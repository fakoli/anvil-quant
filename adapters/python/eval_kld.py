#!/usr/bin/env python3
"""Offline category-sliced logit KLD, perplexity, repetition, and layer-attribution evaluator.

Defaults to `--device auto` (CUDA when available, CPU fallback). Pass `--device cpu`
to force CPU-only evaluation with `CUDA_VISIBLE_DEVICES=""` set before importing PyTorch.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True, type=Path, help="Reference model directory (local)")
    parser.add_argument("--student", required=True, type=Path, help="Quantized student model directory (local)")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "profiles" / "eval" / "default-corpus.json",
        help="Path to categorized JSON corpus or plain text file",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Compute device (default: auto; cpu masks CUDA before torch import)",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "bfloat16", "float16"),
        default="auto",
        help="Model load dtype (auto: float32 on cpu, bfloat16 on cuda)",
    )
    parser.add_argument(
        "--max-tokens-per-category",
        type=int,
        default=192,
        help="Maximum prompt tokens evaluated per corpus category",
    )
    parser.add_argument("--quant-report", type=Path, help="Optional path to quant-report.json")
    parser.add_argument("--generate-prompt", type=str, help="Optional greedy generation prompt")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Max greedy tokens to generate")
    parser.add_argument(
        "--bisect-top-k",
        type=int,
        default=0,
        help="Test restoring top-K suspect layers back to teacher weights to attribute KLD",
    )
    parser.add_argument(
        "--zero-floor",
        action="store_true",
        help="Assert KLD(teacher, teacher) == 0.000000 +/- 1e-6 before scoring student",
    )
    parser.add_argument("--out", type=Path, help="Optional path to write evaluation JSON report")
    parser.add_argument("--json", action="store_true", help="Print JSON output to stdout")
    return parser.parse_args()


def _load_corpus(path: Path) -> dict[str, str]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(raw)
        cats = data.get("categories")
        if not isinstance(cats, dict) or not cats:
            raise ValueError(f"{path} must contain a non-empty 'categories' object")
        return {str(k): str(v) for k, v in cats.items()}
    return {"default": raw}


def _ngram_repetition_ratio(token_ids: list[int], n: int = 4) -> float:
    if len(token_ids) < n:
        return 0.0
    ngrams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    counts = Counter(ngrams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / len(ngrams)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def main() -> int:
    args = _parse_args()

    # Mask CUDA strictly before importing torch when CPU mode is requested.
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import torch
    import torch.nn.functional as F
    from _model_loader import extract_logits, load_model_and_tokenizer

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is not available")

    if args.dtype == "auto":
        load_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    else:
        load_dtype = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }[args.dtype]

    corpus = _load_corpus(args.corpus)
    quant_report_path = args.quant_report or (args.student / "quant-report.json")
    quant_meta: dict[str, Any] = {}
    if quant_report_path.is_file():
        quant_meta = json.loads(quant_report_path.read_text(encoding="utf-8"))

    teacher, tokenizer, arch_kind = load_model_and_tokenizer(args.teacher, load_dtype, device)
    student, _, _ = load_model_and_tokenizer(args.student, load_dtype, device)

    # Pre-tokenize and cache teacher probabilities once per category (speeds up bisection too).
    cached: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        for cat, text in corpus.items():
            enc = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=args.max_tokens_per_category,
            )
            input_ids = enc["input_ids"].to(device)
            if input_ids.shape[1] < 2:
                continue
            t_logits = extract_logits(teacher(input_ids=input_ids))[:, :-1, :].to(torch.float64)
            targets = input_ids[:, 1:]
            t_log_p = F.log_softmax(t_logits, dim=-1)
            t_p = t_log_p.exp()
            t_nll = -t_log_p.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1).squeeze(0)
            t_top1 = t_logits.argmax(dim=-1).squeeze(0)
            cached[cat] = {
                "input_ids": input_ids,
                "targets": targets,
                "t_log_p": t_log_p,
                "t_p": t_p,
                "t_nll": t_nll,
                "t_top1": t_top1,
            }

    if not cached:
        raise ValueError("No valid category sequences with >= 2 tokens were found in corpus")

    def evaluate_student(model: Any) -> tuple[dict[str, Any], float]:
        all_kls: list[float] = []
        all_top128_kls: list[float] = []
        all_t_nll: list[float] = []
        all_s_nll: list[float] = []
        top1_hits = 0
        top5_hits = 0
        hc_total = 0
        hc_flips = 0
        total_tokens = 0
        by_category: dict[str, dict[str, Any]] = {}

        with torch.no_grad():
            for cat, entry in cached.items():
                s_logits = extract_logits(model(input_ids=entry["input_ids"]))[:, :-1, :].to(torch.float64)
                s_log_q = F.log_softmax(s_logits, dim=-1)
                kl_vec = (entry["t_p"] * (entry["t_log_p"] - s_log_q)).sum(dim=-1).squeeze(0)
                k128 = min(128, s_logits.shape[-1])
                top_vals, top_idx = torch.topk(entry["t_p"], k=k128, dim=-1)
                t_log_top = entry["t_log_p"].gather(dim=-1, index=top_idx)
                s_log_top = s_log_q.gather(dim=-1, index=top_idx)
                kl128_vec = (top_vals * (t_log_top - s_log_top)).sum(dim=-1).squeeze(0)
                t_max_p = entry["t_p"].max(dim=-1).values.squeeze(0)
                s_nll = -s_log_q.gather(dim=-1, index=entry["targets"].unsqueeze(-1)).squeeze(-1).squeeze(0)

                s_top1 = s_logits.argmax(dim=-1).squeeze(0)
                s_top5 = torch.topk(s_logits, k=min(5, s_logits.shape[-1]), dim=-1).indices.squeeze(0)
                t_top1 = entry["t_top1"]

                hc_mask = t_max_p >= 0.90
                hc_total += int(hc_mask.sum().item())
                hc_flips += int(((s_top1 != t_top1) & hc_mask).sum().item())

                cat_kls = [float(x) for x in kl_vec.tolist()]
                cat_kls128 = [float(x) for x in kl128_vec.tolist()]
                cat_t_nll = [float(x) for x in entry["t_nll"].tolist()]
                cat_s_nll = [float(x) for x in s_nll.tolist()]
                cat_tokens = len(cat_kls)
                cat_top1_hits = int((s_top1 == t_top1).sum().item())
                cat_top5_hits = int((s_top5 == t_top1.unsqueeze(-1)).any(dim=-1).sum().item())

                t_ppl = math.exp(sum(cat_t_nll) / cat_tokens)
                s_ppl = math.exp(sum(cat_s_nll) / cat_tokens)
                cat_top1_agree = cat_top1_hits / cat_tokens
                by_category[cat] = {
                    "tokens": cat_tokens,
                    "mean_kl_divergence": sum(cat_kls) / cat_tokens,
                    "top128_kl_divergence": sum(cat_kls128) / cat_tokens,
                    "p95_kl_divergence": _percentile(cat_kls, 95.0),
                    "max_kl_divergence": max(cat_kls),
                    "top1_agreement": cat_top1_agree,
                    "top1_flip_rate": 1.0 - cat_top1_agree,
                    "top5_agreement": cat_top5_hits / cat_tokens,
                    "teacher_perplexity": t_ppl,
                    "student_perplexity": s_ppl,
                }

                all_kls.extend(cat_kls)
                all_top128_kls.extend(cat_kls128)
                all_t_nll.extend(cat_t_nll)
                all_s_nll.extend(cat_s_nll)
                top1_hits += cat_top1_hits
                top5_hits += cat_top5_hits
                total_tokens += cat_tokens

        mean_kl = sum(all_kls) / total_tokens
        mean_kl128 = sum(all_top128_kls) / total_tokens
        teacher_ppl = math.exp(sum(all_t_nll) / total_tokens)
        student_ppl = math.exp(sum(all_s_nll) / total_tokens)
        top1_agree = top1_hits / total_tokens
        summary = {
            "total_tokens": total_tokens,
            "mean_kl_divergence": mean_kl,
            "top128_kl_divergence": mean_kl128,
            "high_conf_flip_rate": (hc_flips / hc_total) if hc_total > 0 else 0.0,
            "p95_kl_divergence": _percentile(all_kls, 95.0),
            "max_kl_divergence": max(all_kls),
            "teacher_perplexity": teacher_ppl,
            "student_perplexity": student_ppl,
            "perplexity_delta": student_ppl - teacher_ppl,
            "perplexity_ratio": student_ppl / teacher_ppl if teacher_ppl > 0 else 0.0,
            "top1_agreement": top1_agree,
            "top1_flip_rate": 1.0 - top1_agree,
            "top5_agreement": top5_hits / total_tokens,
            "by_category": by_category,
        }
        return summary, mean_kl

    zero_floor_kl = None
    if args.zero_floor:
        _, zero_floor_kl = evaluate_student(teacher)
        if abs(zero_floor_kl) > 1e-6:
            raise SystemExit(f"zero-floor check FAILED: KLD(teacher, teacher)={zero_floor_kl:.8f} (> 1e-6)")

    metrics, baseline_mean_kl = evaluate_student(student)

    generation: dict[str, Any] | None = None
    if args.generate_prompt:
        prompt_text = args.generate_prompt.replace("\\n", "\n")
        gen_inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
        prompt_len = gen_inputs["input_ids"].shape[1]
        with torch.no_grad():
            t_out = teacher.generate(
                **gen_inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            s_out = student.generate(
                **gen_inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        t_gen_ids = t_out[0][prompt_len:].tolist()
        s_gen_ids = s_out[0][prompt_len:].tolist()
        rep_ratio = _ngram_repetition_ratio(s_gen_ids, n=4)
        generation = {
            "prompt": prompt_text,
            "teacher_text": tokenizer.decode(t_gen_ids, skip_special_tokens=True),
            "student_text": tokenizer.decode(s_gen_ids, skip_special_tokens=True),
            "student_4gram_repetition_ratio": rep_ratio,
            "loop_detected": rep_ratio >= 0.35,
        }

    layer_attribution: list[dict[str, Any]] = []
    if args.bisect_top_k > 0:
        teacher_params = dict(teacher.named_parameters())
        student_params = dict(student.named_parameters())

        candidates: list[str] = []
        seen: set[str] = set()
        for key in ("worst_sqnr_layers", "top_outlier_layers"):
            for item in quant_meta.get(key, []):
                name = item.get("name")
                if name and name not in seen and name in teacher_params and name in student_params:
                    seen.add(name)
                    candidates.append(name)
        if not candidates:
            candidates = [
                n for n, p in student_params.items() if n in teacher_params and p.ndim >= 2
            ]
        candidates = candidates[: args.bisect_top_k]

        for name in candidates:
            s_param = student_params[name]
            t_param = teacher_params[name]
            backup = s_param.detach().clone()
            with torch.no_grad():
                s_param.copy_(t_param)
            try:
                _, restored_mean_kl = evaluate_student(student)
            finally:
                with torch.no_grad():
                    s_param.copy_(backup)
            reduction = baseline_mean_kl - restored_mean_kl
            recovery_pct = (reduction / baseline_mean_kl * 100.0) if baseline_mean_kl > 0 else 0.0
            layer_attribution.append(
                {
                    "layer": name,
                    "baseline_mean_kl": baseline_mean_kl,
                    "restored_mean_kl": restored_mean_kl,
                    "kld_reduction": reduction,
                    "kld_recovery_pct": recovery_pct,
                }
            )
        layer_attribution.sort(key=lambda r: r["kld_reduction"], reverse=True)

    report: dict[str, Any] = {
        "schema": "anvil-quant-eval-kld/v1",
        "name": args.student.name,
        "architecture_kind": arch_kind,
        "teacher": str(args.teacher),
        "student": str(args.student),
        "device": str(device),
        "dtype": str(load_dtype),
        "backend": quant_meta.get("backend"),
        "method": quant_meta.get("method"),
        "bits": None if quant_meta.get("mixed_precision") else quant_meta.get("bits"),
        "mixed_precision": bool(quant_meta.get("mixed_precision", False)),
        "group_size": quant_meta.get("group_size"),
        "effective_packed_bpw": quant_meta.get("effective_packed_bpw"),
        "overall_sqnr_db": quant_meta.get("overall_sqnr_db"),
        "quantized_ratio": quant_meta.get("quantized_ratio"),
        "zero_floor_kl": zero_floor_kl,
        "metrics": metrics,
        "generation": generation,
        "layer_attribution": layer_attribution,
    }

    rendered = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")

    if args.json or not args.out:
        print(rendered, end="")
    else:
        loop_flag = generation["loop_detected"] if generation else False
        print(
            f"name={report['name']} device={device} bits={report['bits']} "
            f"mean_kl={metrics['mean_kl_divergence']:.6f} p95_kl={metrics['p95_kl_divergence']:.6f} "
            f"top1_flip={metrics['top1_flip_rate']:.4f} ppl={metrics['student_perplexity']:.4f} "
            f"(delta={metrics['perplexity_delta']:+.4f}) loop={loop_flag}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
