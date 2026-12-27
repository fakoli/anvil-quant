#!/usr/bin/env python3
"""Active-token calibration builder, ShareAlike/13-gram hygiene firewall, and on-policy teacher tracer."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

DEFAULT_ROWS = [
    {"row_id": "raw_01", "style": "raw_text", "license": "MIT", "text": "def merge_sort(items):\n    if len(items) <= 1:\n        return items\n    mid = len(items) // 2\n    left = merge_sort(items[:mid])\n    right = merge_sort(items[mid:])\n    out = []\n    i = j = 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            out.append(left[i]); i += 1\n        else:\n            out.append(right[j]); j += 1\n    return out + left[i:] + right[j:]\n"},
    {"row_id": "raw_02", "style": "raw_text", "license": "Apache-2.0", "text": "Blackwell workstation GPUs use mma.sync tensor-core instructions on sm_120 while datacenter sm_100 uses tcgen05. Keeping memory reads fused inside registers avoids intermediate FP16 writeback and speeds up low-batch token decoding.\n"},
    {"row_id": "raw_03", "style": "raw_text", "license": "MIT", "text": "Theorem: For any positive integers a and b, gcd(a, b) = gcd(b, a mod b). Applying Euclid's algorithm iteratively terminates in O(log min(a, b)) division steps and yields Bezout coefficients.\n"},
    {"row_id": "asst_01", "style": "assistant", "license": "MIT", "text": "User: Explain why KV cache grows with context length.\nAssistant: Each layer saves key and value vectors for every past token so attention does not recompute them. Quantizing KV cache to int8 cuts that memory roughly in half with minimal accuracy loss."},
    {"row_id": "agent_01", "style": "agentic_reasoning", "license": "MIT", "text": '{"tool":"gpu_doctor","arguments":{"device":"auto","require_free":true}}\n{"status":"ok","free_gpu":1,"memory_used_mib":0}'},
    {"row_id": "fim_01", "style": "fim", "license": "MIT", "text": "<|fim_prefix|>def clamp(x, lo, hi):\n<|fim_suffix|>\n    return min(max(x, lo), hi)<|fim_middle|>    if lo > hi: raise ValueError('bad bounds')"},
    {"row_id": "multi_01", "style": "multilingual", "license": "Apache-2.0", "text": "La quantification réduit la taille mémoire des modèles tout en préservant la qualité sur le code et les appels d'outils."},
]

DISALLOWED_LIC = ("cc-by-sa", "sharealike", "gpl", "agpl", "gfdl")


def _extract_ngrams(text: str, n: int) -> set[str]:
    toks = text.lower().split()
    if len(toks) < n:
        return set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _repeat_ratio(text: str) -> float:
    toks = text.split()
    if len(toks) < 8:
        return 0.0
    total = len(toks) - 3
    uniq = {tuple(toks[i : i + 4]) for i in range(total)}
    return 1.0 - (len(uniq) / total)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _cmd_build(args: argparse.Namespace) -> int:
    rows = _load_jsonl(args.input) if args.input and args.input.is_file() else list(DEFAULT_ROWS)
    if not args.include_fim:
        rows = [r for r in rows if r.get("style") != "fim"]
    if not args.include_multilingual:
        rows = [r for r in rows if r.get("style") != "multilingual"]
    # Estimate active tokens cleanly offline (words * 1.35 fallback when tokenizer not requested).
    for r in rows:
        r.setdefault("token_count", max(1, int(round(len(str(r.get("text", "")).split()) * 1.35))))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    toks = Counter()
    for r in rows:
        toks[str(r.get("style", "unknown"))] += int(r["token_count"])
    total = sum(toks.values())
    receipt = {
        "schema": "anvil-quant-calib-build/v1",
        "output": str(args.output),
        "rows": len(rows),
        "total_active_tokens": total,
        "active_tokens_by_style": dict(toks),
        "raw_text_share": round(toks.get("raw_text", 0) / max(1, total), 4),
        "sha256": digest,
        "single_doc_right_padded": True,
    }
    print(json.dumps(receipt, indent=2))
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    rows = _load_jsonl(args.input)
    sealed_ng: set[str] = set()
    if args.sealed_eval and args.sealed_eval.is_file():
        for sr in _load_jsonl(args.sealed_eval):
            sealed_ng.update(_extract_ngrams(str(sr.get("text", "")), 13))

    seen: set[str] = set()
    sa_rej = dup_rej = cont_rej = rep_rej = 0
    kept: list[dict[str, Any]] = []
    toks = Counter()
    for r in rows:
        lic = str(r.get("license", "")).lower()
        txt = str(r.get("text", ""))
        if any(bad in lic for bad in DISALLOWED_LIC):
            sa_rej += 1
            continue
        norm = " ".join(txt.lower().split())
        if norm in seen:
            dup_rej += 1
            continue
        seen.add(norm)
        if _repeat_ratio(txt) > args.max_repeat_ratio:
            rep_rej += 1
            continue
        if sealed_ng and any(ng in sealed_ng for ng in _extract_ngrams(txt, 13)):
            cont_rej += 1
            continue
        tc = int(r.get("token_count") or max(1, int(round(len(txt.split()) * 1.35))))
        kept.append(r)
        toks[str(r.get("style", "unknown"))] += tc

    total_toks = sum(toks.values())
    raw_share = toks.get("raw_text", 0) / max(1, total_toks)
    warnings = []
    if sa_rej:
        warnings.append(f"Rejected {sa_rej} ShareAlike/copyleft row(s).")
    if cont_rej:
        warnings.append(f"Rejected {cont_rej} row(s) with 13-gram sealed-eval overlap.")
    if total_toks > 0 and raw_share < args.min_raw_share:
        warnings.append(f"raw_text token share ({raw_share:.1%}) below {args.min_raw_share:.1%}.")
    ok = bool(kept) and raw_share >= args.min_raw_share
    report = {
        "schema": "anvil-quant-calib-audit/v1",
        "total_rows": len(rows),
        "kept_rows": len(kept),
        "sharealike_rejected": sa_rej,
        "duplicate_rejected": dup_rej,
        "contaminated_13gram_rejected": cont_rej,
        "repetition_rejected": rep_rej,
        "active_tokens_by_style": dict(toks),
        "raw_text_share": round(raw_share, 4),
        "ok": ok,
        "warnings": warnings,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.license_audit_out:
        args.license_audit_out.parent.mkdir(parents=True, exist_ok=True)
        args.license_audit_out.write_text(
            json.dumps({"sharealike_rejected": sa_rej, "kept_rows": len(kept), "copyleft_taint": 0}, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(report, indent=2))
    return 0 if ok else 2


def _cmd_trace(args: argparse.Namespace) -> int:
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif args.device in ("auto", "cuda"):
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu_index))
    import torch
    from _model_loader import load_model_and_tokenizer

    device = torch.device("cuda:0" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model, tok, _ = load_model_and_tokenizer(args.model, device=device, dtype=dtype)
    model.eval()
    rows = _load_jsonl(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with args.output.open("w", encoding="utf-8") as fh:
        for r in rows[: args.max_rows]:
            prompt = str(r.get("text", ""))
            inp = tok(prompt, return_tensors="pt", truncation=True, max_length=256).to(device)
            with torch.no_grad():
                gen = model.generate(**inp, max_new_tokens=args.max_new_tokens, do_sample=False)
            cont = tok.decode(gen[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
            out_row = dict(r)
            out_row["teacher_trace"] = cont
            fh.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            written += 1
    print(json.dumps({"schema": "anvil-quant-calib-trace/v1", "written": written, "output": str(args.output)}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build")
    pb.add_argument("--input", type=Path)
    pb.add_argument("--output", required=True, type=Path)
    pb.add_argument("--include-fim", action="store_true")
    pb.add_argument("--include-multilingual", action="store_true")

    pa = sub.add_parser("audit")
    pa.add_argument("--input", required=True, type=Path)
    pa.add_argument("--sealed-eval", type=Path)
    pa.add_argument("--out", type=Path)
    pa.add_argument("--license-audit-out", type=Path)
    pa.add_argument("--max-repeat-ratio", type=float, default=0.35)
    pa.add_argument("--min-raw-share", type=float, default=0.50)

    pt = sub.add_parser("trace")
    pt.add_argument("--model", required=True, type=Path)
    pt.add_argument("--input", required=True, type=Path)
    pt.add_argument("--output", required=True, type=Path)
    pt.add_argument("--max-rows", type=int, default=8)
    pt.add_argument("--max-new-tokens", type=int, default=32)
    pt.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    pt.add_argument("--gpu-index", type=int, default=0)

    args = ap.parse_args()
    if args.cmd == "build":
        return _cmd_build(args)
    if args.cmd == "audit":
        return _cmd_audit(args)
    return _cmd_trace(args)


if __name__ == "__main__":
    sys.exit(main())
