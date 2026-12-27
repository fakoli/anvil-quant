#!/usr/bin/env python3
"""Blockwise Hessian-compensated GPTQ quantizer (GPU/CPU, CPU-accumulated Hessians for low VRAM).

Captures per-layer input Hessians H = (2/N) * X^T X over a local calibration corpus,
then applies blockwise asymmetric MSE-clipped quantization with exact Cholesky error
compensation so quantization error in early weights is absorbed by remaining weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from _model_loader import (
    DEFAULT_KEEP_PATTERNS,
    extract_logits,
    load_model_and_tokenizer,
    should_skip_linear,
)

CLIP_ALPHAS = (0.70, 0.78, 0.85, 0.92, 0.96, 1.00)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Local base model directory")
    parser.add_argument("--output", required=True, type=Path, help="Output fake-quant directory")
    parser.add_argument("--bits", type=int, default=3, help="Uniform bit-width (2..=8)")
    parser.add_argument("--bit-map", type=Path, help="Optional anvil-quant-bitmap/v1 JSON overrides")
    parser.add_argument("--group-size", type=int, default=64, help="Quantization group size")
    parser.add_argument("--block-size", type=int, default=128, help="GPTQ Hessian update block size")
    parser.add_argument("--damp", type=float, default=0.01, help="Base Hessian diagonal damping ratio")
    parser.add_argument("--max-tokens-per-category", type=int, default=192)
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "profiles" / "eval" / "default-corpus.json",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "float32", "bfloat16", "float16"), default="auto")
    parser.add_argument("--min-tensor-elements", type=int, default=1024)
    parser.add_argument("--extra-keep", action="append", default=[])
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def _load_texts(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(raw)
        cats = data.get("categories")
        if isinstance(cats, dict) and cats:
            return [str(v) for v in cats.values()]
    return [raw]


def _find_asym_mse_scale_zero(col_group: Any, bits: int, torch: Any) -> tuple[Any, Any]:
    """Per-row asymmetric scale & zero-point minimizing MSE over CLIP_ALPHAS."""
    qmax = float((1 << bits) - 1)
    min_v = col_group.amin(dim=1, keepdim=True)
    max_v = col_group.amax(dim=1, keepdim=True)
    mid = 0.5 * (min_v + max_v)
    half_base = 0.5 * (max_v - min_v)
    best_scale = torch.where(half_base == 0.0, torch.ones_like(half_base), (2.0 * half_base) / qmax)
    best_lo = min_v.clone()
    best_err = torch.full((col_group.shape[0],), float("inf"), device=col_group.device, dtype=torch.float32)

    for alpha in CLIP_ALPHAS:
        half = half_base * alpha
        lo = mid - half
        scale = torch.where(half == 0.0, torch.ones_like(half), (2.0 * half) / qmax)
        q = torch.clamp(torch.round((col_group - lo) / scale), 0.0, qmax)
        dq = lo + q * scale
        err = ((col_group - dq) ** 2).sum(dim=1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better.unsqueeze(1), scale, best_scale)
        best_lo = torch.where(better.unsqueeze(1), lo, best_lo)
    return best_scale, best_lo


def _gptq_quantize_weight(
    w_orig: Any,
    h_cpu: Any,
    bits: int,
    group_size: int,
    block_size: int,
    damp_base: float,
    torch: Any,
) -> tuple[Any, float, float, float]:
    """Run blockwise Cholesky GPTQ with asymmetric MSE-clipped per-group scales."""
    w = w_orig.detach().to(torch.float32).clone()
    rows, cols = w.shape
    h = h_cpu.to(device=w.device, dtype=torch.float32).clone()

    diag = torch.diagonal(h)
    dead = diag == 0.0
    if dead.any():
        h[dead, dead] = 1.0
        w[:, dead] = 0.0

    diag_mean = float(torch.mean(torch.diagonal(h)).item())
    if diag_mean <= 0.0:
        diag_mean = 1.0

    # Progressive damping fallback for near-singular Hessians.
    h_inv_upper = None
    for mult in (1.0, 5.0, 10.0, 50.0):
        try:
            h_d = h.clone()
            idx = torch.arange(cols, device=w.device)
            h_d[idx, idx] += damp_base * mult * diag_mean
            chol = torch.linalg.cholesky(h_d)
            h_inv = torch.cholesky_inverse(chol)
            h_inv_upper = torch.linalg.cholesky(h_inv, upper=True)
            break
        except RuntimeError:
            continue

    if h_inv_upper is None:
        # Rare fallback: diagonal-only asymmetric MSE quantization.
        h_inv_upper = torch.eye(cols, device=w.device, dtype=torch.float32)

    qmax = float((1 << bits) - 1)
    q_out = torch.zeros_like(w)

    for i1 in range(0, cols, block_size):
        i2 = min(i1 + block_size, cols)
        cnt = i2 - i1
        w1 = w[:, i1:i2].clone()
        q1 = torch.zeros_like(w1)
        err1 = torch.zeros_like(w1)
        hinv1 = h_inv_upper[i1:i2, i1:i2]

        cur_scale = None
        cur_lo = None
        for i in range(cnt):
            col_abs = i1 + i
            if col_abs % group_size == 0 or cur_scale is None:
                g_end = min(i + group_size, cnt)
                if g_end == cnt and (col_abs + group_size <= cols):
                    # Use remaining block slice or full unquantized window for group stats.
                    cur_scale, cur_lo = _find_asym_mse_scale_zero(w[:, col_abs : col_abs + group_size], bits, torch)
                else:
                    cur_scale, cur_lo = _find_asym_mse_scale_zero(w1[:, i:g_end], bits, torch)
            wj = w1[:, i : i + 1]
            q = torch.clamp(torch.round((wj - cur_lo) / cur_scale), 0.0, qmax)
            dq = cur_lo + q * cur_scale
            q1[:, i : i + 1] = dq
            denom = hinv1[i, i].clamp(min=1e-8)
            err = (wj - dq) / denom
            err1[:, i : i + 1] = err
            if i + 1 < cnt:
                w1[:, i + 1 :] -= err * hinv1[i : i + 1, i + 1 :]

        q_out[:, i1:i2] = q1
        if i2 < cols:
            w[:, i2:] -= err1 @ h_inv_upper[i1:i2, i2:]

    diff = w_orig.to(torch.float64) - q_out.to(torch.float64)
    sig = float((w_orig.to(torch.float64) ** 2).sum().item())
    noise = float((diff ** 2).sum().item())
    mse = noise / max(int(w_orig.numel()), 1)
    max_abs_err = float(diff.abs().max().item()) if w_orig.numel() else 0.0
    sqnr = 120.0 if noise == 0.0 else (0.0 if sig == 0.0 else 10.0 * math.log10(sig / noise))
    return q_out.to(w_orig.dtype), mse, max_abs_err, sqnr


import math  # noqa: E402


def _write_sha256sums(out_dir: Path) -> tuple[int, int]:
    files = sorted(
        p for p in out_dir.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS" and not any(part.startswith(".") for part in p.relative_to(out_dir).parts)
    )
    lines: list[str] = []
    total_bytes = 0
    for p in files:
        h = hashlib.sha256()
        with p.open("rb") as fh:
            while chunk := fh.read(1024 * 1024):
                h.update(chunk)
                total_bytes += len(chunk)
        rel = p.relative_to(out_dir).as_posix()
        lines.append(f"{h.hexdigest()}  {rel}\n")
    (out_dir / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")
    return len(files), total_bytes


def main() -> int:
    args = _parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import torch
    import torch.nn as nn
    from safetensors.torch import load_file, save_file

    t0 = time.perf_counter()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is not available")

    load_dtype = (
        (torch.bfloat16 if device.type == "cuda" else torch.float32)
        if args.dtype == "auto"
        else {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    )

    bit_overrides: dict[str, int] = {}
    if args.bit_map and args.bit_map.is_file():
        bm = json.loads(args.bit_map.read_text(encoding="utf-8"))
        bit_overrides = {str(k): int(v) for k, v in bm.get("assignments", {}).items()}

    keep_patterns = DEFAULT_KEEP_PATTERNS + tuple(p.lower() for p in args.extra_keep if p)
    model, tokenizer, arch_kind = load_model_and_tokenizer(args.input, load_dtype, device)

    # Collect eligible nn.Linear layers and accumulate Hessians on CPU float32 to keep VRAM low.
    linear_modules: dict[str, nn.Linear] = {}
    hessians: dict[str, torch.Tensor] = {}
    samples: dict[str, int] = {}
    handles = []

    for mod_name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            wname = f"{mod_name}.weight"
            if mod.weight.numel() < args.min_tensor_elements:
                continue
            ov = bit_overrides.get(wname)
            if ov is not None and ov >= 16:
                continue
            if ov is None and should_skip_linear(wname, keep_patterns):
                continue
            linear_modules[wname] = mod

            def make_hook(key: str, in_dim: int):
                def _hook(_m: nn.Module, inputs: tuple[torch.Tensor, ...], _out: Any) -> None:
                    x = inputs[0].detach().reshape(-1, in_dim).to(torch.float32)
                    n = int(x.shape[0])
                    if n == 0:
                        return
                    h_add = (x.t() @ x).to("cpu")
                    if key not in hessians:
                        hessians[key] = h_add
                        samples[key] = n
                    else:
                        hessians[key].add_(h_add)
                        samples[key] += n
                return _hook

            handles.append(mod.register_forward_hook(make_hook(wname, mod.in_features)))

    texts = _load_texts(args.corpus)
    calib_tokens = 0
    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=args.max_tokens_per_category)
            input_ids = enc["input_ids"].to(device)
            if input_ids.shape[1] < 2:
                continue
            calib_tokens += int(input_ids.shape[1])
            _ = extract_logits(model(input_ids=input_ids))

    for h in handles:
        h.remove()

    # Quantize eligible weights in-place using Hessian compensation.
    quantized_weights: dict[str, torch.Tensor] = {}
    tensor_stats: list[dict[str, Any]] = []
    total_sig = 0.0
    total_noise = 0.0
    quantized_params = 0
    quant_bits_acc = 0.0
    total_model_params = 0
    orig_bits_acc = 0.0

    for pname, param in model.named_parameters():
        n = int(param.numel())
        total_model_params += n
        orig_bits_acc += n * 16.0

    print(f"GPTQ calibrating done ({len(linear_modules)} layers, {calib_tokens} tokens, arch={arch_kind}). Quantizing...")
    with torch.no_grad():
        for idx, (wname, mod) in enumerate(linear_modules.items(), 1):
            bits = int(bit_overrides.get(wname, args.bits))
            bits = max(2, min(8, bits))
            w_orig = mod.weight.detach()
            in_dim = w_orig.shape[1]
            if wname in hessians and samples.get(wname, 0) > 0:
                h_cpu = hessians.pop(wname) * (2.0 / float(samples[wname]))
            else:
                h_cpu = torch.eye(in_dim, dtype=torch.float32)

            q_w, mse, max_err, sqnr = _gptq_quantize_weight(
                w_orig, h_cpu, bits, args.group_size, args.block_size, args.damp, torch
            )
            quantized_weights[wname] = q_w.to("cpu")
            elems = int(w_orig.numel())
            sig_e = float((w_orig.to(torch.float64) ** 2).sum().item())
            total_sig += sig_e
            total_noise += mse * elems
            quantized_params += elems
            # Asymmetric scale + zero overhead per group = 32 bits / group_size.
            quant_bits_acc += elems * (float(bits) + 32.0 / float(args.group_size))

            tensor_stats.append(
                {
                    "name": wname,
                    "shape": list(w_orig.shape),
                    "dtype": str(w_orig.dtype),
                    "quantized": True,
                    "elements": elems,
                    "bits": bits,
                    "rms": 0.0,
                    "max_abs": float(w_orig.abs().max().item()),
                    "crest_factor": 0.0,
                    "kurtosis": 0.0,
                    "mse": mse,
                    "max_abs_err": max_err,
                    "sqnr_db": sqnr,
                }
            )
            if idx % 50 == 0 or idx == len(linear_modules):
                print(f"  [GPTQ layer {idx}/{len(linear_modules)}] {wname} ({bits}-bit, {sqnr:.2f} dB)")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Copy auxiliary files and rewrite safetensors shards preserving exact source layout.
    args.output.mkdir(parents=True, exist_ok=True)
    shards = sorted(p for p in args.input.glob("*.safetensors"))
    for p in sorted(args.input.iterdir()):
        if p.name.startswith(".") or p.name in ("SHA256SUMS", "quant-report.json"):
            continue
        if p.is_file() and p.suffix != ".safetensors":
            shutil.copy2(p, args.output / p.name)
            try:
                os.chmod(args.output / p.name, 0o644)
            except OSError:
                pass

    for s_idx, shard in enumerate(shards, 1):
        print(f"  [shard {s_idx}/{len(shards)}] writing {shard.name}")
        data = load_file(str(shard))
        for k in list(data.keys()):
            if k in quantized_weights:
                data[k] = quantized_weights[k].to(data[k].dtype)
        save_file(data, str(args.output / shard.name), metadata={
            "anvil_quant_backend": f"gptq-{device.type}",
            "anvil_quant_method": "gptq",
            "anvil_quant_bits": str(args.bits),
            "anvil_quant_group_size": str(args.group_size),
            "anvil_quant_format": "fake_quant",
        })

    kept_params = max(0, total_model_params - quantized_params)
    packed_bits_total = quant_bits_acc + kept_params * 16.0
    eff_bpw = packed_bits_total / max(total_model_params, 1)
    overall_mse = total_noise / max(quantized_params, 1)
    overall_sqnr = 120.0 if total_noise == 0.0 else (0.0 if total_sig == 0.0 else 10.0 * math.log10(total_sig / total_noise))

    worst_sqnr = sorted(tensor_stats, key=lambda t: t["sqnr_db"])[:5]
    distinct_bits = {t["bits"] for t in tensor_stats}
    report = {
        "schema": "anvil-quant-report/v1",
        "backend": f"gptq-{device.type}",
        "architecture_kind": arch_kind,
        "format": "fake_quant",
        "method": "gptq",
        "bits": args.bits,
        "mixed_precision": len(distinct_bits) > 1 or bool(bit_overrides),
        "group_size": args.group_size,
        "elapsed_secs": time.perf_counter() - t0,
        "total_params": total_model_params,
        "quantized_params": quantized_params,
        "kept_params": kept_params,
        "quantized_ratio": quantized_params / max(total_model_params, 1),
        "original_avg_bpw": orig_bits_acc / max(total_model_params, 1),
        "effective_packed_bpw": eff_bpw,
        "overall_mse": overall_mse,
        "overall_sqnr_db": overall_sqnr,
        "worst_sqnr_layers": worst_sqnr,
        "top_outlier_layers": worst_sqnr,
        "recommended_overrides": [w["name"] for w in worst_sqnr],
        "tensors": tensor_stats,
        "output_files": 0,
        "total_output_bytes": 0,
    }
    (args.output / "quant-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_files, out_bytes = _write_sha256sums(args.output)
    report["output_files"] = out_files
    report["total_output_bytes"] = out_bytes
    (args.output / "quant-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"backend=gptq-{device.type} method=gptq arch={arch_kind} bits={args.bits} "
            f"group={args.group_size} eff_bpw={eff_bpw:.2f} sqnr={overall_sqnr:.2f}dB "
            f"quantized={quantized_params}/{total_model_params} elapsed={report['elapsed_secs']:.2f}s"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
