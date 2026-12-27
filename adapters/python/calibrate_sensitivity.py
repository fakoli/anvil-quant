#!/usr/bin/env python3
"""One-shot activation-weighted sensitivity calibrator for DP mixed-precision allocation.

Runs a single forward pass over a local calibration corpus, capturing diagonal
input activation energy (`H_diag = E[x^2]`) per `nn.Linear` module via forward
hooks, then evaluates candidate bit-widths `[2, 3, 4, 6, 8, 16]` on GPU or CPU.
Emits `anvil-quant-sensitivity/v1` JSON directly consumable by `anvil-quant allocate`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Local base model directory")
    parser.add_argument("--out", required=True, type=Path, help="Output sensitivity JSON path")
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
        help="Model load dtype (auto: bfloat16 on cuda, float32 on cpu)",
    )
    parser.add_argument("--group-size", type=int, default=64, help="Quantization group size")
    parser.add_argument(
        "--method",
        choices=("hadamard", "hadamard-asym", "clip", "rtn"),
        default="hadamard",
        help="Quantization algorithm: hadamard (default), hadamard-asym (full [0,2^b-1] range), clip, or rtn",
    )
    parser.add_argument("--max-tokens-per-category", type=int, default=192, help="Max tokens per category")
    parser.add_argument("--min-tensor-elements", type=int, default=1024, help="Skip tiny layers below this size")
    parser.add_argument("--json", action="store_true", help="Print compact summary JSON to stdout")
    return parser.parse_args()


def _load_texts(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(raw)
        cats = data.get("categories")
        if isinstance(cats, dict) and cats:
            return [str(v) for v in cats.values()]
    return [raw]


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _build_hadamard_basis(length: int, torch: Any, device: Any) -> tuple[Any, Any]:
    """Build exact normalized Sylvester Hadamard matrix and matching Rademacher signs."""
    idx = torch.arange(length, dtype=torch.int64, device=device)
    hashed = (idx * 0x9E3779B1) & 0xFFFFFFFF
    signs = torch.where((hashed >> 31) == 0, 1.0, -1.0).to(torch.float32)

    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < length:
        top = torch.cat([h, h], dim=1)
        bot = torch.cat([h, -h], dim=1)
        h = torch.cat([top, bot], dim=0)
    h = h / (float(length) ** 0.5)
    return signs, h


CLIP_ALPHAS = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00)


def _quantize_groups_with_method(
    w_groups: Any,
    max_abs: Any,
    bits: int,
    method: str,
    torch: Any,
) -> Any:
    """Quantize and dequantize groups using exact MSE-optimal clipping (sym/asym or RTN)."""
    if method == "hadamard-asym":
        qmax_u = float((1 << bits) - 1)
        min_v = w_groups.amin(dim=1, keepdim=True)
        max_v = w_groups.amax(dim=1, keepdim=True)
        mid = 0.5 * (min_v + max_v)
        half_base = 0.5 * (max_v - min_v)
        best_dq = torch.empty_like(w_groups)
        best_err = torch.full((w_groups.shape[0],), float("inf"), device=w_groups.device, dtype=torch.float32)
        zero_mask = half_base.squeeze(1) == 0.0
        for alpha in CLIP_ALPHAS:
            half = half_base * alpha
            lo = mid - half
            scale = torch.where(half == 0.0, torch.ones_like(half), (2.0 * half) / qmax_u)
            cand = lo + torch.clamp(torch.round((w_groups - lo) / scale), 0.0, qmax_u) * scale
            err = ((w_groups - cand) ** 2).sum(dim=1)
            if alpha == CLIP_ALPHAS[0]:
                best_err = err
                best_dq.copy_(cand)
            else:
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                if better.any():
                    best_dq[better] = cand[better]
        if zero_mask.any():
            best_dq[zero_mask] = mid[zero_mask].expand(-1, w_groups.shape[1])[zero_mask]
        return best_dq

    qmax = float((1 << (bits - 1)) - 1)
    if method == "rtn":
        scale = torch.where(max_abs == 0.0, torch.ones_like(max_abs), max_abs / qmax)
        return torch.clamp(torch.round(w_groups / scale), -qmax, qmax) * scale

    # Memory-bounded streaming search over clip ratios to avoid allocating a [G, K] tensor on 7B MLP layers.
    best_dq = torch.empty_like(w_groups)
    best_err = torch.full((w_groups.shape[0],), float("inf"), device=w_groups.device, dtype=torch.float32)
    zero_mask = max_abs.squeeze(1) == 0.0
    for alpha in CLIP_ALPHAS:
        scale = torch.where(max_abs == 0.0, torch.ones_like(max_abs), (max_abs * alpha) / qmax)
        cand = torch.clamp(torch.round(w_groups / scale), -qmax, qmax) * scale
        err = ((w_groups - cand) ** 2).sum(dim=1)
        if alpha == CLIP_ALPHAS[0]:
            best_err = err
            best_dq.copy_(cand)
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            if better.any():
                best_dq[better] = cand[better]
    if zero_mask.any():
        best_dq[zero_mask] = 0.0
    return best_dq


def _should_skip_linear(weight_name: str, keep_patterns: tuple[str, ...]) -> bool:
    lower = weight_name.lower()
    return any(p in lower for p in keep_patterns)


def main() -> int:
    args = _parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import torch
    import torch.nn as nn
    from _model_loader import (
        DEFAULT_KEEP_PATTERNS,
        extract_logits,
        load_model_and_tokenizer,
    )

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

    keep_patterns = DEFAULT_KEEP_PATTERNS
    candidate_bits = [2, 3, 4, 6, 8, 16]
    group_size = args.group_size

    model, tokenizer, arch_kind = load_model_and_tokenizer(args.model, load_dtype, device)

    # Track per-input-channel activation energy H_diag = mean(x^2) via forward hooks.
    act_sq_sum: dict[str, torch.Tensor] = {}
    act_count: dict[str, int] = {}
    handles = []

    linear_modules: list[tuple[str, nn.Linear]] = []
    for mod_name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            weight_name = f"{mod_name}.weight"
            if mod.weight.numel() < args.min_tensor_elements or _should_skip_linear(weight_name, keep_patterns):
                continue
            linear_modules.append((weight_name, mod))

            def make_hook(key: str):
                def _hook(_m: nn.Module, inputs: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
                    x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).to(torch.float32)
                    sq = (x * x).sum(dim=0)
                    if key not in act_sq_sum:
                        act_sq_sum[key] = sq.clone()
                        act_count[key] = x.shape[0]
                    else:
                        act_sq_sum[key].add_(sq)
                        act_count[key] += x.shape[0]
                return _hook

            handles.append(mod.register_forward_hook(make_hook(weight_name)))

    texts = _load_texts(args.corpus)
    calibration_tokens = 0
    with torch.no_grad():
        for text in texts:
            enc = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=args.max_tokens_per_category,
            )
            input_ids = enc["input_ids"].to(device)
            if input_ids.shape[1] < 2:
                continue
            calibration_tokens += int(input_ids.shape[1])
            _ = extract_logits(model(input_ids=input_ids))

    for h in handles:
        h.remove()

    # Match total/kept parameter accounting with quant-core defaults.
    eligible_names = {name for name, _ in linear_modules}
    total_model_params = 0
    kept_params = 0
    for pname, param in model.named_parameters():
        n = int(param.numel())
        total_model_params += n
        if pname not in eligible_names:
            kept_params += n

    # Vectorized groupwise quant error weighted by diagonal Hessian H_diag.
    use_hadamard = args.method in ("hadamard", "hadamard-asym") and _is_power_of_two(group_size)
    had_signs, had_mat = (
        _build_hadamard_basis(group_size, torch, device) if use_hadamard else (None, None)
    )
    layers_out: list[dict[str, Any]] = []
    with torch.no_grad():
        for weight_name, mod in linear_modules:
            w = mod.weight.detach().to(torch.float32)
            out_features, in_features = w.shape
            elements = int(w.numel())

            if weight_name in act_sq_sum and act_count.get(weight_name, 0) > 0:
                h_diag = act_sq_sum[weight_name] / float(act_count[weight_name])
                act_rms = float(torch.sqrt(h_diag.mean().clamp(min=0.0)).item())
            else:
                h_diag = torch.ones(in_features, device=w.device, dtype=torch.float32)
                act_rms = 1.0

            # Compute excess kurtosis over flattened weight matrix.
            flat = w.reshape(-1)
            mu = flat.mean()
            centered = flat - mu
            var = (centered * centered).mean()
            if float(var.item()) > 0.0:
                kurtosis = float((((centered ** 4).mean()) / (var * var) - 3.0).item())
            else:
                kurtosis = 0.0

            # Expand H_diag across rows: shape [out_features, in_features]
            # Pad flattened tensor to multiple of group_size so grouping matches quant-core exactly.
            rem = elements % group_size
            pad = (group_size - rem) if rem else 0
            w_flat = flat if pad == 0 else torch.nn.functional.pad(flat, (0, pad))
            h_expanded = h_diag.unsqueeze(0).expand(out_features, in_features).reshape(-1)
            h_flat = h_expanded if pad == 0 else torch.nn.functional.pad(h_expanded, (0, pad))

            w_groups = w_flat.view(-1, group_size)
            if use_hadamard:
                work_groups = (w_groups * had_signs) @ had_mat
                # Keep unrotated tail if the final group was padded (non-power-of-two real tail in quant-core).
                if pad != 0:
                    work_groups = work_groups.clone()
                    work_groups[-1] = w_groups[-1]
            else:
                work_groups = w_groups
            max_abs = work_groups.abs().amax(dim=1, keepdim=True)
            w_valid_64 = flat.to(torch.float64)
            h_valid_64 = h_flat[:elements].to(torch.float64)
            sig_energy = float(((w_valid_64 ** 2) * h_valid_64).sum().item())

            options: list[dict[str, Any]] = []
            for bits in candidate_bits:
                if bits == 16:
                    options.append(
                        {
                            "bits": 16,
                            "effective_bpw": 16.0,
                            "weighted_error": 0.0,
                        }
                    )
                    continue
                dq_work = _quantize_groups_with_method(
                    work_groups,
                    max_abs,
                    bits,
                    args.method,
                    torch,
                )
                if use_hadamard:
                    dq = (dq_work @ had_mat) * had_signs
                    if pad != 0:
                        dq[-1] = dq_work[-1]
                else:
                    dq = dq_work
                diff = (w_groups - dq).reshape(-1)[:elements]
                # Dimensionless output-relative activation-weighted NMSE so high-norm
                # MLP layers do not drown out sensitive attention layers.
                raw_err = float(((diff.to(torch.float64) ** 2) * h_valid_64).sum().item())
                rel_err = raw_err / max(sig_energy, 1e-12)
                extra_meta = 32.0 if args.method == "hadamard-asym" else 16.0
                options.append(
                    {
                        "bits": bits,
                        "effective_bpw": float(bits) + extra_meta / float(group_size),
                        "weighted_error": rel_err,
                    }
                )

            layers_out.append(
                {
                    "name": weight_name,
                    "elements": elements,
                    "orig_bits": 16,
                    "kurtosis": kurtosis,
                    "activation_rms": act_rms,
                    "options": options,
                }
            )

    profile = {
        "schema": "anvil-quant-sensitivity/v1",
        "model_name": args.model.name,
        "architecture_kind": arch_kind,
        "method": args.method,
        "calibration_tokens": calibration_tokens,
        "group_size": group_size,
        "total_model_params": total_model_params,
        "kept_params": kept_params,
        "kept_avg_bits": 16.0,
        "layers": layers_out,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")

    summary = {
        "schema": profile["schema"],
        "device": str(device),
        "dtype": str(load_dtype),
        "calibration_tokens": calibration_tokens,
        "layers_calibrated": len(layers_out),
        "out": str(args.out),
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Calibrated {len(layers_out)} layers over {calibration_tokens} tokens "
            f"on {device} ({load_dtype}) -> {args.out}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
