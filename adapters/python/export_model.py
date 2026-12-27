#!/usr/bin/env python3
"""Multi-target serving exporter: FLARE, FLARE rebuild, Basalt, FITQ 2.0, GGUF v3, compressed-tensors, FP8, NVFP4, AWQ, and GPTQ."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

IGNORE_TOKENS = (
    "lm_head",
    "embed_tokens",
    "norm",
    "router",
    "vision",
    "visual",
    "mm_projector",
    "multi_modal",
    "merger",
    "mtp",
)

# Standard NVIDIA E2M1 (FP4) non-negative magnitudes for indices 0..7.
_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        choices=(
            "flare",
            "flare-rebuild",
            "basalt",
            "fitq2",
            "gguf",
            "compressed-tensors",
            "fp8",
            "nvfp4",
            "mxfp4",
            "mxfp8",
            "awq",
            "gptq",
        ),
        default="flare",
    )
    parser.add_argument("--source", required=True, type=Path, help="Local source model directory or signed core")
    parser.add_argument("--output", required=True, type=Path, help="Target export directory or output file path")
    parser.add_argument("--recipe", type=Path, help="TOML recipe (required for --target flare / flare-rebuild)")
    parser.add_argument("--bits", type=int, default=4, help="Bit-width for gguf/compressed-tensors/awq/gptq")
    parser.add_argument("--group-size", type=int, default=64, help="Group size for grouped int formats")
    parser.add_argument("--target-bpw", type=float, default=3.0, help="Target BPW for --target fitq2")
    parser.add_argument("--heal", action="store_true", help="Enable +0 B healing for --target fitq2")
    parser.add_argument("--calibrated", action="store_true", help="Use MSE-optimal block-16 scale search for nvfp4 (beats naive amax/6)")
    parser.add_argument("--csf-scales", action="store_true", help="Verify lossless CSF palette compression on block scales (0-byte-diff check)")
    parser.add_argument("--external", action="store_true", help="For --target gguf: invoke external convert_hf_to_gguf.py + llama-quantize")
    parser.add_argument("--ignition-bin", default="ignition")
    parser.add_argument("--form", choices=("directory", "packed"), default="directory", help="FLARE payload form")
    parser.add_argument("--deployment", help="Signed deployment_id for --target flare-rebuild")
    parser.add_argument("--gpus", help="Comma-separated GPU indices for --target flare / flare-rebuild")
    parser.add_argument("--basalt-repo", type=Path, default=Path("basalt"), help="Local Basalt checkout")
    parser.add_argument("--workers", type=int, default=16, help="Worker count for Basalt conversion")
    parser.add_argument("--execute", action="store_true", help="Execute export (default: dry-run preview)")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def _is_eligible_linear(name: str, tensor: Any) -> bool:
    low = name.lower()
    return (
        name.endswith(".weight")
        and tensor.ndim == 2
        and tensor.numel() >= 1024
        and not any(tok in low for tok in IGNORE_TOKENS)
    )


def _write_sha256sums(output: Path) -> None:
    sums = []
    for p in sorted(output.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS" and not p.name.startswith("."):
            h = hashlib.sha256()
            with p.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            sums.append(f"{h.hexdigest()}  {p.name}\n")
    (output / "SHA256SUMS").write_text("".join(sums), encoding="utf-8")


def _export_safetensors_format(
    target: str,
    source: Path,
    output: Path,
    qcfg: dict[str, Any],
    execute: bool,
    pack_fn: Callable[[str, Any, Any], dict[str, Any]],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": "anvil-quant-export/v1",
        "target": target,
        "dry_run": not execute,
        "source": str(source),
        "output": str(output),
        "quantization_config": qcfg,
    }
    if not execute:
        return payload

    import torch
    from safetensors.torch import load_file, save_file

    output.mkdir(parents=True, exist_ok=True)
    for p in sorted(source.iterdir()):
        if p.name.startswith(".") or p.name == "SHA256SUMS" or p.suffix == ".safetensors":
            continue
        if p.is_file():
            shutil.copy2(p, output / p.name)

    cfg_path = output / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    cfg["quantization_config"] = qcfg
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    shards = sorted(source.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"no .safetensors shards found in {source}")

    weight_map: dict[str, str] = {}
    total_bytes = 0
    packed_count = 0
    for shard in shards:
        data = load_file(str(shard))
        out_tensors: dict[str, Any] = {}
        for name, tensor in data.items():
            if _is_eligible_linear(name, tensor):
                emitted = pack_fn(name, tensor, torch)
                for k, v in emitted.items():
                    vc = v.contiguous()
                    out_tensors[k] = vc
                    weight_map[k] = shard.name
                    total_bytes += vc.numel() * vc.element_size()
                packed_count += 1
            else:
                tc = tensor.contiguous()
                out_tensors[name] = tc
                weight_map[name] = shard.name
                total_bytes += tc.numel() * tc.element_size()
        save_file(out_tensors, str(output / shard.name), metadata={"format": "pt"})

    idx_path = output / "model.safetensors.index.json"
    if idx_path.is_file():
        idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
        idx_data.setdefault("metadata", {})["total_size"] = total_bytes
        idx_data["weight_map"] = weight_map
        idx_path.write_text(json.dumps(idx_data, indent=2) + "\n", encoding="utf-8")

    _write_sha256sums(output)
    payload["packed_layers"] = packed_count
    payload["total_tensor_bytes"] = total_bytes
    return payload


def _pack_int_symmetric(w: Any, bits: int, group_size: int, torch: Any) -> tuple[Any, Any]:
    out_f, in_f = w.shape
    pad = (group_size - (in_f % group_size)) % group_size
    if pad:
        w = torch.nn.functional.pad(w, (0, pad))
    padded_in = w.shape[1]
    groups = padded_in // group_size
    wg = w.view(out_f, groups, group_size).to(torch.float32)
    qmax = float((1 << (bits - 1)) - 1)
    max_abs = wg.abs().amax(dim=-1, keepdim=True)
    scales = torch.where(max_abs == 0.0, torch.ones_like(max_abs), max_abs / qmax)
    q = torch.clamp(torch.round(wg / scales), -qmax, qmax).to(torch.int32)
    u = (q + int(qmax)).reshape(out_f, padded_in)
    pack_factor = 32 // bits
    pad_pack = (pack_factor - (padded_in % pack_factor)) % pack_factor
    if pad_pack:
        u = torch.nn.functional.pad(u, (0, pad_pack))
    u_reshaped = u.view(out_f, -1, pack_factor)
    packed = torch.zeros((out_f, u_reshaped.shape[1]), dtype=torch.int32)
    for k in range(pack_factor):
        packed |= u_reshaped[:, :, k] << (k * bits)
    return packed, scales.squeeze(-1).to(torch.float16)


def _pack_int4_along_axis0(u: Any, torch: Any) -> Any:
    """Pack uint/int32 tensor [rows, cols] with values in 0..15 into [rows/8, cols] int32."""
    rows, cols = u.shape
    pad = (8 - (rows % 8)) % 8
    if pad:
        u = torch.nn.functional.pad(u, (0, 0, 0, pad))
    ur = u.view(-1, 8, cols)
    packed = torch.zeros((ur.shape[0], cols), dtype=torch.int32)
    for k in range(8):
        packed |= (ur[:, k, :] & 0xF) << (4 * k)
    return packed


def _pack_int4_along_axis1(u: Any, torch: Any) -> Any:
    """Pack uint/int32 tensor [rows, cols] with values in 0..15 into [rows, cols/8] int32."""
    rows, cols = u.shape
    pad = (8 - (cols % 8)) % 8
    if pad:
        u = torch.nn.functional.pad(u, (0, pad))
    ur = u.view(rows, -1, 8)
    packed = torch.zeros((rows, ur.shape[1]), dtype=torch.int32)
    for k in range(8):
        packed |= (ur[:, :, k] & 0xF) << (4 * k)
    return packed


def _quantize_fp8_channel(name: str, tensor: Any, torch: Any) -> dict[str, Any]:
    base = name[: -len(".weight")]
    wf = tensor.to(torch.float32)
    max_abs = wf.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(max_abs == 0.0, torch.ones_like(max_abs), max_abs / 448.0)
    q = torch.clamp(wf / scale, -448.0, 448.0).to(torch.float8_e4m3fn)
    return {
        f"{base}.weight": q,
        f"{base}.weight_scale": scale.squeeze(-1).to(torch.float32),
    }


def _quantize_nvfp4_block16(name: str, tensor: Any, torch: Any, calibrated: bool = False) -> dict[str, Any]:
    base = name[: -len(".weight")]
    out_f, in_f = tensor.shape
    group_size = 16
    pad = (group_size - (in_f % group_size)) % group_size
    wf = tensor.to(torch.float32)
    if pad:
        wf = torch.nn.functional.pad(wf, (0, pad))
    padded_in = wf.shape[1]

    t_max = float(wf.abs().max().item())
    global_scale = max(t_max / (6.0 * 448.0), 1e-12)
    wg = wf.view(out_f, padded_in // group_size, group_size)
    blk_max = wg.abs().amax(dim=-1)
    mag_table = torch.tensor(_E2M1_POS, dtype=torch.float32, device=wg.device)

    if calibrated:
        # Optimal least-squares block-16 UE4M3 scale search (inspired by Basalt calibrated-nvfp4.md).
        best_err = torch.full(blk_max.shape, float("inf"), dtype=torch.float32, device=wg.device)
        best_sf = torch.clamp(blk_max / (6.0 * global_scale), min=0.0, max=448.0).to(torch.float8_e4m3fn)
        for mult in (0.65, 0.75, 0.85, 0.92, 1.0, 1.08, 1.18, 1.35):
            cand_sf = torch.clamp((blk_max * mult) / (6.0 * global_scale), min=0.0, max=448.0).to(torch.float8_e4m3fn)
            eff = (cand_sf.to(torch.float32) * global_scale).unsqueeze(-1)
            safe = torch.where(eff == 0.0, torch.ones_like(eff), eff)
            norm = torch.clamp(wg / safe, -6.0, 6.0)
            idx = (norm.abs().unsqueeze(-1) - mag_table).abs().argmin(dim=-1)
            dq = mag_table[idx] * torch.sign(norm) * eff
            err = ((wg - dq) ** 2).sum(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_sf = torch.where(better, cand_sf, best_sf)
        blk_scale_fp8 = best_sf
    else:
        blk_scale_f32 = torch.clamp(blk_max / (6.0 * global_scale), min=0.0, max=448.0)
        blk_scale_fp8 = blk_scale_f32.to(torch.float8_e4m3fn)

    eff_scale = (blk_scale_fp8.to(torch.float32) * global_scale).unsqueeze(-1)
    safe_scale = torch.where(eff_scale == 0.0, torch.ones_like(eff_scale), eff_scale)
    norm = torch.clamp(wg / safe_scale, -6.0, 6.0)

    abs_norm = norm.abs().unsqueeze(-1)
    mag_idx = (abs_norm - mag_table).abs().argmin(dim=-1).to(torch.uint8)
    sign_bit = (norm < 0).to(torch.uint8) << 3
    codes = (sign_bit | mag_idx).view(out_f, padded_in)
    even = codes[:, 0::2]
    odd = codes[:, 1::2]
    packed = even | (odd << 4)
    return {
        f"{base}.weight_packed": packed.to(torch.uint8),
        f"{base}.weight_scale": blk_scale_fp8,
        f"{base}.weight_global_scale": torch.tensor([global_scale], dtype=torch.float32),
    }


def _quantize_mxfp4_block32(name: str, tensor: Any, torch: Any) -> dict[str, Any]:
    """OCP MXFP4: E2M1 codes packed 2/byte with block-32 UE8M0 power-of-two exponent scales."""
    base = name[: -len(".weight")]
    out_f, in_f = tensor.shape
    pad = (32 - (in_f % 32)) % 32
    wf = tensor.to(torch.float32)
    if pad:
        wf = torch.nn.functional.pad(wf, (0, pad))
    padded_in = wf.shape[1]
    wg = wf.view(out_f, padded_in // 32, 32)
    blk_max = wg.abs().amax(dim=-1).clamp_min(1e-30)
    exp_biased = torch.clamp(torch.ceil(torch.log2(blk_max / 6.0)) + 127.0, 0.0, 254.0).to(torch.uint8)
    scale = torch.ldexp(torch.ones_like(exp_biased, dtype=torch.float32), exp_biased.to(torch.int32) - 127).unsqueeze(-1)
    norm = torch.clamp(wg / scale, -6.0, 6.0)
    mag_table = torch.tensor(_E2M1_POS, dtype=torch.float32, device=wg.device)
    mag_idx = (norm.abs().unsqueeze(-1) - mag_table).abs().argmin(dim=-1).to(torch.uint8)
    sign_bit = (norm < 0).to(torch.uint8) << 3
    codes = (sign_bit | mag_idx).view(out_f, padded_in)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return {
        f"{base}.weight_packed": packed.to(torch.uint8),
        f"{base}.weight_scale": exp_biased,
    }


def _quantize_mxfp8_block32(name: str, tensor: Any, torch: Any) -> dict[str, Any]:
    """OCP MXFP8: E4M3 weights with block-32 UE8M0 power-of-two exponent scales."""
    base = name[: -len(".weight")]
    out_f, in_f = tensor.shape
    pad = (32 - (in_f % 32)) % 32
    wf = tensor.to(torch.float32)
    if pad:
        wf = torch.nn.functional.pad(wf, (0, pad))
    padded_in = wf.shape[1]
    wg = wf.view(out_f, padded_in // 32, 32)
    blk_max = wg.abs().amax(dim=-1).clamp_min(1e-30)
    exp_biased = torch.clamp(torch.ceil(torch.log2(blk_max / 448.0)) + 127.0, 0.0, 254.0).to(torch.uint8)
    scale = torch.ldexp(torch.ones_like(exp_biased, dtype=torch.float32), exp_biased.to(torch.int32) - 127).unsqueeze(-1)
    q = torch.clamp(wg / scale, -448.0, 448.0).to(torch.float8_e4m3fn).view(out_f, padded_in)
    return {
        f"{base}.weight": q,
        f"{base}.weight_scale": exp_biased,
    }


def _quantize_awq_int4(name: str, tensor: Any, group_size: int, torch: Any) -> dict[str, Any]:
    """AutoAWQ/vLLM GEMM INT4 layout: qweight [in, out/8], qzeros [in/g, out/8], scales [in/g, out]."""
    base = name[: -len(".weight")]
    wt = tensor.t().to(torch.float32)  # [in_f, out_f]
    in_f, out_f = wt.shape
    pad = (group_size - (in_f % group_size)) % group_size
    if pad:
        wt = torch.nn.functional.pad(wt, (0, 0, 0, pad))
    padded_in = wt.shape[0]
    groups = padded_in // group_size
    wg = wt.view(groups, group_size, out_f)
    w_min = wg.amin(dim=1, keepdim=True)
    w_max = wg.amax(dim=1, keepdim=True)
    scales = torch.where((w_max - w_min) == 0.0, torch.ones_like(w_max), (w_max - w_min) / 15.0)
    zeros = torch.clamp(torch.round(-w_min / scales), 0, 15).to(torch.int32)
    q = torch.clamp(torch.round(wg / scales) + zeros, 0, 15).to(torch.int32).view(padded_in, out_f)
    return {
        f"{base}.qweight": _pack_int4_along_axis1(q, torch),
        f"{base}.qzeros": _pack_int4_along_axis1(zeros.squeeze(1), torch),
        f"{base}.scales": scales.squeeze(1).to(torch.float16),
    }


def _quantize_gptq_int4(name: str, tensor: Any, group_size: int, torch: Any) -> dict[str, Any]:
    """GPTQ/vLLM INT4 layout: qweight [in/8, out], qzeros [in/g, out/8], scales [in/g, out], g_idx [in]."""
    base = name[: -len(".weight")]
    wt = tensor.t().to(torch.float32)  # [in_f, out_f]
    in_f, out_f = wt.shape
    pad = (group_size - (in_f % group_size)) % group_size
    if pad:
        wt = torch.nn.functional.pad(wt, (0, 0, 0, pad))
    padded_in = wt.shape[0]
    groups = padded_in // group_size
    wg = wt.view(groups, group_size, out_f)
    max_abs = wg.abs().amax(dim=1, keepdim=True)
    scales = torch.where(max_abs == 0.0, torch.ones_like(max_abs), max_abs / 7.0)
    q = torch.clamp(torch.round(wg / scales) + 8.0, 0, 15).to(torch.int32).view(padded_in, out_f)
    zeros = torch.full((groups, out_f), 7, dtype=torch.int32)
    g_idx = torch.arange(padded_in, dtype=torch.int32) // group_size
    return {
        f"{base}.qweight": _pack_int4_along_axis0(q, torch),
        f"{base}.qzeros": _pack_int4_along_axis1(zeros, torch),
        f"{base}.scales": scales.squeeze(1).to(torch.float16),
        f"{base}.g_idx": g_idx,
    }


def _write_gguf_str(fh: Any, text: str) -> None:
    b = text.encode("utf-8")
    fh.write(struct.pack("<Q", len(b)))
    fh.write(b)


def _pack_q4_0_blocks(arr_f32: Any, np: Any) -> bytes:
    """Vectorized GGML Q4_0 encoder (block-32: fp16 scale + 16 packed bytes, low=0..15, high=16..31)."""
    blocks = arr_f32.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d = (amax / 7.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv = np.where(d_f32 == 0.0, 0.0, 1.0 / d_f32)[:, None]
    qs = np.clip(np.rint(blocks * inv) + 8.0, 0, 15).astype(np.uint8)
    packed = (qs[:, :16] | (qs[:, 16:] << 4)).astype(np.uint8)
    out = np.empty((blocks.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()


def _pack_q8_0_blocks(arr_f32: Any, np: Any) -> bytes:
    """Vectorized GGML Q8_0 encoder (block-32: fp16 scale + 32 int8 quants = 34 bytes)."""
    blocks = arr_f32.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d = (amax / 127.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv = np.where(d_f32 == 0.0, 0.0, 1.0 / d_f32)[:, None]
    qs = np.clip(np.rint(blocks * inv), -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def _export_gguf_native(source: Path, output: Path, bits: int) -> dict[str, Any]:
    """Write a native GGUF v3 binary file directly from safetensors (Q4_0, Q8_0, or F16)."""
    import numpy as np
    from safetensors.torch import load_file
    import torch

    if bits == 4:
        suffix, file_type, mode_label = "Q4_0", 2, "q4_0"
    elif bits == 8:
        suffix, file_type, mode_label = "Q8_0", 7, "q8_0"
    elif bits == 16:
        suffix, file_type, mode_label = "F16", 1, "f16"
    else:
        raise ValueError(
            f"Native GGUF v3 writer supports --bits 4 (Q4_0), 8 (Q8_0), or 16 (F16); got --bits {bits}. "
            "Pass --external to use convert_hf_to_gguf.py + llama-quantize for K-quants."
        )

    out_file = output if output.suffix == ".gguf" else output / f"model-{suffix}.gguf"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_path = source / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    arch = str(cfg.get("model_type") or "llama")
    name = str(cfg.get("_name_or_path") or source.name)

    # Stream shard-by-shard, freeing each shard dict immediately after encoding.
    tensors_meta: list[tuple[str, list[int], int, bytes]] = []
    for shard in sorted(source.glob("*.safetensors")):
        data = load_file(str(shard))
        for tname, tensor in data.items():
            shape = list(tensor.shape)
            t_f32 = tensor.to(torch.float32).contiguous()
            numel = t_f32.numel()
            keep_f16 = any(tok in tname.lower() for tok in IGNORE_TOKENS)
            eligible = (not keep_f16) and tensor.ndim == 2 and numel >= 1024 and (tensor.shape[-1] % 32 == 0)
            if mode_label == "q4_0" and eligible:
                tensors_meta.append((tname, shape, 2, _pack_q4_0_blocks(t_f32.numpy(), np)))
            elif mode_label == "q8_0" and eligible:
                tensors_meta.append((tname, shape, 8, _pack_q8_0_blocks(t_f32.numpy(), np)))
            else:
                raw = t_f32.to(torch.float16).numpy().tobytes()
                tensors_meta.append((tname, shape, 1, raw))
        del data

    kv_items = [
        ("general.architecture", 8, arch),
        ("general.name", 8, name),
        ("general.file_type", 4, file_type),
    ]

    align = 32
    cur_off = 0
    offsets: list[int] = []
    for _, _, _, raw in tensors_meta:
        offsets.append(cur_off)
        cur_off += len(raw)
        rem = cur_off % align
        if rem:
            cur_off += align - rem

    with out_file.open("wb") as fh:
        fh.write(b"GGUF")
        fh.write(struct.pack("<IQQ", 3, len(tensors_meta), len(kv_items)))
        for k, vtype, val in kv_items:
            _write_gguf_str(fh, k)
            fh.write(struct.pack("<I", vtype))
            if vtype == 8:
                _write_gguf_str(fh, str(val))
            else:
                fh.write(struct.pack("<I", int(val)))
        for (tname, shape, ggml_type, _), off in zip(tensors_meta, offsets):
            _write_gguf_str(fh, tname)
            fh.write(struct.pack("<I", len(shape)))
            for dim in reversed(shape):
                fh.write(struct.pack("<Q", dim))
            fh.write(struct.pack("<IQ", ggml_type, off))
        pos = fh.tell()
        pad = (align - (pos % align)) % align
        if pad:
            fh.write(b"\x00" * pad)
        for _, _, _, raw in tensors_meta:
            fh.write(raw)
            rem = len(raw) % align
            if rem:
                fh.write(b"\x00" * (align - rem))

    return {
        "schema": "anvil-quant-export/v1",
        "target": "gguf",
        "mode": f"native-v3-{mode_label}",
        "dry_run": False,
        "output": str(out_file),
        "gguf_type": suffix,
        "tensor_count": len(tensors_meta),
        "q4_0_tensors": sum(1 for _, _, t, _ in tensors_meta if t == 2),
        "q8_0_tensors": sum(1 for _, _, t, _ in tensors_meta if t == 8),
        "f16_tensors": sum(1 for _, _, t, _ in tensors_meta if t == 1),
        "bytes": out_file.stat().st_size,
        "returncode": 0,
    }


def _export_gguf(source: Path, output: Path, bits: int, execute: bool, external: bool) -> dict[str, Any]:
    if execute and not external:
        return _export_gguf_native(source, output, bits)
    gguf_type = {2: "Q2_K", 3: "Q3_K_M", 4: "Q4_K_M", 5: "Q5_K_M", 6: "Q6_K", 8: "Q8_0"}.get(bits, "Q4_K_M")
    fp16_path = output.with_suffix(".f16.gguf") if output.suffix == ".gguf" else output / "model-f16.gguf"
    final_path = output if output.suffix == ".gguf" else output / f"model-{gguf_type}.gguf"
    cmd1 = ["python3", "convert_hf_to_gguf.py", str(source), "--outfile", str(fp16_path), "--outtype", "f16"]
    cmd2 = ["llama-quantize", str(fp16_path), str(final_path), gguf_type]
    payload: dict[str, Any] = {
        "schema": "anvil-quant-export/v1",
        "target": "gguf",
        "mode": "external-llama-cpp" if external else "native-v3 (pass --execute)",
        "dry_run": not execute,
        "output": str(final_path),
        "gguf_type": gguf_type,
        "commands": [cmd1, cmd2],
        "shell": f"{shlex.join(cmd1)} && {shlex.join(cmd2)}",
    }
    if execute and external:
        output.parent.mkdir(parents=True, exist_ok=True)
        r1 = subprocess.run(cmd1, check=False)
        if r1.returncode != 0:
            payload["returncode"] = r1.returncode
            return payload
        r2 = subprocess.run(cmd2, check=False)
        payload["returncode"] = r2.returncode
    return payload


def _export_basalt(source: Path, output: Path, basalt_repo: Path, workers: int, execute: bool) -> dict[str, Any]:
    out_file = output if output.suffix == ".basalt" else output / "model.basalt"
    convert_py = basalt_repo / "tools" / "convert" / "convert.py"
    convert_cmd = [
        "python3",
        str(convert_py),
        "--checkpoint",
        str(source),
        "--out",
        str(out_file),
        "--workers",
        str(workers),
    ]
    verify_cmd = [
        "python3",
        str(convert_py),
        "--verify",
        str(out_file),
        "--checkpoint",
        str(source),
        "--workers",
        str(workers),
    ]
    payload: dict[str, Any] = {
        "schema": "anvil-quant-export/v1",
        "target": "basalt",
        "dry_run": not execute,
        "source": str(source),
        "output": str(out_file),
        "basalt_repo": str(basalt_repo),
        "convert_cmd": convert_cmd,
        "verify_cmd": verify_cmd,
        "shell": f"{shlex.join(convert_cmd)} && {shlex.join(verify_cmd)}",
    }
    if execute:
        if not convert_py.is_file():
            payload["error"] = f"Basalt converter not found: {convert_py}"
            payload["returncode"] = 2
            return payload
        out_file.parent.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(convert_cmd, check=False)
        payload["returncode"] = res.returncode
    return payload


def _export_fitq2(source: Path, output: Path, target_bpw: float, heal: bool, execute: bool) -> dict[str, Any]:
    convert_cmd = [
        "fitq",
        "convert",
        str(source),
        "--output",
        str(output),
        "--bpw",
        f"{target_bpw:.2f}",
        "--gpus",
        "auto",
    ]
    if heal:
        convert_cmd.append("--heal")
    verify_cmd = ["fitq", "verify", str(output)]
    payload: dict[str, Any] = {
        "schema": "anvil-quant-export/v1",
        "target": "fitq2",
        "dry_run": not execute,
        "source": str(source),
        "output": str(output),
        "target_bpw": target_bpw,
        "heal": heal,
        "convert_cmd": convert_cmd,
        "verify_cmd": verify_cmd,
        "shell": f"{shlex.join(convert_cmd)} && {shlex.join(verify_cmd)}",
    }
    if execute:
        if shutil.which("fitq") is None:
            payload["error"] = "FITQ 2.0 CLI (`fitq`) not found on PATH"
            payload["returncode"] = 2
            return payload
        r1 = subprocess.run(convert_cmd, check=False)
        if r1.returncode != 0:
            payload["returncode"] = r1.returncode
            return payload
        r2 = subprocess.run(verify_cmd, check=False)
        payload["returncode"] = r2.returncode
    return payload


def main() -> int:
    args = _parse_args()
    if args.target in ("flare", "flare-rebuild"):
        if not args.recipe:
            raise SystemExit(f"--recipe is required for --target {args.target}")
        script = Path(__file__).resolve().parent / "ignition_export.py"
        cmd = [
            sys.executable,
            str(script),
            "--recipe",
            str(args.recipe),
            "--source",
            str(args.source),
            "--output",
            str(args.output),
            "--ignition-bin",
            args.ignition_bin,
            "--mode",
            "rebuild" if args.target == "flare-rebuild" else "export",
            "--form",
            args.form,
        ]
        if args.deployment:
            cmd.extend(["--deployment", args.deployment])
        if args.gpus:
            cmd.extend(["--gpus", args.gpus])
        if args.execute:
            cmd.append("--execute")
        if args.json:
            cmd.append("--json")
        return subprocess.run(cmd, check=False).returncode

    if args.target == "basalt":
        payload = _export_basalt(args.source, args.output, args.basalt_repo, args.workers, args.execute)
    elif args.target == "fitq2":
        payload = _export_fitq2(args.source, args.output, args.target_bpw, args.heal, args.execute)
    elif args.target == "gguf":
        payload = _export_gguf(args.source, args.output, args.bits, args.execute, args.external)
    elif args.target == "fp8":
        qcfg = {
            "quant_method": "compressed-tensors",
            "format": "float-quantized",
            "ignore": list(IGNORE_TOKENS),
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {"num_bits": 8, "type": "float", "symmetric": True, "strategy": "channel", "dynamic": False},
                }
            },
        }
        payload = _export_safetensors_format("fp8", args.source, args.output, qcfg, args.execute, _quantize_fp8_channel)
    elif args.target == "nvfp4":
        qcfg = {
            "quant_method": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
            "calibrated": bool(args.calibrated),
            "ignore": list(IGNORE_TOKENS),
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {"num_bits": 4, "type": "float", "symmetric": True, "strategy": "tensor_group", "group_size": 16, "dynamic": False},
                }
            },
        }
        payload = _export_safetensors_format(
            "nvfp4",
            args.source,
            args.output,
            qcfg,
            args.execute,
            lambda n, t, torch: _quantize_nvfp4_block16(n, t, torch, calibrated=bool(args.calibrated)),
        )
    elif args.target == "mxfp4":
        qcfg = {
            "quant_method": "mxfp4",
            "format": "ocp-mxfp4",
            "group_size": 32,
            "ignore": list(IGNORE_TOKENS),
        }
        payload = _export_safetensors_format("mxfp4", args.source, args.output, qcfg, args.execute, _quantize_mxfp4_block32)
    elif args.target == "mxfp8":
        qcfg = {
            "quant_method": "mxfp8",
            "format": "ocp-mxfp8",
            "group_size": 32,
            "ignore": list(IGNORE_TOKENS),
        }
        payload = _export_safetensors_format("mxfp8", args.source, args.output, qcfg, args.execute, _quantize_mxfp8_block32)
    elif args.target == "awq":
        qcfg = {
            "quant_method": "awq",
            "bits": 4,
            "group_size": args.group_size,
            "version": "gemm",
            "zero_point": True,
        }
        payload = _export_safetensors_format(
            "awq",
            args.source,
            args.output,
            qcfg,
            args.execute,
            lambda n, t, torch: _quantize_awq_int4(n, t, args.group_size, torch),
        )
    elif args.target == "gptq":
        qcfg = {
            "quant_method": "gptq",
            "bits": 4,
            "group_size": args.group_size,
            "sym": True,
            "desc_act": False,
        }
        payload = _export_safetensors_format(
            "gptq",
            args.source,
            args.output,
            qcfg,
            args.execute,
            lambda n, t, torch: _quantize_gptq_int4(n, t, args.group_size, torch),
        )
    else:
        qcfg = {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "ignore": list(IGNORE_TOKENS),
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": args.bits,
                        "type": "int",
                        "symmetric": True,
                        "strategy": "group",
                        "group_size": args.group_size,
                        "dynamic": False,
                    },
                }
            },
        }
        payload = _export_safetensors_format(
            "compressed-tensors",
            args.source,
            args.output,
            qcfg,
            args.execute,
            lambda n, t, torch: {
                f"{n[:-len('.weight')]}.weight_packed": p,
                f"{n[:-len('.weight')]}.weight_scale": s,
            }
            if (ps := _pack_int_symmetric(t, args.bits, args.group_size, torch)) and (p := ps[0]) is not None and (s := ps[1]) is not None
            else {},
        )

    if args.json:
        print(json.dumps(payload, indent=2))
    elif "error" in payload:
        print(payload["error"], file=sys.stderr)
    elif "shell" in payload:
        print(payload["shell"])
    elif args.target == "gguf":
        print(
            f"exported=gguf output={payload['output']} tensors={payload['tensor_count']} "
            f"q8_0={payload['q8_0_tensors']} f16={payload['f16_tensors']} bytes={payload['bytes']}"
        )
    elif args.execute:
        print(
            f"exported={args.target} output={args.output} "
            f"packed_layers={payload['packed_layers']} bytes={payload['total_tensor_bytes']}"
        )
    else:
        print(json.dumps(payload, indent=2))
    return int(payload.get("returncode", 0))


if __name__ == "__main__":
    sys.exit(main())
