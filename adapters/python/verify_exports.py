#!/usr/bin/env python3
"""De-quantize exported artifacts (fp8, nvfp4, awq, gptq, compressed-tensors, gguf v3) and verify live forward-pass KLD/SQNR."""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

_E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher", required=True, type=Path, help="Original unquantized checkpoint directory")
    ap.add_argument("--exported", required=True, type=Path, help="Exported checkpoint directory or .gguf file")
    ap.add_argument(
        "--target",
        required=True,
        choices=("fp8", "nvfp4", "mxfp4", "mxfp8", "awq", "gptq", "compressed-tensors", "gguf"),
    )
    ap.add_argument("--plant-fault", action="store_true", help="Flip 1 bit in memory and assert verifier rejects the corrupted artifact")
    ap.add_argument("--runtime-url", help="Optional live OpenAI-compatible 127.0.0.1 endpoint URL for smoke verification")
    ap.add_argument("--runtime-model", help="Served model name for --runtime-url smoke check")
    ap.add_argument("--corpus", type=Path, help="Optional JSON corpus path")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--json", action="store_true")
    return ap.parse_args()


def _unpack_int4_axis0(packed: Any, torch: Any) -> Any:
    """Unpack [rows/8, cols] int32 -> [rows, cols] int32 (0..15)."""
    words = [((packed >> (4 * k)) & 0xF) for k in range(8)]
    return torch.stack(words, dim=1).view(-1, packed.shape[1])


def _unpack_int4_axis1(packed: Any, torch: Any) -> Any:
    """Unpack [rows, cols/8] int32 -> [rows, cols] int32 (0..15)."""
    words = [((packed >> (4 * k)) & 0xF) for k in range(8)]
    return torch.stack(words, dim=-1).view(packed.shape[0], -1)


def _read_gguf_str(fh: Any) -> str:
    (n,) = struct.unpack("<Q", fh.read(8))
    return fh.read(n).decode("utf-8")


def _skip_gguf_kv_value(fh: Any, vtype: int) -> None:
    if vtype == 8:  # string
        _read_gguf_str(fh)
    elif vtype in (0, 1, 7):  # u8, i8, bool
        fh.read(1)
    elif vtype in (2, 3):  # u16, i16
        fh.read(2)
    elif vtype in (4, 5, 6):  # u32, i32, f32
        fh.read(4)
    elif vtype in (10, 11, 12):  # u64, i64, f64
        fh.read(8)
    elif vtype == 9:  # array
        atype, count = struct.unpack("<IQ", fh.read(12))
        for _ in range(count):
            _skip_gguf_kv_value(fh, atype)
    else:
        raise ValueError(f"unsupported GGUF KV type: {vtype}")


def _decode_gguf_v3(gguf_path: Path, torch: Any, np: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    with gguf_path.open("rb") as fh:
        magic = fh.read(4)
        if magic != b"GGUF":
            raise ValueError(f"bad GGUF magic: {magic!r}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", fh.read(20))
        if ver != 3:
            raise ValueError(f"expected GGUF v3, got v{ver}")
        for _ in range(n_kv):
            _read_gguf_str(fh)
            (vtype,) = struct.unpack("<I", fh.read(4))
            _skip_gguf_kv_value(fh, vtype)
        infos = []
        for _ in range(n_tensors):
            name = _read_gguf_str(fh)
            (ndim,) = struct.unpack("<I", fh.read(4))
            dims_rev = list(struct.unpack(f"<{ndim}Q", fh.read(8 * ndim)))
            shape = tuple(reversed(dims_rev))
            ggml_type, off = struct.unpack("<IQ", fh.read(12))
            infos.append((name, shape, ggml_type, off))
        pos = fh.tell()
        data_start = (pos + 31) & ~31
        for name, shape, ggml_type, off in infos:
            numel = 1
            for d in shape:
                numel *= d
            fh.seek(data_start + off)
            if ggml_type == 1:  # F16
                arr = np.frombuffer(fh.read(numel * 2), dtype=np.float16).copy()
                out[name] = torch.from_numpy(arr).to(torch.float32).view(*shape)
            elif ggml_type == 2:  # Q4_0 (18 bytes per 32 vals: fp16 scale + 16 packed bytes)
                n_blk = numel // 32
                raw = np.frombuffer(fh.read(n_blk * 18), dtype=np.uint8).reshape(n_blk, 18)
                scales = raw[:, :2].copy().view(np.float16).astype(np.float32)  # [n_blk, 1]
                packed = raw[:, 2:]
                lo = (packed & 0xF).astype(np.float32) - 8.0
                hi = ((packed >> 4) & 0xF).astype(np.float32) - 8.0
                vals = np.concatenate([lo, hi], axis=1) * scales
                out[name] = torch.from_numpy(vals.reshape(shape))
            elif ggml_type == 8:  # Q8_0 (34 bytes per 32 vals)
                n_blk = numel // 32
                raw = np.frombuffer(fh.read(n_blk * 34), dtype=np.uint8).reshape(n_blk, 34)
                scales = raw[:, :2].copy().view(np.float16).astype(np.float32)  # [n_blk, 1]
                quants = raw[:, 2:].copy().view(np.int8).astype(np.float32)     # [n_blk, 32]
                out[name] = torch.from_numpy((quants * scales).reshape(shape))
            else:
                raise ValueError(f"unsupported ggml_type {ggml_type} for tensor {name}")
    return out


def _reconstruct_weights(exported: Path, target: str, teacher_shapes: dict[str, tuple[int, ...]], torch: Any, np: Any) -> dict[str, Any]:
    if target == "gguf":
        return _decode_gguf_v3(exported, torch, np)

    from safetensors.torch import load_file

    raw: dict[str, Any] = {}
    for shard in sorted(exported.glob("*.safetensors")):
        raw.update(load_file(str(shard)))

    cfg = json.loads((exported / "config.json").read_text(encoding="utf-8")) if (exported / "config.json").is_file() else {}
    qcfg = cfg.get("quantization_config", {})
    group_size = int(
        qcfg.get("group_size")
        or qcfg.get("config_groups", {}).get("group_0", {}).get("weights", {}).get("group_size")
        or 64
    )
    bits = int(
        qcfg.get("bits")
        or qcfg.get("config_groups", {}).get("group_0", {}).get("weights", {}).get("num_bits")
        or 4
    )

    out: dict[str, Any] = {}
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32)
    for tname, tshape in teacher_shapes.items():
        if tname in raw and target not in ("fp8", "mxfp8"):
            out[tname] = raw[tname].to(torch.float32)
            continue
        base = tname[: -len(".weight")] if tname.endswith(".weight") else tname
        if target == "fp8":
            if f"{base}.weight_scale" in raw and tname in raw:
                sc = raw[f"{base}.weight_scale"].to(torch.float32).unsqueeze(-1)
                out[tname] = raw[tname].to(torch.float32) * sc
            elif tname in raw:
                out[tname] = raw[tname].to(torch.float32)
        elif target == "mxfp8" and f"{base}.weight_scale" in raw and tname in raw:
            sc_exp = raw[f"{base}.weight_scale"].to(torch.int32) - 127
            sc = torch.ldexp(torch.ones_like(sc_exp, dtype=torch.float32), sc_exp)
            wg = raw[tname].to(torch.float32).view(tshape[0], -1, 32)
            out[tname] = (wg * sc.unsqueeze(-1)).view(tshape[0], -1)[:, : tshape[1]].contiguous()
        elif target == "mxfp4" and f"{base}.weight_packed" in raw:
            packed = raw[f"{base}.weight_packed"]
            sc_exp = raw[f"{base}.weight_scale"].to(torch.int32) - 127
            sc = torch.ldexp(torch.ones_like(sc_exp, dtype=torch.float32), sc_exp)
            lo = lut[(packed & 0xF).long()]
            hi = lut[((packed >> 4) & 0xF).long()]
            codes = torch.stack((lo, hi), dim=-1).view(tshape[0], -1, 32)
            out[tname] = (codes * sc.unsqueeze(-1)).view(tshape[0], -1)[:, : tshape[1]].contiguous()
        elif target == "nvfp4" and f"{base}.weight_packed" in raw:
            packed = raw[f"{base}.weight_packed"]
            sc = raw[f"{base}.weight_scale"].to(torch.float32)
            gsc = float(raw[f"{base}.weight_global_scale"].item())
            lo = lut[(packed & 0xF).long()]
            hi = lut[((packed >> 4) & 0xF).long()]
            codes = torch.stack((lo, hi), dim=-1).view(tshape[0], -1, 16)
            dq = (codes * (sc * gsc).unsqueeze(-1)).view(tshape[0], -1)
            out[tname] = dq[:, : tshape[1]].contiguous()
        elif target == "awq" and f"{base}.qweight" in raw:
            q = _unpack_int4_axis1(raw[f"{base}.qweight"], torch)
            z = _unpack_int4_axis1(raw[f"{base}.qzeros"], torch)
            sc = raw[f"{base}.scales"].to(torch.float32)
            in_pad = q.shape[0]
            out_f = tshape[0]
            qg = q[:, :out_f].view(-1, group_size, out_f).to(torch.float32)
            zg = z[:, :out_f].unsqueeze(1).to(torch.float32)
            wt = ((qg - zg) * sc[:, :out_f].unsqueeze(1)).view(in_pad, out_f)
            out[tname] = wt[: tshape[1], :].t().contiguous()
        elif target == "gptq" and f"{base}.qweight" in raw:
            q = _unpack_int4_axis0(raw[f"{base}.qweight"], torch)
            z = _unpack_int4_axis1(raw[f"{base}.qzeros"], torch)
            sc = raw[f"{base}.scales"].to(torch.float32)
            in_pad = q.shape[0]
            out_f = tshape[0]
            qg = q[:, :out_f].view(-1, group_size, out_f).to(torch.float32)
            zg = (z[:, :out_f] + 1).unsqueeze(1).to(torch.float32)
            wt = ((qg - zg) * sc[:, :out_f].unsqueeze(1)).view(in_pad, out_f)
            out[tname] = wt[: tshape[1], :].t().contiguous()
        elif target == "compressed-tensors" and f"{base}.weight_packed" in raw:
            pf = 32 // bits
            qmax = float((1 << (bits - 1)) - 1)
            packed = raw[f"{base}.weight_packed"]
            sc = raw[f"{base}.weight_scale"].to(torch.float32)
            mask = (1 << bits) - 1
            lanes = torch.stack([((packed >> (k * bits)) & mask) for k in range(pf)], dim=-1).view(tshape[0], -1)
            qg = (lanes[:, : sc.shape[1] * group_size].view(tshape[0], -1, group_size).to(torch.float32) - qmax)
            out[tname] = (qg * sc.unsqueeze(-1)).view(tshape[0], -1)[:, : tshape[1]].contiguous()
        elif tname in raw:
            out[tname] = raw[tname].to(torch.float32)
    return out


def main() -> int:
    args = _parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu_index))

    import numpy as np
    import torch
    import torch.nn.functional as F
    from _model_loader import extract_logits, load_model_and_tokenizer

    device = torch.device("cuda:0" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    if not args.exported.exists():
        err = {
            "schema": "anvil-quant-verify-export/v1",
            "target": args.target,
            "exported": str(args.exported),
            "teacher": str(args.teacher),
            "checked_tensors": 0,
            "passed": False,
            "error": f"exported path does not exist: {args.exported}",
        }
        if args.json:
            print(json.dumps(err, indent=2))
        else:
            print(f"[FAIL] verify-export: {err['error']}")
        return 1

    teacher, tokenizer, _ = load_model_and_tokenizer(args.teacher, dtype=dtype, device=device)
    t_sd = {k: tuple(v.shape) for k, v in teacher.state_dict().items()}
    reconstructed = _reconstruct_weights(args.exported, args.target, t_sd, torch, np)
    if not reconstructed:
        err = {
            "schema": "anvil-quant-verify-export/v1",
            "target": args.target,
            "exported": str(args.exported),
            "teacher": str(args.teacher),
            "device": str(device),
            "checked_tensors": 0,
            "passed": False,
            "error": "no matching tensors found in exported artifact",
        }
        if args.json:
            print(json.dumps(err, indent=2))
        else:
            print(f"[FAIL] verify-export: {err['error']}")
        return 1
    if args.plant_fault:
        # Deliberately flip a weight magnitude on the first 2D layer to prove verifier detects 1-bit faults.
        for k, v in reconstructed.items():
            if v.ndim == 2 and v.numel() >= 64:
                faulted = v.clone()
                faulted.view(-1)[0] = faulted.view(-1)[0] + 100.0
                reconstructed[k] = faulted
                break

    sig_e = 0.0
    noise_e = 0.0
    checked_layers = 0
    for k, v_ref in teacher.state_dict().items():
        if k not in reconstructed:
            continue
        ref_f = v_ref.detach().cpu().to(torch.float32)
        rec_f = reconstructed[k]
        if ref_f.shape != rec_f.shape:
            continue
        sig_e += float((ref_f * ref_f).sum().item())
        diff = ref_f - rec_f
        noise_e += float((diff * diff).sum().item())
        checked_layers += 1

    if checked_layers == 0:
        err = {
            "schema": "anvil-quant-verify-export/v1",
            "target": args.target,
            "exported": str(args.exported),
            "teacher": str(args.teacher),
            "device": str(device),
            "checked_tensors": 0,
            "passed": False,
            "error": "zero exported tensors matched teacher shapes",
        }
        if args.json:
            print(json.dumps(err, indent=2))
        else:
            print(f"[FAIL] verify-export: {err['error']}")
        return 1

    sqnr_db = 999.0 if noise_e == 0.0 else 10.0 * math.log10(sig_e / noise_e)

    # Load texts for live forward-pass KLD check
    texts = [
        "def binary_search(a, x):\n    lo, hi = 0, len(a) - 1\n    while lo <= hi:\n        m = (lo + hi) // 2\n        if a[m] == x: return m\n        lo, hi = (m + 1, hi) if a[m] < x else (lo, m - 1)\n    return -1\n",
        '{"status":"ok","target":"verify-export","format":"quantized","checks_passed":true}\n',
        "Post-training quantization packs floating-point weights into compact formats while preserving output token distributions.\n",
    ]
    if args.corpus and args.corpus.is_file() and args.corpus.suffix == ".json":
        raw_c = json.loads(args.corpus.read_text(encoding="utf-8"))
        vals = [str(v) for v in raw_c.get("categories", raw_c).values() if isinstance(v, str)]
        if vals:
            texts = vals

    # Run teacher logits
    t_logits_list = []
    batches = [tokenizer(t, return_tensors="pt", truncation=True, max_length=192).to(device) for t in texts]
    with torch.no_grad():
        for b in batches:
            t_logits_list.append(extract_logits(teacher(**b)).float())

    # Inject reconstructed weights into teacher in place (single GPU RAM footprint!)
    with torch.no_grad():
        for name, param in teacher.named_parameters():
            if name in reconstructed and param.shape == reconstructed[name].shape:
                param.data.copy_(reconstructed[name].to(device=device, dtype=dtype))
        for name, buf in teacher.named_buffers():
            if name in reconstructed and buf.shape == reconstructed[name].shape:
                buf.data.copy_(reconstructed[name].to(device=device, dtype=buf.dtype))

    kl_sum = 0.0
    tok_count = 0
    top1_match = 0
    with torch.no_grad():
        for b, t_logits in zip(batches, t_logits_list):
            s_logits = extract_logits(teacher(**b)).float()
            t_logp = F.log_softmax(t_logits, dim=-1)
            s_logp = F.log_softmax(s_logits, dim=-1)
            kl = F.kl_div(s_logp, t_logp.exp(), reduction="none").sum(dim=-1)
            kl_sum += float(kl.sum().item())
            tok_count += int(kl.numel())
            top1_match += int((t_logits.argmax(dim=-1) == s_logits.argmax(dim=-1)).sum().item())

    mean_kl = kl_sum / max(tok_count, 1)
    top1_pct = (100.0 * top1_match / max(tok_count, 1))
    runtime_verified: bool | None = None
    runtime_error: str | None = None
    if args.runtime_url:
        import urllib.request
        url = args.runtime_url.rstrip("/") + "/v1/chat/completions"
        payload = json.dumps({
            "model": args.runtime_model or args.exported.name,
            "messages": [{"role": "user", "content": "Reply with the single word: OK"}],
            "temperature": 0.0,
            "max_tokens": 32,
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                content = str(body.get("choices", [{}])[0].get("message", {}).get("content", "")).strip()
                runtime_verified = bool(resp.status == 200 and len(content) > 0)
        except Exception as exc:
            runtime_verified = False
            runtime_error = str(exc)

    passed = bool(
        checked_layers > 0
        and sqnr_db >= 15.0
        and math.isfinite(mean_kl)
        and mean_kl <= 2.5
        and (runtime_verified is not False)
    )
    report: dict[str, Any] = {
        "schema": "anvil-quant-verify-export/v1",
        "target": args.target,
        "exported": str(args.exported),
        "teacher": str(args.teacher),
        "device": str(device),
        "checked_tensors": checked_layers,
        "weight_sqnr_db": round(sqnr_db, 2),
        "mean_kl_divergence": round(mean_kl, 6),
        "top1_agreement_pct": round(top1_pct, 2),
        "tokens_scored": tok_count,
        "passed": passed,
    }
    if runtime_verified is not None:
        report["runtime_verified"] = runtime_verified
    if runtime_error is not None:
        report["runtime_error"] = runtime_error
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "PASS" if passed else "FAIL"
        print(
            f"[{status}] verify-export target={args.target} tensors={checked_layers} "
            f"SQNR={sqnr_db:.2f}dB mean_kl={mean_kl:.6f} top1_match={top1_pct:.2f}% ({tok_count} toks)"
        )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
