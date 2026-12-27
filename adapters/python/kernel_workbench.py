#!/usr/bin/env python3
"""Self-service GPU kernel workbench: list, scaffold (`new`), and live-verify/benchmark (`verify`)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

KERNELS_DIR = Path(__file__).resolve().parent / "kernels"

_CUBECL_TEMPLATE = """// Custom Rust CubeCL quantization kernel template for anvil-quant.
// Drop into crates/cuda-lab/src/ and test with:
//   cargo test -p anvil-quant-cuda-lab --features cubecl-cpu
use cubecl::prelude::*;

#[cube(launch_unchecked)]
pub fn {name}_kernel(
    input: &Array<f32>,
    scales: &Array<f32>,
    output: &mut Array<f32>,
    group_size: u32,
    qmax: f32,
) {{
    let idx = ABSOLUTE_POS;
    if idx < input.len() {{
        let g = idx / group_size;
        let s = scales[g];
        let q = f32::round(input[idx] / s);
        let clamped = f32::max(-qmax, f32::min(qmax, q));
        output[idx] = clamped * s;
    }}
}}
"""


def _resolve_kernel_path(spec: str) -> Path:
    p = Path(spec)
    if p.is_file():
        return p.resolve()
    cand = KERNELS_DIR / (spec if spec.endswith(".py") else f"{spec}.py")
    if cand.is_file():
        return cand.resolve()
    raise SystemExit(f"kernel not found: {spec!r} (run `anvil-quant kernel list` to see built-ins)")


def _load_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(f"anvil_kernel_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"failed to load Python kernel module: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cmd_list(as_json: bool) -> int:
    rows = []
    for p in sorted(KERNELS_DIR.glob("*.py")):
        if p.name.startswith("_"):
            continue
        desc = ""
        kind = ""
        for line in p.read_text(encoding="utf-8").splitlines():
            if '"description":' in line:
                desc = line.split(":", 1)[1].strip().strip('",')
            if '"kind":' in line:
                kind = line.split(":", 1)[1].strip().strip('",')
        rows.append({"name": p.stem, "kind": kind, "description": desc, "path": str(p)})
    if as_json:
        print(json.dumps({"kernels": rows}, indent=2))
    else:
        print("Built-in GPU kernels (run directly with `anvil-quant kernel verify --kernel <name>`):")
        for r in rows:
            print(f"  {r['name']:<22} kind={r['kind']:<12} {r['description']}")
    return 0


def _cmd_new(name: str, kind: str, output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    if kind == "cubecl-quant":
        text = _CUBECL_TEMPLATE.format(name=name.replace("-", "_"))
    elif kind == "nvfp4-gemv":
        src = (KERNELS_DIR / "nvfp4_dequant_gemv.py").read_text(encoding="utf-8")
        text = src.replace('"name": "nvfp4_dequant_gemv"', f'"name": "{name}"', 1)
    elif kind == "fp8-gemv":
        src = (KERNELS_DIR / "int4_dequant_gemv.py").read_text(encoding="utf-8")
        text = src.replace('"name": "int4_dequant_gemv"', f'"name": "{name}"', 1).replace('"kind": "int4-gemv"', '"kind": "fp8-gemv"', 1)
    else:
        src = (KERNELS_DIR / "int4_dequant_gemv.py").read_text(encoding="utf-8")
        text = src.replace('"name": "int4_dequant_gemv"', f'"name": "{name}"', 1)
    output.write_text(text, encoding="utf-8")
    print(f"Created custom kernel template: {output}")
    if kind == "cubecl-quant":
        print("Next step: move into crates/cuda-lab/src/ and run `cargo test -p anvil-quant-cuda-lab --features cubecl-cpu`")
    else:
        print(f"Next step: anvil-quant kernel verify --kernel {output} --device cuda --gpu-index 1")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu_index))

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("Triton kernel verification requires a CUDA GPU (check `anvil-quant gpu doctor`).")

    kpath = _resolve_kernel_path(args.kernel)
    mod = _load_module(kpath)
    device = "cuda:0"
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)

    inp_w, scales, x, w_ref = mod.prepare_inputs(args.n, args.k, args.group_size, device)
    ref = mod.run_reference(w_ref, x)

    # Correctness check
    y_fused = mod.run_kernel(inp_w, scales, x, args.group_size)
    y_base = mod.run_baseline(inp_w, scales, x, args.group_size)
    torch.cuda.synchronize()

    diff = (y_fused.float() - ref).abs()
    max_abs_err = float(diff.max().item())
    mse = float(((y_fused.float() - ref) ** 2).mean().item())
    rmse = math.sqrt(mse)
    sig_energy = float((ref ** 2).sum().item())
    noise_energy = float(((y_fused.float() - ref) ** 2).sum().item())
    sqnr_db = 999.0 if noise_energy == 0.0 else 10.0 * math.log10(sig_energy / noise_energy)
    passed = bool(torch.isfinite(y_fused).all().item() and sqnr_db >= 40.0)

    def bench(fn) -> float:
        for _ in range(args.warmup):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args.iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return (start.elapsed_time(end) * 1000.0) / args.iters  # microseconds

    fused_us = bench(lambda: mod.run_kernel(inp_w, scales, x, args.group_size))
    base_us = bench(lambda: mod.run_baseline(inp_w, scales, x, args.group_size))
    nbytes = int(mod.bytes_moved(inp_w, scales, x, y_fused))
    fused_gb_s = (nbytes / 1e9) / (fused_us / 1e6) if fused_us > 0 else 0.0
    base_gb_s = (nbytes / 1e9) / (base_us / 1e6) if base_us > 0 else 0.0
    speedup_x = base_us / fused_us if fused_us > 0 else 0.0

    report = {
        "schema": "anvil-quant-kernel-verify/v1",
        "kernel": mod.KERNEL_SPEC.get("name", kpath.stem),
        "kind": mod.KERNEL_SPEC.get("kind", "custom"),
        "path": str(kpath),
        "gpu": gpu_name,
        "compute_capability": f"sm_{cc[0]}{cc[1]}",
        "shape": {"n": args.n, "k": args.k, "group_size": args.group_size},
        "accuracy": {
            "passed": passed,
            "max_abs_err": round(max_abs_err, 6),
            "rmse": round(rmse, 6),
            "sqnr_db": round(sqnr_db, 2),
        },
        "timing": {
            "fused_us": round(fused_us, 2),
            "baseline_us": round(base_us, 2),
            "speedup_x": round(speedup_x, 2),
            "bytes_moved": nbytes,
            "fused_gb_s": round(fused_gb_s, 1),
            "baseline_gb_s": round(base_gb_s, 1),
        },
        "tuning_hint": "Try adjusting BLOCK_N (8, 16, 32), BLOCK_K (32, 64, 128), and num_warps (2, 4, 8), then re-run verify.",
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "PASS" if passed else "FAIL"
        print(
            f"[{status}] kernel={report['kernel']} ({report['kind']}) on {gpu_name} ({report['compute_capability']}) "
            f"shape={args.n}x{args.k} g={args.group_size}"
        )
        print(f"  Accuracy:  SQNR={sqnr_db:.2f} dB  max_abs_err={max_abs_err:.6f}  rmse={rmse:.6f}")
        print(
            f"  Speed:     fused={fused_us:.2f} us ({fused_gb_s:.1f} GB/s)  vs  "
            f"unfused={base_us:.2f} us ({base_gb_s:.1f} GB/s)  =>  {speedup_x:.2f}x FASTER"
        )
        print(f"  Next step: {report['tuning_hint']}")
    return 0 if passed else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)

    sp_list = sub.add_parser("list")
    sp_list.add_argument("--json", action="store_true")

    sp_new = sub.add_parser("new")
    sp_new.add_argument("--name", required=True)
    sp_new.add_argument("--kind", choices=("int4-gemv", "nvfp4-gemv", "fp8-gemv", "cubecl-quant"), default="int4-gemv")
    sp_new.add_argument("--output", required=True, type=Path)

    sp_ver = sub.add_parser("verify")
    sp_ver.add_argument("--kernel", required=True)
    sp_ver.add_argument("--n", type=int, default=4096)
    sp_ver.add_argument("--k", type=int, default=4096)
    sp_ver.add_argument("--group-size", type=int, default=64)
    sp_ver.add_argument("--warmup", type=int, default=10)
    sp_ver.add_argument("--iters", type=int, default=50)
    sp_ver.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    sp_ver.add_argument("--gpu-index", type=int, default=0)
    sp_ver.add_argument("--json", action="store_true")

    args = ap.parse_args()
    if args.action == "list":
        return _cmd_list(args.json)
    if args.action == "new":
        return _cmd_new(args.name, args.kind, args.output)
    return _cmd_verify(args)


if __name__ == "__main__":
    sys.exit(main())
