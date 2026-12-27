#!/usr/bin/env python3
"""Emit (or execute) a layer-by-layer BVT PTQ calibration and encoding job."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path


def build_manifest(
    recipe: dict,
    calib_dataset: str,
    num_samples: int,
    seq_len: int,
    *,
    bvt_repo: Path,
    model_dir: Path | None,
    calib_dir: Path | None,
    out_dir: Path | None,
    pack_hf_dir: Path | None,
    codebook: str,
    quality: str,
    gpus: str,
) -> dict:
    encode_script = bvt_repo / "scripts" / "encode_bvt.py"
    encode_cmd = [
        "python3",
        str(encode_script),
        "--model-dir",
        str(model_dir or Path("./models/base")),
        "--calib-dir",
        str(calib_dir or Path("./calib/phase1")),
        "--out-dir",
        str(out_dir or Path("./out/bvt-shards")),
        "--target-bpw",
        str(recipe["target_bpw"]),
        "--tp",
        str(recipe["tp"]),
        "--gpus",
        gpus,
        "--codebook",
        codebook,
        "--quality",
        quality,
    ]
    if pack_hf_dir is not None:
        encode_cmd.extend(["--pack-hf-dir", str(pack_hf_dir)])
    return {
        "schema": "anvil-quant-bvt-ptq-job/v1",
        "recipe": recipe["name"],
        "architecture": recipe["architecture"],
        "quant_method": recipe["quant_method"],
        "target_arch": recipe["target_arch"],
        "target_bpw": recipe["target_bpw"],
        "codebook": codebook,
        "quality": quality,
        "gpus": gpus,
        "calibration": {
            "dataset": calib_dataset,
            "num_samples": num_samples,
            "sequence_length": seq_len,
            "hessian_accumulation": "streaming_layer_by_layer",
            "offload_policy": "host_ram_paged",
        },
        "encode_cmd": encode_cmd,
        "shell": shlex.join(encode_cmd),
        "outputs": {
            "sha256sums": True,
            "layer_error_report": "layer-sqnr.json",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, type=Path, help="Path to an anvil-quant-recipe/v1 TOML file")
    parser.add_argument("--calib-dataset", default="example/calibration-corpus", help="Calibration dataset identifier")
    parser.add_argument("--samples", type=int, default=128, help="Number of calibration sequences")
    parser.add_argument("--seq-len", type=int, default=8192, help="Calibration sequence length")
    parser.add_argument("--bvt-repo", type=Path, default=Path("bvt"), help="Local BVT checkout")
    parser.add_argument("--model-dir", type=Path, help="Base Hugging Face model directory")
    parser.add_argument("--calib-dir", type=Path, help="Phase-1 calibration bank directory")
    parser.add_argument("--out-dir", type=Path, help="Output directory for encoded BVT shards")
    parser.add_argument("--pack-hf-dir", type=Path, help="Optional standalone HF packed output directory")
    parser.add_argument("--codebook", choices=("e4m3_pair8k", "e2m1"), default="e4m3_pair8k")
    parser.add_argument("--quality", choices=("fast", "balanced", "max"), default="balanced")
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU indices for encoding")
    parser.add_argument("--execute", action="store_true", help="Run encode_bvt.py instead of emitting manifest only")
    parser.add_argument("--out", type=Path, help="Optional path to write JSON manifest")
    args = parser.parse_args()

    with args.recipe.open("rb") as fh:
        recipe = tomllib.load(fh)

    manifest = build_manifest(
        recipe,
        args.calib_dataset,
        args.samples,
        args.seq_len,
        bvt_repo=args.bvt_repo,
        model_dir=args.model_dir,
        calib_dir=args.calib_dir,
        out_dir=args.out_dir,
        pack_hf_dir=args.pack_hf_dir,
        codebook=args.codebook,
        quality=args.quality,
        gpus=args.gpus,
    )
    rendered = json.dumps(manifest, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    if args.execute:
        encode_script = args.bvt_repo / "scripts" / "encode_bvt.py"
        if not encode_script.is_file():
            print(f"BVT encoder not found: {encode_script}", file=sys.stderr)
            return 2
        return subprocess.run(manifest["encode_cmd"], check=False).returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
