#!/usr/bin/env python3
"""Emit (or execute) a speculative drafter training job manifest for SoloSpec or LocalSpark."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path


def build_drafter_job(
    method: str,
    model_dir: Path,
    output_dir: Path,
    repo_dir: Path,
    gpus: str,
    steps: int,
    max_seq_len: int,
) -> dict:
    if method == "solospec":
        cmd = [
            "python3",
            str(repo_dir / "train" / "train_solospec.py"),
            "--model",
            str(model_dir),
            "--output",
            str(output_dir),
            "--steps",
            str(steps),
            "--max-seq-len",
            str(max_seq_len),
        ]
        upstream = "https://github.com/NVlabs/SoloSpec"
        notes = "Trains a lightweight LoRA/diffusion self-drafting adapter (MIT) on 1-2 workstation GPUs."
    else:
        cmd = [
            "python3",
            str(repo_dir / "scripts" / "train_mtp_drafter.py"),
            "--model",
            str(model_dir),
            "--output",
            str(output_dir),
            "--steps",
            str(steps),
            "--max-seq-len",
            str(max_seq_len),
        ]
        upstream = "localspark (pass --repo-dir)"
        notes = "Trains a lossless GlobalKVTap/LiteTree MTP speculative drafter for <=95B local models."

    env_prefix = f"CUDA_VISIBLE_DEVICES={gpus}"
    return {
        "schema": "anvil-quant-drafter-job/v1",
        "method": method,
        "upstream": upstream,
        "model_dir": str(model_dir),
        "output_dir": str(output_dir),
        "repo_dir": str(repo_dir),
        "gpus": gpus,
        "steps": steps,
        "max_seq_len": max_seq_len,
        "notes": notes,
        "command": cmd,
        "shell": f"{env_prefix} {shlex.join(cmd)}",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("solospec", "localspark"), default="solospec")
    parser.add_argument("--model", required=True, type=Path, help="Local base/quantized checkpoint directory")
    parser.add_argument("--output", required=True, type=Path, help="Output directory for trained drafter adapter")
    parser.add_argument("--repo-dir", type=Path, help="Local checkout of SoloSpec or LocalSpark")
    parser.add_argument("--gpus", default="0", help="CUDA_VISIBLE_DEVICES value (e.g. 0 or 0,1)")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--out", type=Path, help="Optional JSON manifest output path")
    args = parser.parse_args()

    repo_dir = args.repo_dir or Path(args.method)
    job = build_drafter_job(
        args.method,
        args.model,
        args.output,
        repo_dir,
        args.gpus,
        args.steps,
        args.max_seq_len,
    )
    rendered = json.dumps(job, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    if args.execute:
        entry = Path(job["command"][1])
        if not entry.is_file():
            print(f"Drafter training script not found: {entry}", file=sys.stderr)
            return 2
        import os

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = args.gpus
        return subprocess.run(job["command"], env=env, check=False).returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
