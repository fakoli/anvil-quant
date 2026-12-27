#!/usr/bin/env python3
"""Emit a turnkey 8x H100 cloud QAD/OPD job packet wired to `adapters/python/train_qad.py`."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path


def build_packet(
    recipe: dict,
    teacher_repo: str,
    student_repo: str,
    budget_usd: float,
    *,
    bits: int = 3,
    steps: int = 144,
    kl_mode: str = "forward",
) -> dict:
    if budget_usd <= 0:
        raise ValueError("budget_usd must be positive")
    train_cmd = (
        f"torchrun --nproc_per_node=8 adapters/python/train_qad.py "
        f"--teacher ./models/teacher --student ./models/student "
        f"--output ./out/qad-healed --bits {bits} --steps {steps} "
        f"--kl-mode {kl_mode} --device cuda --json"
    )
    eval_cmd = (
        "python3 adapters/python/eval_kld.py "
        "--teacher ./models/teacher --student ./out/qad-healed "
        "--device cuda --out ./out/qad-healed/eval-report.json"
    )
    return {
        "schema": "anvil-quant-qad-packet/v1",
        "recipe": recipe["name"],
        "hardware": {
            "gpu_class": "H100-SXM-80GB",
            "gpu_count": 8,
            "recommended_interconnect": "NVLink + InfiniBand",
        },
        "models": {
            "teacher_repo": teacher_repo,
            "student_repo": student_repo,
            "target_bpw": recipe["target_bpw"],
            "bits": bits,
            "steps": steps,
            "kl_mode": kl_mode,
        },
        "budget": {
            "max_spend_usd": round(budget_usd, 2),
            "abort_on_budget_exceeded": True,
        },
        "verification": {
            "verify_input_sha256sums": True,
            "emit_output_sha256sums": True,
            "require_kld_gate": True,
        },
        "train_command": train_cmd,
        "eval_command": eval_cmd,
        "shell_template": "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                f"# Budget cap: ${budget_usd:.2f} USD (manual approval required before launch)",
                f"echo 'Teacher: {teacher_repo}'",
                f"echo 'Student: {student_repo}'",
                "sha256sum -c SHA256SUMS",
                train_cmd,
                eval_cmd,
            ]
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, type=Path, help="Path to an anvil-quant-recipe/v1 TOML file")
    parser.add_argument("--teacher-repo", required=True, help="Teacher model repository identifier")
    parser.add_argument("--student-repo", required=True, help="Student quantized model repository identifier")
    parser.add_argument("--budget-usd", required=True, type=float, help="Maximum allowed cloud spend in USD")
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--steps", type=int, default=144)
    parser.add_argument("--kl-mode", choices=("forward", "reverse", "jsd"), default="forward")
    parser.add_argument("--out", type=Path, help="Optional output path for packet JSON")
    args = parser.parse_args()

    with args.recipe.open("rb") as fh:
        recipe = tomllib.load(fh)

    packet = build_packet(
        recipe,
        args.teacher_repo,
        args.student_repo,
        args.budget_usd,
        bits=args.bits,
        steps=args.steps,
        kl_mode=args.kl_mode,
    )
    rendered = json.dumps(packet, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
