#!/usr/bin/env python3
"""Render or optionally execute real `ignition export` or `ignition rebuild` commands from a TOML recipe."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path


def build_command(
    recipe: dict,
    source: Path,
    output: Path,
    ignition_bin: str,
    *,
    mode: str = "export",
    form: str = "directory",
    gpus: str | None = None,
    deployment: str | None = None,
    publisher_keys: list[str] | None = None,
    repo_id: str | None = None,
    mtp_draft_tokens: int | None = None,
    speculative_token_capacity: int | None = None,
) -> list[str]:
    if mode == "rebuild":
        cmd = [
            ignition_bin,
            "rebuild",
            str(source),
            "--output",
            str(output),
            "--form",
            form,
            "--tensor-parallel",
            str(recipe["tp"]),
            "--max-concurrency",
            str(recipe["max_concurrency"]),
        ]
        if deployment:
            cmd.extend(["--deployment", deployment])
    else:
        cmd = [
            ignition_bin,
            "export",
            str(source),
            "--output",
            str(output),
            "--form",
            form,
            "--tp",
            str(recipe["tp"]),
            "--max-concurrency",
            str(recipe["max_concurrency"]),
        ]
    if gpus:
        cmd.extend(["--gpus", gpus])
    if repo_id:
        cmd.extend(["--repo-id", repo_id])
    for key in publisher_keys or []:
        cmd.extend(["--publisher-key", key])
    if mtp_draft_tokens is not None:
        cmd.extend(["--mtp-draft-tokens", str(mtp_draft_tokens)])
    if speculative_token_capacity is not None:
        cmd.extend(["--speculative-token-capacity", str(speculative_token_capacity)])
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, type=Path, help="Path to an anvil-quant-recipe/v1 TOML file")
    parser.add_argument("--source", required=True, type=Path, help="Source model checkpoint dir or signed core")
    parser.add_argument("--output", required=True, type=Path, help="Target export directory or packed file")
    parser.add_argument("--ignition-bin", default="ignition", help="Path or name of the ignition executable")
    parser.add_argument("--mode", choices=("export", "rebuild"), default="export")
    parser.add_argument("--form", choices=("directory", "packed"), default="directory")
    parser.add_argument("--gpus", help="Comma-separated GPU indices (e.g. 0,1)")
    parser.add_argument("--deployment", help="Signed deployment_id (for --mode rebuild)")
    parser.add_argument("--publisher-key", dest="publisher_keys", action="append", default=[])
    parser.add_argument("--repo-id", help="Portable namespace/repository identifier")
    parser.add_argument("--mtp-draft-tokens", type=int)
    parser.add_argument("--speculative-token-capacity", type=int)
    parser.add_argument("--dry-run", action="store_true", default=True, help="Print command without executing (default)")
    parser.add_argument("--execute", action="store_true", help="Execute the rendered command")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args()

    with args.recipe.open("rb") as fh:
        recipe = tomllib.load(fh)

    cmd = build_command(
        recipe,
        args.source,
        args.output,
        args.ignition_bin,
        mode=args.mode,
        form=args.form,
        gpus=args.gpus,
        deployment=args.deployment,
        publisher_keys=args.publisher_keys,
        repo_id=args.repo_id,
        mtp_draft_tokens=args.mtp_draft_tokens,
        speculative_token_capacity=args.speculative_token_capacity,
    )
    payload = {
        "schema": "anvil-quant-ignition-export/v1",
        "mode": args.mode,
        "recipe": recipe.get("name"),
        "dry_run": not args.execute,
        "command": cmd,
        "shell": shlex.join(cmd),
    }

    if args.execute:
        proc = subprocess.run(cmd, check=False)
        payload["returncode"] = proc.returncode
        if args.json:
            print(json.dumps(payload, indent=2))
        return proc.returncode

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(payload["shell"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
