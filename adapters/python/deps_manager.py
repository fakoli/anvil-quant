#!/usr/bin/env python3
"""Stdlib-only pinned upstream dependency manager for `anvil-quant deps list|sync`."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any


def _load_upstreams(manifest: Path) -> list[dict[str, str]]:
    with manifest.open("rb") as fh:
        data = tomllib.load(fh)
    items: list[dict[str, str]] = []
    for key, entry in sorted(data.get("upstreams", {}).items()):
        items.append(
            {
                "name": str(entry.get("name") or key),
                "url": str(entry["url"]),
                "rev": str(entry["rev"]),
                "role": str(entry.get("role") or ""),
            }
        )
    return items


def _git_head(repo_dir: Path) -> str | None:
    if not (repo_dir / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def _status_entry(item: dict[str, str], deps_dir: Path) -> dict[str, Any]:
    repo_dir = deps_dir / item["name"]
    head = _git_head(repo_dir)
    if head is None:
        state = "missing"
    elif head == item["rev"]:
        state = "pinned"
    else:
        state = "drifted"
    return {
        **item,
        "path": str(repo_dir),
        "head": head,
        "state": state,
    }


def _sync_item(item: dict[str, str], deps_dir: Path) -> dict[str, Any]:
    deps_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = deps_dir / item["name"]
    if not (repo_dir / ".git").exists():
        subprocess.run(
            ["git", "clone", "--filter=blob:none", "--no-checkout", item["url"], str(repo_dir)],
            check=True,
        )
    head = _git_head(repo_dir)
    has_files = any(p.name != ".git" for p in repo_dir.iterdir())
    if head != item["rev"] or not has_files:
        # Ensure exact pinned commit is present even on shallow clones.
        fetch = subprocess.run(
            ["git", "-C", str(repo_dir), "fetch", "--depth", "1", "origin", item["rev"]],
            capture_output=True,
            text=True,
            check=False,
        )
        if fetch.returncode != 0:
            subprocess.run(["git", "-C", str(repo_dir), "fetch", "origin"], check=True)
        subprocess.run(
            ["git", "-C", str(repo_dir), "checkout", "--detach", item["rev"]],
            check=True,
        )
    return _status_entry(item, deps_dir)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)

    for name in ("list", "sync"):
        sp = sub.add_parser(name)
        sp.add_argument("--manifest", required=True, type=Path)
        sp.add_argument("--deps-dir", required=True, type=Path)
        sp.add_argument("--only", help="Optional single upstream name (e.g. bvt, solospec)")
        sp.add_argument("--json", action="store_true")

    args = ap.parse_args()
    items = _load_upstreams(args.manifest)
    if args.only:
        items = [x for x in items if x["name"] == args.only]
        if not items:
            print(f"unknown upstream '{args.only}'", file=sys.stderr)
            return 2

    if args.action == "list":
        rows = [_status_entry(item, args.deps_dir) for item in items]
    else:
        rows = [_sync_item(item, args.deps_dir) for item in items]

    if args.json:
        print(json.dumps({"deps_dir": str(args.deps_dir), "upstreams": rows}, indent=2))
    else:
        print(f"Pinned upstreams in {args.deps_dir}:")
        for r in rows:
            head_short = r["head"][:10] if r["head"] else "-"
            print(
                f"  {r['name']:<10} state={r['state']:<8} pinned={r['rev'][:10]} "
                f"head={head_short:<10} path={r['path']}"
            )
            if r["role"]:
                print(f"             {r['role']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
