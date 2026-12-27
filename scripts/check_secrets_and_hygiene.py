#!/usr/bin/env python3
"""Secret and portability scanner for anvil-quant (stdlib-only + optional pinned Gitleaks).

Reports only rule ID, path, line number, and count — never echoes matched values.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable

GITLEAKS_IMAGE = (
    "ghcr.io/gitleaks/gitleaks@sha256:"
    "c00b6bd0aeb3071cbcb79009cb16a60dd9e0a7c60e2be9ab65d25e6bc8abbb7f"
)

BINARY_SUFFIXES = {
    ".mp4",
    ".webm",
    ".mov",
    ".mp3",
    ".wav",
    ".ogg",
    ".webp",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".ico",
    ".woff",
    ".woff2",
    ".ttf",
    ".otf",
    ".safetensors",
    ".bin",
    ".pt",
    ".zip",
    ".gz",
    ".pdf",
}

MAX_SCAN_BYTES = 10 * 1024 * 1024

CREDENTIAL_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private-key-header", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----")),
    ("aws-access-key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("openai-style-key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("github-token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("huggingface-token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b")),
    ("url-embedded-creds", re.compile(r"https?://[^/\s:@]+:[^/\s@]+@[^\s]+")),
    (
        "inline-secret-assignment",
        re.compile(
            r"(?i)\b(?:api_key|secret_key|access_token|refresh_token|device_token|client_secret)"
            r"\s*[:=]\s*['\"][A-Za-z0-9/+_=.-]{16,}['\"]"
        ),
    ),
)

PORTABILITY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "personal-home-path",
        re.compile(r"(?:/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/|[A-Za-z]:\\Users\\[A-Za-z0-9._-]+\\)"),
    ),
    (
        "gpu-uuid",
        re.compile(r"\bGPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b"),
    ),
    (
        "private-tailnet-dns",
        re.compile(r"\b(?!example\.ts\.net\b)[a-z0-9][a-z0-9.-]*\.ts\.net\b", re.I),
    ),
    (
        "private-tailnet-ipv4",
        re.compile(r"(?<![\d.])100\.(?!64\.0\.)(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}(?![\d.])"),
    ),
    (
        "localhost-url",
        re.compile(r"https?://localhost\b", re.I),
    ),
)


def _is_binary(path: Path) -> bool:
    if path.suffix.lower() in BINARY_SUFFIXES:
        return True
    try:
        chunk = path.read_bytes()[:2048]
    except OSError:
        return True
    return b"\x00" in chunk


def _collect_files(repo_root: Path, scope: str) -> list[str]:
    if scope == "staged":
        cmd = ["git", "-C", str(repo_root), "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"]
    elif scope == "tracked":
        cmd = ["git", "-C", str(repo_root), "ls-files", "-z"]
    else:
        cmd = ["git", "-C", str(repo_root), "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
    raw = subprocess.check_output(cmd)
    return [p for p in raw.decode("utf-8", errors="surrogateescape").split("\x00") if p]


def _scan_text(text: str, rel_path: str, secrets_only: bool = False) -> list[tuple[str, str, int]]:
    rules = CREDENTIAL_RULES if secrets_only else (CREDENTIAL_RULES + PORTABILITY_RULES)
    findings: list[tuple[str, str, int]] = []
    # Skip self-definition lines inside this scanner for literal regex tokens.
    for lineno, line in enumerate(text.splitlines(), 1):
        for rule_id, pattern in rules:
            if pattern.search(line):
                findings.append((rule_id, rel_path, lineno))
    return findings


def _scan_paths(
    repo_root: Path, rel_paths: Iterable[str], secrets_only: bool, use_staged: bool
) -> list[tuple[str, str, int]]:
    findings: list[tuple[str, str, int]] = []
    for rel in rel_paths:
        full = repo_root / rel
        if not full.is_file() or full.is_symlink():
            continue
        if full.suffix.lower() in BINARY_SUFFIXES:
            continue
        if use_staged:
            try:
                blob = subprocess.check_output(["git", "-C", str(repo_root), "show", f":{rel}"])
            except subprocess.CalledProcessError:
                continue
            if b"\x00" in blob[:2048] or len(blob) > MAX_SCAN_BYTES:
                continue
            text = blob.decode("utf-8", errors="ignore")
        else:
            if full.stat().st_size > MAX_SCAN_BYTES or _is_binary(full):
                continue
            text = full.read_text(encoding="utf-8", errors="ignore")
        findings.extend(_scan_text(text, rel, secrets_only=secrets_only))
    return findings


def _run_gitleaks(repo_root: Path, rel_paths: list[str], use_staged: bool, secrets_only: bool) -> tuple[bool, str]:
    docker = shutil.which("docker")
    if not docker:
        return True, "docker not found; skipped Gitleaks container scan (semantic scan ran)"

    cfg_path = repo_root / ".gitleaks.toml"
    use_default_only = secrets_only or not cfg_path.is_file()

    with tempfile.TemporaryDirectory(prefix="anvil-quant-scan-") as tmpdir:
        tmp_path = Path(tmpdir)
        copied = 0
        for rel in rel_paths:
            full = repo_root / rel
            if not full.is_file() or full.is_symlink() or full.suffix.lower() in BINARY_SUFFIXES:
                continue
            dst = tmp_path / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if use_staged:
                try:
                    blob = subprocess.check_output(["git", "-C", str(repo_root), "show", f":{rel}"])
                except subprocess.CalledProcessError:
                    continue
                if len(blob) > MAX_SCAN_BYTES or b"\x00" in blob[:2048]:
                    continue
                dst.write_bytes(blob)
            else:
                if full.stat().st_size > MAX_SCAN_BYTES or _is_binary(full):
                    continue
                shutil.copy2(full, dst)
            copied += 1

        if copied == 0:
            return True, "no text files to scan with Gitleaks"

        cmd = [
            docker,
            "run",
            "--rm",
            "--network",
            "none",
            "-v",
            f"{tmp_path}:/repo:ro",
        ]
        if not use_default_only:
            cmd.extend(["-v", f"{cfg_path}:/gitleaks.toml:ro"])
        cmd.extend([GITLEAKS_IMAGE, "dir", "--no-banner", "--redact=100"])
        if not use_default_only:
            cmd.extend(["--config", "/gitleaks.toml"])
        cmd.append("/repo")

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            return True, f"gitleaks clean ({copied} text file(s))"
        # Never dump raw source lines; summarize stderr/stdout safely.
        return False, f"gitleaks reported findings (exit={proc.returncode}); inspect with redacted scan locally"


def _run_self_test(repo_root: Path) -> int:
    # Build synthetic probes dynamically so this file stays completely clean.
    fake_aws = "AKIA" + "IOSFODNN7EXAMPLE"
    fake_sk = "sk-" + ("AbCdEfGhIjKlMnOpQrSt" * 2)
    fake_home = "/home/" + "alice" + "/secret.txt"
    fake_gpu = "GPU-" + "12345678-1234-1234-1234-1234567890ab"
    fake_ts = "my-private-box" + ".ts.net"

    probe_lines = "\n".join(
        [
            f"aws = {fake_aws}",
            f"tok = {fake_sk}",
            f"path = {fake_home}",
            f"uuid = {fake_gpu}",
            f"host = {fake_ts}",
        ]
    )
    hits = _scan_text(probe_lines, "<self-test>", secrets_only=False)
    hit_rules = {r for r, _, _ in hits}
    expected = {"aws-access-key", "openai-style-key", "personal-home-path", "gpu-uuid", "private-tailnet-dns"}
    missing = expected - hit_rules
    if missing:
        print(f"SELF-TEST FAILED: semantic scanner missed {sorted(missing)}", file=sys.stderr)
        return 1

    # Also prove pinned Gitleaks container rejects the synthetic AWS key + home path when Docker exists.
    if shutil.which("docker") and (repo_root / ".gitleaks.toml").is_file():
        with tempfile.TemporaryDirectory(prefix="anvil-quant-selftest-") as tmpdir:
            p = Path(tmpdir) / "probe.txt"
            p.write_text(probe_lines + "\n", encoding="utf-8")
            cmd = [
                shutil.which("docker"),
                "run",
                "--rm",
                "--network",
                "none",
                "-v",
                f"{tmpdir}:/repo:ro",
                "-v",
                f"{repo_root / '.gitleaks.toml'}:/gitleaks.toml:ro",
                GITLEAKS_IMAGE,
                "dir",
                "--no-banner",
                "--redact=100",
                "--config",
                "/gitleaks.toml",
                "/repo",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 1:
                print(
                    f"SELF-TEST FAILED: Gitleaks returned exit={proc.returncode} (expected 1 for leaks)",
                    file=sys.stderr,
                )
                return 1
        print("SELF-TEST OK: semantic + Gitleaks caught all synthetic probes")
    else:
        print("SELF-TEST OK: semantic scanner caught all synthetic probes (docker/config unavailable)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--staged", action="store_true", help="Scan staged git index contents")
    group.add_argument("--tracked", action="store_true", help="Scan tracked files")
    group.add_argument("--all", action="store_true", help="Scan tracked + non-ignored untracked files")
    parser.add_argument("--with-gitleaks", action="store_true", help="Also run pinned Gitleaks container scan")
    parser.add_argument("--secrets-only", action="store_true", help="Scan credential rules only")
    parser.add_argument("--self-test", action="store_true", help="Verify detectors catch synthetic probes")
    args = parser.parse_args()

    repo_root = Path(
        subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()
    )
    if args.self_test:
        return _run_self_test(repo_root)

    if args.staged:
        scope = "staged"
    elif args.tracked:
        scope = "tracked"
    else:
        scope = "all"

    rel_paths = _collect_files(repo_root, scope)
    if not rel_paths:
        print(f"SECRET_SCAN_OK ({scope}, 0 files)")
        return 0

    findings = _scan_paths(repo_root, rel_paths, args.secrets_only, use_staged=(scope == "staged"))
    if findings:
        print(f"SECRET_SCAN_FAILED ({len(findings)} finding(s), scope={scope}):", file=sys.stderr)
        for rule_id, rel, lineno in findings:
            print(f"  [{rule_id}] {rel}:{lineno}", file=sys.stderr)
        return 1

    if args.with_gitleaks:
        ok, msg = _run_gitleaks(repo_root, rel_paths, use_staged=(scope == "staged"), secrets_only=args.secrets_only)
        if not ok:
            print(f"SECRET_SCAN_FAILED: {msg}", file=sys.stderr)
            return 1
        print(f"SECRET_SCAN_OK ({scope}, {msg})")
    else:
        print(f"SECRET_SCAN_OK ({scope}, {len(rel_paths)} file(s) semantic clean)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
