# PRD-004 — Offline Content-Addressed Storage, Zero-Friction Packaging & Setup

**Target release:** `v0.2.0`
**Status:** Implemented & Verified

## Problem Statement

1. Running `anvil-quant` outside its source repository fails unless `ANVIL_QUANT_HOME` points to `adapters/python/` and `profiles/eval/default-corpus.json`.
2. Without `--python <path>`, `runner.rs` invokes `uv run --with torch --with transformers ...`, which fails on air-gapped machines and pins no local interpreter inside `config.toml`.
3. Repeated experiments copy or re-hash identical multi-gigabyte shards across scratch folders with no unified local checkpoint cache.
4. When Python adapters fail, raw tracebacks obscure common root causes (OOM, busy GPU, missing module, corrupt shard, connection refused).

## Bazel vs. Built-in Rust CAS Analysis

| Criterion | Bazel Remote/Disk Cache | Built-in Rust SHA-256 CAS (`anvil-quant cache`) |
| --- | --- | --- |
| Runtime prerequisites | JVM + Bazel/Bazelisk + Starlark rules | Zero extra dependencies (pure Rust binary) |
| Handling `50–500 GiB` model shards | Slow action-graph hashing & duplicate sandbox copies | Zero-copy hardlinks on same filesystem + incremental `SHA256SUMS` reuse |
| Air-gap portability | Complex offline repo cache (`--distdir`) | Single self-contained binary + embedded Python adapters + optional offline wheelhouse |
| Build & release caching | Best-in-class for massive polyglot monorepo builds | GitHub Actions / Cargo cache already covers our 3-crate workspace in seconds |
| Verdict for `v0.2` | **Deferred** (revisit only if C++/CUDA multi-platform build graph grows large) | **Adopted** (`crates/quant-core/src/cas.rs` + `anvil-quant cache`) |

## Requirements

- **Built-in SHA-256 CAS (`crates/quant-core/src/cas.rs`):** `put`, `get`, `list`, `verify`, and `prune` storing immutable blobs under `blobs/sha256/<prefix>/<hash>` (hardlinking when on the same filesystem, atomic copying otherwise) with JSON manifests under `refs/<name>.json`. Re-hashing detects 1-byte corruption fail-closed.
- **Embedded Python assets & default corpus (`crates/cli/src/assets.rs`):** Embed all `adapters/python/*.py`, built-in Triton kernels, and `profiles/eval/default-corpus.json` via `include_str!` and extract deterministically to `$XDG_CACHE_HOME/anvil-quant/assets/<sha16>/` whenever running outside a repo checkout.
- **Interactive setup (`anvil-quant setup`):** Support `--yes`, `--dry-run`, `--python`, `--gpu-index`, `--offline-bundle`, `--export-bundle`, and `--json`. Persist `default_python`, `default_gpu_index`, `default_runs_dir`, and `cas_dir` in `OperatorConfig` (`~/.config/anvil-quant/config.toml`).
- **Actionable diagnostics (`crates/cli/src/diagnostics.rs`):** Classify adapter stderr into concise root-cause explanations and a single recovery command.

## Acceptance Criteria

- Single release binary copied/run from `/tmp` with no `ANVIL_QUANT_HOME` locates embedded adapters and runs cleanly.
- `cache put` deduplicates identical blobs on a second `put`, `cache verify` fails closed on 1-byte blob corruption, and `cache prune` removes unreferenced blobs.
- `setup --dry-run --json` emits the resolved `OperatorConfig` cleanly without shell scripts.
- Diagnostics unit tests classify OOM, missing CUDA driver, missing module/offline `uv`, corrupt safetensors, and connection-refused errors.
