# PRD-005 — Modular CLI Architecture, Auto-Free GPU Guard & CI

**Target release:** `v0.2.0`
**Status:** Implemented & Verified

## Problem Statement

1. `crates/cli/src/main.rs` grew to `3,809` lines, making navigation, review, and maintenance unnecessarily difficult.
2. Every GPU-capable command defaulted to `--gpu-index 0`, risking accidental OOM collisions with a live inference server running on GPU 0.
3. `inspect-safetensors` and `inspect-basalt` duplicate read-only header inspection intent as separate top-level commands.
4. `.github/workflows/` only ran `secret-scan.yml` — no automated CI ran `cargo test`, `cargo clippy`, or Python adapter unit tests (allowing a `verify_exports.py` `checked_layers == 0` silent-pass bug to reach live testing).

## Refactor Strategy

Perform a clean, behavior-preserving modular split of `crates/cli/src/main.rs` into focused domain modules (`args.rs`, `assets.rs`, `gpu_guard.rs`, `diagnostics.rs`, and `commands/*.rs`) so all `v0.2` features land directly in the modular layout.

## Requirements

- **Modular CLI layout (`crates/cli/src/`):** Thin `main.rs` (`< 150` lines) dispatching to `commands::{setup_ops, inspect_plan, auto_flow, quant_eval, export_stage, kernel_drafter, cloud_ops}`, `studio`, and `wizard`.
- **Auto-free GPU selection & busy-GPU interlock (`crates/cli/src/gpu_guard.rs`):**
  - Default `--gpu-index` to `"auto"` across GPU commands.
  - When `"auto"`, select the GPU with the most free VRAM (`>= 2048 MiB` free and `< 50%` used); fail clearly if all GPUs are busy.
  - When an explicit GPU index is supplied without `--force-gpu` (and `device != "cpu"`), refuse to allocate if `< 1024 MiB` free or `> 80%` VRAM occupied.
- **Unified `inspect <path>`:** Auto-detect `.safetensors` (file or directory) vs. `.basalt` containers. Keep `inspect-safetensors` and `inspect-basalt` as hidden backward-compatible aliases.
- **Automated CI (`.github/workflows/ci.yml`):** Run `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, and `python3 -m unittest discover -s adapters/python/tests` on every push and pull request.

## Acceptance Criteria

- `cargo test --workspace` and `cargo clippy --workspace --all-targets -- -D warnings` pass with zero warnings.
- `--gpu-index auto` selects the free second GPU on dual-GPU hosts with GPU 0 busy, and explicit `--gpu-index 0` without `--force-gpu` fails closed immediately.
- `anvil-quant inspect` succeeds on both a `.safetensors` directory and a `.basalt` fixture.
