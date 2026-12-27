# Changelog

All notable changes to `anvil-quant` are documented in this file.

## `0.2.0` — 2026-12-27

### Added

- **Offline SHA-256 Content-Addressed Store (`anvil-quant cache`):** `put`, `get`, `list`, `verify`, and `prune` with same-filesystem hardlink deduplication and fail-closed corruption detection (`PRD-004`).
- **Single-binary embedded assets & `anvil-quant setup`:** Python adapters, built-in Triton kernels, and `default-corpus.json` are embedded via `include_str!` and auto-extracted outside repo checkouts; `setup` persists `default_python`, `default_gpu_index`, `default_runs_dir`, and `cas_dir` in `config.toml` (`PRD-004`).
- **Actionable error diagnostics:** Adapter failures classify OOM, missing driver, offline dependency misses, corrupt safetensors, missing tokenizers, and refused connections into plain-English guidance plus recovery commands (`PRD-004`).
- **Auto-free GPU selection & busy-GPU interlock:** `--gpu-index auto` default skips busy GPUs automatically; explicit busy-GPU selection fails closed unless `--force-gpu` is passed (`PRD-005`).
- **Unified `anvil-quant inspect <path>`:** Auto-detects `.safetensors` and `.basalt` containers (keeping `inspect-safetensors` and `inspect-basalt` as hidden aliases) (`PRD-005`).
- **Modular CLI architecture & CI:** Split `crates/cli/src/main.rs` into domain modules under `crates/cli/src/commands/` and added `.github/workflows/ci.yml` running `cargo test`, `cargo clippy -D warnings`, and Python adapter unit tests (`PRD-005`).
- **Stage-by-stage checkpointing & true `runs resume --execute`:** `auto` checkpoints `run.json` before Step 1 and after every stage with real `elapsed_secs`; `runs resume <id> --execute` skips completed stages and runs remaining work; `export`, `verify-export`, and `bench` accept `--run-id` / `--runs-dir` (`PRD-006`).
- **Honest native GGUF `Q4_0` export & decode:** Native writer encodes real GGML `Q4_0` (`--bits 4`), `Q8_0` (`--bits 8`), and `F16` (`--bits 16`), failing closed on unsupported native bit-widths without `--external`; native exporters stream shard-by-shard; `verify-export` decodes `Q4_0` and supports optional `--runtime-url` / `--runtime-model` live serving checks (`PRD-006`).
- **Self-contained offline HTML reports (`anvil-quant report --run <id>`):** Zero-CDN HTML with inline SVG category KLD bar chart, metrics table, tested/pending checks, and provenance JSON (`PRD-006`).
- **Interactive offline Studio Web UI (`anvil-quant studio --web`):** Impeccable `Operate`-mode SPA on `127.0.0.1` with live GPU protection strip, hardware presets, BPW/TP/DCP slider, live job launcher/log streaming/cancel, clickable runs/cards/HTML reports, and side-by-side Teacher vs. Student chat (`PRD-007`).

## `0.1.0` — 2026-12-26

- Initial standalone release: 34-command CLI, `PRD-001`–`PRD-003` (`studio`, `runs`, `preflight`, `plan`, `card`, `calib`, `heal`, `train-qad --on-policy`, `mxfp4`/`mxfp8`/`nvfp4 --calibrated`, `verify-export --plant-fault`, `sign`, `packet`, `bench --stability`, `train-drafter --verify-rollback`), scenario-based user manual, 8-journey live verification checklist, field guides, 5 notebooks, and 6 narrated explainer videos.
