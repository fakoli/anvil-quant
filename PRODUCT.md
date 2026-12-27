# PRODUCT.md — Anvil Quant

`anvil-quant` is a local-first, offline-capable quantization, verification, and serving-prep workbench built in Rust + CUDA + Python with `$0` pay-per-token API spend.

## Users & Core Promise

- **Primary users:** Systems and ML engineers (including newcomers to quantization) running local GPUs who need reliable VRAM/KV sizing, measurable quality guarantees, safe dual-GPU isolation, and clean handoffs to cloud runs when scaling to frontier models.
- **Core promise:** Every step from planning to export verification is deterministic, inspectable, reversible where possible, and safe to run alongside live production inference on another GPU.

## Product Surfaces

- **CLI (`anvil-quant`):** Single Rust binary with embedded Python adapters and offline glossary (`70` terms), safe `--gpu-index auto` default with busy-GPU interlock, built-in SHA-256 Content-Addressed Store (`cache`), stage-resumable `runs`, and self-contained HTML reports (`report`).
- **Studio Web UI (`anvil-quant studio --web`):** Zero-dependency `127.0.0.1` `Operate`-mode dashboard for hardware/GPU status, interactive BPW-vs-KV planning, hardware presets, background job execution with streaming logs/cancel, run/report browsing, and side-by-side Teacher vs. Student chat.
- **Docs & Learning Materials:** Scenario-based user manual, field guides, interactive offline notebooks, and narrated explainer videos.

## Non-Goals

- Cloud billing orchestration or auto-launching paid GPU pods (cloud packets always require manual operator launch).
- Replacing specialized serving engines (vLLM, SGLang, HyperFlare, Basalt, llama.cpp); `anvil-quant` produces, verifies, and signs artifacts for them.
- External CDN, telemetry, or mandatory network access during core local workflows.
