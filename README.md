# Anvil Quant

Hybrid **Rust + CUDA + Python** toolkit for offline LLM quantization, debugging, VRAM/KV budgeting, and plain-English evaluation scorecards—100% offline with zero API costs and strict GPU isolation so active serving GPUs stay untouched.

![Anvil Quant — Offline Quantization Pipeline](docs/assets/anvil-quant-pipeline.jpg)

## Quick Start (`v0.2.0`)

```bash
# 0. One-time setup: persist offline Python, auto GPU safety guard, CAS cache & archive roots
anvil-quant setup --dry-run

# 1. Fail-closed hardware preflight + unified header-only inspect / KV planner (0 VRAM)
anvil-quant preflight --seconds 5
anvil-quant inspect ./models/base
anvil-quant plan ./models/base --vram-gib 96 --target-bpw 4.0

# 2. Launch the interactive offline Studio UI (bound to 127.0.0.1)
anvil-quant studio --web --port 38765

# 3. Stage-resumable one-command pipeline (--gpu-index auto protects busy GPUs)
anvil-quant auto --input ./models/base --output ./models/out --fit-vram 12 --context 32768 --heal --run-id demo
anvil-quant runs resume demo --execute

# 4. Calibrated NVFP4 or honest native GGUF Q4_0 export, verification & offline HTML report
anvil-quant export --target gguf --bits 4 --source ./models/base --output ./models/gguf-q4 --execute --run-id demo
anvil-quant verify-export --teacher ./models/base --exported ./models/gguf-q4/model-Q4_0.gguf --target gguf --run-id demo
anvil-quant report --run demo --out ./report.html
```

Prefer plain-English definitions or guided steps offline?

```bash
anvil-quant wizard
anvil-quant explain kl-divergence
```

## Video Explainers

| Video | Poster | Topic |
| --- | --- | --- |
| [`docs/media/01-how-quantization-works.mp4`](docs/media/01-how-quantization-works.mp4) | ![How quantization works poster](docs/media/01-how-quantization-works-poster.webp) | Why 16-bit weights shrink 3.33×, how outliers break RTN, how Walsh-Hadamard rotation + MSE clipping rescue coding quality, and how to read KLD. |
| [`docs/media/02-using-anvil-quant.mp4`](docs/media/02-using-anvil-quant.mp4) | ![Using Anvil Quant poster](docs/media/02-using-anvil-quant-poster.webp) | Safe GPU isolation with `gpu doctor`, `stage apply`, one-command `anvil-quant auto`, Tradeoff Scorecards, and built-in offline learning tools. |
| [`docs/media/03-fixing-a-broken-quant.mp4`](docs/media/03-fixing-a-broken-quant.mp4) | ![Fixing a broken quant poster](docs/media/03-fixing-a-broken-quant-poster.webp) | Category slices (`code_kl`/`json_kl`), `--bisect-top-k` culprit ranking, automatic `--heal`, and live `chat --compare-teacher`. |
| [`docs/media/04-how-gpu-kernels-work.mp4`](docs/media/04-how-gpu-kernels-work.mp4) | ![How GPU kernels work poster](docs/media/04-how-gpu-kernels-work-poster.webp) | Why memory bandwidth rules decode, unfused vs. fused Triton kernels, Blackwell `SM120` (`mma.sync`) guardrails, and `kernel verify` (`8×–28.8×`). |
| [`docs/media/05-how-speculative-drafters-work.mp4`](docs/media/05-how-speculative-drafters-work.mp4) | ![How speculative drafters work poster](docs/media/05-how-speculative-drafters-work-poster.webp) | Draft-then-verify lossless greedy decoding, acceptance-rate curves (`K=2/4/7`), KV-cache tradeoffs, and `train-drafter` / `job drafter`. |
| [`docs/media/06-export-targets-deep-dive.mp4`](docs/media/06-export-targets-deep-dive.mp4) | ![Export targets deep dive poster](docs/media/06-export-targets-deep-dive-poster.webp) | All 10 export targets, live `verify-export` ladder across 5 native formats, FLARE / Basalt / FITQ 2.0, and `stage apply` integrity checks. |

## Interactive Jupyter Notebooks

Run completely offline—no GPU, no model downloads, and no internet required:

```bash
uv run --no-project --with jupyter --with matplotlib --with numpy --with safetensors \
  jupyter lab notebooks/
```

- [`notebooks/01-quantization-intuition-and-outliers.ipynb`](notebooks/01-quantization-intuition-and-outliers.ipynb) — Visual intuition for outliers, MSE clipping, and Hadamard rotation (`D × H`) with an editable sandbox.
- [`notebooks/02-hands-on-anvil-quant-workflow.ipynb`](notebooks/02-hands-on-anvil-quant-workflow.ipynb) — Runs the real `anvil-quant` CLI on a synthetic `.safetensors` model and plots per-layer SQNR vs. kurtosis.
- [`notebooks/03-reading-scorecards-and-fixing-broken-quants.ipynb`](notebooks/03-reading-scorecards-and-fixing-broken-quants.ipynb) — Interactive KLD visualizer (`EXCELLENT` → `COLLAPSED`) plus live `compare --explain` scorecards.
- [`notebooks/04-fix-a-broken-model-challenge.ipynb`](notebooks/04-fix-a-broken-model-challenge.ipynb) — Hands-on challenge: diagnose a sabotaged outlier layer, apply `hadamard` + `--extra-keep`, and verify whole-model SQNR recovery.
- [`notebooks/05-kernels-drafters-and-export-verification.ipynb`](notebooks/05-kernels-drafters-and-export-verification.ipynb) — Fused vs. unfused kernel bandwidth roofline (`SM120` speedups), speculative tokens/step math + lossless greedy proof, and real `verify-export` ladder across 5 native formats.

See [`notebooks/README.md`](notebooks/README.md) for details.

## Documentation

- [`PRODUCT.md`](PRODUCT.md), [`DESIGN.md`](DESIGN.md) & [`CHANGELOG.md`](CHANGELOG.md) — Product scope, Operate-mode Studio UI design system, and `v0.2.0` release notes.
- [`docs/user-manual.md`](docs/user-manual.md) — Scenario-based manual covering all 8 end-to-end journeys, the KLD-vs-KV tradeoff, and a full 34-command CLI sprawl audit.
- [`docs/journey-verification-checklist.md`](docs/journey-verification-checklist.md) — Live end-to-end verification receipt for all 8 journeys plus defects caught and fixed during testing.
- [`docs/prds/README.md`](docs/prds/README.md) — Completed `v0.1` (`PRD-001`–`PRD-003`) and `v0.2` (`PRD-004`–`PRD-007`) roadmap covering offline CAS, modular CLI, resumable runs, and Studio UI.
- [`docs/field-guides/README.md`](docs/field-guides/README.md) — Pinch-ready offline field guides for [quantization](docs/field-guides/quantization-field-guide.md), [kernels](docs/field-guides/kernels-field-guide.md), [drafters](docs/field-guides/drafters-field-guide.md), and [export targets](docs/field-guides/export-targets-field-guide.md) (plus where community quants can be improved).
- [`docs/command-verification-matrix.md`](docs/command-verification-matrix.md) — Honest end-to-end verification matrix distinguishing live E2E proofs from dry-run-only external targets across every CLI command.
- [`docs/kernels-and-drafters.md`](docs/kernels-and-drafters.md) — Plain-English guide to fused Triton/CubeCL GPU kernels, speculative drafters, and live GPU verification.
- [`docs/quantization-formats.md`](docs/quantization-formats.md) — Practical comparison of **FLARE**, **Basalt**, **FITQ 2.0**, **Compressed-Tensors**, and **GGUF**.
- [`docs/cheat-sheet.md`](docs/cheat-sheet.md) — 1-page Symptom → Command → Pass Threshold pocket reference.
- [`docs/case-studies.md`](docs/case-studies.md) — Annotated real-world results (`SmolLM2-135M` 2-bit cliff + `Olmo-3-1025-7B` `14G → 4.1G` Hadamard win).
- [`docs/getting-started.md`](docs/getting-started.md) — Step-by-step offline closed loop (`Inspect → Calibrate → Allocate → Quantize → Eval & Bisect → Compare`).
- [`docs/code-walkthrough.md`](docs/code-walkthrough.md) — Guided tour of the Rust, CubeCL, and Python modules tracing one tensor end to end.
- [`docs/glossary.md`](docs/glossary.md) — 70-term plain-English dictionary matching `anvil-quant explain <term>`.
- [`docs/curriculum.md`](docs/curriculum.md) — Structured self-paced learning path from VRAM budgets to targeted low-bit recovery.
- [`docs/troubleshooting-playbook.md`](docs/troubleshooting-playbook.md) — Symptom-to-fix playbook for repetition loops, JSON/code drift, DCP KV sizing, SM120 ISA guards, and busy GPUs.
- [`docs/cli-reference.md`](docs/cli-reference.md) — Complete flags and `--json` outputs for every Rust subcommand and Python adapter.

## Build & Verify

```bash
# Default CPU-only build and unit tests (no CUDA toolkit required)
cargo test --workspace

# Optional GPU discovery via dynamic libcuda.so.1 (no nvcc, 0 VRAM)
cargo test -p anvil-quant-cuda-lab --features cuda-driver

# Optional CubeCL CPU kernel parity tests
cargo test -p anvil-quant-cuda-lab --features cubecl-cpu

# Release binary with all optional hardware features
cargo build --release --features "cuda-driver,cubecl-cuda"
```

Workstation Blackwell (**SM120**) uses `mma.sync` rather than datacenter-only `tcgen05` (SM100/SM103); `anvil-quant recipe validate` enforces this automatically.

## License

MIT License — Copyright (c) 2026 Sekou Doumbouya. See [`LICENSE`](LICENSE).
