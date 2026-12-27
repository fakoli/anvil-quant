# Anvil Quant Product Requirements

Sequenced engineering roadmap covering self-service hardware preflight, calibration hygiene, calibrated low-bit exports, verification gates, offline CAS storage, resumable runs, and the interactive Studio UI.

## Roadmap & Dependency Order

| PRD | Release | Focus | Primary User Win | Status |
| --- | --- | --- | --- | --- |
| [`PRD-001`](PRD-001-self-service-studio-and-preflight.md) | `v0.1` | Self-Service Studio, Run Ledger, Hardware/KV Preflight & Model Cards | Zero shell back-and-forth; fail closed before wasting GPU time; plain-English confirmation before running. | Implemented & Verified (`e8ae264`) |
| [`PRD-002`](PRD-002-calibration-moe-nvfp4-and-opd.md) | `v0.1` | Calibration Hygiene, MoE Audits, Calibrated NVFP4 & Stabilized QAD/OPD/`heal` | Eliminate silent MoE expert starvation, router drift, uncalibrated NVFP4 loss, and sub-3.5 bpw collapse. | Implemented & Verified (`e414b93`) |
| [`PRD-003`](PRD-003-dual-metric-eval-gates-and-packets.md) | `v0.1` | Zero-Floor Dual-Metric Eval, Long-Context/Speculative Gates & Cloud Packets | Catch OOD overfit, PDL races, NaNs, KV drift, and rollback bugs; bridge local screening to safe `4–8×` cloud pods. | Implemented & Verified (`4a8597a`) |
| [`PRD-004`](PRD-004-offline-cas-packaging-and-setup.md) | `v0.2` | Offline SHA-256 CAS, Embedded Adapters, `setup` & Error Diagnostics | Single portable binary working anywhere offline, zero-copy checkpoint cache, and actionable failure hints. | Implemented & Verified |
| [`PRD-005`](PRD-005-modular-cli-auto-gpu-and-ci.md) | `v0.2` | Modular CLI Split, Auto-Free GPU Guard, Unified `inspect` & CI | Safe defaults that never hit a busy GPU, clean `< 450`-line modules, and automated Rust/Python CI gates. | Implemented & Verified |
| [`PRD-006`](PRD-006-resumable-runs-honest-gguf-and-reports.md) | `v0.2` | Stage Checkpointing, True `runs resume`, Native GGUF `Q4_0` & HTML Reports | Real crash recovery, honest 4-bit GGUF export/verify, shard streaming, and shareable offline HTML reports. | Implemented & Verified |
| [`PRD-007`](PRD-007-impeccable-interactive-studio-ui.md) | `v0.2` | Impeccable Interactive Offline Studio UI (`127.0.0.1`) | Live planner slider, presets, background job launcher/logs/cancel, run/report viewer, and side-by-side chat. | Implemented & Verified |

## Local Workstation vs. Cloud Packet Boundary

- **Local Workstation Mode (`1–2×` Blackwell workstation / single GPU):** Runs `setup`, `cache`, `studio`, `runs`, `preflight`, `plan`, `inspect`, `calib`, `quantize`, calibrated `nvfp4`/`mxfp4`/`mxfp8`/native `gguf` (`Q4_0`/`Q8_0`/`F16`) exports, `verify-export`, `heal`, `train-qad --on-policy` (small/medium models), `SoloSpec` `8B–30B` drafters, `card`, `report`, and **4-layer local screening** (`--layers ...`) for large checkpoints.
- **Cloud Packet Mode (`4–8× H100` / `8× Blackwell` pod):** Emitted via `anvil-quant packet create` (`PRD-003`) as a `< 5 MB`, hash-pinned bundle for frontier `400B–754B` PTQ, Wave-1 continuous QAD + Wave-2 Student-OPD, and large-model `LocalSpark` / `SoloSpec` runs — baking in documented stability invariants so users never burn cloud dollars debugging OOMs or scatter races.

## Shared Verification & Release Contract

Every PRD ships only after passing all four gates:

1. **Unit, lint & schema tests:** `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, and Python adapter unit tests.
2. **Real live E2E proof:** Verified against real/synthetic checkpoints on a **free GPU** (never touching live serving on busy GPUs), with honest tracking in [`../command-verification-matrix.md`](../command-verification-matrix.md).
3. **Plain-English UX audit:** No required command forces a novice to copy raw JSON fields or juggle absolute shard paths between steps.
4. **Secret & portability gate:** `python3 scripts/check_secrets_and_hygiene.py --all --with-gitleaks` passes with `0` findings.
