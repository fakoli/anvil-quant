# PRD-001 — Self-Service Studio, Run Ledger & Hardware/KV Preflight

- **Status:** Implemented & Verified (`e8ae264`)
- **Depends on:** Current `anvil-quant` baseline (`v1` core + Milestones 6–8)
- **Target Persona:** Offline Python/Rust engineer who is a quantization novice and wants **zero terminal back-and-forth**

## 1. Problem Statement

All core primitives (`gpu doctor`, `models list`, `budget`, `auto`, `eval`, `compare`, `chat`, `export`, `verify-export`, `stage`) exist, yet users still have to:

- Copy paths and flags manually from `wizard` into separate terminal commands.
- Track which sensitivity profile, quantized checkpoint, and eval report belong together.
- Guess exact KV headroom across modern GQA, MLA, and hybrid DeltaNet/Mamba architectures.
- Discover hardware hazards (PCIe link flapping, AER errors, SM-count mismatches, CUDA/FlashInfer version traps, or `stage plan` missing `SHA256SUMS`) only after starting a job.

## 2. Goals & Non-Goals

**Goals:**

- One runnable cockpit (`anvil-quant studio`) with a **two-column plain-English confirmation gate** before executing GPU work.
- Named experiment runs with atomic, `plan_signature`-checked crash resume (`anvil-quant runs`).
- Fail-closed hardware, fabric, and exact per-architecture KV/VRAM preflight (`anvil-quant preflight`, `anvil-quant plan`).
- Symmetric `stage plan --auto-hash`, live `compressed-tensors` `verify-export` round-trip, and auto-generated model cards (`anvil-quant card`).

**Non-Goals:**

- Cloud pod orchestration (covered by `PRD-003`).
- Calibration math / MoE audits / calibrated NVFP4 / QAD-OPD (covered by `PRD-002`).
- Pay-per-token API calls of any kind (`$0` API spend remains mandatory).

## 3. Functional Requirements

### R1. Executable Studio Cockpit (`anvil-quant studio`)
- Interactive stdlib/TUI workflow (no external JS/cloud deps) plus optional `--web` bound strictly to `127.0.0.1`:
  1. Auto-runs `preflight` + `gpu doctor` and selects the first free GPU (refuses busy GPUs).
  2. Lets user pick a model from `models list` (or local path).
  3. Offers 4 plain-English goals: **Fit a GPU / Target Context**, **Fix a Broken Quant**, **Export & Verify**, **Train a Fast Drafter**.
  4. Displays a mandatory **two-column confirmation table** (`Technical Plan` | `What This Means For You`: GPU memory, host RAM, context tokens, expected ETA, accuracy expectation) before writing anything or allocating VRAM.
  5. Streams live progress, saves a named run record, and opens the Tradeoff Scorecard + Teacher/Student `chat` comparison on completion.

### R2. Named Run Ledger & Atomic Crash Resume (`anvil-quant runs`)
- Store one `run.json` per experiment under the operator workspace (`~/.local/share/anvil-quant/runs/<run-id>/` or `--runs-dir`):
  - `anvil-quant runs list` — table of run IDs, model, method, effective BPW, grade, status (`running`, `failed`, `done`).
  - `anvil-quant runs show <run-id>` — artifacts, timings, scorecards, and exact resume command.
  - `anvil-quant runs resume <run-id>` — resumes from the last completed atomic layer/stage checkpoint, validating a path-free **`plan_signature` SHA-256** (refuses to resume if bits, method, corpus, or flags changed).
  - `anvil-quant runs clean <run-id> [--keep-work]` — removes temporary scratch after `verify` PASS while preserving receipts (`--keep-work` retains sensitivity/`H_out` for multi-size sweeps).
- Add `--run <run-id>` shortcut on `eval`, `compare`, `heal`, `export`, and `verify-export` to auto-resolve `--teacher`, `--student`, `--sensitivity`, and `--exported`.

### R3. Fail-Closed Hardware & Fabric Preflight (`anvil-quant preflight`)
- Upgrade `gpu doctor` and add `anvil-quant preflight [--seconds 10] [--json]`:
  - **1 Hz PCIe Link-Speed & AER Monitor:** Samples `/sys/bus/pci/devices/*/current_link_speed` and correctable/nonfatal/fatal AER counters for 10s (catches switch flapping invisible to one-shot `nvidia-smi`).
  - **OS / P2P Sanity:** Checks kernel cmdline for `pcie_aspm=off`, `pcie_port_pm=off`, `iommu=off` (warn/fail on multi-GPU rigs), host page size (`4 KiB` vs. `64 KiB`), `/dev/shm` quota, free disk, and flags QLC/network scratch paths for FP32 activation memmaps.
  - **Optional Multi-GPU P2P Probe (`--p2p`):** Lightweight peer-to-peer copy bandwidth & contention check across visible free GPUs.
  - **Blackwell Runtime / Kernel Guard:** Reports GPU SKU class (`Workstation` / `Server` / `Max-Q`), SM count (e.g., `188` vs. `170`), CUDA/`ptxas` version (flags CUDA `< 13.2` on `sm_121a`), NVRTC availability, and FlashInfer `b12x` / `cute-DSL` capability check (warns against silent `2.5×` slower Marlin NVFP4 fallback).

### R4. Exact Per-Architecture Memory & KV Planner (`anvil-quant plan`)
- Header-only (`config.json` + `.safetensors`/`.basalt` headers, `< 2 s`, `0` VRAM):
  - Splits **GPU weights**, **host-RAM tables (PLE/Engram)**, **vision tower**, **MTP/DFlash drafter**, and **`SM120_TMA_RESERVE_BYTES`**.
  - Computes exact KV bytes/token across **GQA**, **MLA** (`kv_lora_rank + qk_rope_head_dim`), **hybrid DeltaNet/Mamba** (only full-attention layers scale with context), and **sliding-window** layers across `fp16`, `fp8`, `int8`, and `nvfp4` KV dtypes.
  - Enforces a default **`>= 128K` single-user KV floor** (highlighting `500K+` target where feasible) and warns on **Hadamard/TP divisibility** (`intermediate_size / tp % 128 != 0`, listing legal TP sizes).
  - Supports `--time-probe` (optional short stage timing probe on real hardware to replace heuristic ETAs).

### R5. CLI Polish & Self-Documenting Model Card (`anvil-quant card`)
- Add `--auto-hash` to `anvil-quant stage plan` (matching `stage apply --auto-hash`).
- Complete live `export --target compressed-tensors` + `verify-export` round-trip so all 6 local/standard formats are `[x]` live verified.
- Add `anvil-quant card --run <run-id> --out MODEL_CARD.md` emitting a clean, public-safe model card: per-part format table, exact VRAM/RAM/KV matrix, calibration recipe + library versions JSON, tested serving command + minimum engine version, and honest tested-vs-pending badges.

## 4. Acceptance Criteria & Verification

- [ ] `cargo test --workspace` passes all existing + new tests for `plan_signature`, KV bytes/token math (GQA/MLA/hybrid), Hadamard/TP divisibility, `stage plan --auto-hash`, and `card` rendering.
- [ ] Live E2E proof on `gpu1` (with `gpu0` untouched): `anvil-quant preflight --seconds 5 --json` returns clean SKU/SM/PCIe/AER telemetry; `anvil-quant plan` accurately sizes both a dense and an MoE/MLA `config.json`.
- [ ] `anvil-quant studio --dry-run` walks through all 4 goals and prints the two-column plain-English plan; interactive run creates a `run.json` resumable via `anvil-quant runs resume`.
- [ ] Mismatched resume flags fail closed with a clear `plan_signature mismatch` error.
- [ ] `export --target compressed-tensors` + `verify-export` passes live on `SmolLM2-135M`, promoted from `[~]` to `[x]` in `docs/command-verification-matrix.md`.
- [ ] `python3 scripts/check_secrets_and_hygiene.py --all --with-gitleaks` passes with `0` findings.
