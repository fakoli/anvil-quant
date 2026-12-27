# PRD-002 — Calibration Hygiene, MoE Audits, Calibrated NVFP4 & Stabilized QAD/OPD

- **Status:** Implemented & Verified (`e414b93`)
- **Depends on:** `PRD-001` (Run Ledger, Preflight, `config.json` Planner)
- **Focus:** Active-token stratified calibration, MoE routing QC, calibrated NVFP4/MXFP4/MXFP8, and stabilized QAD/OPD + `+0 B` row-scale healing

## 1. Problem Statement

Current `anvil-quant` PTQ/QAD/export paths miss the highest-impact late-2026 quality levers documented by top local-inference contributors:

- Static generic calibration corpora starve MoE experts, omit chat-templated tool calls/FIM/multilingual data, and lack contamination or ShareAlike license checks.
- `calibrate` and `eval` protect tensors named `router`, yet do not audit **0-hit experts**, **routing skew**, **Top-K router agreement**, **dead `w2` columns**, or **`SwiGLU` vs. `ReLU²` `W1/W2` sensitivity ratios**.
- Native `export --target nvfp4` performs uncalibrated block-16 casting instead of input-weighted UE4M3 scale search + GPTQ/LDLQ error feedback + `block_scale_interleave` alignment validation.
- `train-qad` runs off-policy on a short static corpus without pre-snap `W_ldlq` warm-start, Schmitt-trigger hysteresis, or standalone `+0 B` KL-distilled row-scale healing (`heal`).

## 2. Goals & Non-Goals

**Goals:**

- Active-token-budgeted, decontaminated, license-audited calibration builder (`anvil-quant calib build|audit`) with target-model `chat_template` rendering and on-policy teacher trace capture.
- Fail-closed pre-encode MoE & architecture QC gate (`allocation_qc.json`).
- Calibrated/rotated native `nvfp4` (plus `mxfp4`/`mxfp8` no-double-rounding repack and optional lossless `CSF` scale compression).
- Stabilized `train-qad --on-policy` (Student-OPD) + standalone `+0 B` KL-distilled `anvil-quant heal` with `--revert`.

**Explicit Non-Goals (FITQ & BVT Disproved List):**

- **No** un-distilled analytical post-hoc row-scale refit (regressed GSM8K in FITQ tests).
- **No** `g²` router-weighted expert Hessians.
- **No** sequential closed-loop `X_q` PTQ Hessians on deep MoE trunks (always parallel clean-teacher `X_0 → Y_0`).
- **No** MoE `ActOrder` column reordering after randomized Hadamard rotation.
- **No** cross-document packing across hybrid DeltaNet/SSM/MoE sequence boundaries.
- **No** `SpinQuant`-style learned Hadamard signs by default.

## 3. Functional Requirements

### R1. Active-Token Calibration Builder & Firewall (`anvil-quant calib build|audit`)
- **Strict Active-Token Budgeting** (row-count sampling banned):
  - Default active-token stratified mix: `55%` packed `raw_text` (up to `4096`), `20%` unpacked `assistant`, `25%` unpacked `agentic_reasoning` (with native tool calls & thinking traces).
  - Optional explicit `--include-fim` and `--include-multilingual` slices so users never ship blind spots.
  - Default `2K` rows on hybrid MoE (avoid fewer longer `4K` rows reducing routing diversity), **single-document right-padded** with `valid_mask` + assistant-only `kl_mask` whenever DeltaNet/SSM layers are detected.
  - Renders chat/tool rows through the **target model's own `chat_template`**.
- **On-Policy Teacher Trace Sidecar:** `anvil-quant calib trace --model <teacher>` generates fresh teacher responses joined 1:1 on `row_id` (zero third-party off-policy drift).
- **Automated Hygiene Firewall (`calib audit`):**
  - Rejects ShareAlike (`CC-BY-SA`, etc.) rows by default and writes `license_audit.json`.
  - Runs union-find prompt-cluster dedup + **13-gram decontamination** (`0.0%` overlap against sealed eval packs, ignoring an explicit boilerplate 13-gram list) and rejects repetitive rollouts (`repeat_ratio > 0.35`).

### R2. Pre-Encode MoE & Architecture QC Gate (`allocation_qc.json`)
- **Architecture Auto-Rules:**
  - Auto-detects `SwiGLU` vs. `ReLU²` / `clamped_relu2` and sets `w2_importance_mult` (`0.70` vs. `0.35`) automatically.
  - Checks mandatory protected-tensor allowlist (`*.mlp.gate`/routers, `lm_head`, `embed_tokens`, `mtp.fc`, norms, hyper-connections, vision convs/norms, Engram/PLE tables, KV scales).
  - Detects exact `±0.0` **dead `w2` columns** pre-Hadamard and offers lossless zeroing of paired `w1` rows (zero numerical diff, boosts post-refit SNR).
- **Parallel Clean-Teacher Sensitivity & MoE Routing Audit:**
  - Attaches `LayerSensitivityRecorder` (`rms(Δh) / rms(h_in)`) in FP64 during parallel clean-teacher capture; blocks flat layer weights unless `--allow-flat-layer-weights` is set.
  - Audits and fails closed (with actionable fix advice) on:
    - `0`-hit or `< 100`-hit experts
    - Routing skew `p99/p10 > 22×` or `Gini > 0.42`
    - `Spearman r(sensitivity, assigned_bpw) < 0.95`
  - Reports **Top-K MoE router agreement** (teacher vs. quantized) in `eval` and optional 4-cell `B×Q` fixed-route diagnostic separating codec error from router drift.
- **Numerically Safe Hessians:** Normalizes per-expert route counts *within each layer*, uses **ESS** weighting for KL-weighted Hessians, applies single `eff_rank`-adaptive ridge damping (`0.03–0.05` default, up to `0.20–0.25` for `eff_rank < 10`), and enforces a **16-token layer-mean prior** on rarely routed experts (Basalt/FITQ pattern). Clones weights before any in-place quantizer call.

### R3. Calibrated Native `nvfp4`, `mxfp4`/`mxfp8` & Lossless `CSF` Compression
- Upgrade `export --target nvfp4` to support `--calib` / `--stats`:
  - **Input-squared-weighted UE4M3 block-16 scale search** + **16-token layer-mean prior** + **GPTQ/LDLQ block-128 error feedback** (`layer-H` for `gate`/`up`, expert-own `H` + prior for `down`).
  - Optional FlashInfer `4over6` scale selector flag when supported, plus strict **`block_scale_interleave` 128-row-aligned layout validator**.
  - Default **signed least-squares scale search** if compressing PLE/Engram n-gram tables (fixes Basalt `#9` clipping regression).
- Add **`--target mxfp4`** and **`--target mxfp8`** exporters with **zero-double-rounding repack** when source tensors are already native `MXFP4`/`MXFP8`.
- Add optional **`--csf-scales`** lossless scale compression (`csf_32x2_v1`-style palette + exception arena) with mandatory **0-byte-diff roundtrip check**.
- Preserve non-expert shards **byte-for-byte untouched** so storage and transfer deduplication remain intact.

### R4. Stabilized QAD, Student-OPD & Standalone `+0 B` Healing
- Upgrade `anvil-quant train-qad`:
  - `--on-policy` (Student-OPD): live `T=1.0` student rollouts scored by the frozen teacher with `55/45` rollout/raw mix.
  - Composite loss: `1.0·KL + 0.15·SmoothNucleusTV + 4.0·HMSE` (+ optional Wave-2 Router-KL).
  - Pre-snap **`W_ldlq` warm-start** option (avoids Voronoi dead-zones).
  - **Changed-sub-block Schmitt-trigger flip hysteresis (`τ = 0.05`)** with live warnings if chatter `> 5%` or STE staleness drops flips to `0%`.
  - Freezes `s0_dense`, norms, and MoE `e_score_correction_bias` (`--aux-bias-gamma 0.0`) by default.
  - Dual step spike guards (`grad_norm` & `hmse` thresholds).
- Add standalone **`anvil-quant heal`**:
  - Forward-KL distillation targeting **only existing FP32 row scales (`s_row`)** — **`+0 B` added to disk/VRAM**.
  - Enforces a general-quality regression guard and writes a bit-exact **`--revert` sidecar** so bad heals undo cleanly.
  - Auto-recommended by `scorecard` / `studio` when base KL `>= 0.06` (`<= 3.5 bpw` dense, `<= 2.75 bpw` MoE).

## 4. Acceptance Criteria & Verification

- [ ] Unit tests cover active-token budgeting, 13-gram decontamination, ShareAlike rejection, dead-column zeroing (0.0 diff), `ReLU²` vs. `SwiGLU` multipliers, `eff_rank` damping, `block_scale_interleave` padding, and `CSF` bit-exact roundtrip.
- [ ] Live `gpu1` A/B proof on `SmolLM2-135M`: calibrated `nvfp4` beats uncalibrated `nvfp4` in `verify-export` SQNR and KLD (matching Basalt's direction with zero size/speed penalty).
- [ ] Live `gpu1` MoE audit proof on a tiny synthetic MoE model: detects simulated `0`-hit experts, high routing skew, and reports Top-K router agreement accurately.
- [ ] Live `gpu1` `train-qad --on-policy` and `anvil-quant heal` proof on 3-bit `SmolLM2-135M`: lowers KLD, passes `+0 B` disk-size check, and `heal --revert` restores exact pre-heal SHA-256.
- [ ] `check_secrets_and_hygiene.py --all --with-gitleaks` passes with `0` findings.
