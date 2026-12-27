# PRD-003 — Zero-Floor Dual-Metric Eval, Long-Context/Speculative Gates & Hardened Cloud Packets

- **Status:** Implemented & Verified (`4a8597a`)
- **Depends on:** `PRD-001` & `PRD-002`
- **Focus:** Zero-floor dual-metric KLD, Canary Gate, long-context KV drift probing, Ed25519 manifest signing, and hardened cloud job packets

## 1. Problem Statement

Even well-quantized checkpoints fail in production because single-number PPL/KLD hides critical defects:

- Cross-engine KLD produces `0.06–0.08` false divergence between unmodified native MoEs, and Top-128 vs. Full-Vocab KLD can move in opposite directions.
- Short 192-token evals miss **long-context KV attention drift** (`--kv int8` / `nvfp4`), **runaway output-length inflation**, **state-dependent NaN `prompt_logprobs`**, **silent temperature clamping**, **Blackwell PDL graph races**, and **hybrid Mamba/GDN/Conv drafter rollback bugs**.
- Users lack a reproducible, novice-safe way to run **4-layer local screening** and emit hardened `4–8× H100` / `8× Blackwell` cloud packets for frontier `400B–754B` builds without re-hitting documented OOMs and scatter races.

## 2. Goals & Non-Goals

**Goals:**

- Honest, jargon-free, zero-floor dual-metric evaluation (`eval` & `compare`) with statistical CIs, paired A/B verdicts, and automated Canary Gate regression protection.
- Live serving stability, KV-precision drift, speculative rollback, planted-fault verifier, and Ed25519 provenance gates.
- One-command hardened cloud job packet generator (`anvil-quant packet create`) bridged from local 4-layer screening.

**Non-Goals:**

- Automatic rental/provisioning of paid cloud GPUs (packets are emitted dry-run with explicit USD budget caps and require manual human launch).
- Replacing heavy full-cluster serving benchmark suites (stay complementary and lightweight for fast offline/local gating).

## 3. Functional Requirements

### R1. Zero-Floor, Dual-Metric, Assistant-Masked Evaluation (`eval` & `compare`)
- **Zero-Floor Same-Engine Guard:** Refuses to score cross-engine pairs without an explicit override; asserts `KLD(teacher, teacher) == 0.000000 ± 1e-6` self-check before scoring.
- **Silent Temperature-Clamping Detector:** Sends repeated deterministic probes (`T=0`) on live serving endpoints and fails closed if outputs drift (catches silent `[0.7, 1.0]` clamping).
- **Dual-Metric & Assistant-Masked Scoring:**
  - Computes **both Full-Vocab FP64 KLD and Top-128 Lumped KLD**, plus Top-1/Top-5, High-Confidence Flips (`p >= 0.90`), ΔPPL, and Nucleus TV.
  - Masks **assistant tokens only** on chat/tool/reasoning rows (all tokens on raw prose/code) and supports stored BF16 reference logprobs (like `basalt-kld-bases`).
  - Reports per-domain slices (`equal`/`ood`/`code`/`json`/`reas`/`prose`/`fim`/`multilingual`), **in-sample calibration overlap detection**, and **output-length inflation** (`> +10%` completion bloat flagged even on tied accuracy).
- **Statistical Rigor & Plain-English Verdict:**
  - **Source-cluster / conversation-level bootstrap 95% CIs** (not naive token-level bootstrap).
  - Paired **exact McNemar** A/B verdict in `compare` answering *"Is Candidate B measurably better than A?"* in one sentence.
  - **Canary Gate:** When testing a new per-tensor layout map, automatically rejects any map that falls worse than heuristic KLD-per-bit beyond noise.
  - **VBF-style Procedural Smoke Pack:** Small offline Python-generated deterministic JSON-verified task pack (no LLM judge) so KLD improvements never mask task regressions.

### R2. Long-Context KV, Live NaN, PDL, Speculative & Provenance Gates
- **Long-Context KV Drift Probe (`eval` / `bench --long-context`):** Position-bucket KL (`0–2K`, `2K–8K`, `8K–16K+`) and `4K–32K` needle/code recall across `bf16`, `fp8`, `int8`, and `nvfp4` KV dtypes; verifies runtime `--kv-cache-dtype` matches checkpoint calibration (catches KV-dtype mismatch gibberish).
- **Live Serving Stability Suite (`bench --stability`):**
  - Sustained-load **NaN `prompt_logprobs`** detector (catches state-dependent FP8 NaNs).
  - Short-prompt collapse probe (`"Hi"`, `"Hello"` at `T=0` & `T=1`) and decode **exact-repetition loop guard** (fails cells instead of printing fake throughput).
  - Low-temp vs. recommended-temp reasoning-loop comparison.
- **Speculative & Hybrid-State Rollback Gate (`verify-drafter`):**
  - Asserts greedy AR parity, **EOS/stop-inside-block clipping**, **forced mid-block rejection rollback** (KV + Mamba/GDN/Conv recurrent state vs. fresh prefill), and **`T=1.0` production acceptance** (never `T=0`-only!).
  - When a `DUO` steering sidecar is present, runs a 7-gate baseline-identity check asserting `0.000000` drift at `steering_scale = 0.0` and batch isolation across concurrent requests.
- **Planted-Fault Verifier & Graph/PDL Audit:**
  - Add `anvil-quant verify-export --plant-fault` proving the verifier actually fails on a deliberate 1-bit corruption (`bounded RAM --max-ram`).
  - Add optional **`flare inspect` graph-node audit** (flags bloated unfused graphs, e.g., `1,660` vs. `738` nodes) and live-graph **CUDA-graph replay parity** (`L = 128..8192`) catching Blackwell PDL / `griddepcontrol` races.
- **Ed25519 Signing & Verification (`anvil-quant sign` / `verify-sig`):**
  - Offline Ed25519 signing/verification over `SHA256SUMS` + `publisher.json` companion manifests. Keys remain strictly file-backed outside Git.

### R3. Hardened Cloud Job Packet Generator (`anvil-quant packet create`)
- Integrates with local **4-layer screening** (`--layers 0,10,20,30 --eval-heldout`) so users tune calibration mix, `w2_importance_mult`, and damping at `$0` locally before generating a `< 5 MB` packet.
- Four turnkey profiles:
  - `ptq-sub1hr` — 2×TP4 DP capture → 8-GPU Phase-2 `BVT v3.3 PAIR8K` encode → standalone HF pack + `HF_XET_HIGH_PERFORMANCE=1` push.
  - `qad-opd` — `8× H100` `EP=8` Wave-1 continuous QAD + Wave-2 Student-OPD baking in **every `QAD_DOS_AND_DONTS.md` invariant**: deterministic slot-sequential MoE scatter, tiled logit loss, pageable host buffers + longest-first microbatching + `malloc_trim(0)`, frozen `s0_dense`/norms/`e_score_correction_bias`, `S <= 4096` differentiable indexer cap, dual `grad_norm`/`hmse` spike guards, Step-20 save/reload `0.0` parity gate, and fail-closed Step-5a discrete flip A/B gate.
  - `localspark` — `GlobalKVTap` (`pre_mtp1_ffn` / `pre_attn` placement only), `L36_widen8`, and Mode B `--mtp-local-window 256` distillation recipe.
  - `solospec` — Model Optimizer offline-greedy + LoRA self-speculation recipe with `grouped_sdpa`.
- Every packet includes an explicit `--budget-usd` cap, pinned upstream commit SHAs, `SHA256SUMS`, post-run verification commands, and clean auto-teardown instructions.

## 4. Acceptance Criteria & Verification

- [ ] Unit tests cover cluster bootstrap CI, exact McNemar p-value, zero-floor assertion, NaN/loop detectors, `--plant-fault` failure injection, Ed25519 sign/verify round-trip (rejects 1-byte tamper), and packet schema/invariant checks.
- [ ] Live `gpu1` proof: `eval` outputs both Full-Vocab and Top-128 KLD with cluster 95% CIs, passes `KLD(teacher, teacher) == 0.0`, and fails loudly when given `--plant-fault`.
- [ ] Live local endpoint check (`bench --stability`) runs read-only against a free or healthy endpoint confirming `T=0` repeatability, zero NaN `prompt_logprobs`, and zero repetition loops.
- [ ] `anvil-quant packet create --profile {ptq-sub1hr,qad-opd,localspark,solospec}` emits schema-valid `< 5 MB` bundles verified with dry-run inspection (zero hardcoded secrets or local paths).
- [ ] `check_secrets_and_hygiene.py --all --with-gitleaks` passes with `0` findings.
