# Anvil Quant User Manual

This manual turns the `anvil-quant` CLI into 8 repeatable, scenario-based workflows. Every workflow is designed to run offline on a local workstation before you spend money renting multi-GPU cloud nodes, and every command matches the live CLI surface verified in the accompanying [Journey Verification Checklist](journey-verification-checklist.md).

> **New in `v0.2.0`:** One-time `anvil-quant setup`, offline SHA-256 checkpoint cache (`anvil-quant cache`), embedded Python adapters (single portable binary), `--gpu-index auto` default with busy-GPU interlock (`--force-gpu`), unified `anvil-quant inspect <path>`, stage-checkpointed `runs resume <id> --execute`, honest native GGUF `Q4_0`, self-contained HTML reports (`anvil-quant report --run <id>`), and the interactive offline `anvil-quant studio --web` UI. See [`CHANGELOG.md`](../CHANGELOG.md).

## Why This Workflow Exists: The KLD vs. KV Capacity Tradeoff

When you serve frontier models on fixed dual-GPU VRAM (for example, `2x 96 GiB` cards), two goals pull against each other:

- **Lower KL divergence (KLD):** Stronger quantization calibration, Outlier-spreading Hadamard rotations, and distillation (QAD / Student-OPD) keep the quantized model's token probabilities closer to the original teacher, especially on coding, reasoning, and tool calls.

- **Larger pure-VRAM KV cache:** Lower bits per weight (`bpw`), decode context parallelism (`DCP=2`), smaller speculative drafters, host-offloaded embedding/Engram tables, and windowed draft attention free tens of gigabytes of VRAM for concurrent sessions and long context windows (`C=16` to `C=32`).

A great community quant can score better on KLD yet hold far less KV cache if it ships with a larger drafter, disables `DCP=2`, or runs at a higher effective bit-width. Conversely, an ultra-compact checkpoint can hold massive KV cache yet collapse on rare tokens or tool syntax without sensitivity-guided allocation, scale healing, or QAD.

`anvil-quant` makes both sides **deterministic and locally testable** before you rent expensive `4x–8x H100` or `8x Blackwell` GPUs:

1. **Header-only planning & preflight** lock in exact VRAM, KV, TP/DCP divisibility, and PCIe link health at zero VRAM cost.

2. **Local iteration on a small proxy checkpoint** validates calibration hygiene, DP bit allocation, export decoders, fused Triton kernels, speculative drafter rollback, and Ed25519 manifest signing before scaling up.

3. **Hardened cloud packets (`< 5 MB`)** freeze every script, recipe, corpus audit rule, budget cap, and verification command so paid GPU hours go strictly to training or full-scale quantization—never debugging broken paths or silent precision bugs.

4. **Independent post-export gates** dequantize packed outputs, assert zero-floor teacher consistency, reject planted faults, and verify live serving stability on `127.0.0.1` endpoints at `$0` API spend.

---

## Quick Reference: The 8 Journeys

| Journey | Goal | Primary Commands |
| --- | --- | --- |
| **J1** | Design a VRAM + KV layout before touching weights | `preflight`, `gpu`, `budget`, `recipe`, `plan`, `inspect-safetensors`, `inspect-basalt` |
| **J2** | One-command quant with named run ledger, comparison, chat, and model card | `auto --run-id`, `runs`, `compare`, `chat`, `card` |
| **J3** | Diagnose and rescue a broken 3-bit quant | `quantize`, `eval`, `heal`, `train-qad`, `compare` |
| **J4** | Multi-target export, fail-closed fault check, dedup staging, and Ed25519 signing | `export`, `verify-export`, `stage`, `sign` |
| **J5** | Author, compile, accuracy-check, and benchmark a custom GPU kernel | `kernel list|bench|new|verify` |
| **J6** | Train and rollback-verify a lossless speculative drafter | `deps`, `train-drafter` |
| **J7** | Build deterministic pre-cloud packets for frontier models | `calib`, `calibrate`, `allocate`, `recipe`, `packet`, `job` |
| **J8** | Verify live serving stability and navigate offline | `bench`, `studio`, `wizard`, `explain`, `config`, `models` |

---

## Conventions Used in Examples

Replace the placeholder paths below with your local directories. All GPU commands pass `--gpu-index 1` so a live production server on GPU 0 remains undisturbed.

- `<base-model>`: local directory containing original `.safetensors`, `config.json`, and tokenizer files.

- `<work-dir>`: temporary experiment directory (for example, `./work/j1`).

- `<runs-dir>`: directory holding named `run.json` ledgers (or set `ANVIL_QUANT_RUNS_DIR`).

- `<corpus>`: optional custom `.json` or `.txt` calibration/eval file (defaults to `profiles/eval/default-corpus.json`).

---

## Journey 1 — Design a VRAM + KV Layout Before Touching Weights

**Scenario:** You want to deploy a large checkpoint (or test candidate builds) on fixed VRAM and know upfront whether it fits, how many KV tokens remain under `DCP=1` vs. `DCP=2`, and whether your hardware/PCIe links are healthy—without allocating VRAM or reading tensor payloads.

**Goal:** Produce a verified hardware health readout, a header-only memory/KV plan, a validated hardware recipe, and metadata checks for both `.safetensors` and `.basalt` artifacts.

**Commands:**

```bash
# 1. Fail-closed host, PCIe link-speed stability, AER, OS cmdline, and CUDA preflight
anvil-quant preflight --seconds 2 --json

# 2. Check attached GPUs and see which index is FREE vs. busy
anvil-quant gpu probe
anvil-quant gpu doctor

# 3. Quick back-of-the-envelope VRAM + DCP-scaled KV budget
anvil-quant budget --params-b 543.6 --bpw 2.60 --tp 2 --dcp 2 --vram-gib 96 --mtp-gib 6 --overhead-gib 4 --json

# 4. Validate a recipe against SM120 / Blackwell ISA rules (rejects invalid tcgen05 on SM120)
anvil-quant recipe validate profiles/examples/tp2-dcp2-540b-bvt3.toml --json

# 5. Header-only per-architecture planner (reads only config.json, 0 VRAM)
anvil-quant plan <base-model> --vram-gib 96 --tp 2 --dcp 2 --target-bpw 2.60 --hadamard-block 128 --json

# 6. Inspect .safetensors headers (and .basalt headers when evaluating Basalt packages)
anvil-quant inspect-safetensors <base-model> --json
anvil-quant inspect-basalt <path-to-model.basalt> --json
```

**Expected Output:**

- `preflight` prints OS page size, `/dev/shm` free MiB, PCIe flapping count (`[]`), `aer_fatal_delta: 0`, and flags missing kernel cmdline hints such as `pcie_aspm=off`.

- `gpu doctor` clearly marks which GPU index is free so you never collide with a live serving lane.

- `budget` and `plan` report weight GiB/GPU, KV capacity scaled by `DCP`, and Hadamard/TP divisibility checks.

- `recipe validate` exits `0` with resolved ISA (`mma_sync` on SM120).

**Defect Prevented:** Starting a multi-hour quantization or cloud rental for a layout that OOMs, violates `DCP <= tp` or TP divisibility, uses the wrong Blackwell ISA, or lands on a flapping PCIe link.

---

## Journey 2 — One-Command Quant, Run Ledger, Comparison, Chat & Model Card

**Scenario:** You want a repeatable baseline quantization of a local model from a single command, recorded under a named run ID so you can inspect it, guard crash-resumes against flag drift, compare reports, smoke-chat teacher vs. student side by side, and export a public-safe model card.

**Goal:** Run `auto --run-id`, verify `runs` ledger management and fail-closed `plan_signature` mismatch rejection, inspect outputs, and generate a Markdown model card.

**Commands:**

```bash
# 1. Inspect -> calibrate -> DP bit-allocate -> quantize -> eval -> scorecard -> run.json
anvil-quant auto \
  --input <base-model> \
  --output <work-dir>/auto-q4 \
  --target-bpw 4.0 \
  --method hadamard \
  --device cuda \
  --gpu-index 1 \
  --run-id j2-hadamard-q4 \
  --runs-dir <runs-dir>

# 2. List and inspect the recorded run
anvil-quant runs list --runs-dir <runs-dir> --json
anvil-quant runs show j2-hadamard-q4 --runs-dir <runs-dir> --json

# 3. Verify resume signature (succeeds when parameters match; fails closed when changed)
anvil-quant runs resume j2-hadamard-q4 --runs-dir <runs-dir> --method hadamard --json
anvil-quant runs resume j2-hadamard-q4 --runs-dir <runs-dir> --method rtn --json   # expected non-zero exit

# 4. Side-by-side plain-English comparison scorecard
anvil-quant compare <work-dir>/auto-q4/eval-report.json --explain

# 5. Single-prompt teacher vs. student smoke check (no interactive TTY required)
anvil-quant chat \
  --model <work-dir>/auto-q4 \
  --compare-teacher <base-model> \
  --prompt "Write a Python function to reverse a string." \
  --max-new-tokens 48 \
  --device cuda \
  --gpu-index 1 \
  --json

# 6. Render a public-safe Markdown model card and clean temporary scratch files
anvil-quant card --run j2-hadamard-q4 --runs-dir <runs-dir> --out <work-dir>/MODEL_CARD.md
anvil-quant runs clean j2-hadamard-q4 --runs-dir <runs-dir> --keep-work --json
```

**Expected Output:**

- `auto` saves `sensitivity.json`, `bit-allocation.json`, `eval-report.json`, and `<runs-dir>/j2-hadamard-q4/run.json` containing `plan_signature`, `effective_bpw`, `grade`, and completed stages (`calibrate`, `allocate`, `quantize`, `eval`).

- `runs resume --method rtn` exits non-zero with a `plan_signature mismatch` error, refusing to silently mix incompatible parameters.

- `card` outputs a Markdown card with summary metrics, tested vs. pending checks, provenance metadata, and zero local host paths.

**Defect Prevented:** Orphaned experiment folders with forgotten flags, silent parameter drift on resumed runs, and model cards that omit provenance or leak local paths.

---

## Journey 3 — Diagnose and Rescue a Broken 3-Bit Quant

**Scenario:** A naive 3-bit round-to-nearest (`rtn`) quant degrades severely on coding/reasoning prompts or collapses into repetition loops. You need to prove the evaluator is calibrated, isolate the exact culprit layers, upgrade the quantization method, apply zero-byte-overhead row-scale healing (with reversible sidecar verification), and recover quality further with on-policy distillation (Student-OPD).

**Goal:** Show measurable KLD and top-1 recovery from baseline `rtn` through `hadamard`, `+0 B` `heal`, and `train-qad --on-policy`, proving `heal --revert` restores bit-exact bytes.

**Commands:**

```bash
# 1. Produce a deliberately fragile 3-bit RTN baseline
anvil-quant quantize --input <base-model> --output <work-dir>/rtn-3b --bits 3 --method rtn --group-size 64 --json

# 2. Evaluate with --zero-floor (teacher-vs-teacher == 0.0) and bisect culprit layers
anvil-quant eval \
  --teacher <base-model> \
  --student <work-dir>/rtn-3b \
  --zero-floor \
  --bisect-top-k 3 \
  --device cuda \
  --gpu-index 1 \
  --out <work-dir>/eval-rtn-3b.json

# 3. Quantize with outlier-spreading Hadamard rotation (optional --extra-keep for fragile layers)
anvil-quant quantize \
  --input <base-model> \
  --output <work-dir>/had-3b \
  --bits 3 \
  --method hadamard \
  --group-size 64 \
  --extra-keep lm_head \
  --json

# 4. Run optional Student-OPD (on-policy teacher-scored rollouts) BEFORE the final +0 B heal pass
#    (QAD applies STE fake-quant, so running heal last preserves the fitted row scales.)
anvil-quant train-qad \
  --teacher <base-model> \
  --student <work-dir>/had-3b \
  --output <work-dir>/had-3b-opd \
  --bits 3 \
  --group-size 64 \
  --steps 12 \
  --on-policy \
  --device cuda \
  --gpu-index 1 \
  --json

# 5. Standalone +0 B forward-KL distilled FP32 row-scale healing (run on had-3b or had-3b-opd)
anvil-quant heal \
  --teacher <base-model> \
  --student <work-dir>/had-3b \
  --output <work-dir>/had-3b-healed \
  --steps 25 \
  --device cuda \
  --gpu-index 1

# 6. Verify bit-exact revert sidecar restores the unhealed weights (run on a copy)
cp -a <work-dir>/had-3b-healed <work-dir>/had-3b-revert-test
anvil-quant heal --student <work-dir>/had-3b-revert-test --revert

# 7. Evaluate and compare the full rescue ladder
anvil-quant eval --teacher <base-model> --student <work-dir>/had-3b-opd --device cuda --gpu-index 1 --out <work-dir>/eval-had-opd.json
anvil-quant eval --teacher <base-model> --student <work-dir>/had-3b-healed --device cuda --gpu-index 1 --out <work-dir>/eval-had-healed.json
anvil-quant compare <work-dir>/eval-rtn-3b.json <work-dir>/eval-had-opd.json <work-dir>/eval-had-healed.json --explain
```

**Expected Output:**

- `eval --zero-floor` asserts `KLD(teacher, teacher) == 0.000000 +/- 1e-6` and lists `layer_attribution` candidates ranked by KLD reduction.

- `heal` reduces forward KLD with `delta_bytes = 0` (no model size growth), and `heal --revert` restores bit-exact SHA-256 checksums.

- `train-qad --on-policy` logs declining KL loss with `0` gradient-spike skips.

- `compare --explain` ranks every step side by side with plain-English grade verdicts.

**Defect Prevented:** Guessing blindly at higher bits or renting QAD hardware when a rotation change, a single `--extra-keep` layer, or `+0 B` row-scale healing fixes most of the damage.

---

## Journey 4 — Multi-Target Export, Fault Injection, Staging & Ed25519 Signing

**Scenario:** You are ready to ship checkpoints to serving runtimes (`nvfp4`, `mxfp8`, `mxfp4`, `fp8`, `compressed-tensors`, `gguf`). Before deploying or publishing, you must independently verify each packed output against the teacher, prove your verifier actually fails closed on corruption, stage deduplicated copies via SHA-256 hardlinks, and sign the manifest offline with Ed25519.

**Goal:** Export multiple serving formats, pass `verify-export`, catch a planted fault, stage with zero extra disk duplication, and reject a 1-byte tampered manifest.

**Commands:**

```bash
# 1. Export native serving targets (pass --execute to write packed artifacts; omit for dry-run preview)
anvil-quant export --target nvfp4 --calibrated --source <base-model> --output <work-dir>/exp-nvfp4 --python <python-bin> --execute --json
anvil-quant export --target mxfp8 --source <base-model> --output <work-dir>/exp-mxfp8 --python <python-bin> --execute --json
anvil-quant export --target mxfp4 --source <base-model> --output <work-dir>/exp-mxfp4 --python <python-bin> --execute --json
anvil-quant export --target fp8 --source <base-model> --output <work-dir>/exp-fp8 --python <python-bin> --execute --json
anvil-quant export --target compressed-tensors --source <base-model> --output <work-dir>/exp-ct --bits 4 --group-size 64 --python <python-bin> --execute --json
anvil-quant export --target gguf --source <base-model> --output <work-dir>/exp-gguf --bits 4 --python <python-bin> --execute --json

# 2. Independently dequantize and verify SQNR + forward-pass KLD
anvil-quant verify-export --teacher <base-model> --exported <work-dir>/exp-nvfp4 --target nvfp4 --device cuda --gpu-index 1 --json
anvil-quant verify-export --teacher <base-model> --exported <work-dir>/exp-mxfp8 --target mxfp8 --device cuda --gpu-index 1 --json

# 3. Fail-closed negative test: plant a single-weight fault and verify non-zero exit
anvil-quant verify-export --teacher <base-model> --exported <work-dir>/exp-nvfp4 --target nvfp4 --plant-fault --device cuda --gpu-index 1 --json

# 4. Read-only dedup stage preview (--auto-hash never mutates source), then apply into a clean destination
anvil-quant stage plan --source <work-dir>/exp-nvfp4 --auto-hash --json
anvil-quant stage apply --source <work-dir>/exp-nvfp4 --dest <work-dir>/staged-nvfp4 --auto-hash --json

# 5. Offline pure-Rust Ed25519 keygen, manifest signing, verification, and 1-byte tamper test
anvil-quant sign keygen --publisher demo-lab --priv-out <work-dir>/ed25519.priv --pub-out <work-dir>/ed25519.pub
anvil-quant sign sign --dir <work-dir>/staged-nvfp4 --publisher demo-lab --priv-key <work-dir>/ed25519.priv
anvil-quant sign verify --dir <work-dir>/staged-nvfp4 --pub-key <work-dir>/ed25519.pub
```

**Expected Output:**

- Valid `verify-export` calls report `passed: true` with high SQNR (especially `mxfp8`) and bounded forward-pass KLD.

- `verify-export --plant-fault` exits non-zero with exploding KLD, proving the gate cannot silently rubber-stamp corrupt weights.

- `stage plan --auto-hash` computes digests purely in memory; `stage apply --auto-hash` hardlinks identical blobs across the destination with SHA-256 verification.

- `sign verify` passes on the signed manifest and fails immediately if even one byte of `SHA256SUMS` is altered.

**Defect Prevented:** Shipping silently unscaled FP8/MXFP8/NVFP4 exports, copying duplicate multi-gigabyte shards across NVMe, or loading tampered model snapshots.

---

## Journey 5 — Author, Compile, Accuracy-Check & Benchmark a Custom GPU Kernel

**Scenario:** You want to inspect built-in fused kernels, measure the CPU reference baseline, scaffold a new custom fused Triton kernel, compile it live on GPU, verify numerical accuracy (SQNR) against PyTorch, and benchmark fused vs. unfused latency without hand-writing a benchmark harness.

**Goal:** Go from `kernel list` to a freshly scaffolded Triton kernel passing `kernel verify` live on GPU.

**Commands:**

```bash
# 1. List built-in GPU kernels
anvil-quant kernel list

# 2. Run the deterministic CPU reference microbenchmark
anvil-quant kernel bench --size 65536 --bits 4 --group-size 64 --json

# 3. Scaffold a fresh heavily commented custom Triton kernel
anvil-quant kernel new --name custom_int4_gemv --kind int4-gemv --output <work-dir>/custom_int4_gemv.py

# 4. Live-compile, verify SQNR accuracy, and benchmark fused vs. unfused PyTorch on GPU 1
anvil-quant kernel verify \
  --kernel <work-dir>/custom_int4_gemv.py \
  --n 4096 \
  --k 4096 \
  --group-size 64 \
  --warmup 10 \
  --iters 50 \
  --device cuda \
  --gpu-index 1 \
  --json
```

**Expected Output:**

- `kernel new` writes a self-contained, commented Triton kernel template.

- `kernel verify` compiles the freshly generated file live on GPU, reports `passed: true`, high SQNR vs. the unfused reference, and fused vs. unfused latency / speedup.

**Defect Prevented:** Broken Triton memory strides, wrong group-scale indexing, or shipping a "fused" kernel that is slower or less accurate than PyTorch eager mode.

---

## Journey 6 — Train & Rollback-Verify a Lossless Speculative Drafter

**Scenario:** Speculative decoding (MTP / LocalSpark / SoloSpec) speeds up single-stream generation dramatically, but a buggy drafter verifier can silently alter output tokens, fail to roll back rejected tokens, or overshoot EOS.

**Goal:** Check pinned upstream toolchains, train a local speculative drafter on GPU 1, and assert exact lossless token match plus forced mid-block rejection rollback and EOS clipping.

**Commands:**

```bash
# 1. Inspect pinned upstream toolchain commits (BVT, SoloSpec)
anvil-quant deps list

# 2. Train a local drafter and verify lossless rollback + EOS clipping in float32
anvil-quant train-drafter \
  --model <base-model> \
  --output <work-dir>/drafter-k4 \
  --steps 30 \
  --draft-k 4 \
  --eval-tokens 24 \
  --max-seq-len 192 \
  --verify-rollback \
  --device cuda \
  --gpu-index 1 \
  --json
```

Use `anvil-quant deps sync` only when you are ready to clone the pinned upstream repositories (`profiles/upstreams.toml`) onto disk for full-scale BVT or SoloSpec runs.

**Expected Output:**

- `deps list` prints pinned upstream repos and local checkout status.

- `train-drafter --verify-rollback` reports `lossless_exact_match: true`, `rollback_verified: true`, and `eos_clip_verified: true`.

**Defect Prevented:** Subtle off-by-one KV-cache rollback bugs, silent token divergence between draft verification and greedy decoding, or post-EOS generation leaks.

---

## Journey 7 — Deterministic Pre-Cloud Frontier Prep

**Scenario:** You are preparing to rent `4x–8x H100` or `8x Blackwell` GPUs for a frontier-scale model (`540B+`). Every minute on rented GPUs costs real money, so you build and audit the calibration dataset, capture teacher traces, solve the bit-allocation plan, validate the hardware recipe, and emit self-contained cloud job packets (`< 5 MB`) locally first.

**Goal:** Produce an audited calibration corpus, real teacher rollout traces, a sensitivity-driven DP bit allocation, all 4 hardened cloud packets, and exact `job ptq|qad|drafter` manifests without touching a cloud API.

**Commands:**

```bash
# 1. Build an active-token stratified calibration JSONL and run ShareAlike / 13-gram firewall audit
anvil-quant calib build --output <work-dir>/calib.jsonl --include-fim --include-multilingual
anvil-quant calib audit --input <work-dir>/calib.jsonl --out <work-dir>/calib-audit.json --license-audit-out <work-dir>/license-audit.json

# 2. Capture short local teacher traces for Student-OPD / calibration checks
anvil-quant calib trace \
  --model <base-model> \
  --input <work-dir>/calib.jsonl \
  --output <work-dir>/teacher-traces.jsonl \
  --max-rows 4 \
  --max-new-tokens 16 \
  --device cuda \
  --gpu-index 1

# 3. Calibrate sensitivity and solve convex DP mixed-precision allocation
anvil-quant calibrate --model <base-model> --out <work-dir>/sensitivity.json --device cuda --gpu-index 1
anvil-quant allocate --sensitivity <work-dir>/sensitivity.json --target-bpw 3.5 --min-bits 3 --max-bits 16 --out <work-dir>/bit-map.json --json

# 4. Validate the target frontier recipe before emitting packets
anvil-quant recipe validate profiles/examples/tp2-dcp2-540b-bvt3.toml --json

# 5. Generate all 4 hardened self-contained cloud packets (< 5 MB each, manual launch only)
anvil-quant packet create --profile ptq-sub1hr --model-repo org/frontier-model --budget-usd 50 --out <work-dir>/packets/ptq-sub1hr
anvil-quant packet create --profile qad-opd --model-repo org/frontier-model --budget-usd 150 --out <work-dir>/packets/qad-opd
anvil-quant packet create --profile localspark --model-repo org/frontier-model --budget-usd 40 --out <work-dir>/packets/localspark
anvil-quant packet create --profile solospec --model-repo org/frontier-model --budget-usd 40 --out <work-dir>/packets/solospec

# 6. Emit targeted job manifests (BVT PTQ, 8x H100 QAD/OPD, and SoloSpec drafter)
anvil-quant job ptq --recipe profiles/examples/tp2-dcp2-540b-bvt3.toml --out <work-dir>/job-ptq.json
anvil-quant job qad --recipe profiles/examples/tp2-dcp2-540b-bvt3.toml --teacher-repo org/teacher --student-repo org/student --budget-usd 150 --out <work-dir>/job-qad.json
anvil-quant job drafter --method solospec --model org/frontier-model --output ./drafter-out --out <work-dir>/job-drafter.json
```

**Expected Output:**

- `calib audit` verifies license hygiene, contamination checks, and raw-token mix before a single GPU hour is billed.

- `calib trace` writes verified teacher rollouts to JSONL.

- `allocate` prints the DP bit histogram and predicted error reduction vs. uniform precision.

- All 4 packets in `<work-dir>/packets/` include `sha256sum`-verifiable manifests well under `5 MB`, and never auto-launch or incur spend.

**Defect Prevented:** Burning rented H100/Blackwell hours on license-tainted calibration text, broken dataset paths, invalid recipes, or unbudgeted cloud runs.

---

## Journey 8 — Live Endpoint Stability & Offline Discovery

**Scenario:** After loading a quantized model on a local `127.0.0.1` OpenAI/Anthropic-compatible serving endpoint, you need to verify deterministic `T=0` repeatability, short-prompt non-collapse, and repetition-loop absence at `$0` API spend. You also want offline discovery tools (glossary, operator config, local/NAS model listing, interactive wizard, and cockpit studio) for working without internet access.

**Goal:** Run read-only stability checks against a live local endpoint and exercise every offline discovery and UI entrypoint cleanly.

**Commands:**

```bash
# 1. Read-only live stability qualification ($0 API spend)
anvil-quant bench \
  --base-url http://127.0.0.1:8080 \
  --model <served-model-name> \
  --label primary-live \
  --quick \
  --stability \
  --json

# 2. Offline plain-English glossary lookup (70 terms)
anvil-quant explain kld --json
anvil-quant explain --list | head -n 20

# 3. Operator config (stored outside Git repos) & NAS-first model discovery
anvil-quant config show
anvil-quant config init --help
anvil-quant models list
anvil-quant models fetch --help

# 4. Interactive guided wizard and studio cockpit (safe non-interactive --dry-run preview)
anvil-quant wizard --step budget --dry-run
anvil-quant studio --model <base-model> --dry-run
```

**Expected Output:**

- `bench --quick --stability` verifies `t0_repeatable: true`, `short_prompt_ok: true`, and zero repetition loops (automatically passing `reasoning_effort: "none"` with fallback `"low"` so hidden reasoning budgets do not truncate short checks).

- `explain` works completely offline with zero network calls.

- `config show` and `models list` resolve configured archive roots without leaking paths into Git repos.

- `studio` runs as a terminal cockpit or an offline web UI bound strictly to `127.0.0.1` (`--web --port 38765`).

**Defect Prevented:** Promoting an endpoint that passes synthetic throughput benchmarks yet drops short prompts, diverges at `T=0`, or enters infinite repetition loops under real client traffic.

---

## Complete 34-Command Coverage & CLI Sprawl Audit

Every one of the 34 top-level commands in `anvil-quant --help` maps to at least one journey above. Where two commands appear similar, the table documents why both exist—and calls out the one consolidation candidate for `v0.2`.

| # | Command | Journey(s) | Role & Overlap Rationale |
| --- | --- | --- | --- |
| 1 | `auto` | J2 | End-to-end 5-step pipeline (`inspect -> calibrate -> allocate -> quantize -> eval -> scorecard`) plus optional `--heal` and `--run-id` ledger persistence. |
| 2 | `wizard` | J8 | **Intentional pair with `studio`:** prompt-by-prompt linear Q&A for novices who want one decision per screen. |
| 3 | `explain` | J8 | Offline 70-term plain-English glossary (`--list`, `--search`, `--json`). |
| 4 | `calibrate` | J7 | Step 2 of `auto` exposed standalone for multi-size sweeps and pre-cloud prep. |
| 5 | `allocate` | J7 | Step 3 of `auto` exposed standalone to sweep `--target-bpw` values from one `sensitivity.json`. |
| 6 | `eval` | J3 | Independent teacher-vs-student KLD evaluation with `--zero-floor` and `--bisect-top-k`. |
| 7 | `recipe` | J1, J7 | Validates TOML hardware/ISA recipes against SM120/Blackwell constraints. |
| 8 | `budget` | J1 | **Intentional pair with `plan`:** pure math estimator needing only `--params-b` / `--bpw` (no model directory on disk). |
| 9 | `inspect-safetensors` | J1 | **v0.2 consolidation candidate:** header-only `.safetensors` inspector; candidate to merge with `inspect-basalt` under `inspect <path>` auto-detection. |
| 10 | `inspect-basalt` | J1 | **v0.2 consolidation candidate:** header-only `.basalt` (`BASALTMF v2/v3`) inspector; shares read-only metadata intent with `inspect-safetensors`. |
| 11 | `quantize` | J3 | Direct pluggable-backend quantizer (`hadamard`, `hadamard-asym`, `gptq`, `clip`, `rtn`) for A/B diagnostics. |
| 12 | `compare` | J2, J3 | Side-by-side scorecard comparison across one or more `eval-report.json` files. |
| 13 | `stage` | J4 | SHA-256 deduplicated hardlink/copy planner (`--auto-hash` read-only) and applier. |
| 14 | `config` | J8 | Manages user-level operator archive roots outside Git repositories. |
| 15 | `models` | J8 | Discovers local/NAS archives first, falling back to Hugging Face only when absent. |
| 16 | `chat` | J2 | Local teacher-vs-student smoke prompt or interactive chat verification. |
| 17 | `export` | J4 | Multi-target exporter (`flare`, `flare-rebuild`, `basalt`, `fitq2`, `gguf`, `compressed-tensors`, `fp8`, `nvfp4`, `mxfp4`, `mxfp8`, `awq`, `gptq`). |
| 18 | `calib` | J7 | Active-token calibration builder, ShareAlike/13-gram firewall auditor, and teacher trace capturer. |
| 19 | `heal` | J3 | Standalone `+0 B` FP32 row-scale forward-KL healing with bit-exact `--revert` sidecar. |
| 20 | `train-qad` | J3 | PyTorch STE QAD / on-policy Student-OPD distillation with spike skipping. |
| 21 | `bench` | J8 | `$0` live serving endpoint qualifier with `--stability` repeatability/collapse/loop checks. |
| 22 | `job` | J7 | **Intentional pair with `packet`:** single-stage JSON manifest emitter (`ptq`, `qad`, `drafter`) with optional local `--execute` for `ptq` / `drafter`. |
| 23 | `gpu` | J1 | **Intentional pair with `preflight`:** fast GPU inventory & busy/free check (`gpu doctor`) with zero PCIe wait loop. |
| 24 | `kernel` | J5 | Built-in kernel list, CPU reference microbench, custom kernel scaffolding (`new`), and live GPU verify (`verify`). |
| 25 | `deps` | J6 | Pinned upstream toolchain manager (`BVT`, `SoloSpec`) backed by `profiles/upstreams.toml`. |
| 26 | `train-drafter` | J6 | Trains speculative drafter weights and verifies lossless rollback + EOS clipping in `float32`. |
| 27 | `studio` | J8 | **Intentional pair with `wizard`:** stateful cockpit dashboard / zero-dep `127.0.0.1` web UI showing live model/run context. |
| 28 | `runs` | J2 | Named `run.json` ledger (`list`, `show`, `resume` with `plan_signature` guard, `clean`). |
| 29 | `preflight` | J1 | **Intentional pair with `gpu`:** fail-closed 1 Hz PCIe flapping, AER delta, `/dev/shm`, and OS cmdline audit. |
| 30 | `plan` | J1 | **Intentional pair with `budget`:** reads real `config.json` headers for hybrid/MLA KV math and Hadamard/TP divisibility. |
| 31 | `card` | J2 | Renders a public-safe Markdown model card directly from a recorded `run.json`. |
| 32 | `sign` | J4 | Offline pure-Rust Ed25519 keygen, signing, and verification over `SHA256SUMS`. |
| 33 | `packet` | J7 | **Intentional pair with `job`:** bundles a complete `< 5 MB` self-contained cloud folder (`ptq-sub1hr`, `qad-opd`, `localspark`, `solospec`) with scripts, checklists, and checksums. |
| 34 | `verify-export` | J4 | Dequantizes packed exports (`fp8`/`mxfp4`/`mxfp8`/`nvfp4`/`awq`/`gptq`/`compressed-tensors`/`gguf`) and tests SQNR + KLD + `--plant-fault`. |

### Sprawl Guardrail Summary

- **Intentional pairs kept separate:** `budget` (formula-only) vs. `plan` (`config.json`-aware); `gpu` (instant free/busy) vs. `preflight` (fail-closed PCIe/AER stability window); `wizard` (linear novice Q&A) vs. `studio` (cockpit / `127.0.0.1` web UI); `job` (single JSON manifest + optional local `--execute`) vs. `packet` (self-contained `< 5 MB` cloud bundle).

- **Single `v0.2` consolidation candidate:** Merge `inspect-safetensors` and `inspect-basalt` into `anvil-quant inspect <path>` with format auto-detection (keeping the old subcommands as deprecated aliases during migration).
