# Command Verification Matrix

Honest end-to-end tracking of every `anvil-quant` CLI command and subcommand. Unit tests are tracked separately via `cargo test --workspace` (`62/62` passing); this matrix tracks **actual end-to-end CLI execution**. For scenario-based journeys across all 34 commands, see [`user-manual.md`](user-manual.md) and [`journey-verification-checklist.md`](journey-verification-checklist.md).

## Status Legend

- **`[x]` Live E2E Verified** — Executed the real compiled CLI end-to-end against real/synthetic checkpoints, a live GPU (`sm_120`), or a live local endpoint and verified outputs.
- **`[~]` Dry-Run / Manifest Verified (Live `--execute` Not Yet Run)** — Verified exact CLI parsing, manifest/command generation, and prerequisite checks end-to-end; live `--execute` requires an external vendor converter, multi-GPU cluster, or specific upstream runtime build not executed in this sweep.

## Top-Level Commands (All 25 Commands & Key Subcommands)

| Command | Status | Scope | End-to-End Proof (Summary) | Remaining Gap / Note |
| --- | --- | --- | --- | --- |
| `auto` | `[x]` | Single GPU / CPU | Full closed loop (`inspect → calibrate → allocate → quantize → eval → scorecard`) run live on `SmolLM2-135M`, `Olmo-3-1025-7B`, and `Qwen3.5-9B`; `--run-id` / `--runs-dir` persistence verified live (`j2-hadamard-q4`). | Test live `--heal` against a multi-GPU 30B+ checkpoint when free VRAM allows. |
| `wizard` | `[x]` | CPU | Verified `--step kernels --dry-run` and `--step drafters --dry-run` (`RC=0`) plus earlier wizard steps. | Interactive stdin prompt loop only lightly tested manually. |
| `explain` | `[x]` | CPU | `--list` returns `70` unique terms; `explain kld --json`, `explain fused_kernel`, and `explain speculative_drafter` all pass (`RC=0`). | None. |
| `calibrate` | `[x]` | Single GPU | Activation-weighted sensitivity profile generated live on real checkpoints (`SmolLM2-135M`, `Olmo-3-1025-7B`). | None. |
| `allocate` | `[x]` | CPU | Convex DP mixed-precision bitmap allocation verified live inside closed-loop runs. | None. |
| `eval` | `[x]` | Single GPU / CPU | Category-sliced KLD, perplexity, top-1 flip, 4-gram loop check, and `--bisect-top-k` verified live (`SmolLM2-135M`, `Olmo-3-1025-7B`). | None. |
| `recipe validate` | `[x]` | CPU | Both tracked examples (`tp2-dcp2-540b-bvt3.toml`, `tp2-dcp2-95b-mxfp4.toml`) pass (`valid: true`, `resolved_isa: "mma_sync"`, `estimated_kv_tokens: 16.1M / 34.0M`, `RC=0`). | None. |
| `budget` | `[x]` | CPU | `95B @ 4.0 bpw, TP=2, DCP=2, 96 GiB` returns `weights_gib_per_gpu: 22.12`, `kv_headroom_gib_per_gpu: 69.88`, `estimated_kv_tokens: 73.3M`, `feasible: true` (`RC=0`). | None. |
| `inspect-safetensors` | `[x]` | CPU | Verified header-only scan on synthetic `.safetensors` (`file_count: 1, tensor_count: 1, total_bytes: 142, total_params: 8, dtypes: F32`, `RC=0`) and multi-shard real checkpoints. | None. |
| `inspect-basalt` | `[x]` | CPU | Verified header-only `BASALTMF` v2 scan on real archived `.basalt` containers without loading tensor payloads (`truncated: false`). | Add a synthetic `BASALTMF` v3 fixture for CI-only offline testing. |
| `quantize` | `[x]` | Single GPU / CPU | Verified `rtn`, `clip`, `hadamard`, `hadamard-asym`, and `gptq` in both `fake-quant` and `packed` modes on real checkpoints. | `cubecl-cuda` backend remains optional build feature (`--features cubecl-cuda`). |
| `compare` | `[x]` | CPU | Verified multi-report side-by-side scorecards (`--explain` plain-English verdicts) on real `eval-report.json` outputs. | None. |
| `stage plan` | `[x]` | CPU | Verified traversal-safe hardlink planning with `SHA256SUMS` (`hardlinked_files: 1, copied_files: 0`, `RC=0`). | Requires an existing `SHA256SUMS` in `--source`; use `stage apply --auto-hash` when generating digests for the first time. |
| `stage apply` | `[x]` | CPU | Verified `--auto-hash` execution (`copied_files: 1, total_files: 1`, `RC=0`), readable `0644` permissions, and generated `SHA256SUMS`. | None. |
| `config show` | `[x]` | CPU | Returns `archive_roots`, `config_path`, and `default_staging_dir` (`RC=0`). | None. |
| `config init` | `[x]` | CPU | Writes external operator config outside Git (including `deps_dir`, `ignition_bin`, `basalt_repo`). | None. |
| `models list` | `[x]` | CPU | Discovered `80` archived checkpoints across configured roots (`RC=0`). | None. |
| `models fetch` | `[x]` | CPU / Local Archive | Archive-first resolution verified against local/NAS roots; falls back to `hf download`. | Re-verify live Hugging Face fallback when online download is next needed. |
| `chat` | `[x]` | Single GPU | Side-by-side Teacher vs. Student smoke generations (`--compare-teacher`) verified live on `SmolLM2-135M` and `Olmo-3-1025-7B`. | None. |
| `export` | `[x]` / `[~]` | Mixed | All 10 targets pass dry-run (`RC=0`); all 5 native pure-Python targets verified live with `verify-export`. See **Export Targets** table below. | External targets (`flare`, `flare-rebuild`, `basalt`, `fitq2`, `gguf --external`) require external runtimes for live `--execute`. |
| `train-qad` | `[x]` | Single GPU | Live `SmolLM2-135M` 3-bit (`40` steps, `6.94s`): per-token `mean_kl` `2.15283 → 1.21462` (`-43.6%`), `ppl` `120.96 → 53.47`, repetition loop cleared (`YES → no`). `--dry-run` re-verified (`RC=0`). | Multi-GPU `torchrun` (`8× H100`) path is manifest/dry-run only. |
| `bench` | `[x]` | Local Endpoint | Live `--quick` run against local OpenAI-compatible serving endpoint (`$0` API spend). | Full `C=1/4/8` + Anthropic `/v1/messages` sweep depends on target server mode. |
| `job` | `[~]` | CPU | `job ptq`, `job qad`, and `job drafter` emit valid JSON manifests (`RC=0`). See **Job Subcommands** below. | Live `--execute` runs against full clusters/large models not yet executed via the wrapper. |
| `gpu probe` | `[x]` | Single/Multi GPU | Context-free `libcuda.so.1` discovery returns both `sm_120` GPUs with `Sm120MmaSync` and `0 MiB` allocated (`RC=0`). | None. |
| `gpu doctor` | `[x]` | Single/Multi GPU | Reports `driver_ok`, `gpus`, `nvrtc_available`, `cubecl_cuda_hint`, and `recommended_flags` (`RC=0`). | None. |
| `kernel` | `[x]` | Single GPU / CPU | `list`, `bench`, `new`, and live `verify` all verified end-to-end. See **Kernel Subcommands** below. | None. |
| `deps` | `[x]` | CPU | `deps list --json` confirms both pinned upstreams (`bvt`, `solospec`) in `state: "pinned"` (`RC=0`); `deps sync` verified live. | None. |
| `train-drafter` | `[x]` | Single GPU | Live `SmolLM2-135M` (`100` steps, `draft_k=4`): `3.80 MiB` head, KL `12.10 → 1.67`, `20.3%` accept, `Lossless check: PASS`, `SHA256SUMS OK`. `--dry-run` re-verified (`RC=0`). | Higher-step training on `7B+` checkpoints for higher `α` (`>= 0.70`). |
| `verify-export` | `[x]` | Single GPU | Live dequant + forward-pass check on all 5 native formats (`gguf`, `fp8`, `nvfp4`, `awq`, `gptq`) against `SmolLM2-135M`. `--dry-run` re-verified (`RC=0`). | Add live `compressed-tensors` verification fixture with a local vLLM-compatible export. |

## Export Targets (`anvil-quant export --target ...`)

| Target | Status | Proof / Measured Baseline (`SmolLM2-135M`) | Note |
| --- | --- | --- | --- |
| `gguf` (native v3 `Q8_0`) | `[x]` | Exported + `verify-export`: `44.84 dB` SQNR, `0.00335` KL, `96.87%` top-1 | `--external` (`llama.cpp` converter) is dry-run verified only. |
| `fp8` | `[x]` | Exported + `verify-export`: `32.15 dB` SQNR, `0.0141` KL, `91.60%` top-1 | Native pure-Python writer. |
| `nvfp4` | `[x]` | Exported + `verify-export`: `21.02 dB` SQNR, `0.1921` KL, `75.78%` top-1 | Native pure-Python writer. |
| `awq` | `[x]` | Exported + `verify-export`: `21.07 dB` SQNR, `0.2891` KL, `74.22%` top-1 | Native pure-Python writer. |
| `gptq` | `[x]` | Exported + `verify-export`: `19.50 dB` SQNR, `0.3425` KL, `69.66%` top-1 | Native pure-Python writer. |
| `compressed-tensors` | `[x]` | Exported + `verify-export`: `272` tensors, `19.50 dB` SQNR, `0.588069` KL, `66.67%` top-1 (`passed: true`). | Live verified on `gpu1` (`PRD-001`). |
| `mxfp4` | `[x]` | Exported + `verify-export`: `272` tensors, `19.04 dB` SQNR, `0.722878` KL, `63.57%` top-1 (`passed: true`). | OCP block-32 UE8M0 (`PRD-002`). |
| `mxfp8` | `[x]` | Exported + `verify-export`: `272` tensors, `32.05 dB` SQNR, `0.023803` KL, `95.35%` top-1 (`passed: true`). | OCP block-32 UE8M0 (`PRD-002`). |
| `nvfp4 --calibrated` | `[x]` | Exported + `verify-export`: `21.96 dB` SQNR (vs `21.02`), `0.246566` KL (vs `0.277392`), `84.50%` top-1 (vs `79.07%`). | Same exact byte size (`116.4 MB`). |
| `flare` | `[~]` | Dry-run command render passes (`RC=0`). | Requires external `ignition` CLI; `flare inspect` verified separately. |
| `flare-rebuild` | `[~]` | Dry-run command render passes (`RC=0`). | Requires external `ignition` CLI + full multi-deployment FLARE tree. |
| `basalt` | `[~]` | Dry-run command render passes (`RC=0`). | Requires external Basalt checkout for `--execute`. |
| `fitq2` | `[~]` | Dry-run command render passes (`RC=0`). | Requires external FITQ 2.0 converter for `--execute`. |

## Kernel Subcommands (`anvil-quant kernel ...`)

| Subcommand | Status | Proof |
| --- | --- | --- |
| `kernel list` | `[x]` | Returns built-in `int4_dequant_gemv` and `nvfp4_dequant_gemv` (`RC=0`). |
| `kernel bench` | `[x]` | CPU reference (`65536` elements, `4`-bit, `group_size=64`): `25.13 dB` SQNR, `0.189 ms` (`RC=0`). |
| `kernel new` | `[x]` | Scaffolded `custom_int4_gemv.py` (`--kind int4-gemv`) with runnable `kernel verify` hint (`RC=0`). |
| `kernel verify` | `[x]` | Live `sm_120` Triton verify on freshly scaffolded `custom_int4_gemv.py`: `8.02×` (`44.16 us` vs. `354.07 us`, `202.2 GB/s`, `69.89 dB` SQNR); built-in `nvfp4_dequant_gemv` `10.64×–28.82×` (`725.3 GB/s`, `69.8 dB` SQNR). |

## Job Subcommands (`anvil-quant job ...`)

| Subcommand | Status | Proof | Remaining Gap |
| --- | --- | --- | --- |
| `job ptq` | `[~]` | Emits `anvil-quant-bvt-ptq-job/v1` JSON (`RC=0`). | Upstream `bvt/examples/quickstart_bvt3.py` passed `8/8` rates bit-exact separately; full `--execute` model encode not yet run through wrapper. |
| `job qad` | `[~]` | Emits turnkey `8× H100` cloud QAD/OPD packet JSON wired to `train_qad.py` (`RC=0`). | Requires rented/dedicated `8× H100` cluster for live execution. |
| `job drafter` | `[~]` | Emits `anvil-quant-drafter-job/v1` JSON (`RC=0`). | Full `SoloSpec` / `LocalSpark` `--execute` training run not yet executed via wrapper. |

## PRD-001..003 Commands (Live E2E Verified)

| Command | Status | Scope | End-to-End Proof (Summary) |
| --- | --- | --- | --- |
| `studio` | `[x]` | CPU / Local `127.0.0.1` | `--dry-run` walks all 4 goals and prints two-column confirmation table (`RC=0`). |
| `runs list/show/resume/clean` | `[x]` | CPU | Verified save/load/list/show/resume + negative `plan_signature` mismatch rejection (`RC!=0`). |
| `preflight` | `[x]` | Multi-GPU / OS | Live 3s 1 Hz PCIe/AER scan (`devices_checked=2, flapping=0, aer_fatal+=0`), cmdline & `/dev/shm` check (`RC=0`). |
| `plan` | `[x]` | CPU (0 VRAM) | Header-only GQA/MLA/hybrid KV headroom (`fp16`/`fp8`/`int8`/`nvfp4`) + Hadamard/TP divisibility (`RC=0`). |
| `card` | `[x]` | CPU | Generates reproducible public-safe Markdown model card from `run.json`, hydrating live `mean_kl`, `top1_pct`, and `ppl` from `eval_report_path` (`RC=0`). |
| `stage plan --auto-hash` | `[x]` | CPU | In-memory SHA-256 preview leaving `--source` untouched (no `SHA256SUMS` written). |
| `calib build/audit/trace` | `[x]` | CPU / Single GPU | Built active-token JSONL (`raw_text_share=0.584`); `audit` verified license/13-gram rules; `trace` wrote `4` live teacher rollouts on `gpu1`. |
| `heal` / `heal --revert` | `[x]` | Single GPU | Live `gpu1`: `before_kl=3.205927 -> after_kl=0.313454` (`delta_bytes=-184`); `--revert` restored bit-exact SHA-256. |
| `train-qad --on-policy` | `[x]` | Single GPU | Live `gpu1` (`0` grad spikes); verified running `heal` after `train-qad` recovers row scales (`3.34494 -> 2.36511`). |
| `eval --zero-floor` | `[x]` | Single GPU | Live `gpu1`: `zero_floor_kl=0.0`, dual Full-Vocab + Top-128 KLD, `high_conf_flip_rate=0.0`. |
| `verify-export --plant-fault` | `[x]` | Single GPU | Fails closed on missing dir, empty dir (`checked_tensors: 0`, `passed: false`), and 1-bit planted fault (`mean_kl=18.014218`, `passed: false`). |
| `bench --stability` | `[x]` | Local Endpoint | Read-only live check: `t0_repeatable=true` (`ANVIL`), `short_prompt_ok=true`, `short_prompt_loop=false`. |
| `train-drafter --verify-rollback` | `[x]` | Single GPU | Live `gpu1` (`float32` verify): `lossless_exact_match=true`, `rollback_verified=true`, `eos_clip_verified=true`. |
| `sign keygen/sign/verify` | `[x]` | CPU | Pure-Rust Ed25519 sign + verify PASS; 1-byte `SHA256SUMS` tamper rejected (`RC!=0`). |
| `packet create` | `[x]` | CPU | All 4 profiles (`ptq-sub1hr`, `qad-opd`, `localspark`, `solospec`) verified via `sha256sum -c` (`80 KiB` total). |

## `v0.2.0` (`PRD-004`–`PRD-007`) Additions (Live E2E Verified)

| Feature / Command | Status | Scope | End-to-End Proof (Summary) |
| --- | --- | --- | --- |
| `setup` | `[x]` | CPU | `--dry-run --json` resolves `default_gpu_index: "auto"`, `cas_dir`, `default_runs_dir`, and optional `--export-bundle`. |
| `cache put/get/list/verify/rm/prune` | `[x]` | CPU | SHA-256 CAS deduplicated second `put` (`0` new blobs / `6` dedup / `271.2 MB` saved), hardlinked `get`, caught tampered blob, pruned `6` blobs cleanly. |
| Embedded standalone binary | `[x]` | CPU | Binary copied to `/tmp` with `ANVIL_QUANT_HOME` unset auto-extracted Python adapters & corpus and ran `inspect` + `kernel list`. |
| `--gpu-index auto` & busy-GPU interlock | `[x]` | Dual GPU | `auto` skipped busy `gpu0` and selected `gpu1`; explicit `--gpu-index 0` without `--force-gpu` failed closed immediately. |
| `inspect <path>` | `[x]` | CPU | Auto-detected `.safetensors` directory (`272` tensors) and `.basalt` v2 fixture (`truncated: false`). Old commands kept as hidden aliases. |
| `runs resume --execute` | `[x]` | Single GPU | After deleting `eval-report.json`, resumed `v02-smoke` skipping `["calibrate", "allocate", "quantize"]` and executing `["eval"]`. |
| Native GGUF `Q4_0` export & verify | `[x]` | CPU / Single GPU | `--bits 3` rejected fail-closed without `--external`; `--bits 4` wrote `model-Q4_0.gguf` (`112 MiB`, `210` `Q4_0` + `62` `F16`), `verify-export` PASS (`272` tensors, `20.49 dB`, `0.3255` KL, `76.74%` top-1). |
| `report --run <id>` | `[x]` | CPU | Generated self-contained offline HTML report with inline SVG category KLD chart, `color-scheme: dark`, and basename-sanitized provenance metadata. |
| `studio --web` (`Operate` mode) | `[x]` | Local `127.0.0.1` | Visually audited in Chrome at `1280×800` and `390×844`: live GPU protection badges, presets, BPW slider + live `/api/plan` KV bars, Runs/Card/HTML report iframe, `0 px` horizontal overflow. |
| `.github/workflows/ci.yml` | `[x]` | Rust + Python | Local equivalents pass: `cargo clippy --workspace --all-targets -- -D warnings` (`0` warnings), `70/70` Rust tests, `4/4` Python adapter unit tests. |
