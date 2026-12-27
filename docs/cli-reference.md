# CLI & Adapter Reference

Every Rust subcommand supports `--json` for structured machine-readable output. All Python adapters under `adapters/python/` are stdlib-only (aside from `eval_kld.py`, which imports `torch`, `transformers`, and `safetensors` at runtime) and dry-run by default where external commands are rendered.

For honest live end-to-end test status per command, see [`command-verification-matrix.md`](command-verification-matrix.md). For quick offline pinch workflows, see [`field-guides/README.md`](field-guides/README.md).

## Quick Summary

| Command | Role |
| --- | --- |
| `anvil-quant studio` | Executable offline terminal cockpit (or zero-dep `127.0.0.1` `--web` UI) with two-column plain-English confirmation. |
| `anvil-quant runs list/show/resume/clean` | Named experiment run ledger with path-free `plan_signature` crash-resume guards and scratch cleanup (`--keep-work`). |
| `anvil-quant preflight` | Fail-closed hardware check: 1 Hz PCIe link-speed flapping, AER deltas, OS cmdline, page size, `/dev/shm`, and CUDA `sm_121a` guard. |
| `anvil-quant plan` | Header-only per-architecture memory, exact GQA/MLA/hybrid KV capacity (`128K` floor / `500K` target), and Hadamard/TP divisibility planner. |
| `anvil-quant card` | Auto-generates reproducible, public-safe Markdown model cards with tested-vs-pending badges. |
| `anvil-quant calib build/audit/trace` | Active-token calibration builder, ShareAlike/13-gram/repetition firewall, and on-policy teacher trace sidecar capture. |
| `anvil-quant heal` | Standalone `+0 B` forward-KL distilled FP32 row-scale healing with bit-exact `--revert` sidecar. |
| `anvil-quant sign keygen/sign/verify` | Pure-Rust offline Ed25519 signing and verification over `SHA256SUMS` + `publisher.json` manifests. |
| `anvil-quant packet create` | Generates `< 5 MB` hardened cloud job packets (`ptq-sub1hr`, `qad-opd`, `localspark`, `solospec`) with manual approval. |
| `anvil-quant auto` | One-command pipeline: inspect, calibrate sensitivity, solve DP per-layer bits (`--target-bpw` or `--fit-vram`), quantize with shard progress, evaluate, and optional `--heal` auto-repair. |
| `anvil-quant config show/init` | Inspect or save user-level NAS/archive roots and default staging dir outside Git. |
| `anvil-quant models list/fetch` | Discover archived `.safetensors` and `.basalt` checkpoints across configured NAS/local roots and fetch (NAS first, else Hugging Face `hf download`). |
| `anvil-quant chat` | Interactive local prompt REPL or single-shot smoke test (`--compare-teacher` shows Teacher vs. Student side by side). |
| `anvil-quant export` | Unified exporter for `flare`, `flare-rebuild`, `basalt`, `fitq2`, `gguf` (native v3 or `--external`), `compressed-tensors`, `fp8`, `nvfp4`, `awq`, and `gptq` (dry-run by default; `--execute` opt-in). |
| `anvil-quant train-qad` | Runnable PyTorch STE Quantization-Aware Distillation (forward/reverse KL or JSD; single local GPU or `torchrun` `8x H100`). |
| `anvil-quant bench` | Stdlib-only local serving endpoint qualification (`$0` API spend): tool calls, Anthropic `/v1/messages`, Python unit tests, reasoning, and `C=1/4/8` concurrency. |
| `anvil-quant job ptq/qad/drafter` | First-class wrappers for BVT trellis PTQ, `8x H100` cloud QAD packets (wired to `train_qad.py`), and `SoloSpec`/`LocalSpark` drafter training. |
| `anvil-quant calibrate` | Capture one-shot activation-weighted relative layer sensitivity (`anvil-quant-sensitivity/v1`). |
| `anvil-quant allocate` | Solve convex DP mixed-precision per-layer bit allocation (`anvil-quant-bitmap/v1`). |
| `anvil-quant eval` | Run category-sliced KLD + optional `--bisect-top-k` attribution and print the plain-English scorecard. |
| `anvil-quant wizard` | Interactive offline walkthrough covering budgeting, quantization, diagnosis, comparison, and glossary lookup. |
| `anvil-quant explain` | Print plain-English definitions for quantization metrics, formats, and ISA terms. |
| `anvil-quant recipe validate` | Validate an `anvil-quant-recipe/v1` TOML file against schema, Blackwell ISA, and VRAM/KV rules. |
| `anvil-quant budget` | Estimate total weights, per-GPU KV headroom, and DCP-scaled KV token capacity. |
| `anvil-quant inspect-safetensors` | Read `.safetensors` headers (counts, bytes, params, dtypes) without loading tensor payloads. |
| `anvil-quant inspect-basalt` | Read `.basalt` (`BASALTMF` v2/v3) headers, section table, capabilities, and `meta` JSON without loading weights. |
| `anvil-quant quantize` | Quantize a checkpoint directory (`fake-quant` or `packed`) with outlier profiling via a pluggable `QuantBackend`. |
| `anvil-quant compare` | Compare one or more eval JSON reports side by side with `grade` (`--explain` adds plain-English scorecards and sample outputs). |
| `anvil-quant stage plan` | Plan traversal-safe, SHA-256 deduplicated hardlink/copy staging against existing index directories. |
| `anvil-quant stage apply` | Execute SHA-256 deduplicated staging with readable file permissions and a `SHA256SUMS` manifest. |
| `anvil-quant gpu doctor` | Check CUDA driver visibility, free vs busy GPUs, exact `--device`/`--gpu-index` flags, and optional NVRTC availability. |
| `anvil-quant gpu probe` | Discover attached GPUs via context-free `cudarc` dynamic `libcuda.so.1` loading (0 VRAM allocated). |
| `anvil-quant kernel list/new/verify/bench` | List, scaffold (`int4-gemv`, `nvfp4-gemv`, `fp8-gemv`, `cubecl-quant`), live-verify/benchmark fused Triton GPU kernels, or run the CPU reference microbenchmark. |
| `anvil-quant train-drafter` | Train a lightweight Eagle/MTP-style residual draft head and run live lossless speculative acceptance checks. |
| `anvil-quant verify-export` | Dequantize any exported format (`fp8`, `nvfp4`, `awq`, `gptq`, `compressed-tensors`, `gguf` v3) and measure real weight SQNR + forward-pass KLD/top-1. |
| `anvil-quant deps list/sync` | List or sync exact pinned upstream toolchains (`BVT`, `SoloSpec`) from `profiles/upstreams.toml`. |
| `adapters/python/eval_kld.py` | Offline category-sliced logit KLD, perplexity, top-1 flip rate, repetition-loop check, and `--bisect-top-k` attribution. |
| `adapters/python/ignition_export.py` | Render (or `--execute`) an `ignition export` command from a TOML recipe. |
| `adapters/python/bvt_ptq_job.py` | Emit a structured layer-by-layer PTQ calibration and Hessian job manifest JSON. |
| `adapters/python/qad_cloud_packet.py` | Emit a turnkey `8x H100` cloud QAD/OPD job packet JSON with an explicit USD budget cap. |

## Rust Subcommands

### `wizard`

Guided interactive TUI that explains each stage of the offline quantization loop and outputs copy-pasteable commands.

```bash
anvil-quant wizard [--step <budget|quantize|diagnose|compare|glossary>] [--dry-run]
```

- `--step <step>`: Jump straight to a single section (`budget`, `quantize`, `diagnose`, `compare`, or `glossary`).
- `--dry-run`: Print guidance and planned commands without running actions.

### `explain`

Built-in offline dictionary for quantization concepts, metrics, and error messages.

```bash
anvil-quant explain [term] [--list] [--search <query>] [--json]
```

- `term`: Term slug or keyword to explain (e.g., `kurtosis`, `sqnr`, `dcp`, `mma-sync`).
- `--list`: Print all available terms.
- `--search <query>`: Filter terms matching a keyword.
- `--json`: Emit structured JSON output.

### `recipe validate`

Checks recipe schema (`anvil-quant-recipe/v1`), rejects `tcgen05` on `sm120_workstation` (resolving `auto` to `mma_sync`), and validates VRAM/KV feasibility. Exits non-zero when the budget is infeasible or validation fails.

```bash
anvil-quant recipe validate <file> [--json]
```

Example:

```bash
anvil-quant recipe validate profiles/examples/tp2-dcp2-540b-bvt3.toml --json
```

### `budget`

Deterministic VRAM and KV-cache capacity estimator supporting `TP × DCP` KV sharding.

```bash
anvil-quant budget \
  --params-b <f64> \
  --bpw <f64> \
  --tp <u32> \
  --dcp <u32> \
  --vram-gib <f64> \
  [--mtp-gib <f64>] \
  [--vision-gib <f64>] \
  [--kv-bytes-per-tok <u64>] \
  [--overhead-gib <f64>] \
  [--json]
```

Defaults: `--mtp-gib 0.0`, `--vision-gib 0.0`, `--kv-bytes-per-tok 2048`, `--overhead-gib 4.0`.

`--json` returns `weights_gib_total`, `weights_gib_per_gpu`, `kv_headroom_gib_per_gpu`, `estimated_kv_tokens`, `feasible`, and `notes`.

### `inspect-safetensors`

Header-only scanner for a single `.safetensors` file or a directory of shards.

```bash
anvil-quant inspect-safetensors <path> [--json]
```

`--json` returns `file_count`, `tensor_count`, `total_bytes`, `total_params`, and per-dtype counts.

### `inspect-basalt`

Header-only scanner for a single `.basalt` (`BASALTMF` v2/v3) container file or a directory of packs. Reads only the 64-byte header, section table, and bounded `meta` JSON section without loading weight payloads.

```bash
anvil-quant inspect-basalt <path> [--json]
```

`--json` returns an array of pack summaries including `format_version`, `part`, `extra_parts`, `file_bytes_declared`, `file_bytes_actual`, `truncated`, `sections`, `capabilities`, `model_name`, `architecture`, `tensor_count`, `dtypes`, and `license`.

### `quantize`

Streams `.safetensors` shards through the selected `QuantBackend`, computes per-tensor kurtosis/crest-factor/SQNR telemetry, keeps sensitive default patterns (`embed`, `lm_head`, `norm`, `router`, `wte`, `wpe`) plus any `--extra-keep` substrings unquantized, and writes `quant-report.json`.

```bash
anvil-quant quantize \
  --input <dir> \
  --output <dir> \
  --bits <u8> \
  [--group-size 64] \
  [--method hadamard|clip|rtn] \
  [--format fake-quant|packed] \
  [--backend cpu|cubecl-cpu|cubecl-cuda] \
  [--gpu-index 0] \
  [--extra-keep <substr>]... \
  [--json]
```

- `--bits`: Integer in `2..=8`.
- `--method`: Quantization algorithm — `hadamard` (default: randomized blockwise Walsh-Hadamard rotation + MSE-optimal clipping, best 3–4 bit quality), `clip` (MSE-optimal clipping), or `rtn` (classic max-abs baseline).
- `--format`: `fake-quant` (default; PyTorch-loadable float weights) or `packed` (bit-packed codes + scales for compressed storage/export; updates multi-shard `model.safetensors.index.json` automatically).
- `--backend`: `cpu` (default `rayon`), `cubecl-cpu` (requires `--features cubecl-cpu`), or `cubecl-cuda` (requires `--features cubecl-cuda`).
- `--extra-keep`: Repeatable substring match appended to default keep patterns.
- `--json`: Emits the full `anvil-quant-report/v1` JSON report to stdout (also saved as `<output>/quant-report.json`).

### `compare`

Reads one or more `anvil-quant-eval-kld/v1` JSON files and prints a side-by-side comparison table including `bpw`, `sqnr`, `mean_kl`, `p95_kl`, `flip%`, `ppl`, `ppl_dlt`, `code_kl`, `json_kl`, `reas_kl`, `pros_kl`, `loop`, `grade` (`EXCELLENT` / `GOOD` / `CAUTION` / `DEGRADED` / `COLLAPSED`), and plain-English `Next step:` guidance.

```bash
anvil-quant compare <eval-report.json>... [--json]
```

`--json` outputs an array of structured row objects suitable for automation or regression checks.

### `stage plan` / `stage apply`

Computes SHA-256 hashes and previews (`plan`) or executes (`apply`) traversal-safe staging preferring hardlinks when an identical shard already exists in any `--index` directory. `stage apply` also normalizes copied file permissions to readable `0644` and writes `SHA256SUMS` into `--dest`.

```bash
anvil-quant stage plan --source <dir> [--index <dir>]... [--json]
anvil-quant stage apply --source <dir> --dest <dir> [--index <dir>]... [--auto-hash] [--json]
```

`--json` returns `actions`, `hardlinked_files`, and `copied_files` for `plan`, or `target_dir`, `hardlinked_files`, `copied_files`, and `total_files` for `apply`.

### `gpu probe`

Enumerates attached CUDA devices using context-free `cudarc` dynamic `libcuda.so.1` driver queries (`0 MiB` VRAM allocated; no host `nvcc` required). Requires building with `--features cuda-driver`.

```bash
anvil-quant gpu probe [--json]
```

`--json` returns a list of device objects with `index`, `name`, `compute_major`, `compute_minor`, `total_vram_mib`, `sm_count`, `max_shared_mem_per_block_bytes`, and `isa_class`.

### `kernel bench`

Runs the deterministic CPU blockwise symmetric quantize-dequantize reference kernel against a synthetic float vector.

```bash
anvil-quant kernel bench [--size 65536] [--bits 4] [--group-size 64] [--json]
```

`--json` returns `backend`, `elements`, `bits`, `group_size`, `mse`, `max_abs_err`, `sqnr_db`, and `elapsed_ms`.

## Python Adapters

### `adapters/python/eval_kld.py`

Computes offline teacher-vs-student logit KLD, perplexity, top-1/top-5 agreement and flip rate, 4-gram repetition-loop detection, and optional `--bisect-top-k` layer restoration attribution.

```bash
python3 adapters/python/eval_kld.py \
  --teacher <dir> \
  --student <dir> \
  [--corpus profiles/eval/default-corpus.json] \
  [--device auto|cpu|cuda] \
  [--dtype auto|float32|bfloat16|float16] \
  [--max-tokens-per-category 192] \
  [--quant-report <path>] \
  [--generate-prompt <text>] \
  [--max-new-tokens 64] \
  [--bisect-top-k 0] \
  [--out <path>] \
  [--json]
```

- `--device cpu` sets `CUDA_VISIBLE_DEVICES=""` strictly before importing PyTorch so live GPU workloads stay untouched.
- `--dtype auto` picks `float32` on CPU and `bfloat16` on CUDA.
- `--quant-report` defaults to `<student>/quant-report.json` when present.
- `--json` prints the full `anvil-quant-eval-kld/v1` report to stdout (also written to `--out` when supplied).

### `adapters/python/ignition_export.py`

Builds an `ignition export` command from an `anvil-quant-recipe/v1` TOML file. Dry-run by default; pass `--execute` to actually invoke `ignition`.

```bash
python3 adapters/python/ignition_export.py \
  --recipe <recipe.toml> \
  --source <dir> \
  --output <dir> \
  [--ignition-bin ignition] \
  [--dry-run] \
  [--execute] \
  [--json]
```

`--json` emits `schema` (`anvil-quant-ignition-export/v1`), `recipe`, `dry_run`, `command`, `shell`, and `returncode` (when `--execute` is set).

### `adapters/python/bvt_ptq_job.py`

Generates a structured layer-by-layer PTQ calibration and streaming Hessian accumulation job manifest JSON.

```bash
python3 adapters/python/bvt_ptq_job.py \
  --recipe <recipe.toml> \
  [--calib-dataset example/calibration-corpus] \
  [--samples 128] \
  [--seq-len 8192] \
  [--out <path>]
```

Always outputs `anvil-quant-bvt-ptq-job/v1` JSON (to `--out` if given, otherwise stdout).

### `adapters/python/qad_cloud_packet.py`

Generates a turnkey `8x H100` cloud QAD/OPD job packet JSON containing an explicit USD budget cap, checksum verification steps, and a shell template for manual approval before launch.

```bash
python3 adapters/python/qad_cloud_packet.py \
  --recipe <recipe.toml> \
  --teacher-repo <repo-id> \
  --student-repo <repo-id> \
  --budget-usd <positive-float> \
  [--out <path>]
```

Always outputs `anvil-quant-qad-packet/v1` JSON (to `--out` if given, otherwise stdout).
