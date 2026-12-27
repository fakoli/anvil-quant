# Troubleshooting Playbook

Use this offline playbook when a quantization run, build, or evaluation behaves unexpectedly. Every entry follows the same pattern: **Symptom → Likely Root Cause → Diagnostic Command → Fix**.

For quick background on any metric or term mentioned here, run `anvil-quant explain <term>`.

## 1. Repetition Loops (`loop = YES`)

- **Symptom:** `eval_kld.py` reports `loop_detected: true` (`loop = YES` in `anvil-quant compare`), or greedy outputs repeat the same phrase over and over (`student_4gram_repetition_ratio >= 0.35`).
- **Likely Root Cause:** Quantization noise in a small number of attention or early-layer projection tensors (often `o_proj`, `k_proj`, `v_proj`, or high-kurtosis MLP projections) corrupts logits enough to trigger self-reinforcing attention patterns during greedy decoding.
- **Diagnostic Command:** Run layer attribution against the teacher and inspect outlier layers in `quant-report.json`:

```bash
python3 adapters/python/eval_kld.py \
  --teacher ./models/base \
  --student ./models/q3_g64 \
  --corpus profiles/eval/default-corpus.json \
  --generate-prompt "Explain tensor parallelism in two sentences." \
  --bisect-top-k 5 \
  --out ./evals/q3_g64.json
```

- **Fix:**
  - Re-quantize with `--extra-keep <layer_name>` for the top 1–3 layers returned in `layer_attribution` that recover the most `mean_kl_divergence`.
  - If loops persist after protecting the top outlier layers, reduce `group_size` (for example from `128` to `64` or `32`) or raise `--bits` by 1 bit.
  - Confirm with a fresh greedy `--generate-prompt` run that `loop` flips back to `no`.

## 2. Prose Looks Fine, but JSON or Code Breaks (`json_kl` / `code_kl` Spike)

- **Symptom:** `pros_kl` looks acceptable and sample sentences read naturally, yet `json_kl` or `code_kl` (and `p95_kl` or `flip%`) jump sharply. Tool calls produce malformed braces, wrong field names, or syntax errors.
- **Likely Root Cause:** Structured tokens (`{`, `}`, `"`, indentation, punctuation) occupy sharp, narrow logit spikes. Low-bit rounding flattens rare formatting tokens and hurts `code` and `json_tools` long before ordinary English prose sounds incoherent.
- **Diagnostic Command:** Compare category slices across your candidate runs and check `p95_kl` alongside `mean_kl`:

```bash
./target/release/anvil-quant compare ./evals/q4_g64.json ./evals/q3_g64.json
```

- **Fix:**
  - Never sign off on a quant based only on prose perplexity. Gate acceptance on `json_kl`, `code_kl`, `p95_kl`, and `flip%`.
  - Run `--bisect-top-k 5` on a corpus that emphasizes your real code/tool schemas (pass a custom JSON corpus via `--corpus`) and add the top-impact layers with `--extra-keep`.
  - Keep sensitive layers unquantized (`DEFAULT_KEEP_PATTERNS` already preserves `embed`, `lm_head`, `norm`, `router`, `wte`, `wpe`), and step up bit-width if `json_kl` or `code_kl` still exceeds your threshold.

## 3. Out of VRAM or Tiny KV Cache (`dcp=1` vs `dcp=2`)

- **Symptom:** The serving engine fails to allocate KV cache, crashes at startup with OOM, or fits far fewer concurrent context tokens than expected on a multi-GPU node.
- **Likely Root Cause:** Running tensor parallelism (`tp > 1`) with `dcp = 1` replicates the per-rank KV cache on every rank instead of sharding it. Auxiliary modules (`mtp_gib`, `vision_gib`) or underestimated `runtime_overhead_gib` can also eat into KV headroom.
- **Diagnostic Command:** Run `budget` twice—once with `--dcp 1` and once with `--dcp 2` (or up to `tp`)—to compare exact headroom and token capacity:

```bash
# Replicated KV (dcp=1)
./target/release/anvil-quant budget \
  --params-b 543.6 --bpw 2.42 --tp 2 --dcp 1 \
  --vram-gib 95.6 --mtp-gib 3.0 --vision-gib 1.5 \
  --kv-bytes-per-tok 1700 --overhead-gib 4.0

# Sharded KV across both ranks (dcp=2 doubles effective KV tokens)
./target/release/anvil-quant budget \
  --params-b 543.6 --bpw 2.42 --tp 2 --dcp 2 \
  --vram-gib 95.6 --mtp-gib 3.0 --vision-gib 1.5 \
  --kv-bytes-per-tok 1700 --overhead-gib 4.0
```

- **Fix:**
  - Raise `--dcp` up to `--tp` in your recipe (`dcp` cannot exceed `tp`) when your serving runtime supports distributed KV context parallelism.
  - Lower `effective_packed_bpw` only after checking quality via `eval_kld.py`, or trim unnecessary kept layers that inflate `weights_gib_per_gpu`.
  - Verify the updated TOML file with `anvil-quant recipe validate <file>` before exporting.

## 4. 2-Bit / 3-Bit Collapse

- **Symptom:** `compare` grades the run `COLLAPSED` or `DEGRADED`, `flip%` approaches `70–100%`, `sqnr` drops into single digits (e.g., `< 12 dB`), and `ppl` explodes by orders of magnitude.
- **Likely Root Cause:** Naive symmetric round-to-nearest (RTN) quantization has only 4 levels at 2-bit and 8 levels at 3-bit. Even a single extreme weight outlier stretches the whole group scale, crushing ordinary weights to zero. At ultra-low bits, RTN alone cannot preserve model distributions without outlier handling, Hessian-aware PTQ, or distillation.
- **Diagnostic Command:** Inspect `quant-report.json` outlier layers and run a quick `compare` across 8-bit, 4-bit, 3-bit, and 2-bit:

```bash
./target/release/anvil-quant compare \
  ./evals/q8_g64.json \
  ./evals/q4_g64.json \
  ./evals/q3_g64.json \
  ./evals/q2_g64.json
```

- **Fix:**
  - Use `q4_g64` (`4-bit`, `group_size=64`) as the practical baseline for symmetric RTN.
  - At `3-bit`, test smaller `group_size` (`32`) plus `--extra-keep` on the highest-impact layers from `--bisect-top-k`.
  - For production `2-bit` or `3-bit` targets, move beyond naive RTN to Hessian-aware PTQ (`adapters/python/bvt_ptq_job.py`) and/or quantization-aware distillation (`adapters/python/qad_cloud_packet.py`).

## 5. `sm120_workstation` Rejects `tcgen05`

- **Symptom:** `anvil-quant recipe validate` exits non-zero with:

  `target_arch 'sm120_workstation' does not support datacenter-only 'tcgen05' tensor instructions; use 'mma_sync' or 'auto'`

- **Likely Root Cause:** Workstation Blackwell GPUs (`SM 12.0` / `sm120_workstation`) use `mma.sync` tensor-core instructions, whereas `tcgen05` is restricted to datacenter Blackwell (`SM 10.0` / `SM 10.3`).
- **Diagnostic Command:** Inspect the recipe and (on GPU hosts built with `--features cuda-driver`) verify detected device ISA class:

```bash
./target/release/anvil-quant recipe validate path/to/recipe.toml --json
./target/release/anvil-quant gpu probe --json
```

- **Fix:**
  - Edit the recipe TOML to set `isa_preference = "mma_sync"` or `isa_preference = "auto"` (which resolves to `mma_sync` automatically on `sm120_workstation`).
  - Only use `isa_preference = "tcgen05"` on `target_arch = "sm100_datacenter"`.

## 6. `packed` Shard Won't Load Directly in PyTorch (`fake-quant` vs `packed`)

- **Symptom:** `eval_kld.py` or `AutoModelForCausalLM.from_pretrained` fails to load a `--format packed` output directory (unexpected tensor dtypes, mismatched shapes, or missing float weights).
- **Likely Root Cause:** `--format packed` writes bit-packed unsigned integer codes and separate per-group scale tensors to achieve real on-disk compression. Standard PyTorch model loaders expect floating-point weights matching the original model config.
- **Diagnostic Command:** Check the shard headers and `quant-report.json`:

```bash
./target/release/anvil-quant inspect-safetensors ./models/q4_g64_packed
```

- **Fix:**
  - Use `--format fake-quant` for all offline PyTorch evaluation (`eval_kld.py`), layer bisection, and generation checks. `fake-quant` applies exact quantize-dequantize rounding so numerical behavior matches the packed weights while keeping original float shapes and dtypes.
  - Generate `--format packed` only after quality passes—to measure real compressed byte size and stage artifacts for packed-aware serving/export loaders.

## 7. `gpu probe` vs. CUDA OOM on a Busy Host

- **Symptom:** PyTorch or CUDA-allocating tools crash with `CUDA out of memory` while an inference server already fills GPU VRAM, and you wonder whether `anvil-quant gpu probe` is safe to run.
- **Likely Root Cause:** Normal CUDA runtimes initialize a device context (`cuCtxCreate`) and reserve allocator buffers (hundreds of MiB to several GiB), which fails or disturbs live workloads on a full GPU. By contrast, `anvil-quant gpu probe` (built with `--features cuda-driver`) uses context-free `cudarc` dynamic `libcuda.so.1` driver queries (`cuInit`, `cuDeviceGet`, `cuDeviceGetName`, `cuDeviceGetAttribute`, `cuDeviceTotalMem_v2`). It creates **zero** CUDA contexts and allocates **0 MiB** of VRAM.
- **Diagnostic Command:** Probe safely even when GPUs are occupied, and keep evaluations on CPU until a device is free:

```bash
# Safe on a busy host (0 MiB VRAM allocated)
./target/release/anvil-quant gpu probe --json

# Force CPU-only evaluation before PyTorch is even imported
CUDA_VISIBLE_DEVICES="" python3 adapters/python/eval_kld.py \
  --teacher ./models/base \
  --student ./models/q4_g64 \
  --device cpu \
  --out ./evals/q4_g64.json
```

- **Fix:**
  - Leave `--device cpu` and `--backend cpu` enabled whenever a live serving process occupies the GPUs.
  - Switch to `--backend cubecl-cuda --gpu-index <idx>` and `--device cuda` only after the target GPU is free and confirmed idle.
  - If `gpu probe` reports `CUDA driver feature is not enabled`, rebuild with `cargo build --release -p anvil-quant-cli --features cuda-driver`.

## 8. `cubecl` Build Fails on `llvm-sys 231.0.6`

- **Symptom:** Building with `--features cubecl-cpu` or `--features cubecl-cuda` fails during compilation inside `llvm-sys` or `pliron-llvm` with missing `LLVM_InitializeAll*` symbols.
- **Likely Root Cause:** `llvm-sys 231.0.6` gates `LLVM_InitializeAll*` behind `!disable-alltargets-init`, which breaks compatibility with `pliron-llvm 0.19.0` pulled in by `cubecl 0.11.4`.
- **Diagnostic Command:** Check the locked `llvm-sys` version in `Cargo.lock`:

```bash
grep -A 2 'name = "llvm-sys"' Cargo.lock
```

- **Fix:**
  - Keep `llvm-sys` pinned to `231.0.5` in `Cargo.lock` (do not run an unconstrained `cargo update -p llvm-sys`).
  - If a lockfile update bumped it to `231.0.6`, pin it back and rebuild:

```bash
cargo update -p llvm-sys --precise 231.0.5
cargo test -p anvil-quant-cuda-lab --features cubecl-cpu
```

  - Verify `cargo check -p anvil-quant-cuda-lab --features cubecl-cuda` succeeds cleanly (it type-checks even without host `nvcc`).
