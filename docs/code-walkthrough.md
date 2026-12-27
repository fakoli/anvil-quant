# Code Walkthrough

This guide maps the `anvil-quant` codebase so you can trace one `.safetensors` tensor from disk through quantization, evaluation, and plain-English reporting—without needing prior Rust or CUDA experience.

## Workspace Layout

| Path | Language | Role |
| --- | --- | --- |
| [`crates/quant-core/src/quantize.rs`](../crates/quant-core/src/quantize.rs) | Rust | Streaming `.safetensors` loader/writer, `QuantBackend` trait, `QuantAlgorithm` (`rtn`/`clip`/`hadamard`), FWHT, MSE clipping, outlier profiling, LSB bit-packing, and multi-shard index rewrite. |
| [`crates/quant-core/src/allocate.rs`](../crates/quant-core/src/allocate.rs) | Rust | Convex dynamic-programming (DP) mixed-precision allocator turning layer sensitivity curves into per-layer bit assignments. |
| [`crates/quant-core/src/staging.rs`](../crates/quant-core/src/staging.rs) | Rust | Traversal-safe `SHA256SUMS` hardlink/copy planner and executor (`stage plan` / `stage apply`). |
| [`crates/quant-core/src/bitbudget.rs`](../crates/quant-core/src/bitbudget.rs) | Rust | Deterministic VRAM and `TP × DCP` KV-cache token capacity estimator. |
| [`crates/quant-core/src/recipe.rs`](../crates/quant-core/src/recipe.rs) | Rust | `anvil-quant-recipe/v1` validator enforcing Blackwell SM120 (`mma_sync`) vs. SM100 (`tcgen05`) ISA rules. |
| [`crates/quant-core/src/scorecard.rs`](../crates/quant-core/src/scorecard.rs) | Rust | Translates KLD, flip rate, perplexity, and loop flags into plain-English Tradeoff Scorecards. |
| [`crates/quant-core/src/glossary.rs`](../crates/quant-core/src/glossary.rs) | Rust | Compiled-in 51-term offline dictionary backing `anvil-quant explain`. |
| [`crates/cuda-lab/src/driver.rs`](../crates/cuda-lab/src/driver.rs) | Rust | Context-free `cudarc` dynamic `libcuda.so.1` GPU discovery (`0 MiB` VRAM allocated). |
| [`crates/cuda-lab/src/cube_kernels.rs`](../crates/cuda-lab/src/cube_kernels.rs) | Rust / CubeCL | Feature-gated `#[cube]` quantization kernels (`cubecl-cpu` and `cubecl-cuda`) implementing `QuantBackend`. |
| [`crates/cli/src/main.rs`](../crates/cli/src/main.rs) | Rust | Unified CLI dispatcher (`auto`, `wizard`, `explain`, `calibrate`, `allocate`, `eval`, `quantize`, `compare`, `stage`, `gpu`, `kernel`). |
| [`crates/cli/src/runner.rs`](../crates/cli/src/runner.rs) | Rust | Runs Python adapters with strict `CUDA_VISIBLE_DEVICES` isolation and optional air-gapped `--python`. |
| [`adapters/python/calibrate_sensitivity.py`](../adapters/python/calibrate_sensitivity.py) | Python | One-shot forward-hook activation energy (`H_diag`) calibrator mirroring exact Rust Hadamard signs and clipping ratios. |
| [`adapters/python/eval_kld.py`](../adapters/python/eval_kld.py) | Python | Category-sliced logit KLD, perplexity, 4-gram repetition-loop detector, and `--bisect-top-k` layer attribution. |

## End-to-End Tensor Flow

```mermaid
flowchart LR
    A[".safetensors shard"] --> B["decode_to_f32 (rayon)"]
    B --> C["should_quantize_tensor\n(protect embed/norm/lm_head)"]
    C --> D["hadamard_signs + fwht_in_place\n(D * H rotation)"]
    D --> E["find_mse_optimal_scale\n(clip alpha in 0.60..1.00)"]
    E --> F{"OutputFormat"}
    F -->|"fake_quant"| G["encode_from_f32\n(PyTorch eval)"]
    F -->|"packed"| H["pack_codes_lsb +\nrewrite index.json"]
    G --> I["eval_kld.py\n(KLD / PPL / loops)"]
    I --> J["build_tradeoff_scorecard\n(plain-English verdict)"]
```

## Five Functions Worth Reading First

1. **`QuantBackend` & `CpuRayonBackend`** ([`crates/quant-core/src/quantize.rs`](../crates/quant-core/src/quantize.rs))
   - Why it matters: decouples shard loading, packing, and reporting from the math kernel so CPU (`rayon`), `CubeCL` CPU, and `CubeCL` CUDA plug into the exact same pipeline.
   - Start with `quantize_groupwise_with_algorithm`.

2. **`hadamard_signs` & `fwht_in_place`** ([`crates/quant-core/src/quantize.rs`](../crates/quant-core/src/quantize.rs))
   - Why it matters: uses a deterministic 32-bit hash (`0x9E37_79B1`) so Rust and Python agree bit-for-bit on every Rademacher sign (`±1.0`). Because the normalized Walsh-Hadamard transform is symmetric and orthogonal (`H × H = I`), calling `fwht_in_place` twice recovers the original values to `< 1e-5`.

3. **`solve_bit_allocation`** ([`crates/quant-core/src/allocate.rs`](../crates/quant-core/src/allocate.rs))
   - Why it matters: reads output-relative activation-weighted sensitivity curves from `calibrate_sensitivity.py` and assigns more bits only to layers where extra precision buys the largest drop in error per bit spent.

4. **`execute_stage_plan`** ([`crates/quant-core/src/staging.rs`](../crates/quant-core/src/staging.rs))
   - Why it matters: validates every manifest path against `..` traversal, hardlinks identical blobs across staged directories to save disk space, normalizes copied files to `0644` for safe reading, and writes a fresh `SHA256SUMS` manifest.

5. **`build_tradeoff_scorecard`** ([`crates/quant-core/src/scorecard.rs`](../crates/quant-core/src/scorecard.rs))
   - Why it matters: turns raw stats (`mean_kl`, `p95_kl`, `top1_flip_rate`, `student_perplexity`, `loop_detected`) into five readable lines: what you gained, brain drift, word agreement, weakest skill, and what to do next.

## Key Data Schemas

| Schema ID | Produced By | Consumed By |
| --- | --- | --- |
| `anvil-quant-recipe/v1` | Human / operator TOML | `recipe validate`, `ignition_export.py`, `bvt_ptq_job.py`, `qad_cloud_packet.py` |
| `anvil-quant-sensitivity/v1` | `calibrate_sensitivity.py` | `anvil-quant allocate` |
| `anvil-quant-bitmap/v1` | `anvil-quant allocate` | `anvil-quant quantize --bit-map` |
| `anvil-quant-report/v1` | `anvil-quant quantize` | `eval_kld.py` (metadata), human audit |
| `anvil-quant-eval-kld/v1` | `eval_kld.py` | `anvil-quant compare [--explain]` |

## Next Steps

- Run [`notebooks/02-hands-on-anvil-quant-workflow.ipynb`](../notebooks/02-hands-on-anvil-quant-workflow.ipynb) to exercise these functions live on a synthetic model.
- Check [`docs/cli-reference.md`](cli-reference.md) for every subcommand flag and JSON output field.
- Run `cargo test --workspace` to see every unit test proving the invariants above.
