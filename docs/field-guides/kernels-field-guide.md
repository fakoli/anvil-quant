# Custom GPU Kernels Field Guide

Pinch-ready offline guide for understanding why decode speed depends on fused kernels, verifying custom Triton kernels safely on a free GPU, and hitting Blackwell workstation (`SM120`) speedups without an LLM.

## Why Memory Bandwidth Rules Decode

During single-stream token generation (GEMV: matrix × 1 vector), a GPU spends almost all of its time **moving weights from HBM memory to registers**, not doing math:

- **Unfused path (slow):** Read 4-bit packed weights from HBM → dequantize to FP16 and **write FP16 back to HBM** → **read FP16 back from HBM** → multiply-accumulate. That multiplies memory traffic by `2×–4×` and launches two separate kernels.
- **Fused path (fast):** Read 4-bit packed weights + scales **once** from HBM → dequantize inside GPU registers → multiply-accumulate immediately → write only the tiny output vector.

On a single Blackwell workstation GPU (`sm_120`), the two built-in `anvil-quant` Triton kernels measured:

| Built-In Kernel | Effective Speedup vs. Unfused PyTorch | Peak Bandwidth | Accuracy (`SQNR`) |
| --- | --- | --- | --- |
| `int4_dequant_gemv` | `8.05× – 12.78×` | `321.4 GB/s` | `69.9 dB` |
| `nvfp4_dequant_gemv` | `10.64× – 28.82×` | `725.3 GB/s` | `69.8 dB` |

## 5-Minute Pinch Workflow

```bash
# 1. Inspect available built-in kernels
anvil-quant kernel list

# 2. Check the deterministic CPU reference baseline (0 VRAM)
anvil-quant kernel bench --size 65536 --bits 4 --group-size 64

# 3. Scaffold a heavily commented starter kernel
anvil-quant kernel new --name my_int4_gemv --kind int4-gemv --output ./my_kernels/my_int4_gemv.py

# 4. Compile live on a FREE GPU, check SQNR, and benchmark fused vs. unfused PyTorch
anvil-quant kernel verify ./my_kernels/my_int4_gemv.py --device cuda --gpu-index 0
```

Available `--kind` templates for `kernel new`: `int4-gemv`, `nvfp4-gemv`, `fp8-gemv`, and `cubecl-quant`.

## Blackwell Architecture Guard (`SM120` vs. `SM100`/`SM103`)

Workstation and datacenter Blackwell GPUs do **not** share every tensor-core instruction:

| Hardware Class | Compute Capability | Matrix Instruction | Safe Setting in Recipes |
| --- | --- | --- | --- |
| Workstation Blackwell (e.g., RTX PRO 6000 / RTX 5090) | `sm_120` | `mma.sync` | `isa = "mma_sync"` (or `"auto"`) |
| Datacenter Blackwell (e.g., B200 / GB200) | `sm_100` / `sm_103` | `tcgen05` | `isa = "tcgen05"` |

`anvil-quant recipe validate` automatically rejects `tcgen05` on `sm120_workstation` profiles so you never waste a build on an illegal PTX instruction.

## Quick Tuning Knobs

| Knob | Typical Starting Range | Effect |
| --- | --- | --- |
| `BLOCK_N` | `16`, `32`, `64` | Rows processed per thread block; raise until occupancy saturates without spilling registers |
| `BLOCK_K` | `64`, `128`, `256` | Inner-dimension tile; match your quantization `group_size` to avoid redundant scale loads |
| `num_warps` | `2`, `4`, `8` | More warps hide HBM latency on large matrices; smaller tiles prefer `2–4` warps |
| `num_stages` | `2`, `3` | Software-pipelined loads; test carefully because extra stages raise shared-memory usage |

Always re-benchmark across **multiple matrix shapes** (attention projections, wide MLP `down_proj`, and `lm_head`). A tile that wins at `4096×4096` can underperform at `1024×14336`.

## Fast Debugging Table

| Symptom | Most Likely Cause | Fix |
| --- | --- | --- |
| `SQNR < 60 dB` or NaNs | Wrong nibble shift/mask (`& 0x0F` vs. signed sign-extension) or mismatched `group_size` scale index | Compare first 8 unpacked values against CPU reference tensor; check `k // group_size` indexing |
| Fast on tiny test, slow on real model | Non-coalesced memory access (striding down columns instead of rows) | Ensure adjacent threads load contiguous `int32`/`uint8` words along `K` |
| Lower speedup at batch `B > 8` | Workload shifted from memory-bound GEMV to compute-bound GEMM | Use fused tensor-core GEMM (`mma.sync`) at large batches; keep register-dequant GEMV for low-batch decode |
| `CUDA illegal instruction` or PTX compile error | Datacenter-only `tcgen05` emitted on `sm_120` | Run `anvil-quant recipe validate` and switch kernel target to `mma.sync` / Triton |
| `GPU busy` or OOM during verify | Ran against a GPU already serving live inference | Run `anvil-quant gpu doctor` and pass the free `--gpu-index` |

## Where Community Kernel Stacks Can Be Improved

- **Separate dequant kernels hiding inside "fast" loaders:** Fallback PyTorch paths often silently materialize FP16 weights in VRAM before multiplying, erasing both speed and memory savings. Always run `kernel verify` to confirm the fused path is active and beats unfused PyTorch.
- **Unchecked numeric drift after micro-optimizations:** Aggressive FP16/BF16 accumulator shortcuts can lose precision on long reduction dimensions (`K >= 8192`). Keep FP32 accumulators inside the inner loop and gate every edit on `SQNR >= 60 dB`.
- **Single-shape benchmarks:** Published speedups frequently measure one square matrix. Benchmark the real shapes of your target model's `q_proj`, `o_proj`, `gate_up_proj`, and `down_proj`.
