# Custom GPU Kernels & Speculative Drafters

A plain-English guide for Python and Rust engineers who want to build, verify, and understand **fused GPU kernels** and **speculative drafters** offline—without needing a large language model or cloud cluster.

## 1. Why Custom Kernels Matter

Single-token LLM decode is **memory-bandwidth bound**. During generation, the GPU spends most of its time reading model weights out of VRAM rather than doing arithmetic.

- **Unfused PyTorch (slow):** reads packed 4-bit weights from VRAM → writes a giant expanded FP16 matrix back to VRAM → reads that FP16 matrix again to multiply by the token vector.
- **Fused Triton/CUDA kernel (fast):** reads packed 4-bit weights **once**, unpacks and scales them directly inside tiny on-chip **GPU registers**, multiplies by the input vector on the fly, and writes only the small output vector.

Typical wins on Blackwell (`SM120`) GPUs are **2×–10× faster** per layer than unfused PyTorch unpacking.

| Option | Language | Compiler Needed | Best For |
| --- | --- | --- | --- |
| **Triton** (`anvil-quant kernel new`) | Python | None (JIT compiles straight to SM120 PTX/CUBIN) | Fastest path to write, test, and tune fused kernels |
| **Rust CubeCL** (`crates/cuda-lab`) | Rust | Optional (`cubecl-cpu` / `cubecl-cuda`) | Portable Rust GPU kernels sharing logic with `anvil-quant` |
| **CUDA C++** (BVT kernels) | C++ / `.cu` | `nvcc` | Maximum hand-tuned control for production megakernels |

### Self-Service Kernel Workflow

```bash
# List built-in SM120 kernels (INT4 symmetric & Blackwell NVFP4 E2M1)
anvil-quant kernel list

# Scaffold a new heavily commented custom kernel file
anvil-quant kernel new --name my_int4 --kind int4-gemv --output ./my_int4.py

# Compile on GPU, check accuracy (SQNR), and benchmark fused vs. unfused PyTorch
anvil-quant kernel verify --kernel ./my_int4.py --n 4096 --k 4096 --device cuda --gpu-index 1
```

Tuning knobs inside every starter kernel:

- `BLOCK_N`: number of output rows handled per GPU thread block (try `8`, `16`, `32`).
- `BLOCK_K`: input elements loaded per loop step (try `32`, `64`, `128`).
- `num_warps`: threads per block in groups of 32 (try `2`, `4`, `8`).

## 2. Why Speculative Drafters Matter

Normally, an LLM produces **one token per full forward pass** over all weights. A **speculative drafter** (such as Eagle, MTP, or SoloSpec) breaks that bottleneck **with zero quality loss**:

1. A tiny draft head (~1–5% of model size, sharing the target's frozen `embed_tokens` and `lm_head`) guesses `K` upcoming tokens cheaply.
2. The full target model checks **all `K` guessed tokens in one parallel forward pass**.
3. Matching guesses are accepted immediately, plus 1 verified bonus token from the target model.

Because the target model verifies every token, greedy output is **100% mathematically identical** (`lossless_exact_match: true`).

- **Acceptance rate (`%`):** fraction of guessed tokens the target agreed with.
- **Mean tokens per verify step:** average tokens produced per expensive target forward pass (higher = faster decode; `1.0` means no speedup, `2.5` means `60%` fewer target passes).

### Self-Service Drafter & Verification Workflow

```bash
# Train a compact residual draft head and run live lossless acceptance testing
anvil-quant train-drafter \
  --model ./models/base \
  --output ./models/drafter \
  --steps 100 --draft-k 4 \
  --device cuda --gpu-index 1

# Dequantize any exported format and run a real forward-pass KLD/SQNR check
anvil-quant verify-export \
  --teacher ./models/base \
  --exported ./out/nvfp4 \
  --target nvfp4 \
  --device cuda --gpu-index 1

# List or sync pinned upstream toolchains (BVT, SoloSpec)
anvil-quant deps list
anvil-quant deps sync
```
