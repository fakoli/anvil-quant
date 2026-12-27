# Quantization & Serving Formats: FLARE vs. Basalt vs. FITQ 2.0

This guide compares the primary quantization and serving formats you will encounter in the local-inference ecosystem so you know where to spend your time.

## At a Glance

| Name | What It Actually Is | Typical Bit-Widths | Strengths | Tradeoffs | Best For |
| --- | --- | --- | --- | --- | --- |
| **FLARE** (HyperFlare / Ignition) | Rust-based local serving format & runtime (`model.safetensors`, `.locations`, cubins, CUDA graphs) | `MXFP8`, `NVFP4`, `BVT3` (`~2.2–2.6 bpw` MoE) | Purpose-built for Blackwell workstations, `TP × DCP` KV sharding, MTP speculative decoding, vision towers, and zero-Python serving | Requires Ignition/HyperFlare to build and run signed runtime cores | **Your primary high-throughput all-in-VRAM serving stack** on Blackwell GPUs |
| **Basalt** | MIT-licensed C++/CUDA local inference engine & single-file `.basalt` container format hard-locked to NVIDIA Blackwell (`sm_120` / `sm_121`) | Native Blackwell `NVFP4` (4-bit FP) converted from BF16 `safetensors`, plus speculative/MTP drafting (e.g., DFlash) | 3-tier MoE memory tiering (attention, KV cache, and hot experts in VRAM; cold MoE experts in system RAM; SSD n-gram/retrieval lookup), dual OpenAI + Anthropic local APIs, open MIT runtime | Blackwell-only (`sm_120`/`sm_121`); single-file `.basalt` packs require Basalt's converter/runtime rather than standard vLLM/HyperFlare; primarily `NVFP4` rather than sub-3-bit trellis/BVT | **Larger-than-VRAM MoE models** on single-GPU or RAM-rich Blackwell workstations (VRAM + host RAM tiering) |
| **FITQ 2.0** | Open-source trellis weight format (*Fewest-Instruction Trellis Quantization*) in `safetensors` + `fitq_manifest.json` | `0.5–6.0 bpw` + `8-bit` | Lookup-free direct-to-INT8 decoding, 128-wide rotation, multi-backend (`CUDA sm_120`, `ROCm`, `Metal`), strong sub-3-bit quality | Standard vLLM / `transformers` cannot load it natively yet; requires a FITQ loader/engine | Worth **tracking & benchmarking** as an open cross-vendor low-bit format |
| **Compressed-Tensors** (`pack-quantized`) | Standard `config.json` + int-packed `safetensors` format | `4-bit` / `8-bit` (groupwise) | Supported natively by **vLLM** and **SGLang** out of the box | Less aggressive than trellis/BVT formats at `2.4 bpw` | Broad GPU serving portability (`anvil-quant export --target compressed-tensors`) |
| **GGUF** | Single-file weight container from `llama.cpp` | `Q2_K`–`Q8_0` | Runs everywhere (CPU, Metal, CUDA, Vulkan, Ollama, LM Studio) | Slower than tensor-core native FP4/MXFP8 runtimes on multi-GPU Blackwell | CPU/Apple Silicon/mixed offload (`anvil-quant export --target gguf`) |

## Practical Recommendation

1. **Keep serving all-in-VRAM production models on FLARE** when you want maximum Blackwell throughput, multi-GPU `TP × DCP` KV capacity, ultra-low-bit `2.4–2.6 bpw` MoEs, MTP draft acceleration, and vision support (`anvil-quant export --target flare`).
2. **Test and keep Basalt on your radar** for `NVFP4` MoE models that benefit from hot/cold VRAM-to-RAM expert tiering, SSD n-gram lookup, single-GPU Blackwell deployments, and built-in OpenAI + Anthropic API endpoints.
3. **Watch FITQ 2.0** as the most interesting emerging open-source cross-vendor alternative: because it uses `safetensors`, 128-wide rotation, and lookup-free INT8 decode on `SM120`, ROCm, and Metal, it fills a real gap between `GGUF` and Blackwell-specific runtimes like `FLARE` and `Basalt`.
4. **Export `compressed-tensors` or `GGUF`** whenever you need a checkpoint to load immediately in vLLM, SGLang, or `llama.cpp`.

## How `anvil-quant` Fits In

Inspect `.basalt` packs offline without loading weights, discover archived `.basalt` repos, or render conversion commands:

```bash
anvil-quant inspect-basalt ./models/model.basalt
anvil-quant models list --search basalt
anvil-quant export --target fp8 --source ./models/base --output ./out/fp8 --execute
anvil-quant export --target nvfp4 --source ./models/base --output ./out/nvfp4 --execute
anvil-quant export --target awq --source ./models/base --output ./out/awq --execute
anvil-quant export --target gptq --source ./models/base --output ./out/gptq --execute
anvil-quant export --target gguf --source ./models/base --output ./out/model.gguf --execute
anvil-quant export --target fitq2 --source ./models/base --output ./out/fitq2 --target-bpw 3.0 --heal
anvil-quant export --target flare-rebuild --recipe ./profiles/examples/tp2-dcp2-540b-bvt3.toml --source ./core --output ./out/core
anvil-quant export --target basalt --source ./models/base --output ./out/model.basalt --basalt-repo ./basalt
```

Use `anvil-quant explain <term>` offline for quick refreshers:

```bash
anvil-quant explain flare
anvil-quant explain basalt
anvil-quant explain fitq2
anvil-quant explain gptq
anvil-quant explain compressed-tensors
```
