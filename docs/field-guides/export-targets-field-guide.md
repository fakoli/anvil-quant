# Export Targets Field Guide

Pinch-ready offline reference for choosing among all **10 `anvil-quant export` targets**, verifying exported artifacts live against the teacher, and staging checksummed files safely.

## 10-Target Decision Matrix

All `anvil-quant export` calls are **dry-run by default**; pass `--execute` to run the export.

| Target (`--target`) | Mode | Primary Serving Engines | Measured `verify-export` Baseline (`SmolLM2-135M`) | Pick This When |
| --- | --- | --- | --- | --- |
| `gguf` | Native pure-Python v3 (`Q8_0`), or `--external` | `llama.cpp`, desktop/CPU/Metal runtimes | `44.84 dB` SQNR · `0.00335` KL · `96.87%` top-1 | Maximum portability and near-lossless CPU/hybrid inference |
| `fp8` | Native pure-Python | vLLM, SGLang, TensorRT-LLM | `32.15 dB` SQNR · `0.0141` KL · `91.60%` top-1 | Fast 8-bit serving with minimal quality loss on Ada/Hopper/Blackwell |
| `nvfp4` | Native pure-Python | Blackwell engines supporting FP4 | `21.02 dB` SQNR · `0.1921` KL · `75.78%` top-1 | Peak Blackwell 4-bit memory density and throughput |
| `awq` | Native pure-Python | vLLM, SGLang, AutoAWQ consumers | `21.07 dB` SQNR · `0.2891` KL · `74.22%` top-1 | Classic 4-bit activation-aware ecosystem compatibility |
| `gptq` | Native pure-Python | vLLM, SGLang, ExLlama/GPTQ loaders | `19.50 dB` SQNR · `0.3425` KL · `69.66%` top-1 | Legacy 4-bit serving stacks expecting GPTQ pack format |
| `compressed-tensors` | Native adapter | vLLM, SGLang (`compressed-tensors` loader) | Supported by `verify-export` | Standard Hugging Face config-driven quantized serving |
| `flare` | External (`ignition` CLI) | HyperFlare TP1/TP2 serving | External runtime required | High-density workstation TP2 deployments with `DCP` KV sharding |
| `flare-rebuild` | External (`ignition` CLI) | HyperFlare signed deployment rebuilds | External runtime required | Repacking an existing FLARE model with a new `deployment` / `DCP` layout |
| `basalt` | External (Basalt checkout) | Basalt single-file engine (`v0.11.0+`) | Header-checked via `inspect` | Fast single-file `.basalt` packs with native `NVFP4`/`MXFP4`/`MXFP8` + `DFlash 2` |
| `fitq2` | External adapter (`--target-bpw`, `--heal`) | FITQ 2.0 consumers | External runtime required | Testing ultra-low-bit (`~3 bpw`) exports with `+0 B` FP32 row-scale healing |

> Note: Native `SmolLM2-135M` baselines above are live dequant + forward-pass checks from `anvil-quant verify-export` on one GPU. Small 135M models amplify 4-bit KL relative to 7B–500B+ models — use the relative **ordering** (`GGUF Q8_0 > FP8 > NVFP4/AWQ > GPTQ`) and always verify your actual target model before serving.

## Exact Pinch Commands

```bash
# Native pure-Python exports (dry-run first, then add --execute)
anvil-quant export --target gguf --source ./models/base --output ./out/model-q8_0.gguf --execute
anvil-quant export --target fp8 --source ./models/base --output ./out/model-fp8 --execute
anvil-quant export --target nvfp4 --source ./models/base --output ./out/model-nvfp4 --execute
anvil-quant export --target awq --source ./models/base --output ./out/model-awq --execute
anvil-quant export --target gptq --source ./models/base --output ./out/model-gptq --execute

# Engine-specific external exports (render command safely with dry-run first)
anvil-quant export --target flare --recipe ./profiles/examples/tp2-dcp2-540b-bvt3.toml --source ./models/base --output ./out/flare-dir --gpus 0,1
anvil-quant export --target flare-rebuild --source ./models/flare-dir --output ./out/flare-dcp2 --deployment gb202-tp2-dcp2 --gpus 0,1
anvil-quant export --target basalt --source ./models/base --output ./out/model.basalt --basalt-repo /path/to/basalt --workers 16
anvil-quant export --target fitq2 --source ./models/base --output ./out/model-fitq2 --target-bpw 3 --heal
```

## Mandatory Post-Export Gate (`verify-export` + `stage`)

Never ship an exported artifact without verifying **both** numeric fidelity and file integrity:

```bash
# 1. Inspect headers without loading huge payloads
anvil-quant inspect-safetensors ./out/model-fp8
anvil-quant inspect-basalt ./out/model.basalt

# 2. Dequantize the exported file and check real SQNR + forward-pass KLD against the teacher
anvil-quant verify-export \
  --teacher ./models/base \
  --exported ./out/model-fp8 \
  --target fp8 \
  --device cuda \
  --gpu-index 0

# 3. Preview (in-memory --auto-hash), execute staging, verify faults, and Ed25519 sign
anvil-quant stage plan --source ./out/model-fp8 --index ./existing-models --auto-hash
anvil-quant stage apply --source ./out/model-fp8 --dest ./staged/model-fp8 --index ./existing-models --auto-hash
anvil-quant verify-export --teacher ./models/base --exported ./out/model-fp8 --target fp8 --plant-fault
anvil-quant sign sign --dir ./staged/model-fp8 --publisher my-lab --priv-key /path/to/ed25519.key
```

## How Existing Community Exports Can Be Improved

1. **Add `SHA256SUMS` and header checks:** Before moving multi-hundred-GiB shards over LAN/NAS, `stage apply` deduplicates shared blobs via hardlinks and records exact SHA-256 manifests; `inspect-basalt` immediately catches truncated single-file archives (`truncated: true`).
2. **Rebuild `DCP` layouts instead of accepting default `DCP=1`:** With `flare-rebuild`, you can tune KV sharding across TP ranks without re-running expensive PTQ/QAD weight training.
3. **Prefer `GGUF Q8_0` or `FP8` over naive 4-bit when VRAM allows:** On small/medium models, jumping from `4-bit` (`~21 dB` SQNR) to `FP8` (`32.15 dB`) or `Q8_0` (`44.84 dB`) cuts KLD by more than `10×`.
4. **Always run `verify-export` after any packing script change:** Scale-shape transposes and off-by-one zero points silently produce valid-looking files with garbage logits. Live dequant + forward-pass KLD catches them in seconds.
