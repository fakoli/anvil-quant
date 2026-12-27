# Quantization Field Guide

Pinch-ready offline guide for shrinking a checkpoint to fit your VRAM budget, checking real quality (especially code, JSON, and reasoning), and repairing broken quants without an LLM.

## 5-Minute Pinch Workflow

```bash
# 1. Fail-closed hardware + PCIe/AER preflight & header-only KV/TP planner
anvil-quant preflight --seconds 5
anvil-quant plan ./models/base --vram-gib 16 --target-bpw 4.0

# 2. Or launch the interactive offline Studio cockpit (adds two-column plain-English confirmation)
anvil-quant studio --model ./models/base

# 3. Run the closed loop: inspect -> calibrate -> DP allocate -> quantize -> eval -> auto-heal
anvil-quant auto \
  --input ./models/base \
  --output ./models/out-fit16 \
  --fit-vram 16 \
  --context 32768 \
  --method hadamard \
  --format packed \
  --heal \
  --device auto \
  --gpu-index 0

# 4. Audit calibration hygiene (ShareAlike + 13-gram decontam), run zero-floor dual KLD, or +0 B heal
anvil-quant calib audit --input ./calib.jsonl --sealed-eval ./sealed.jsonl
anvil-quant eval --teacher ./models/base --student ./models/out-fit16 --zero-floor --gpu-index 1
anvil-quant heal --teacher ./models/base --student ./models/out-fit16 --gpu-index 1
anvil-quant train-qad --teacher ./models/base --student ./models/base --output ./models/out-qad --on-policy --gpu-index 1

# 4. Read the plain-English Tradeoff Scorecard
anvil-quant compare --explain ./models/out-fit16/eval-report.json

# 5. Spot-check real answers side by side against the teacher
anvil-quant chat --model ./models/out-fit16 --compare-teacher ./models/base --prompt "Write a JSON tool call for search." --device auto --gpu-index 0
```

## Method Selection Cheat Table

Pick the cheapest method that passes your target quality floor:

| Method (`--method`) | Best Bit Range | What It Does | When to Pick It |
| --- | --- | --- | --- |
| `rtn` | 6–8 bit | Symmetric round-to-nearest using max-abs scale | Fast baseline check or 8-bit near-lossless runs |
| `clip` | 4–6 bit | Searches MSE-optimal clipping threshold per group | Slightly sharper than `rtn` with zero runtime overhead |
| `hadamard` (default) | 3–4 bit | Randomized blockwise Walsh-Hadamard rotation (`D × H`) + MSE clipping | Default for 3–4 bit code/JSON models with weight outliers |
| `hadamard-asym` | 2.5–3.5 bit | Walsh-Hadamard rotation + asymmetric `[0, 2^b-1]` MSE clipping | Better dynamic range on skewed layers below 3.5 bpw |
| `gptq` | 3–4 bit | Blockwise Hessian error-feedback rounding + asymmetric MSE clipping | When activation statistics exist and you want PTQ accuracy at low bits |
| `train-qad` (command) | 2–3.5 bit | PyTorch STE fake-quant distillation on teacher logits (`forward`/`reverse`/`jsd` KL) | Recovering a sub-3.5-bit model that repeats or degrades under pure PTQ |

## Pocket Quality Thresholds (`anvil-quant eval` / `compare`)

Never trust average perplexity alone — prose stays fluent long after JSON tool calls and code break. Always check slice KLD and loop status:

| Grade | `mean_kl` | `flip%` (Top-1) | `loop` | Safe Action |
| --- | --- | --- | --- | --- |
| `EXCELLENT` | `< 0.05` | `< 3%` | `false` | Ship candidate to export + `verify-export` |
| `GOOD` | `0.05 – 0.15` | `3% – 8%` | `false` | Acceptable for most coding/chat workloads; check `code_kl` and `json_kl` |
| `CAUTION` | `0.15 – 0.35` | `8% – 15%` | `false` | Run `--bisect-top-k 5`, raise bit budget or heal culprit layers |
| `DEGRADED` | `0.35 – 0.80` | `15% – 25%` | maybe | Do not serve; switch to `hadamard-asym`/`gptq`, promote culprit layers, or run `train-qad` |
| `COLLAPSED` | `> 0.80` | `> 25%` | often `true` | Stop immediately; model is past its bit-width cliff (raise `--min-bits` to `3` or `4` or distill) |

Check these slice metrics first:

- **`code_kl`:** Sensitive to exact syntax, indentation, and symbol names. Spikes here predict subtle bugs.
- **`json_kl`:** Sensitive to braces, quotes, and tool-argument keys. First metric to break under outlier clipping.
- **`reas_kl`:** Tracks multi-step logic; elevated `reas_kl` often shows up as longer thinking traces before truncation.
- **`pros_kl`:** Usually looks best even when the model is broken — never approve a quant on `pros_kl` alone.

## 3-Step Emergency Repair Loop

When `eval` grades `CAUTION`, `DEGRADED`, or `COLLAPSED`:

```bash
# Step 1: Attribute which specific layers hurt KLD most
anvil-quant eval --teacher ./models/base --student ./models/out --bisect-top-k 5 --device auto --gpu-index 0

# Step 2: Re-quantize protecting the top culprit substrings in BF16/FP16
anvil-quant quantize --input ./models/base --output ./models/out-healed --bits 4 --method hadamard \
  --extra-keep model.layers.2.self_attn.o_proj --extra-keep model.layers.11.mlp.down_proj

# Step 3: If sub-4-bit still loops or shows mean_kl > 0.35, run short QAD recovery
anvil-quant train-qad --teacher ./models/base --student ./models/base --output ./models/out-qad \
  --bits 3 --steps 40 --kl-mode forward --device auto --gpu-index 0
```

Measured reference (`SmolLM2-135M`, 3-bit, `40` steps on one GPU in `6.94s`): per-token KL dropped from `2.15283` to `1.21462` (`-43.6%`), perplexity improved from `120.96` to `53.47` (`2.3×`), and the repetition loop cleared (`YES -> no`).

## Where Existing Community Quants Can Be Improved

When evaluating or rebuilding community quants, look for these six high-leverage wins first:

1. **KV-cache layout and DCP headroom (`DCP=2`, tuned concurrency):** Many published multi-GPU checkpoints ship `DCP=1` or oversized concurrency caps. Re-running `anvil-quant budget` and rebuilding the serving layout with `DCP=2` frequently doubles or quadruples pure-VRAM KV capacity without losing a single bit of weight precision.
2. **Adaptive thinking / answer-room budgets:** Aggressively quantized reasoning models tend to spend 2×–4× extra tokens in `<think>` loops and hit output ceilings mid-answer. Verify `reas_kl` and enforce enough answer room for final visible output before assuming the model "got dumber."
3. **Selective protection of outlier layers (`o_proj`, `down_proj`, `lm_head`, `embed_tokens`):** Uniform bit assignment spends the same bits on flat FFN tensors and extreme-kurtosis attention/output projections. Running `--bisect-top-k` + `--extra-keep` (or convex DP `allocate`) keeps fragile layers crisp for a tiny VRAM cost.
4. **`+0 B` row-scale healing (`--heal`):** After quantization, re-fitting FP32 row/group scales to minimize reconstruction error recovers SQNR and KLD without growing the checkpoint by a single byte (`anvil-quant export --target fitq2 --heal`).
5. **Targeted QAD on sub-3.2 bpw releases:** Pure PTQ hits a steep quality cliff around 3 bits. Adding even a short per-token KL distillation pass (`train-qad` locally on small models, or `job qad` packet for `8× H100` on large models) restores coherent tool calls and eliminates loops.
6. **Pre-serve verification and checksums:** Community repositories occasionally ship truncated multi-part archives, mispacked scales, or broken dequant math. Always run `inspect-safetensors` / `inspect-basalt`, `verify-export`, and `stage apply` (`SHA256SUMS`) before promoting a checkpoint.

## Fast Failure Lookup

- **OOM before calibration finishes:** Run `anvil-quant gpu doctor` to ensure you picked the free GPU (`--gpu-index`), or fall back to `--device cpu` for small models.
- **Model repeats the same token forever:** Check `loop` in `eval-report.json`. Raise `--min-bits` from `2` to `3`/`4`, enable `--method hadamard-asym`, or run `train-qad`.
- **High overall SQNR (`> 25 dB`) yet broken JSON:** A single outlier projection is likely clipped. Run `--bisect-top-k 5` and inspect `json_kl`.
