# Speculative Drafters Field Guide

Pinch-ready offline guide for speeding up single-stream decoding with tiny speculative draft heads while keeping **100% lossless greedy output** and managing the KV-cache tradeoff.

## Why Speculative Drafting Works (in 30 Seconds)

Normal autoregressive decode runs the entire giant target model **once per generated token**. Because decode is memory-bandwidth bound, checking 4–8 tokens in parallel costs nearly the same time as checking 1 token.

A **speculative drafter** splits the work:

1. A tiny draft head (often just a few megabytes, e.g., `3.80 MiB` in the built-in `train-drafter` proof) quickly guesses the next `K` candidate tokens.
2. The target model verifies **all `K` tokens in one parallel forward pass**.
3. Matching tokens are accepted immediately; the first mismatch is replaced by the target model's exact token.

Result: **100% token-identical greedy output** (`Lossless check: PASS`) with fewer slow target forward passes whenever the draft acceptance rate is high.

## Expected Speedup Rule of Thumb

With per-token acceptance probability `α` and draft length `K`, expected accepted tokens per target step (before accounting for tiny draft overhead) is:

`E[tokens] = (1 - α^(K+1)) / (1 - α)`

| Acceptance Rate `α` | `K = 2` | `K = 4` | `K = 7` | Typical Workload |
| --- | --- | --- | --- | --- |
| `0.25` | `1.31` | `1.33` | `1.33` | Early under-trained head or very noisy/creative text |
| `0.50` | `1.75` | `1.94` | `1.99` | General English prose |
| `0.70` | `2.19` | `2.77` | `3.14` | Mixed chat and reasoning |
| `0.85` | `2.57` | `3.71` | `4.85` | Repetitive boilerplate, JSON schemas, structured code |

Notice the diminishing returns curve: raising `K` from `4` to `7` barely helps when `α <= 0.50`, but pays off hugely on structured code/JSON when `α >= 0.75`.

## Drafter Families Compared

| Family / Tool | How It Works | Typical Cost | When to Use |
| --- | --- | --- | --- |
| `anvil-quant train-drafter` | Local Eagle/MTP-style residual head trained on target hidden states | Tiny (`~3.8 MiB` on `SmolLM2-135M`); runs on 1 local GPU | Learning, fast local iteration, verifying lossless pipeline end to end |
| `SoloSpec` (`deps sync` + `job drafter`) | Self-drafting LoRA/diffusion speculative adapter pinned via `NVlabs/SoloSpec` | Moderate; avoids separate giant draft model | Large checkpoints where you want an open MIT self-drafting recipe |
| `LocalSpark` Mode B (`GlobalKVTap`) | Reuses target global KV projections directly in a compact `MTP` draft head | Very low VRAM overhead vs. uncompressed `MTP-7` | Workstation multi-GPU serving needing both long KV context and high structured throughput |
| `MTP-7` (uncompressed vs. `BVT v3.2`) | Native multi-token prediction heads predicting up to 7 steps ahead | Highest KV/VRAM cost if unwindowed | Peak `C=1..4` structured/code throughput when VRAM headroom permits |
| `DFlash 2` | Engine-integrated fast draft head (seen in Basalt packs) | Low VRAM overhead | Single-GPU serving engines with native DFlash 2 support |

## 5-Minute Pinch Workflow

```bash
# 1. Inspect or sync pinned upstream drafter toolchains (SoloSpec / bvt)
anvil-quant deps list
anvil-quant deps sync

# 2. Train a compact Eagle/MTP residual head locally and verify 100% lossless greedy output
anvil-quant train-drafter \
  --model ./models/base \
  --output ./models/drafter-out \
  --steps 100 \
  --draft-k 4 \
  --eval-tokens 48 \
  --device cuda \
  --gpu-index 0

# 3. Verify rollback + EOS clipping in float32, or emit hardened cloud packets
anvil-quant train-drafter --model ./models/base --output ./models/drafter-out --verify-rollback --gpu-index 1
anvil-quant packet create --profile localspark --model-repo example/model --budget-usd 50 --out ./packet-localspark
```

Measured reference (`SmolLM2-135M`, `100` steps, `draft_k=4`, single GPU): trained a `3.80 MiB` residual draft head, cut draft KL from `12.10` to `1.67`, hit `20.3%` acceptance (early-stage training baseline), passed `Lossless check: PASS` (100% token-identical greedy output), and wrote `SHA256SUMS OK`.

## When Drafting Helps vs. Hurts

- **Drafting helps most:** Low concurrency (`C=1..4`), code generation, JSON tool calls, diffs, and templated prose (`α` is high and spare GPU compute is idle).
- **Drafting helps least (or hurts):** Very high concurrency (`C=16..32+`) where target compute is already saturated, ultra-creative sampling, or tight VRAM budgets where an unwindowed `MTP` head evicts millions of KV tokens.

## Where Community Drafter Packages Can Be Improved

1. **Bounding `MTP` KV footprint (`--mtp-local-window` / `DCP=2`):** Community `MTP-7` builds often allocate full global context for the draft head even though drafting only needs recent local context. Windowing the draft KV cache preserves millions of target KV tokens.
2. **Compressing draft weights only as far as acceptance allows:** Over-quantizing `MTP` heads saves modest disk space compared to the main trunk, yet drops `α` and reduces real tokens/step. Benchmark **uncompressed stock `MTP-7`** vs. **compressed `BVT v3.2` `MTP-7`** on identical prompts before picking one.
3. **Separating `structured` vs. `prose` speed claims:** Speculative benchmarks on JSON/code can report `3×–4×` higher throughput than open-ended prose. Always record `conv`, `struct`, and `prose` speeds separately alongside concurrency (`C=1`, `C=4`, `C=8`).
4. **Always proving lossless verification:** Any drafter change should assert token-identical greedy output against the base target (`Lossless check: PASS`) before looking at throughput numbers.
