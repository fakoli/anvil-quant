# Anvil Quant Field Guides

Short, offline, zero-LLM pocket guides for a Python or Rust engineer working under time pressure without internet access. Each guide opens with a 60-second workflow, lists exact flags and pass/fail thresholds, and ends with fast triage for common failure modes.

## 60-Second Guide Picker

| Situation Right Now | Open This Guide | First Command |
| --- | --- | --- |
| Need to shrink a model to fit VRAM without breaking code or JSON | [`quantization-field-guide.md`](quantization-field-guide.md) | `anvil-quant auto --input ./base --output ./out --fit-vram 16 --heal` |
| Quantized model loops, drops accuracy, or truncates answers | [`quantization-field-guide.md`](quantization-field-guide.md) | `anvil-quant eval --teacher ./base --student ./out --bisect-top-k 5` |
| 4-bit model still feels slow at decode time, or you want a custom fused kernel | [`kernels-field-guide.md`](kernels-field-guide.md) | `anvil-quant kernel list` |
| Want faster single-stream decode without losing a single greedy token | [`drafters-field-guide.md`](drafters-field-guide.md) | `anvil-quant train-drafter --model ./base --output ./drafter --device auto --gpu-index 0` |
| Need to ship a quantized model to FLARE, Basalt, GGUF, vLLM, or SGLang | [`export-targets-field-guide.md`](export-targets-field-guide.md) | `anvil-quant export --target gguf --source ./base --output ./out.gguf` |

## Where Existing Community Quants Leave Quality & Capacity on the Table

Across real December 2026 workstation evaluations, several repeated gaps appear in published community quants that `anvil-quant` directly addresses or helps you diagnose:

- **Under-provisioned KV layouts (`DCP=1` vs. `DCP=2`):** Many multi-GPU packages ship with `DCP=1` or rigid concurrency defaults, cutting pure-VRAM KV capacity by 2×–4× compared to `DCP=2` with tuned concurrency. See [`quantization-field-guide.md`](quantization-field-guide.md#where-existing-community-quants-can-be-improved).
- **Missing thinking-token guardrails (`answer-room`):** Reasoning models quantized aggressively can burn 2×–4× more hidden thinking tokens before answering, silently hitting output caps. Reserve adaptive answer headroom and verify `reas_kl` alongside `code_kl`.
- **Unprotected outlier projections:** Uniform 3–4 bit rounding crushes high-kurtosis projections (`o_proj`, `down_proj`, `lm_head`, `embed_tokens`). Combining Walsh-Hadamard rotation (`--method hadamard`) with `--bisect-top-k` + `--extra-keep` recovers structured output quality at minimal size cost.
- **Left-on-the-table row-scale accuracy:** Re-optimizing FP32 row/group scales (`--heal` on `fitq2` / MSE clipping) recovers SQNR with `+0 B` extra bytes on disk.
- **Skipping QAD below ~3.2 bpw:** Pure PTQ hits a sharp repetition-loop cliff at 3-bit and below; even a short per-token KL distillation run (`anvil-quant train-qad`) cuts KLD by more than 40% and removes repetition loops.
- **Unverified exported shards:** Uploaded community packages occasionally ship mismatched scales, packing layouts, or truncated archives. Running `inspect-basalt` / `inspect-safetensors`, `verify-export`, and `stage apply` (`SHA256SUMS`) catches corrupt artifacts before serving.
- **Oversized speculative heads:** Unwindowed `MTP-7` drafters eat millions of KV tokens at high concurrency. Pairing `--mtp-local-window` or compact residual heads with `DCP=2` keeps fast single-stream decode without starving long context. See [`drafters-field-guide.md`](drafters-field-guide.md#where-community-drafter-packages-can-be-improved).

## Companion Offline Resources

- [`../command-verification-matrix.md`](../command-verification-matrix.md) — Honest end-to-end verification status for every CLI command (live E2E vs. dry-run).
- [`../cheat-sheet.md`](../cheat-sheet.md) — Single-page symptom → command → threshold table.
- [`../glossary.md`](../glossary.md) — 61-term offline dictionary (also via `anvil-quant explain <term>`).
- [`../../notebooks/README.md`](../../notebooks/README.md) — 5 pre-executed offline Jupyter notebooks with charts and hands-on checks.
