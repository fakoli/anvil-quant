# Anvil Quant Curriculum

Six self-paced, fully offline modules teaching ML quantization, serving memory math, quality evaluation, and SM120 GPU engineering — written for Linux, Docker, GPU, and distributed-systems engineers.

No internet access is required. Every lab runs against local tools inside this repository (`anvil-quant` and `adapters/python/eval_kld.py`).

## Course Roadmap

```mermaid
flowchart LR
    M1["1. Memory Math<br/>Weights, KV & DCP"] --> M2["2. Inside Quantization<br/>Groups, Scales & Packing"]
    M2 --> M3["3. Outlier Protection<br/>Kurtosis & Keep Rules"]
    M3 --> M4["4. Quality Evaluation<br/>KLD, Flips & Bisection"]
    M4 --> M5["5. Beyond Naive RTN<br/>Hessian, Trellis & QAD"]
    M5 --> M6["6. Rust + CUDA (SM120)<br/>mma.sync, cudarc & CubeCL"]
```

You can also step through the interactive workflow anytime:

```bash
anvil-quant wizard --dry-run
anvil-quant explain --list
```

---

## Module 1 — Memory Math: Weights, KV Cache, DCP Sharding, and Concurrency

### Why Models OOM Even When "Weights Fit"

Treat a GPU serving node like a router line card with a hard RAM ceiling: **VRAM is fixed**. Every byte inside `vram_gib_per_gpu` has to cover three buckets at the same time:

1. **Sharded model weights** (`core_weights_gib + mtp_gib + vision_gib`, divided by `tp`).
2. **Runtime overhead** (CUDA contexts, activation scratch buffers, NCCL rings, CUDA graph captures — typically `4–8 GiB/GPU`).
3. **KV cache headroom** (everything left over for active prompts and concurrent requests).

Here is the exact deterministic math implemented in `anvil-quant budget`:

- `core_weights_gib = (params_b × 1e9 × bpw / 8) / 1024³`
- `weights_gib_total = core_weights_gib + mtp_gib + vision_gib`
- `weights_gib_per_gpu = weights_gib_total / tp`
- `kv_headroom_gib_per_gpu = vram_gib_per_gpu - weights_gib_per_gpu - runtime_overhead_gib`
- `estimated_kv_tokens = floor((kv_headroom_gib_per_gpu × 1024³ × dcp) / kv_bytes_per_token)`

Notice the critical multiplier on the last line: **`dcp`** (Decode Context Parallelism).

### TP vs. DCP: Stop Paying for Replicated KV Cache

Think of Tensor Parallelism (`tp`) as RAID-0 striping model weights across GPUs. With `tp = 2`, weight memory per GPU drops in half.

However, with **`dcp = 1`** (the default for replicated KV caches such as MLA latent caches), **every GPU stores the full KV cache copy** for all active sequences. Setting **`dcp = 2`** (up to `tp`) turns that replicated cache into a partitioned cache cluster across both GPUs — keeping weights identical while **doubling usable KV tokens**.

| Scenario (2× 95.6 GiB GPUs, 4.0 GiB overhead) | `bpw` | `tp` / `dcp` | Weights/GPU | KV Headroom/GPU | Usable KV Tokens | Status |
| --- | ---: | :---: | ---: | ---: | ---: | --- |
| 543.6B MoE-MLA at `bf16` | `16.00` | `2 / 2` | `508.52 GiB` | `-416.92 GiB` | `0` | Infeasible (OOM) |
| 543.6B MoE-MLA at `4.0 bpw` | `4.00` | `2 / 2` | `128.82 GiB` | `-37.22 GiB` | `0` | Infeasible (OOM) |
| 543.6B MoE-MLA (`bvt3`, `dcp=1`) | `2.42` | `2 / 1` | `78.82 GiB` | `12.78 GiB` | `8,070,195` (`8.07M`) | Feasible (replicated KV) |
| 543.6B MoE-MLA (`bvt3`, `dcp=2`) | `2.42` | `2 / 2` | `78.82 GiB` | `12.78 GiB` | `16,140,390` (`16.14M`) | Feasible (**2× KV**) |
| 95.0B MoE-Vision (`mxfp4`, `dcp=1`) | `4.50` | `2 / 1` | `26.78 GiB` | `64.82 GiB` | `16,991,184` (`16.99M`) | Feasible (replicated KV) |
| 95.0B MoE-Vision (`mxfp4`, `dcp=2`) | `4.50` | `2 / 2` | `26.78 GiB` | `64.82 GiB` | `33,982,368` (`33.98M`) | Feasible (**2× KV**) |

### Turning KV Tokens into Real Concurrency

Divide `estimated_kv_tokens` by your expected active context per request (and leave safety headroom for bursty prompts). For the `543.6B` `bvt3` example (`16.14M` tokens) at `32` concurrent sessions, each session averages up to `~504K` tokens of theoretical KV capacity before preemption or host offload. At `95.0B` `mxfp4`, you have huge headroom (`33.98M` tokens) for massive batch sizes or long-context coding sessions.

> **Systems rule of thumb:** Don't forget auxiliary modules (`--mtp-gib` for speculative Multi-Token Prediction heads and `--vision-gib` for image encoders). A model that looks `2 GiB` safe on paper often fails startup when MTP, vision weights, and CUDA graph buffers load together.

### Hands-On Offline Lab

```bash
# 1. Validate both example recipes offline
anvil-quant recipe validate profiles/examples/tp2-dcp2-540b-bvt3.toml --json
anvil-quant recipe validate profiles/examples/tp2-dcp2-95b-mxfp4.toml --json

# 2. Compare DCP=1 (replicated KV) vs DCP=2 (sharded KV) directly
anvil-quant budget --params-b 543.6 --bpw 2.42 --tp 2 --dcp 1 --vram-gib 95.6 --mtp-gib 3.0 --vision-gib 1.5 --kv-bytes-per-tok 1700 --overhead-gib 4.0 --json
anvil-quant budget --params-b 543.6 --bpw 2.42 --tp 2 --dcp 2 --vram-gib 95.6 --mtp-gib 3.0 --vision-gib 1.5 --kv-bytes-per-tok 1700 --overhead-gib 4.0 --json

# 3. Verify what happens at 4.0 bpw (intentionally infeasible)
anvil-quant budget --params-b 543.6 --bpw 4.0 --tp 2 --dcp 2 --vram-gib 95.6 --mtp-gib 3.0 --vision-gib 1.5 --kv-bytes-per-tok 1700 --overhead-gib 4.0 --json

# 4. Walk through the interactive budget step in dry-run mode
anvil-quant wizard --step budget --dry-run
```

### Check Your Understanding

<details>
<summary>1. Why does raising <code>dcp</code> from 1 to 2 double KV token capacity without changing <code>weights_gib_per_gpu</code>?</summary>

`tp` already shards the model weights across the GPUs (`weights_gib_total / tp`), so changing `dcp` does not move any weight bytes. When `dcp = 1`, each rank keeps a full replica of the KV cache entries; when `dcp = 2`, each token's KV entry is split evenly across the 2 ranks, doubling how many tokens fit inside the exact same `kv_headroom_gib_per_gpu`.
</details>

<details>
<summary>2. Why can <code>anvil-quant budget</code> report <code>feasible: false</code> if <code>kv_bytes_per_tok</code> is small?</summary>

Feasibility checks `kv_headroom_gib_per_gpu = vram_gib_per_gpu - weights_gib_per_gpu - runtime_overhead_gib > 0`. Even if each token's KV entry is tiny, you still have zero KV headroom when model weights plus runtime overhead exceed per-GPU VRAM.
</details>

<details>
<summary>3. If your checkpoint is labeled "4-bit", why should you budget with <code>bpw = 4.3–4.6</code> instead of <code>4.0</code>?</summary>

Effective `bpw` includes per-group scales, zero/metadata overhead, and unquantized sensitive tensors kept at 16 bits (`embed_tokens`, `lm_head`, norms, routers). Budgeting with raw nominal bits systematically underestimates real VRAM usage.
</details>

---

## Module 2 — Inside Quantization: Groups, Scales, Fake-Quant, and Bit-Packing

### What Symmetric Groupwise Quantization Actually Does

A `bf16` weight consumes 16 bits (`2 bytes`) to store a floating-point number with 8 exponent bits and 7 mantissa bits. Symmetric `b`-bit integer quantization maps numbers into evenly spaced integer ticks between `-qmax` and `+qmax`, where:

- `qmax = 2^(bits - 1) - 1`
- `4-bit`: `qmax = 7` (levels `-7..+7`, plus shifted unsigned code `0..14`)
- `3-bit`: `qmax = 3` (levels `-3..+3`, shifted `0..6`)
- `2-bit`: `qmax = 1` (levels `-1..+1`, shifted `0..2`)
- `8-bit`: `qmax = 127` (levels `-127..+127`, shifted `0..254`)

Instead of picking **one** scale for an entire multi-million-element matrix, we slice the flattened tensor into fixed-size chunks called **groups** (`group_size`, commonly `32`, `64`, or `128`):

```mermaid
flowchart LR
    W["Float weights<br/>chunk of 64 elements"] --> M["Find group peak<br/>max_abs = max(|x|)"]
    M --> S["Compute scale<br/>scale = max_abs / qmax"]
    S --> Q["Round & clamp<br/>q = clamp(round(x / scale), -qmax, qmax)"]
    Q --> FQ["Fake-Quant<br/>write q * scale as bf16/fp16"]
    Q --> PK["Packed<br/>pack (q + qmax) bits + scales"]
```

Systems analogy: think of `group_size` like chunk size in block compression.

- **Smaller groups (`32`):** Better outlier isolation — one weird spike only degrades 31 neighbors — at higher scale-header overhead.
- **Balanced groups (`64`):** The default sweet spot for 4-bit experimentation.
- **Larger groups (`128+`):** Lower metadata overhead, but a single spike drags down more normal weights in the same chunk.

| Bit-width | `qmax` | Scale bits/weight (`group_size=64`, FP32 scale) | Approx. quantized payload + scale `bpw` | Typical use |
| ---: | ---: | ---: | ---: | --- |
| `8-bit` | `127` | `0.50` | `8.50 bpw` | Near-lossless baseline |
| `4-bit` | `7` | `0.50` | `4.50 bpw` | Everyday workstation compression |
| `3-bit` | `3` | `0.50` | `3.50 bpw` | Aggressive; sensitive to outliers |
| `2-bit` | `1` | `0.50` | `2.50 bpw` | Extreme; needs Hessian/trellis/QAD |

*(With FP16/BF16 scales instead of FP32 scales, scale overhead halves from `0.50` to `0.25 bpw` at `group_size = 64`.)*

### Fake-Quant vs. Packed: Why Both Modes Exist

When iterating on quality, you don't want to write a custom CUDA dequant-matmul kernel just to check whether `group_size = 64` beats `group_size = 128`. That is why `anvil-quant quantize` supports two explicit output formats:

| Format flag | What gets written to `.safetensors` | Disk/VRAM size | Primary purpose |
| --- | --- | --- | --- |
| `--format fake-quant` | Reconstructed `q * scale` values cast back to original float dtype (`bf16`/`fp16`) | Same as original checkpoint | Fast quality evaluation with standard Hugging Face Transformers (`eval_kld.py`) |
| `--format packed` | Tightly bit-packed unsigned codes (`q + qmax`) + separate scale tensors | Actually shrinks to low-bit size | Verifying real compression ratio (`effective_packed_bpw`) and artifact packaging |

### Zero-Copy Inspection and SHA-256 Deduplicated Staging

Before reading gigabytes of tensor payloads into RAM, always inspect `.safetensors` headers only (`inspect-safetensors` reads just the JSON header prefix). When archiving multiple quantization candidates side by side, `stage plan` hashes shards with SHA-256 and plans hardlinks for identical unchanged shards (such as tokenizers, configs, or unmodified layers) instead of duplicating terabytes on disk.

### Hands-On Offline Lab

```bash
# 1. Benchmark synthetic groupwise quantization across bit-widths and group sizes
anvil-quant kernel bench --size 65536 --bits 8 --group-size 64 --json
anvil-quant kernel bench --size 65536 --bits 4 --group-size 64 --json
anvil-quant kernel bench --size 65536 --bits 3 --group-size 64 --json
anvil-quant kernel bench --size 65536 --bits 4 --group-size 32 --json

# 2. If you have a local checkpoint directory (./base), inspect its header without loading weights
anvil-quant inspect-safetensors ./base --json

# 3. Quantize in fake-quant vs packed mode (CPU backend, deterministic)
anvil-quant quantize --input ./base --output ./q4-fq --bits 4 --group-size 64 --format fake-quant --backend cpu --json
anvil-quant quantize --input ./base --output ./q4-pk --bits 4 --group-size 64 --format packed --backend cpu --json

# 4. Plan SHA-256 deduplicated staging across candidate directories
anvil-quant stage plan --source ./q4-pk --index ./base --json
```

### Check Your Understanding

<details>
<summary>1. Why does <code>fake-quant</code> output stay just as large on disk as the original <code>bf16</code> checkpoint?</summary>

`fake-quant` simulates the rounding loss (`q * scale`) and stores the reconstructed numbers back as standard 16-bit floats so off-the-shelf PyTorch/Transformers loaders can evaluate exact quantization damage without custom low-bit matmul kernels.
</details>

<details>
<summary>2. How does <code>group_size = 32</code> compare to <code>group_size = 128</code> in quality and metadata overhead?</summary>

`group_size = 32` isolates outlier spikes across fewer neighboring weights (higher SQNR / better fidelity) but requires 4× as many stored scales per tensor, increasing effective `bpw`.
</details>

<details>
<summary>3. If you lower <code>bits</code> from 4 to 3 on the synthetic kernel benchmark, what roughly happens to SQNR?</summary>

Each lost bit reduces symmetric dynamic resolution by roughly a factor of 2, which costs about `6 dB` of SQNR on uniform/well-behaved signals.
</details>

---

## Module 3 — Why Certain Layers Break: Outliers, Kurtosis, and Protection Rules

### The Outlier Tax

Suppose a group of 64 weights contains 63 ordinary values sitting in `[-0.08, +0.08]` and **one** huge outlier spike of `4.0`. Under symmetric 4-bit quantization (`qmax = 7`):

- `scale = 4.0 / 7 ≈ 0.571`
- Quantization step size is `0.571`
- Every ordinary value in `[-0.08, +0.08]` rounds straight to **`0`**!

One tail spike wiped out 63 useful weights in the same group. That is why uniform RTN looks surprisingly fine on smooth Gaussian layers and collapses on heavy-tailed layers.

Two statistics emitted per tensor in `quant-report.json` catch these troublemakers instantly:

- **`crest_factor = max(|x|) / rms(x)`** — how many RMS units tall the single largest spike is (peak-to-average ratio).
- **`kurtosis`** — fourth standardized moment measuring heavy tails (excess kurtosis near `0` means a clean bell curve; high positive numbers mean extreme outlier spikes).

### Which Layers Should Stay Unquantized?

Think of a neural network like an HTTP/gRPC gateway stack: compressing bulk static assets is cheap, but corrupting routing tables, auth headers, or framing lengths breaks everything downstream.

| Tensor pattern | Default in `anvil-quant`? | Why it matters |
| --- | :---: | --- |
| `embed` / `wte` / `wpe` | Yes (kept) | Token/position lookup tables; rounding errors corrupt input semantics before layer 0 even starts. |
| `lm_head` | Yes (kept) | Final projection to the full vocabulary logits; tiny distortion shifts every next-token probability globally. |
| `norm` | Yes (kept) | 1D LayerNorm / RMSNorm scaling vectors — tiny parameter count (`< 0.1%`), massive amplification across hidden states. |
| `router` | Yes (kept) | MoE gating switchboard — flipping small router logits sends tokens to the completely wrong expert network. |
| `o_proj` / `v_proj` / `down_proj` | Opt-in (`--extra-keep`) | High-leverage output projections where accumulated outlier channels amplify across residual streams. Protect selectively after profiling/bisection. |

### The Classic Footgun: Why Bare `"gate"` Breaks SwiGLU Models

> **Warning:** Never add bare `"gate"` to your keep patterns!

In modern MoE architectures, the MoE expert router is sometimes named `...mlp.gate.weight` — *and* every SwiGLU MLP block contains a giant matrix named **`gate_proj.weight`**. Matching bare `"gate"` as a substring accidentally exempts `gate_proj` across every layer and expert, which can keep a massive fraction of the entire model unquantized and blow straight past your VRAM budget.

That is why `anvil-quant` uses `["embed", "lm_head", "norm", "router", "wte", "wpe"]` by default and omits bare `"gate"`. When you need to protect a specific fragile layer discovered during diagnosis, pass an exact path fragment with `--extra-keep` (for example, `--extra-keep layers.14.self_attn.o_proj`).

### Hands-On Offline Lab

```bash
# 1. Look up the exact protection rule and outlier metrics
anvil-quant explain keep_patterns
anvil-quant explain kurtosis
anvil-quant explain crest_factor

# 2. Quantize with default keep patterns and inspect top_outlier_layers + recommended_overrides in quant-report.json
anvil-quant quantize --input ./base --output ./q3-baseline --bits 3 --group-size 64 --format fake-quant --backend cpu --json

# 3. Re-run protecting one fragile layer explicitly (never bare "gate")
anvil-quant quantize --input ./base --output ./q3-protect-oproj --bits 3 --group-size 64 --format fake-quant --backend cpu --extra-keep layers.14.self_attn.o_proj --json
```

### Check Your Understanding

<details>
<summary>1. Why does one outlier of <code>4.0</code> ruin a group of 64 weights whose other 63 values lie in <code>[-0.08, +0.08]</code>?</summary>

Symmetric quantization computes `scale = max(|group|) / qmax`. At 4 bits (`qmax = 7`), the scale becomes `4.0 / 7 ≈ 0.571`, so all values smaller than half a step (`~0.285`) collapse to zero.
</details>

<details>
<summary>2. Why does <code>anvil-quant</code> intentionally omit bare <code>"gate"</code> from <code>DEFAULT_KEEP_PATTERNS</code>?</summary>

Substring matching on `"gate"` catches every SwiGLU MLP projection named `gate_proj`, which makes up a huge share of total parameters. Keeping all `gate_proj` tensors unquantized silently ruins the target `bpw` and VRAM budget.
</details>

<details>
<summary>3. If a tensor has a huge <code>crest_factor</code> in <code>quant-report.json</code>, should you immediately keep it unquantized?</summary>

Treat high `crest_factor` and `kurtosis` as **suspects**, not a final verdict. Confirm whether restoring that specific layer actually recovers end-to-end KLD using layer bisection (Module 4) before spending permanent VRAM on it.
</details>

---

## Module 4 — Measuring Quality Without Guessing: KLD, Flips, Slicing, and Bisection

### Why Perplexity Alone Lies to You

Perplexity (`exp(cross_entropy)`) gives one coarse average score over a text passage. A quantized model can look almost identical on aggregate perplexity while silently breaking JSON tool schemas, dropping rare code punctuation, or drifting into repetition loops.

Instead, `adapters/python/eval_kld.py` measures **five complementary signals** against the frozen reference teacher model:

| Metric | What it measures | Why it matters |
| --- | --- | --- |
| **Mean KLD (`KL(teacher \|\| student)`)** | Full-vocabulary distribution drift from teacher | Strongly correlated (`~0.96–0.97`) with top-1 token flip rate; far more sensitive than perplexity alone. |
| **Top-1 / Top-5 flip rate** | How often greedy #1 (or top-5) token choices change | Directly predicts broken syntax, wrong tool argument names, and subtle logic divergence. |
| **Category slices** | Separate scores for `code`, `json_tools`, `reasoning`, `prose` | Exposes targeted regressions masked by averaging prose with structured outputs. |
| **4-gram repetition ratio** | Repeated 4-token spans during `--generate-prompt` | Catches stuck repetition loops early on aggressive 2–3 bit runs. |
| **Layer bisection (`--bisect-top-k`)** | KLD delta when restoring one suspect layer to teacher | Pinpoints the exact single layer causing disproportionate damage. |

### Worked Example: One `0.25%` Layer Moves the Needle

Suppose you run a 3-bit (`q3`) RTN quantization baseline and measure catastrophic degradation against the teacher. Instead of blindly bumping the entire model from `3` bits to `4` bits (+33% weight VRAM!), you pass `--bisect-top-k 5` to `eval_kld.py`, which temporarily restores each suspect layer one at a time back to teacher weights and measures KLD recovery:

| Experiment | Extra VRAM cost | Mean KLD (lower is better) | Perplexity (lower is better) | Change vs. baseline |
| --- | ---: | ---: | ---: | --- |
| `q3` baseline (default keep patterns) | `0.00%` | `2.519` | `183.5` | Baseline |
| `q3` + protect **one** `o_proj` layer (`--extra-keep`) | **`+0.25%`** | **`2.398`** | **`164.3`** | **`-0.121 KLD` (`-4.8%`), `-19.2 PPL` (`-10.5%`)** |

Restoring **one quarter of one percent** of the model recovered `19.2` perplexity points and `0.121` KLD — proving why targeted attribution beats blanket bit-width increases every time.

*(Note: when running `eval_kld.py` on small/local checks, teacher probabilities are cached once per category before bisection begins, so testing `--bisect-top-k 5` avoids re-running the teacher forward pass five times.)*

### Hands-On Offline Lab

```bash
# 1. Run category-sliced KLD evaluation + greedy repetition check + top-5 layer bisection
python3 adapters/python/eval_kld.py \
  --teacher ./base \
  --student ./q3-baseline \
  --corpus profiles/eval/default-corpus.json \
  --device auto \
  --dtype auto \
  --max-tokens-per-category 192 \
  --generate-prompt "Write a concise checklist for checking GPU VRAM headroom before loading a model:" \
  --max-new-tokens 64 \
  --bisect-top-k 5 \
  --out ./q3-baseline-eval.json

# 2. Run the same evaluation after protecting the top attributed layer
python3 adapters/python/eval_kld.py \
  --teacher ./base \
  --student ./q3-protect-oproj \
  --corpus profiles/eval/default-corpus.json \
  --device auto \
  --dtype auto \
  --max-tokens-per-category 192 \
  --generate-prompt "Write a concise checklist for checking GPU VRAM headroom before loading a model:" \
  --max-new-tokens 64 \
  --bisect-top-k 5 \
  --out ./q3-protect-eval.json

# 3. Compare both reports side by side
anvil-quant compare ./q3-baseline-eval.json ./q3-protect-eval.json

# 4. Inspect the guided diagnose & compare workflow steps
anvil-quant wizard --step diagnose --dry-run
anvil-quant wizard --step compare --dry-run
```

### Check Your Understanding

<details>
<summary>1. Why does KLD catch quantization regressions earlier than perplexity alone?</summary>

KLD compares the *entire* next-token probability distribution between teacher and student at every position (`~0.96–0.97` correlation with top-1 flip rate). A student can assign slightly shifted probabilities that barely move average perplexity while dramatically increasing the chance of flipping critical tokens in code or JSON.
</details>

<details>
<summary>2. Why does <code>profiles/eval/default-corpus.json</code> slice evaluation into <code>code</code>, <code>json_tools</code>, <code>reasoning</code>, and <code>prose</code>?</summary>

A single blended score lets forgiving English prose hide serious regressions in structured JSON schemas, exact syntax, or multi-step arithmetic reasoning.
</details>

<details>
<summary>3. Why did protecting a single <code>0.25%</code> <code>o_proj</code> layer drop PPL from <code>183.5</code> to <code>164.3</code> in the worked example?</summary>

Attention output projections (`o_proj`) feed directly into the residual stream where amplified outlier errors compound across every downstream layer. Isolating and keeping that one fragile projection eliminates disproportionate downstream distribution drift at almost zero VRAM cost.
</details>

---

## Module 5 — Beyond Naive RTN: Hessians, DP Bit Allocation, Trellis/BVT, and QAD

### Why Naive RTN Hits a Wall Below 4 Bits

Round-to-nearest (`RTN`) treats every weight as equally important. Below 4 bits, errors compound rapidly because:

1. Some input channels are almost always zero, while others carry huge active features.
2. Uniformly spaced scalar ticks waste levels on rare tails instead of matching the dense center of weights.
3. Uncompensated rounding errors add constructively down long residual streams.

Here is the escalation ladder from cheapest/fastest to highest quality at extreme compression:

```mermaid
flowchart LR
    L1["1. RTN + Keep Rules<br/>(Minutes, CPU/GPU)<br/>Fast baseline & bisection"] --> L2["2. Hessian PTQ (H = X^T X)<br/>(Hours, 1–2 GPUs)<br/>Error compensation"]
    L2 --> L3["3. DP Bit Allocation +<br/>Hadamard + Trellis/BVT<br/>(Hours–1 day, 2× 96 GiB)"]
    L3 --> L4["4. Cloud QAD / OPD<br/>(Multi-node / 8× H100)<br/>Teacher-student distillation"]
```

### Key Techniques Explained Simply

- **Hessian (`H = X^T X`):** Built by running a small calibration set through each layer and capturing its input activations `X`. Directions with large diagonal/curvature entries amplify weight errors strongly; GPTQ/EXL3-style algorithms adjust neighboring unquantized weights in the same row to cancel out the rounding error along high-curvature directions.
- **Hadamard rotation:** Multiplying weights (and inversely activations) by an orthogonal Hadamard matrix smears giant single-coordinate spikes across all coordinates so the tensor looks nearly Gaussian before rounding — cutting outlier damage without changing the exact dot product.
- **DP Bit Allocation:** Solves a constrained optimization problem (like packing servers into a strict power budget): assign higher bits to fragile layers and lower bits to forgiving layers so total KLD is minimized while hitting an exact target average `bpw`.
- **Trellis / BVT / EXL3 codebooks:** Instead of rounding each weight independently to a scalar integer, encode overlapping sequences of weights along a state-machine trellis (or block vector table). This unlocks fractional `bpw` targets (`~2.4–3.5 bpw`) with dramatically better fidelity than scalar RTN.
- **QAD / OPD (Quantization-Aware / On-Policy Distillation):** When static PTQ still drifts below 3 bits, unfreeze the student and train it to match the frozen teacher's logits (`QAD`) — or match the teacher on the student's *own* generated continuations (`OPD`) to eliminate multi-step drift and repetition loops.

### Hardware Reality Check: What Fits Where?

| Hardware tier | Practical techniques | Practical model ceilings |
| --- | --- | --- |
| **Workstation `2× 96 GiB` (e.g., SM120)** | RTN, kurtosis/KLD profiling, layer bisection, Hessian PTQ, Hadamard + Trellis/BVT encoding, mid-size serving | ~95B at `mxfp4`/`~4.5 bpw`, ~540B MoE serving at `~2.42 bpw` with `dcp=2` |
| **Cloud `8× H100` (640 GiB HBM3)** | Full-scale calibration, fast QAD/OPD distillation runs with frozen teacher + trainable quantized student + optimizer states | Large MoE QAD/OPD distillation with explicit USD budget caps and verified manifests |

Anvil Quant keeps dry-run Python adapter manifests in `adapters/python/` (`bvt_ptq_job.py`, `ignition_export.py`, `qad_cloud_packet.py`) — they emit reproducible JSON job specs and SHA-256 verification steps by default without executing external commands unless you explicitly opt in (`--execute`).

### Hands-On Offline Lab

```bash
# 1. Generate a dry-run PTQ/Hessian job manifest (no external execution)
python3 adapters/python/bvt_ptq_job.py --help

# 2. Generate a dry-run 8x H100 QAD/OPD cloud packet manifest (no spend, no execution)
python3 adapters/python/qad_cloud_packet.py --help

# 3. Review recipe configs for BVT (543.6B) vs MXFP4 (95B)
anvil-quant recipe validate profiles/examples/tp2-dcp2-540b-bvt3.toml --json
anvil-quant recipe validate profiles/examples/tp2-dcp2-95b-mxfp4.toml --json

# 4. Look up theory entries offline
anvil-quant explain hessian
anvil-quant explain dp_bit_allocation
anvil-quant explain trellis
anvil-quant explain qad
```

### Check Your Understanding

<details>
<summary>1. What physical problem does <code>H = X^T X</code> solve that pure weight-magnitude RTN ignores?</summary>

RTN only looks at weight values (`W`). The Hessian (`H = X^T X`) captures which **input activation channels** are actually active and large, revealing which weight rounding errors will cause massive downstream output distortion.
</details>

<details>
<summary>2. Why does a random Hadamard rotation help before 2–4 bit quantization without changing the model's exact math?</summary>

A Hadamard transform is orthogonal, so rotating both weights and activations preserves their dot product exactly while spreading extreme single-channel spikes evenly across all coordinates so group scales stay tight.
</details>

<details>
<summary>3. Why do QAD/OPD runs for massive MoE checkpoints normally move to cloud <code>8× H100</code> nodes rather than running on <code>2× 96 GiB</code> workstations?</summary>

Distillation must hold the quantized student, optimizer states, gradients, activations, and teacher supervision simultaneously — far exceeding the `192 GiB` VRAM ceiling of a dual-workstation box even when inference serving fits comfortably.
</details>

---

## Module 6 — Rust + CUDA for Systems Engineers (SM120 Edition)

### GPU Execution Mental Model (No ML Background Needed)

Think of a GPU like a massive fleet of tiny lockstep worker threads sitting behind ultra-fast local scratchpad RAM:

| CPU / Linux concept | GPU / CUDA concept | What to remember |
| --- | --- | --- |
| Host RAM (`malloc`, DDR5) | Device VRAM (HBM / GDDR7) | Copies across PCIe are slow; batch transfers and keep hot tensors resident on the device. |
| Thread pool | Grid of thread blocks (cubes) | Work launches asynchronously in 1D/2D/3D grids (`CubeCount × CubeDim`). |
| SIMD lane width (AVX-512) | **Warp** (32 threads in lockstep, SIMT) | All 32 threads execute one instruction together; divergent `if/else` branches serialize execution. |
| L1 scratchpad you manage manually | **Shared memory** (per block) | Fast on-chip SRAM shared across threads in a block — crucial for tiling matrix ops and fused dequant. |

### The Blackwell ISA Trap: SM120 (`mma.sync`) vs. SM100 (`tcgen05`)

Not all "Blackwell" GPUs expose the same tensor-core instruction set:

- **Datacenter Blackwell (`SM100` / `SM103`):** Introduces 5th-gen asynchronous `tcgen05` tensor-core instructions backed by dedicated Tensor Memory (TMEM).
- **Workstation Blackwell (`SM120`):** Uses warp-synchronous **`mma.sync`** tensor-core instructions — it **does not** support `tcgen05`.

`anvil-quant` enforces this hardware guard in two places so you fail fast instead of hitting runtime illegal-instruction crashes:

1. `recipe::validate_recipe` rejects `target_arch = "sm120_workstation"` paired with `isa_preference = "tcgen05"`, and resolves `auto` → `mma_sync`.
2. `cuda_lab::classify_compute_capability(major, minor)` maps `major == 12` → `Sm120MmaSync` and `major == 10` → `Sm100Tcgen05`.

### How `cudarc` and `CubeCL` Plug Into `QuantBackend`

Rather than locking the CLI to one vendor toolchain or breaking builds on laptops without `nvcc`, `anvil-quant` separates orchestration from compute behind one tiny Rust trait (`QuantBackend` in `crates/quant-core/src/quantize.rs`):

```mermaid
flowchart LR
    CLI["anvil-quant quantize<br/>--backend cpu|cubecl-cpu|cubecl-cuda"] --> Trait["QuantBackend trait<br/>(quantize_groupwise)"]
    Trait --> CPU["CpuRayonBackend<br/>(default, portable)"]
    Trait --> CCPU["CubeClCpuBackend<br/>(--features cubecl-cpu)"]
    Trait --> CCUDA["CubeClCudaBackend<br/>(--features cubecl-cuda)"]
```

- **`cudarc` (`--features cuda-driver`):** Dynamically loads `libcuda.so.1` via `dlopen` at runtime to probe attached GPUs (name, compute capability, VRAM, SM count, shared memory per block, ISA class) — **zero host `nvcc` required**.
- **`CubeCL` (`#[cube]` kernels):** One Rust kernel (`symmetric_qdq_groupwise` in `crates/cuda-lab/src/cube_kernels.rs`) compiles cleanly to CPU SIMD under `cubecl-cpu` for deterministic offline unit tests, and to CUDA PTX under `cubecl-cuda` for GPU execution.

Because the shard loader, kurtosis/crest profiler, bit-packer, and JSON reporter all sit *above* `QuantBackend`, swapping backends never changes report schemas or protection rules.

### Hands-On Offline Lab

```bash
# 1. Run default CPU-only workspace tests (works with zero GPU/CUDA installed)
cargo test --workspace

# 2. Check the CubeCL CPU backend tests (compiles #[cube] kernels to CPU SIMD)
cargo test -p anvil-quant-cuda-lab --features cubecl-cpu

# 3. Type-check the CubeCL CUDA backend (works even without host nvcc)
cargo check -p anvil-quant-cuda-lab --features cubecl-cuda

# 4. On a CUDA host, probe live GPU compute capability and ISA classification
cargo run -p anvil-quant-cli --features cuda-driver -- gpu probe --json

# 5. Run the standalone microbenchmark CLI
anvil-quant kernel bench --size 65536 --bits 4 --group-size 64 --json
```

### Check Your Understanding

<details>
<summary>1. Why does <code>anvil-quant recipe validate</code> reject <code>isa_preference = "tcgen05"</code> when <code>target_arch = "sm120_workstation"</code>?</summary>

Workstation Blackwell GPUs (compute capability `SM120`) do not support datacenter-only `tcgen05` instructions (`SM100`/`SM103`). They use warp-synchronous `mma.sync` instructions instead, so `auto` resolves to `mma_sync`.
</details>

<details>
<summary>2. How does <code>anvil-quant gpu probe</code> query NVIDIA hardware without requiring <code>nvcc</code> on the host?</summary>

The optional `cuda-driver` feature uses `cudarc` to load `libcuda.so.1` dynamically at runtime and read device attributes directly from the NVIDIA driver API.
</details>

<details>
<summary>3. What benefit does writing <code>symmetric_qdq_groupwise</code> in <code>CubeCL</code> behind the <code>QuantBackend</code> trait give you?</summary>

The exact same kernel logic compiles and runs deterministic unit tests on CPU (`cubecl-cpu`) and targets CUDA GPUs (`cubecl-cuda`) while sharing the identical `.safetensors` loader, kurtosis profiler, bit-packer, and report schema used by `CpuRayonBackend`.
</details>
