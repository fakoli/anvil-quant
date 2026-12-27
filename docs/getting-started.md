# Getting Started with Anvil Quant

If you know servers, VRAM budgets, and performance debugging—and you are learning model quantization hands-on—start here. Every workflow in `anvil-quant` works completely offline on local `.safetensors` checkpoints with no cloud calls and no GPU required for the default CPU loop.

## 1. Fastest Path: One Command (`anvil-quant auto`)

If you just want to compress a local model and read a plain-English scorecard showing **what you gained vs. what you gave up**, start with three short commands:

```bash
# 1. Check which GPU is free (never touches busy GPUs)
anvil-quant gpu doctor

# 2. Inspect -> calibrate -> allocate per-layer bits -> quantize -> evaluate -> scorecard
#    Uses --method hadamard by default (outlier-spreading rotation + MSE clipping).
#    Note: --target-bpw is average bits/weight across the WHOLE model
#    (includes unquantized embeddings/norms/scales; 4-bit weights on small models are ~6-7 BPW).
anvil-quant auto \
  --input ./models/base \
  --output ./models/mixed-65 \
  --target-bpw 6.50 \
  --method hadamard \
  --device auto \
  --gpu-index 0

# 3. Compare runs side by side with plain-English scorecards and sample outputs
anvil-quant compare --explain ./models/mixed-65/eval-report.json
```

If you prefer a step-by-step guided menu or want to look up any term offline, run:

```bash
# Launch the interactive offline wizard (adds explanations and prints runnable commands)
anvil-quant wizard

# Jump straight to one topic or preview without running anything
anvil-quant wizard --step budget --dry-run
anvil-quant wizard --step quantize --dry-run

# Look up any quantization term in plain English
anvil-quant explain target-bpw
anvil-quant explain kl-divergence
anvil-quant explain kurtosis
anvil-quant explain --list
anvil-quant explain --search vram
```

Use `anvil-quant explain <term>` whenever a report or guide shows an unfamiliar metric. Pass `--json` if you want machine-readable definitions.

## 2. How the Offline Closed Loop Works

Quantization works best as a tight measure-and-fix loop rather than a blind guess at bit-width:

```mermaid
flowchart LR
    A["Inspect\n(headers & budget)"] --> B["Quantize\n(fake-quant / packed)"]
    B --> C["Eval & Bisect\n(KLD, PPL, loops, top-K)"]
    C --> D["Targeted Fix\n(--extra-keep layers)"]
    D --> E["Compare\n(grade & next step)"]
    E -->|"Still degraded"| D
    E -->|"EXCELLENT / GOOD"| F["Export or Pack\n(packed shards / recipe)"]
```

- **Inspect** confirms tensor shapes, dtypes, and whether your target hardware has enough VRAM and KV headroom before you spend time quantizing.
- **Quantize** compresses weights to `2..=8` bits per group while leaving sensitive layers (`embed`, `lm_head`, `norm`, `router`, `wte`, `wpe`) at full precision.
- **Eval & Bisect** runs the quantized student alongside the unquantized teacher on a small categorized corpus (`code`, `json_tools`, `reasoning`, `prose`), flags repetition loops, and tests restoring the top suspect layers one at a time.
- **Targeted Fix** re-runs quantization with `--extra-keep <layer>` to protect the few high-outlier layers that caused most of the KL damage instead of raising bit-width across the whole model.
- **Compare** lines up every experiment side by side with a quality `grade` and a plain-English `Next step:` recommendation.

## 3. Build `anvil-quant`

The default build is pure CPU with zero CUDA toolkit requirement:

```bash
cargo build --release -p anvil-quant-cli
./target/release/anvil-quant --help
```

Optional GPU and kernel-lab Cargo features are enabled only when you want them:

- `--features cuda-driver` enables `gpu probe` via dynamic `libcuda.so.1` loading (no `nvcc` required, 0 VRAM allocated).
- `--features cubecl-cpu` enables `--backend cubecl-cpu` to test `#[cube]` quantization kernels on CPU.
- `--features cubecl-cuda` enables `--backend cubecl-cuda` for GPU quantization kernels.

## 4. Walk Through Your First Offline Experiment

Assume you have a local reference model checkpoint at `./models/base` and Python 3.12 with `torch`, `transformers`, and `safetensors` installed.

### Step A: Inspect Checkpoints and Check Your VRAM Budget

`inspect-safetensors` reads only file headers—it never loads tensor payloads into RAM:

```bash
./target/release/anvil-quant inspect-safetensors ./models/base
```

Check whether a target deployment fits on your GPUs with enough KV-cache headroom:

```bash
# Example: 543.6B model at 2.42 bpw across 2 GPUs (95.6 GiB each) with DCP=2 KV sharding
./target/release/anvil-quant budget \
  --params-b 543.6 \
  --bpw 2.42 \
  --tp 2 \
  --dcp 2 \
  --vram-gib 95.6 \
  --mtp-gib 3.0 \
  --vision-gib 1.5 \
  --kv-bytes-per-tok 1700 \
  --overhead-gib 4.0
```

Validate a full TOML recipe against hardware and ISA rules:

```bash
./target/release/anvil-quant recipe validate profiles/examples/tp2-dcp2-540b-bvt3.toml
```

### Step B: Quantize a Safe Baseline (`8-bit` and `4-bit`)

Start with `--format fake-quant` so PyTorch and `transformers` can load the output directory immediately for evaluation. When you are ready to measure actual disk/weight compression, run again with `--format packed`.

```bash
# Near-lossless sanity check
./target/release/anvil-quant quantize \
  --input ./models/base \
  --output ./models/q8_g64 \
  --bits 8 \
  --group-size 64 \
  --format fake-quant \
  --backend cpu

# Standard 4-bit candidate
./target/release/anvil-quant quantize \
  --input ./models/base \
  --output ./models/q4_g64 \
  --bits 4 \
  --group-size 64 \
  --format fake-quant \
  --backend cpu
```

Each output directory contains a `quant-report.json` with effective packed `bpw`, overall `SQNR`, `worst_sqnr_layers`, and `top_outlier_layers` (sorted by kurtosis and crest factor).

### Step C: Push Lower (`3-bit`) and Measure Category-Sliced KLD

Test an aggressive 3-bit build to see where quality bends and which layers break first:

```bash
./target/release/anvil-quant quantize \
  --input ./models/base \
  --output ./models/q3_g64 \
  --bits 3 \
  --group-size 64 \
  --format fake-quant \
  --backend cpu
```

Evaluate each quantized directory against `./models/base`. Use `--device cpu` to hide GPUs if another workload occupies them, or `--device auto` / `--device cuda` when a GPU is free:

```bash
python3 adapters/python/eval_kld.py \
  --teacher ./models/base \
  --student ./models/q8_g64 \
  --corpus profiles/eval/default-corpus.json \
  --device auto \
  --generate-prompt "Write a concise Python function to check if a number is prime." \
  --out ./evals/q8_g64.json

python3 adapters/python/eval_kld.py \
  --teacher ./models/base \
  --student ./models/q4_g64 \
  --corpus profiles/eval/default-corpus.json \
  --device auto \
  --generate-prompt "Write a concise Python function to check if a number is prime." \
  --out ./evals/q4_g64.json

python3 adapters/python/eval_kld.py \
  --teacher ./models/base \
  --student ./models/q3_g64 \
  --corpus profiles/eval/default-corpus.json \
  --device auto \
  --generate-prompt "Write a concise Python function to check if a number is prime." \
  --bisect-top-k 5 \
  --out ./evals/q3_g64.json
```

Passing `--bisect-top-k 5` temporarily restores each of the top 5 suspect tensors from the teacher, measures the exact drop in `mean_kl_divergence`, and writes a ranked `layer_attribution` list into `./evals/q3_g64.json`.

### Step D: Apply a Targeted Fix with `--extra-keep`

Suppose `layer_attribution` flags `model.layers.0.self_attn.o_proj.weight` as responsible for a large share of KLD error while using well under 1% of model parameters. Keep just that tensor unquantized and re-evaluate:

```bash
./target/release/anvil-quant quantize \
  --input ./models/base \
  --output ./models/q3_g64_targeted \
  --bits 3 \
  --group-size 64 \
  --format fake-quant \
  --backend cpu \
  --extra-keep model.layers.0.self_attn.o_proj.weight

python3 adapters/python/eval_kld.py \
  --teacher ./models/base \
  --student ./models/q3_g64_targeted \
  --corpus profiles/eval/default-corpus.json \
  --device auto \
  --generate-prompt "Write a concise Python function to check if a number is prime." \
  --out ./evals/q3_g64_targeted.json
```

### Step E: Compare All Arms Side by Side

```bash
./target/release/anvil-quant compare \
  ./evals/q8_g64.json \
  ./evals/q4_g64.json \
  ./evals/q3_g64.json \
  ./evals/q3_g64_targeted.json
```

Pass `--json` to feed the comparison table into scripts or CI checks.

### Step F: Produce Bit-Packed Shards When Happy

Once a configuration meets your quality grade, emit compressed bit-packed shards to measure true on-disk size:

```bash
./target/release/anvil-quant quantize \
  --input ./models/base \
  --output ./models/q4_g64_packed \
  --bits 4 \
  --group-size 64 \
  --format packed \
  --backend cpu
```

> Note: `packed` shards store compact integer codes and per-group scales for serving/export pipelines. They do not load directly in standard PyTorch `AutoModelForCausalLM.from_pretrained`; always run `eval_kld.py` against the matching `fake-quant` directory.

## 5. Reading the `compare` Table

Every column in `anvil-quant compare` answers one practical question:

| Column | Plain-English Meaning | What to Look For |
| --- | --- | --- |
| `bpw` | **Effective packed bits per weight**, including unquantized kept layers and per-group scales. | Lower saves more VRAM and bandwidth. Remember kept layers and small `group_size` add overhead above the nominal `--bits`. |
| `sqnr` | **Signal-to-Noise Ratio (dB)** comparing original weights to quantized-dequantized weights. | Higher is cleaner (`~40+ dB` at 8-bit, `~18–22 dB` at 4-bit). Drops sharply before outputs collapse. |
| `mean_kl` | **Average KL divergence** between teacher and student next-token probability distributions across the corpus. | Closer to `0.0` is better. A tiny `mean_kl` (`< 0.05`) means the student mostly agrees with the teacher's probabilities. |
| `p95_kl` | **95th-percentile KL divergence** across tokens (tail damage). | Catches rare catastrophic mistakes that `mean_kl` hides—especially formatting tokens or edge-case syntax. |
| `flip%` | **Top-1 token flip rate (%)**—how often greedy decoding picks a different next token than the teacher. | Low is safer for exact code and JSON. High `flip%` with moderate `mean_kl` can still cause subtle tool-call errors. |
| `ppl` | **Student perplexity** on the evaluation corpus (lower is better; also paired with `ppl_dlt` vs teacher). | Compare against the teacher's perplexity. Massive spikes (10× or 1,000,000×) mean the model is broken. |
| `code_kl` | Mean KL divergence restricted to the **`code`** slice (syntax, indentation, API names). | Sensitive to attention projection errors and low-bit rounding of rare syntax tokens. |
| `json_kl` | Mean KL divergence restricted to the **`json_tools`** slice (brackets, quoted keys, schemas). | If this spikes while prose looks fine, tool calling will fail in production. |
| `reas_kl` | Mean KL divergence restricted to the **`reasoning`** slice (multi-step math/logic). | Tracks whether chained arithmetic and intermediate deductions stay faithful. |
| `pros_kl` | Mean KL divergence restricted to the **`prose`** slice (plain explanatory text). | Usually the most forgiving category—never trust `prose` alone to declare a quant safe. |
| `loop` | **4-gram repetition-loop flag** (`YES` or `no`) from greedy generation (`ratio >= 0.35`). | `YES` means the model got stuck repeating phrases; treat as unusable until fixed even if `ppl` looks tolerable. |
| `grade` | Overall health label computed from the metrics above: `EXCELLENT`, `GOOD`, `CAUTION`, `DEGRADED`, or `COLLAPSED`. | Paired with a plain-English `Next step:` line telling you whether to accept, bisect/protect outlier layers, raise bits, or abort. |

## 6. Next Steps

- Watch the narrated 1080p explainers: [`01-how-quantization-works.mp4`](media/01-how-quantization-works.mp4), [`02-using-anvil-quant.mp4`](media/02-using-anvil-quant.mp4), and [`03-fixing-a-broken-quant.mp4`](media/03-fixing-a-broken-quant.mp4).
- Keep the 1-page [`docs/cheat-sheet.md`](cheat-sheet.md) and [`docs/case-studies.md`](case-studies.md) handy.
- Work through the 4 offline interactive notebooks in [`notebooks/README.md`](../notebooks/README.md).
- Trace one tensor through the Rust, CubeCL, and Python code in [`docs/code-walkthrough.md`](code-walkthrough.md).
- Look up concepts as you go with [`docs/glossary.md`](glossary.md) or `anvil-quant explain <term>`.
- Follow a structured hands-on learning path in [`docs/curriculum.md`](curriculum.md).
- Diagnose broken runs fast with [`docs/troubleshooting-playbook.md`](troubleshooting-playbook.md).
- Keep exact flags and adapter options handy in [`docs/cli-reference.md`](cli-reference.md).
