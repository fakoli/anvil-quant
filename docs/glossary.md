# Anvil Quant Glossary

A self-contained, offline reference for systems and infrastructure engineers who know Linux, Docker, GPUs, VRAM, and distributed networking well, and want plain-English definitions of ML quantization, serving, evaluation, and packaging terms.

Every term is also queryable from the CLI:

```bash
anvil-quant explain --list
anvil-quant explain mma_sync
anvil-quant explain --search outlier
anvil-quant wizard --step glossary
```

## Quick A–Z Index

| Letter | Terms |
| --- | --- |
| **B** | [basalt](#basalt) · [bf16](#bf16) · [bpw](#bpw) · [bvt](#bvt) |
| **C** | [codebook](#codebook) · [compressed_tensors](#compressed_tensors) · [concurrency](#concurrency) · [crest_factor](#crest_factor) · [cubecl](#cubecl) · [cudarc](#cudarc) |
| **D** | [dcp](#dcp) · [decode](#decode) · [dp_bit_allocation](#dp_bit_allocation) |
| **E** | [ed25519](#ed25519) · [exl3](#exl3) |
| **F** | [fake_quant](#fake_quant) · [fitq2](#fitq2) · [flare](#flare) · [fp16](#fp16) · [fp8](#fp8) |
| **G** | [gptq](#gptq) · [gqa](#gqa) · [group_size](#group_size) |
| **H** | [hadamard](#hadamard) · [hessian](#hessian) |
| **K** | [keep_patterns](#keep_patterns) · [kld](#kld) · [kurtosis](#kurtosis) · [kv_cache](#kv_cache) |
| **L** | [layer_attribution](#layer_attribution) |
| **M** | [mla](#mla) · [mma_sync](#mma_sync) · [moe](#moe) · [mse](#mse) · [mtp](#mtp) · [mxfp4](#mxfp4) |
| **N** | [nvfp4](#nvfp4) |
| **O** | [opd](#opd) |
| **P** | [packed](#packed) · [perplexity](#perplexity) · [prefill](#prefill) · [ptq](#ptq) |
| **Q** | [qad](#qad) · [qat](#qat) · [quantization](#quantization) |
| **R** | [repetition_loop](#repetition_loop) · [rtn](#rtn) |
| **S** | [scale](#scale) · [sha256sums](#sha256sums) · [sm120](#sm120) · [sqnr](#sqnr) |
| **T** | [tcgen05](#tcgen05) · [top1_flip](#top1_flip) · [tp](#tp) · [trellis](#trellis) |
| **V** | [vram](#vram) |

---

## 1. Quantization & Compression

### `quantization`

- **Plain-English meaning:** Mapping high-precision floating-point model weights (usually 16-bit) onto a smaller set of lower-bit numbers (2 to 8 bits) so the model uses less VRAM and less memory bandwidth per token.
- **Systems analogy:** Re-encoding a raw PCM WAV file as FLAC or Opus — you trade a controlled amount of numeric fidelity for much smaller storage footprint and faster streaming throughput.
- **Rule of thumb:** Cutting bit-width in half roughly doubles how many parameters fit in the same VRAM and often halves memory-bandwidth latency during single-stream token generation, but below 4 bits you need outlier protection and quality checks.
- **Try it:** `anvil-quant explain quantization`

### `bpw`

- **Plain-English meaning:** Bits per weight — the average number of bits stored per model parameter after accounting for quantized payloads, per-group scales, metadata, and unquantized layers kept at 16 bits.
- **Systems analogy:** Effective on-disk bitrate including container headers and uncompressed metadata tracks, not just the raw audio codec target.
- **Rule of thumb:** Always budget with **effective** `bpw` rather than nominal bit-width; a "4-bit" model with group size 64 and protected layers usually lands around `4.25–4.6` `bpw` (not `4.0`).
- **Try it:** `anvil-quant budget --params-b 95.0 --bpw 4.5 --tp 2 --dcp 2 --vram-gib 95.6 --kv-bytes-per-tok 4096 --json`

### `bf16`

- **Plain-English meaning:** Brain Floating Point 16-bit — a 16-bit float with 1 sign bit, 8 exponent bits (same huge dynamic range as FP32), and 7 mantissa bits (coarser precision than FP16).
- **Systems analogy:** Wide-range telemetry logging with coarser rounding steps: it rarely overflows or underflows into `Inf`/`NaN` even on spiky values.
- **Rule of thumb:** Prefer `bf16` as the default reference/teacher dtype on modern GPUs (Ampere, Hopper, Blackwell) and for sensitive unquantized layers; it takes `2 bytes` per parameter (`16 bpw`).
- **Try it:** `python3 adapters/python/eval_kld.py --teacher ./base --student ./q4 --corpus profiles/eval/default-corpus.json --device auto --dtype bfloat16 --max-tokens-per-category 192 --out ./eval.json`

### `fp16`

- **Plain-English meaning:** IEEE 754 half-precision 16-bit float — 1 sign bit, 5 exponent bits (smaller dynamic range than `bf16`), and 10 mantissa bits (finer rounding precision within normal ranges).
- **Systems analogy:** A precision caliper with a shorter ruler: sharper resolution for values near zero, but values above `65504` clip straight to infinity.
- **Rule of thumb:** Fine for older GPUs or bounded weights/scales, but watch for overflow on models trained natively in `bf16` with extreme outlier activations.
- **Try it:** `anvil-quant inspect-safetensors ./model --json`

### `fp8`

- **Plain-English meaning:** 8-bit floating-point format (commonly E4M3 for weights/activations or E5M2 for wider dynamic range gradients), supported natively on Hopper and Blackwell tensor cores.
- **Systems analogy:** Dropping from 16-bit integers to 8-bit floats with hardware SIMD support: half the bandwidth, minimal quality loss on most linear layers.
- **Rule of thumb:** `fp8` (`~8.0–8.5 bpw` with scales) is the low-risk "near-lossless" baseline when you have enough VRAM; reach for 4-bit or sub-4-bit only when the model or KV cache won't fit at 8 bits.
- **Try it:** `anvil-quant explain fp8`

### `mxfp4`

- **Plain-English meaning:** Microscaling FP4 — a standardized 4-bit floating-point format (E2M1) where each block of 32 elements shares a single 8-bit power-of-two exponent scale (E8M0).
- **Systems analogy:** Storing a block of 32 sensor readings as tiny relative offsets paired with one shared bit-shift header — super fast for hardware to unpack in parallel.
- **Rule of thumb:** Because `mxfp4` uses power-of-two block scales, effective overhead is tiny (`~4.25 bpw` before protected layers); it works well around 4–4.5 `bpw` on 2x 96 GiB workstations for mid-to-large models (for example, 95B parameters).
- **Try it:** `anvil-quant recipe validate profiles/examples/tp2-dcp2-95b-mxfp4.toml --json`

### `nvfp4`

- **Plain-English meaning:** NVIDIA's 4-bit floating-point microscaling format (E2M1) designed for Blackwell hardware, typically using smaller block sizes (16 elements) with higher-precision FP8 (E4M3) block scales plus a per-tensor FP32 global scale.
- **Systems analogy:** Fine-grained hierarchical compression — smaller blocks catch local spikes without blowing up the scale for neighboring numbers.
- **Rule of thumb:** Smaller blocks (16 vs 32) and FP8 scales give better dynamic range than `mxfp4` at slightly higher scale overhead (`~4.5+ bpw` effective); verify your serving runtime supports SM120 `nvfp4` kernels before committing.
- **Try it:** `anvil-quant explain nvfp4`

### `group_size`

- **Plain-English meaning:** How many consecutive weights share a single quantization scale factor (commonly `32`, `64`, or `128`).
- **Systems analogy:** Chunk size in block-level deduplication or adaptive compression: smaller chunks isolate rare spikes so they don't degrade the whole stripe, at the cost of storing more chunk headers.
- **Rule of thumb:** `group_size = 64` is a balanced default for 4-bit experiments. Smaller groups (`32`) reduce outlier damage at higher `bpw` overhead; larger groups (`128+`) shrink metadata overhead but let outliers smear more neighboring weights.
- **Try it:** `anvil-quant kernel bench --size 65536 --bits 4 --group-size 64 --json`

### `scale`

- **Plain-English meaning:** The multiplier stored alongside each weight group that maps small integer or low-bit codes back to real floating-point magnitudes (`weight ≈ q * scale`).
- **Systems analogy:** The unit multiplier in a fixed-point wire protocol header (for example, "each tick equals 0.0025 volts").
- **Rule of thumb:** For symmetric quantization, `scale = max(|group|) / qmax`, where `qmax = 2^(bits-1) - 1`. One giant outlier in the group stretches `scale`, making every normal weight in that group snap coarsely toward zero.
- **Try it:** `anvil-quant kernel bench --size 65536 --bits 4 --group-size 64 --json`

### `rtn`

- **Plain-English meaning:** Round-To-Nearest quantization — divide each weight by its group scale and round to the closest allowed discrete value, without looking at calibration data or activation importance.
- **Systems analogy:** Blindly downsampling an image using nearest-neighbor rounding without checking which pixels carry sharp edges.
- **Rule of thumb:** Fast, deterministic, and zero calibration data required — ideal for quick baselines, smoke tests, and outlier profiling (`anvil-quant quantize`). Below 4 bits, RTN degrades rapidly compared to Hessian-aware or codebook methods.
- **Try it:** `anvil-quant quantize --input ./base --output ./q4 --bits 4 --group-size 64 --format fake-quant --backend cpu --json`

### `ptq`

- **Plain-English meaning:** Post-Training Quantization — compressing an already-trained model using zero or a small calibration dataset, without running full gradient-descent retraining across the model.
- **Systems analogy:** Optimizing a compiled binary's layout and lookup tables after build time without re-running the full build pipeline or modifying source code.
- **Rule of thumb:** PTQ runs in minutes to hours on a workstation and is the right starting point for almost every deployment; escalate to QAT/QAD only when PTQ hits an unacceptable quality floor at your target `bpw`.
- **Try it:** `anvil-quant explain ptq`

### `qat`

- **Plain-English meaning:** Quantization-Aware Training — inserting fake-quantization rounding noise into the forward pass during training so the optimizer adjusts weights to tolerate low-bit rounding.
- **Systems analogy:** Testing a service under continuous fault injection during staging so it adapts its retries and timeouts before hitting production constraints.
- **Rule of thumb:** QAT recovers significant accuracy at 2–3 bits, but requires training infrastructure (many GPUs, optimizer states, gradients, and representative data).
- **Try it:** `anvil-quant explain qat`

### `qad`

- **Plain-English meaning:** Quantization-Aware Distillation — training a quantized student model to match the output probability distribution (logits) of a higher-precision frozen teacher model, rather than just ground-truth next-token labels.
- **Systems analogy:** Replaying production traffic against a shadow cluster and tuning the smaller cluster to match the reference cluster's response distribution closely.
- **Rule of thumb:** QAD needs far less data than pretraining because the teacher provides dense per-token supervision across the whole vocabulary. On large models (for example, 540B MoE), QAD belongs on rented cloud `8x H100`-class nodes — not a 2x 96 GiB workstation.
- **Try it:** `anvil-quant explain qad`

### `opd`

- **Plain-English meaning:** On-Policy Distillation — a distillation variant where the quantized student generates its own trajectories/responses and the frozen teacher grades/aligns the student on the states the student actually visits.
- **Systems analogy:** Fixing bugs discovered from real canary rollouts instead of only replaying canned historical unit tests — it stops error compounding along the student's own drift path.
- **Rule of thumb:** Useful after initial PTQ/QAD when the student shows subtle reasoning drift or multi-step repetition loops that don't show up on short static prompts.
- **Try it:** `anvil-quant explain opd`

### `codebook`

- **Plain-English meaning:** A compact lookup table of allowed reconstructed values (scalars or small vectors) so low-bit codes can represent non-uniform or multi-dimensional clusters instead of evenly spaced integers.
- **Systems analogy:** Dictionary compression (like LZ or color palettes in PNG): store short index numbers that point into a richer table of common patterns.
- **Rule of thumb:** Codebooks shine below 4 bits because evenly spaced integer steps waste representational budget on rare tails while starving the dense bell curve near zero.
- **Try it:** `anvil-quant explain codebook`

### `trellis`

- **Plain-English meaning:** A structured state-machine codebook where consecutive weight codes share state bits along a sliding window (like a Viterbi trellis decoder), allowing fractional bits per weight and smooth vector transitions.
- **Systems analogy:** Convolutional coding from digital communications / Wi-Fi PHY — each encoded symbol depends on neighboring state bits, buying higher signal-to-noise ratio per transmitted bit.
- **Rule of thumb:** Trellis quantization (used in EXL3/QTIP-style formats) consistently beats scalar RTN at 2–3.5 `bpw`, at the expense of heavier offline encoding time and specialized fused dequant-GEMM kernels.
- **Try it:** `anvil-quant explain trellis`

### `bvt`

- **Plain-English meaning:** Block-Vector Trellis (or Bit-Vector Trellis) — a low-bit structured quantization approach targeting ~2.0–3.5 `bpw` with block-level vector/trellis encoding and hardware-friendly decoding.
- **Systems analogy:** Fixed-size packed records with intra-block error correction: designed to squeeze massive MoE checkpoints into tight workstation VRAM while staying fast enough to decode inside GPU shared memory/registers.
- **Rule of thumb:** In `anvil-quant`, `quant_method = "bvt"` is the example path for fitting a ~540B MoE model inside 2x 96 GiB GPUs at `~2.42 bpw` with `dcp = 2` KV sharding.
- **Try it:** `anvil-quant recipe validate profiles/examples/tp2-dcp2-540b-bvt3.toml --json`

### `exl3`

- **Plain-English meaning:** ExLlamaV3 quantization format — a modern trellis-coded quantization (TCQ) family combining random Hadamard rotation with vector/trellis codebooks and GPU-fused decoding kernels for sub-4-bit LLM serving.
- **Systems analogy:** A next-generation container codec that bundles preprocessing (rotation), variable-rate bit allocation, and a fast hardware decoder in one package.
- **Rule of thumb:** Expect large quality wins over naive RTN at 2.5–3.5 `bpw`, but verify your target serving engine natively supports the exact checkpoint format and tensor-parallel sharding mode you plan to run.
- **Try it:** `anvil-quant explain exl3`

### `hessian`

- **Plain-English meaning:** Second-order curvature matrix (`H = X^T X`, built from layer input activations `X`) that measures which weight directions change the layer's output the most when perturbed.
- **Systems analogy:** A sensitivity heatmap from load testing: instead of treating every database column as equally critical, it highlights the hot paths where a small error causes a huge downstream spike.
- **Rule of thumb:** Diagonal or full Hessian information lets methods like GPTQ/EXL3 compensate rounding errors on high-sensitivity weights using neighboring weights in the same row, dramatically lowering output error at low bit-widths.
- **Try it:** `anvil-quant explain hessian`

### `dp_bit_allocation`

- **Plain-English meaning:** Dynamic Programming bit allocation — solving a knapsack-like optimization problem to assign different bit-widths (for example, 2, 3, 4, or 6 bits) to different layers so total KLD/error is minimized under a strict average `bpw` budget.
- **Systems analogy:** Tiered storage placement (NVMe vs SATA vs cold archive): put the hottest, most fragile layers on high-precision storage and the forgiving, bulky layers on lower-bit storage within a fixed disk budget.
- **Rule of thumb:** Mixed-precision allocation almost always beats uniform bit-width at the same total VRAM footprint; spend extra bits on fragile attention outputs and early/late layers, not bulk MLP tensors uniformly.
- **Try it:** `anvil-quant explain dp_bit_allocation`

### `hadamard`

- **Plain-English meaning:** Fast orthogonal matrix transform (entries `+1`/`-1`, normalized) applied to weights and activations before quantization to spread giant outlier spikes evenly across all coordinates.
- **Systems analogy:** Load-balancing hash/shuffling across shards: turns a hot-partition spike into flat, predictable traffic so one outlier doesn't blow out an entire group's dynamic range.
- **Rule of thumb:** Because a Hadamard transform is orthogonal, rotating both weights and activations preserves the exact dot product while making the distribution nearly Gaussian — ideal before 2–4 bit quantization.
- **Try it:** `anvil-quant explain hadamard`

### `fake_quant`

- **Plain-English meaning:** Quantize-and-immediately-dequantize mode: weights are rounded through the target bit-width grid and then written back as standard 16-bit floats in `.safetensors`.
- **Systems analogy:** Running a lossy audio codec and exporting back to WAV so any standard audio player can inspect the artifacts without needing the custom decoder plugin yet.
- **Rule of thumb:** File size on disk stays large (`bf16`/`fp16`), which makes `fake_quant` perfect for fast, backend-agnostic quality evaluation (`eval_kld.py`) in standard Hugging Face Transformers before writing fused low-bit packing kernels.
- **Try it:** `anvil-quant quantize --input ./base --output ./q4-fq --bits 4 --group-size 64 --format fake-quant --backend cpu --json`

### `packed`

- **Plain-English meaning:** Bit-packed storage mode: low-bit unsigned quantization codes are tightly packed multiple codes per byte alongside separate scale arrays (`__scales`) so the checkpoint actually shrinks on disk.
- **Systems analogy:** Actually writing the compressed archive instead of a dry-run simulation of what compression would do to the signal.
- **Rule of thumb:** Use `packed` when measuring real storage/effective `bpw` savings or feeding a serving runtime that understands packed tensors; use `fake_quant` when running standard Transformers `eval_kld.py` error checks.
- **Try it:** `anvil-quant quantize --input ./base --output ./q4-pk --bits 4 --group-size 64 --format packed --backend cpu --json`

### `keep_patterns`

- **Plain-English meaning:** Case-insensitive substring rules telling the quantizer which tensor names must stay unquantized at original precision.
- **Systems analogy:** An exclusion list in `tar` or `rsync` — critical config files and headers pass through untouched while bulk data gets compressed.
- **Rule of thumb:** `anvil-quant` defaults to `["embed", "lm_head", "norm", "router", "wte", "wpe"]`. **Never** add bare `"gate"` because SwiGLU MLP layers are named `gate_proj` and account for a huge fraction of model parameters. Use specific substrings via `--extra-keep` (for example, `layers.12.self_attn.o_proj`).
- **Try it:** `anvil-quant quantize --input ./base --output ./q4 --bits 4 --group-size 64 --format fake-quant --backend cpu --extra-keep layers.0.self_attn.o_proj --json`

### `gptq`

- **Plain-English meaning:** A post-training quantization algorithm that uses the input activation Hessian (`X^T X`) so rounding error in early weight columns is compensated by adjusting remaining columns in the same matrix.
- **Systems analogy:** Balancing a checkbook as you round each line item so the running total still lands spot-on.
- **Rule of thumb:** Strong upgrade over naive rounding at 3-bit and below; slower than Hadamard RTN because it needs a calibration pass.
- **Try it:** `anvil-quant quantize --method gptq --help`

---

## 2. GPU Hardware & Serving

### `vram`

- **Plain-English meaning:** High-bandwidth video memory soldered directly onto the GPU package (for example, ~95.6 GiB usable on a 96 GiB workstation card).
- **Systems analogy:** RAM directly on a router's line card — orders of magnitude faster than fetching over PCIe from host DRAM, and a hard capacity ceiling before OOM or catastrophic paging kicks in.
- **Rule of thumb:** Total VRAM per GPU must hold three buckets simultaneously: **sharded model weights + runtime/CUDA overhead + KV cache**. Whatever remains after weights and overhead sets your real context and concurrency limit.
- **Try it:** `anvil-quant gpu probe --json`

### `kv_cache`

- **Plain-English meaning:** Cached Key and Value tensors from previously processed prompt/output tokens so the model doesn't recompute full attention over the entire history on every new token.
- **Systems analogy:** A per-connection stateful TCP/HTTP session buffer in RAM — it makes each incremental turn fast, but grows linearly with context length × concurrent active users.
- **Rule of thumb:** Model weights are a fixed cost; KV cache is your variable capacity bill. Always calculate `kv_headroom_gib_per_gpu` and `estimated_kv_tokens`, not just whether weights "barely fit."
- **Try it:** `anvil-quant budget --params-b 543.6 --bpw 2.42 --tp 2 --dcp 2 --vram-gib 95.6 --kv-bytes-per-tok 1700 --json`

### `tp`

- **Plain-English meaning:** Tensor Parallelism — splitting each individual layer's weight matrices across `tp` GPUs so every GPU computes a slice and synchronizes partial results over NVLink/PCIe via all-reduce.
- **Systems analogy:** RAID-0 striping a single hot database query across multiple nodes so both memory capacity and memory bandwidth scale together — at the cost of tight lockstep network sync per layer.
- **Rule of thumb:** `tp = 2` cuts per-GPU model weight footprint in half (`weights_gib_per_gpu = weights_gib_total / tp`), but **replicates** KV cache unless you also enable `dcp > 1` (or shard attention heads cleanly across ranks).
- **Try it:** `anvil-quant budget --params-b 543.6 --bpw 2.42 --tp 2 --dcp 1 --vram-gib 95.6 --kv-bytes-per-tok 1700 --json`

### `dcp`

- **Plain-English meaning:** Decode Context Parallelism — sharding KV cache entries across `dcp` ranks (up to `tp`) instead of duplicating the exact same KV cache on every tensor-parallel GPU.
- **Systems analogy:** Turning a replicated in-memory session cache on every app server into a partitioned cache cluster (like consistent-hashed Redis shards) so total usable cache capacity multiplies by `dcp`.
- **Rule of thumb:** On `tp = 2`, raising `dcp` from `1` to `2` leaves weight memory untouched and **doubles** usable KV token capacity (for example, `8.07M → 16.14M` tokens in the 543.6B example recipe). Requires `1 <= dcp <= tp`.
- **Try it:** `anvil-quant budget --params-b 543.6 --bpw 2.42 --tp 2 --dcp 2 --vram-gib 95.6 --kv-bytes-per-tok 1700 --json`

### `mla`

- **Plain-English meaning:** Multi-head Latent Attention — an attention design that compresses each token's Key and Value states into a tiny shared latent vector before storing them in the KV cache.
- **Systems analogy:** Sending compact protobuf structs into your session cache instead of huge raw JSON blobs — dramatically smaller bytes-per-token (`~1.7 KB/tok` even on massive models).
- **Rule of thumb:** MLA shrinks KV cache so aggressively that huge models become feasible on workstation VRAM, *provided* you watch for KV replication under `tp > 1` and enable `dcp` when available.
- **Try it:** `anvil-quant recipe validate profiles/examples/tp2-dcp2-540b-bvt3.toml --json`

### `gqa`

- **Plain-English meaning:** Grouped-Query Attention — multiple query heads share a smaller number of Key/Value heads (for example, 32 Q heads sharing 8 KV heads) to cut KV cache size by 4× or more versus classic Multi-Head Attention.
- **Systems analogy:** Connection pooling where many reader threads share a smaller pool of cached backend handles instead of each keeping a private copy.
- **Rule of thumb:** With standard GQA, KV cache can still be sharded across TP ranks when `num_kv_heads >= tp`; verify the exact per-rank `kv_bytes_per_token` before budgeting.
- **Try it:** `anvil-quant explain gqa`

### `moe`

- **Plain-English meaning:** Mixture of Experts — an architecture where each layer contains dozens or hundreds of specialized MLP "experts," and a lightweight `router` picks only a handful (for example, 2–8) per token.
- **Systems analogy:** A microservices switchboard behind a load balancer: total disk/VRAM footprint reflects *all* services deployed, while per-request CPU/compute reflects only the few services routed for that request.
- **Rule of thumb:** MoE models are **VRAM-bound** (every expert must reside in memory) yet **fast to decode** (few active parameters per token). Never quantize the `router` tensors, because tiny routing noise sends tokens to the wrong expert entirely.
- **Try it:** `anvil-quant explain moe`

### `mtp`

- **Plain-English meaning:** Multi-Token Prediction — an auxiliary draft/head module attached to the main model that predicts multiple upcoming tokens per step, enabling speculative decoding speedups.
- **Systems analogy:** HTTP/2 server push or CPU branch prediction — speculate ahead on the next few items and verify them in one cheaper parallel pass.
- **Rule of thumb:** Always budget `mtp_gib` separately (`--mtp-gib`) alongside vision encoders (`--vision-gib`). Forgetting auxiliary modules is a classic reason a "barely fits" recipe OOMs at startup.
- **Try it:** `anvil-quant budget --params-b 543.6 --bpw 2.42 --tp 2 --dcp 2 --vram-gib 95.6 --mtp-gib 3.0 --vision-gib 1.5 --kv-bytes-per-tok 1700 --json`

### `prefill`

- **Plain-English meaning:** The initial prompt-ingestion phase where the server processes all input tokens in parallel and populates the KV cache before emitting the first output token.
- **Systems analogy:** Bulk index/ingest of a batch upload — typically **compute-bound** (saturating tensor core FLOPs) rather than memory-bandwidth bound.
- **Rule of thumb:** Long prompts stress prefill latency (TTFT, time to first token). Heavy software dequantization without fused kernels can bottleneck prefill; measure both prefill and decode speeds.
- **Try it:** `anvil-quant explain prefill`

### `decode`

- **Plain-English meaning:** The autoregressive token-generation phase where the model reads all active weights (plus KV cache) to produce one new token per step, repeating until done.
- **Systems analogy:** Serving small synchronous random reads one after another — typically **memory-bandwidth-bound** at low concurrency because you stream gigabytes of weights for just a few FLOPs per token.
- **Rule of thumb:** Single-stream decode tokens/sec scales almost inversely with active bytes read per token. Lower `bpw` speeds up decode dramatically as long as unpacking overhead stays inside registers/shared memory.
- **Try it:** `anvil-quant explain decode`

### `concurrency`

- **Plain-English meaning:** The number of active inference requests sharing the GPU(s) simultaneously (continuous batching).
- **Systems analogy:** Worker pool concurrency on an API server — batching amortizes the fixed cost of streaming model weights across multiple requests, boosting total aggregate throughput while consuming more KV cache.
- **Rule of thumb:** Your ceiling on `max_concurrency` is usually set by `estimated_kv_tokens / average_active_context_tokens`. Leave headroom below peak so bursts don't trigger preemption or host offload stalls.
- **Try it:** `anvil-quant recipe validate profiles/examples/tp2-dcp2-540b-bvt3.toml --json`

### `sm120`

- **Plain-English meaning:** Compute Capability `12.0` — workstation/desktop Blackwell GPU architecture (distinct from datacenter Blackwell `SM100`/`SM103`).
- **Systems analogy:** Two CPU SKUs from the same marketing generation that expose different SIMD instruction extensions (think AVX-512 missing on a consumer SKU).
- **Rule of thumb:** Workstation Blackwell (`SM120`) uses `mma.sync` tensor instructions and **does not** execute datacenter-only `tcgen05` (`SM100`/`SM103`) instructions. Check `isa_class` in `anvil-quant gpu probe --json`.
- **Try it:** `anvil-quant gpu probe --json`

### `mma_sync`

- **Plain-English meaning:** Warp-synchronous matrix-multiply-accumulate PTX instruction family (`mma.sync.aligned.*`) used by Ampere, Hopper, and workstation Blackwell (`SM120`) tensor cores.
- **Systems analogy:** Well-supported baseline vector/matrix SIMD instructions compiled cleanly across every node in a workstation fleet.
- **Rule of thumb:** In `anvil-quant` recipes, `target_arch = "sm120_workstation"` automatically resolves `isa_preference = "auto"` to `mma_sync`.
- **Try it:** `anvil-quant recipe validate profiles/examples/tp2-dcp2-540b-bvt3.toml --json`

### `tcgen05`

- **Plain-English meaning:** 5th-generation Tensor Core instruction set introduced exclusively on **datacenter** Blackwell GPUs (`SM100`/`SM103`) for asynchronous tensor-memory-backed matrix operations.
- **Systems analogy:** Calling a datacenter-only hardware offload instruction on a workstation chip — it fails at compile/JIT or runtime with illegal-instruction errors.
- **Rule of thumb:** Never request `isa_preference = "tcgen05"` on `sm120_workstation`. `anvil-quant recipe validate` rejects that combination automatically.
- **Try it:** `anvil-quant explain tcgen05`

### `cudarc`

- **Plain-English meaning:** Safe Rust bindings over CUDA driver/runtime APIs (`libcuda.so.1`) that support dynamic loading at runtime without requiring a full `nvcc` compiler toolchain on the host.
- **Systems analogy:** Calling a system shared library via `dlopen` with clean Rust wrappers instead of shipping an entire C++ SDK in your build container.
- **Rule of thumb:** In `anvil-quant`, `cudarc` sits behind the optional `--features cuda-driver` Cargo flag so default builds and CI tests stay CPU-only and green on any machine.
- **Try it:** `anvil-quant explain cudarc`

### `cubecl`

- **Plain-English meaning:** A Rust multi-backend compute kernel framework (`#[cube]`) that compiles one Rust kernel definition into CPU SIMD, CUDA PTX, ROCm, or WebGPU shaders.
- **Systems analogy:** Write-once portable eBPF/WASM-style compute kernels: keep validation, error handling, and profiling identical while swapping `cpu`, `cubecl-cpu`, and `cubecl-cuda` execution backends.
- **Rule of thumb:** Develop and unit-test kernel logic under `--features cubecl-cpu` with deterministic assertions, then run the exact same kernel on NVIDIA GPUs via `--features cubecl-cuda` and the `QuantBackend` trait.
- **Try it:** `anvil-quant explain cubecl`

---

## 3. Evaluation & Debugging

### `kld`

- **Plain-English meaning:** Kullback-Leibler Divergence (`KL(teacher || student)`) — measures how much the quantized student's full next-token probability distribution drifts away from the unquantized teacher's distribution across the entire vocabulary.
- **Systems analogy:** Comparing two load balancer health-weighted routing tables element by element instead of only checking which single backend got picked #1 — catches subtle fragility before traffic flips.
- **Rule of thumb:** `kld = 0.0` means identical distributions. Lower is better, and mean KLD correlates strongly (`~0.96–0.97`) with top-1 token flip rate — making it a far more sensitive canary than raw perplexity alone.
- **Try it:** `python3 adapters/python/eval_kld.py --teacher ./base --student ./q4 --corpus profiles/eval/default-corpus.json --device auto --max-tokens-per-category 192 --out ./q4-eval.json`

### `perplexity`

- **Plain-English meaning:** `exp(cross_entropy_loss)` — the effective branching factor or "surprise" of the model when predicting the next token in evaluation text.
- **Systems analogy:** Cache-miss penalty score: `1.0` means perfect certainty; higher means the model is more confused about what comes next.
- **Rule of thumb:** Useful as a coarse sanity check (huge spikes immediately flag broken quantizations), but it misses subtle probability shifts and category-specific failures (for example, JSON syntax or code) — always pair it with category-sliced `kld` and flip rate.
- **Try it:** `anvil-quant compare ./q4-eval.json`

### `sqnr`

- **Plain-English meaning:** Signal-to-Quantization-Noise Ratio in decibels (`10 * log10(signal_energy / noise_energy)`) — measures how strong the original weight tensor is compared to the rounding error introduced by quantization.
- **Systems analogy:** Classic RF/telecom SNR: every `+6 dB` is roughly equivalent to gaining `1` extra bit of clean precision; higher is cleaner.
- **Rule of thumb:** Weight-level `sqnr_db` quickly flags broken scales or heavy-tailed layers in `quant-report.json`, though a low-SQNR layer isn't automatically the biggest *output* KLD culprit — confirm with layer bisection.
- **Try it:** `anvil-quant kernel bench --size 65536 --bits 4 --group-size 64 --json`

### `mse`

- **Plain-English meaning:** Mean Squared Error — the average of `(original - reconstructed)^2` across elements in a tensor.
- **Systems analogy:** Average squared packet-jitter error: squares penalize large single-element spikes much more heavily than tiny rounding ripples everywhere else.
- **Rule of thumb:** Hard to compare across layers with wildly different weight magnitudes on its own — pair `mse` with scale-invariant `sqnr_db` and `crest_factor`.
- **Try it:** `anvil-quant kernel bench --size 65536 --bits 4 --group-size 64 --json`

### `kurtosis`

- **Plain-English meaning:** A statistical measure of "tailedness" (fourth standardized moment; excess kurtosis is `0` for a clean Gaussian bell curve, positive and large when a tensor has rare extreme spikes).
- **Systems analogy:** p99.99-to-median tail latency ratio: normal systems sit near a mild bell curve; pathological tensors show massive spikes towering above everyday values.
- **Rule of thumb:** Layers with high kurtosis (`>> 3` excess) are prime outlier suspects because one extreme weight stretches its group scale and crushes resolution for ordinary weights in that group.
- **Try it:** `anvil-quant quantize --input ./base --output ./q4 --bits 4 --group-size 64 --format fake-quant --backend cpu --json`

### `crest_factor`

- **Plain-English meaning:** Peak-to-RMS amplitude ratio (`max(|x|) / rms(x)`) — how many standard deviations tall the single biggest spike in a tensor is relative to its typical value.
- **Systems analogy:** Peak burst throughput divided by sustained average throughput — tells you how wildly oversized your static buffer (quantization scale) has to be just to fit one spike.
- **Rule of thumb:** For a uniform or mild Gaussian distribution, crest factor stays small (`~3–5`). Values shooting far higher signal outliers that will crush groupwise RTN fidelity unless rotated, grouped smaller, or protected.
- **Try it:** `anvil-quant quantize --input ./base --output ./q4 --bits 4 --group-size 64 --format fake-quant --backend cpu --json`

### `top1_flip`

- **Plain-English meaning:** The fraction of token positions where the quantized student's #1 greedy prediction differs from the unquantized teacher's #1 prediction.
- **Systems analogy:** Config/route diff rate under shadow-traffic replay — how often the compressed service actually chooses a *different* action than the reference service.
- **Rule of thumb:** Even a few percent of flips can derail exact JSON keys, tool arguments, or syntax tokens; compare `top1_flip` across `code`, `json_tools`, `reasoning`, and `prose` categories instead of relying on one average.
- **Try it:** `python3 adapters/python/eval_kld.py --teacher ./base --student ./q4 --corpus profiles/eval/default-corpus.json --device auto --max-tokens-per-category 192 --out ./q4-eval.json`

### `repetition_loop`

- **Plain-English meaning:** A failure mode where a degraded quantized model gets trapped repeating the exact same phrase or token sequence endlessly during greedy generation.
- **Systems analogy:** A routing loop or stuck retry storm with zero backoff: once state drifts into a tight cycle, every step points right back into the same cycle.
- **Rule of thumb:** `eval_kld.py` tracks 4-gram repetition ratio during `--generate-prompt` checks. Any sharp jump in repetition means the quantization is too aggressive or a critical attention/norm/output layer got damaged.
- **Try it:** `python3 adapters/python/eval_kld.py --teacher ./base --student ./q4 --corpus profiles/eval/default-corpus.json --device auto --generate-prompt "Write a concise checklist for verifying GPU VRAM headroom:" --max-new-tokens 64 --out ./q4-eval.json`

### `layer_attribution`

- **Plain-English meaning:** Temporarily restoring individual suspect layers (one at a time) from the quantized student back to teacher weights and re-measuring KLD to find which specific layers cause the most end-to-end damage.
- **Systems analogy:** `git bisect` or disabling one middleware filter at a time in staging to isolate which single component causes a latency/error spike instead of upgrading the whole cluster.
- **Rule of thumb:** Always bisect before raising global `bpw` — restoring a single `0.25%` `o_proj` or `down_proj` layer can recover a huge chunk of lost KLD and perplexity at negligible VRAM cost.
- **Try it:** `python3 adapters/python/eval_kld.py --teacher ./base --student ./q4 --corpus profiles/eval/default-corpus.json --device auto --bisect-top-k 5 --out ./q4-eval.json`

---

## 4. Integrity & Packaging

### `sha256sums`

- **Plain-English meaning:** A manifest file mapping every shard, config, and report artifact to its SHA-256 cryptographic digest so downloads, copies, and hardlink staging can be verified byte-for-byte.
- **Systems analogy:** Container image layer digests or `sha256sum -c` checks after syncing multi-hundred-gigabyte artifacts over NFS or object storage.
- **Rule of thumb:** Always generate and verify SHA-256 digests before publishing, transferring, or hardlink-deduplicating multi-shard checkpoints (`anvil-quant stage plan` uses SHA-256 to deduplicate identical shards safely).
- **Try it:** `anvil-quant stage plan --source ./q4 --index ./archive-q4 --json`

### `ed25519`

- **Plain-English meaning:** A modern, fast public-key digital signature scheme used to sign release manifests (`SHA256SUMS`) so consumers can cryptographically verify who produced a quantized checkpoint and that it wasn't tampered with.
- **Systems analogy:** SSH host/user signing keys (`ed25519`) applied to model release manifests — small keys, instant verification, zero heavy PKI ceremony required.
- **Rule of thumb:** Never store private signing keys in Git repositories (public or private). Keep private keys in protected local/operator secret storage and verify signatures offline against the pinned public key before deploying a checkpoint.
- **Try it:** `anvil-quant explain ed25519`

---

## 5. Serving & Export Formats

### `flare`

- **Plain-English meaning:** A Rust-based local inference format and runtime optimized for Blackwell workstations, supporting TP/DCP KV sharding, MTP speculative decoding, vision towers, and microscaling formats (`MXFP8`/`NVFP4`/`BVT3`).
- **Systems analogy:** An ahead-of-time compiled binary bundle specifically tuned for your GPU instead of an interpreted script.
- **Rule of thumb:** Best choice when serving large MoE or multimodal models at high concurrency on Blackwell GPUs.
- **Try it:** `anvil-quant export --target flare --help`

### `basalt`

- **Plain-English meaning:** An MIT-licensed C++/CUDA local inference engine and single-file `.basalt` container format hard-locked to NVIDIA Blackwell (`sm_120`/`sm_121`), using native `NVFP4` weights, 3-tier MoE memory tiering (VRAM hot experts, system RAM cold experts, NVMe n-gram/retrieval lookup), DFlash/MTP drafting, and dual OpenAI/Anthropic APIs.
- **Systems analogy:** A tiered NVMe-to-RAM-to-VRAM cache engine built specifically for running huge Mixture-of-Experts models on a single Blackwell workstation.
- **Rule of thumb:** Strong option for larger-than-VRAM MoE models on RAM-rich Blackwell systems; requires Basalt's converter and runtime instead of standard vLLM or HyperFlare.
- **Try it:** `anvil-quant explain basalt`

### `fitq2`

- **Plain-English meaning:** Fewest-Instruction Trellis Quantization (`0.5–8 bpw`): an open `safetensors`-based weight format with 128-wide rotation and lookup-free direct-to-INT8 decoding across CUDA `SM120`, ROCm, and Metal.
- **Systems analogy:** A compact zip format that unpacks straight into native CPU/GPU registers without needing a big lookup dictionary.
- **Rule of thumb:** Worth tracking for open cross-vendor low-bit deployment, though standard runtimes need a FITQ loader plugin.
- **Try it:** `anvil-quant explain fitq2`

### `compressed_tensors`

- **Plain-English meaning:** A standard vLLM and SGLang quantization config format (`config.json` `quantization_config` + int-packed `safetensors` weights and per-group scales).
- **Systems analogy:** A widely accepted shipping container that multiple inference servers can open without custom plugins.
- **Rule of thumb:** Use `anvil-quant export --target compressed-tensors --execute` to emit a vLLM-compatible packed checkpoint.
- **Try it:** `anvil-quant export --target compressed-tensors --help`

---

## 6. Kernels & Speculative Decoding

### `fused_kernel`

- **Plain-English meaning:** A single GPU program that unpacks quantized weights, scales them in registers, and multiplies by the input vector without writing an expanded FP16 weight matrix back to VRAM.
- **Systems analogy:** Cooking ingredients straight from the pan instead of plating each chopped vegetable back into the fridge between steps.
- **Rule of thumb:** Can make single-token LLM decode 2×–10× faster than naive unfused PyTorch unpacking.
- **Try it:** `anvil-quant kernel list`

### `memory_bandwidth`

- **Plain-English meaning:** A workload bottleneck where total speed is limited by how many bytes per second the GPU can read from VRAM, not by raw arithmetic compute.
- **Systems analogy:** A fast chef waiting on a narrow dumbwaiter to bring ingredients from the pantry.
- **Rule of thumb:** Single-stream LLM decode is almost always bandwidth bound; smaller bit-widths and fused kernels raise tokens/sec directly.
- **Try it:** `anvil-quant kernel verify --kernel int4_dequant_gemv --device cuda --gpu-index 0`

### `triton_kernel`

- **Plain-English meaning:** A GPU kernel written in Python using Triton's `@triton.jit` decorator that compiles just-in-time straight to NVIDIA PTX/CUBIN (including Blackwell `SM120`) without requiring `nvcc`.
- **Systems analogy:** Writing high-speed assembly-class GPU loops with Python syntax and zero CMake boilerplate.
- **Rule of thumb:** Best starting point for authoring and tuning custom quantization kernels before committing to CUDA C++.
- **Try it:** `anvil-quant kernel new --name my_int4 --kind int4-gemv --output ./my_int4.py`

### `speculative_drafter`

- **Plain-English meaning:** A tiny auxiliary model or residual head (1–5% of target size) that guesses several upcoming tokens cheaply so the full target model can verify all of them in a single parallel pass.
- **Systems analogy:** A fast assistant drafting four lines of a reply so the senior reviewer approves them in one read instead of writing one word at a time.
- **Rule of thumb:** Mathematically lossless when verified greedily by the target model — exact same output tokens, fewer expensive forward passes.
- **Try it:** `anvil-quant train-drafter --help`

### `acceptance_rate`

- **Plain-English meaning:** The percentage of speculatively guessed tokens that match what the full target model actually chooses during verification.
- **Systems analogy:** How many autocomplete suggestions you press Tab on without having to retype them.
- **Rule of thumb:** 45%–65% acceptance on prose/code already yields big speedups; structured JSON often hits 90%+.
- **Try it:** `anvil-quant train-drafter --help`

### `zero_floor_kld`

- **Plain-English meaning:** Checking that comparing the teacher model against itself on the exact same engine yields `0.000000` KL divergence before trusting any student score.
- **Systems analogy:** Zeroing a kitchen scale with the empty bowl before weighing ingredients.
- **Rule of thumb:** Never compare KLD across different inference engines (e.g., `TP=8` vs. `EP=16`), which can show `0.06–0.08` false drift on unmodified MoEs.
- **Try it:** `anvil-quant eval --teacher ./base --student ./base --zero-floor`

### `plan_signature`

- **Plain-English meaning:** A path-free SHA-256 fingerprint of your quantization hyperparameters (`method`, `bits`, `group_size`, `target_bpw`, `corpus_digest`, `extra_keep`) stored inside `run.json`.
- **Systems analogy:** A recipe seal on a batch of paint — moving the bucket works, changing the formula stops the mix.
- **Rule of thumb:** Refusing mismatched resume flags prevents accidentally combining incompatible layer checkpoints.
- **Try it:** `anvil-quant runs resume <run-id>`

### `active_token_budget`

- **Plain-English meaning:** Balancing calibration datasets by actual non-padding tokens per style (`~55%` packed `raw_text`, `20%` `assistant`, `25%` `agentic`) instead of equal row counts.
- **Systems analogy:** Measuring groceries by weight instead of counting bags.
- **Rule of thumb:** Equal-row sampling starves short `raw_text`/code docs down to `~2.4%` and hurts OOD KLD by `+50–70%`.
- **Try it:** `anvil-quant calib build --output ./calib.jsonl`

### `canary_gate`

- **Plain-English meaning:** An automated head-to-head check that rejects a custom per-tensor quantization layout map if its KLD performs worse than a simple heuristic baseline beyond noise.
- **Systems analogy:** A safety fuse that trips back to the proven circuit when an experiment regresses.
- **Rule of thumb:** Never ship a hand-tuned layer map without beating the baseline curve.
- **Try it:** `anvil-quant compare --explain`

### `schmitt_hysteresis`

- **Plain-English meaning:** Requiring a weight's update to cross a small dead-band threshold (`τ = 0.05`) before flipping to a neighboring discrete quantization code during QAD.
- **Systems analogy:** A thermostat that waits a degree past the setpoint before clicking the furnace on and off.
- **Rule of thumb:** Cuts discrete flip ping-pong chatter from `24.1%` down to `0.0%` without stalling learning (`τ >= 0.15` goes stale).
- **Try it:** `anvil-quant train-qad --hysteresis-tau 0.05 --help`

### `csf_scales`

- **Plain-English meaning:** Lossless block-scale compression that stores the two most common scale values in a 1-bit palette plus an exact exception list for rare outliers.
- **Systems analogy:** Zipping repeated spreadsheet values with a tiny dictionary of exceptions.
- **Rule of thumb:** Saves gigabytes of scale memory with a mandatory 0-byte-diff roundtrip check.
- **Try it:** `anvil-quant export --help`

### `on_policy_distillation`

- **Plain-English meaning:** Distillation where the quantized student generates live `T=1.0` rollouts and the full-precision teacher scores those exact tokens (Student-OPD).
- **Systems analogy:** Coaching a driver on the exact mistakes they actually make on the road instead of only showing perfect replays.
- **Rule of thumb:** Fixes exposure bias that static off-policy corpora miss, especially below 3.5 bpw.
- **Try it:** `anvil-quant train-qad --on-policy --help`

### `row_scale_healing`

- **Plain-English meaning:** Distilling only existing per-row FP32 scales against teacher logits in forward KL and folding them back into the existing weights (`+0 B` on disk).
- **Systems analogy:** Re-calibrating the gain knobs on each speaker channel without replacing any speakers.
- **Rule of thumb:** Cuts KLD sharply on low-bit checkpoints; always keep a bit-exact `--revert` sidecar.
- **Try it:** `anvil-quant heal --teacher ./base --student ./out`

### `pdl_barrier`

- **Plain-English meaning:** A Programmatic Dependent Launch synchronization wait (`griddepcontrol`) ensuring a dependent Blackwell GPU kernel waits until the previous kernel finishes writing HBM.
- **Systems analogy:** Holding the second relay runner behind the line until the baton is actually in hand.
- **Rule of thumb:** Missing PDL waits pass standalone kernel unit tests (`cos = 1.0`) yet corrupt live CUDA-graph prefills.
- **Try it:** `anvil-quant preflight --seconds 5`
