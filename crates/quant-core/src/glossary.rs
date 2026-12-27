//! Offline plain-English glossary and KLD quality-grade interpreter.
//!
//! Designed for hands-on systems and infrastructure engineers learning ML
//! quantization, serving layouts, and offline quality diagnostics without
//! requiring network access.

use serde::{Deserialize, Serialize};

/// A single built-in glossary entry compiled into the binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct GlossaryEntry {
    pub term: &'static str,
    pub title: &'static str,
    pub aliases: &'static [&'static str],
    pub category: &'static str,
    pub plain_english: &'static str,
    pub analogy: &'static str,
    pub rule_of_thumb: &'static str,
    pub related_command: &'static str,
}

/// Coarse quality band derived from offline KLD, top-1 flip rate, and loop checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualityGrade {
    Excellent,
    Good,
    Caution,
    Degraded,
    Collapsed,
}

/// Plain-English verdict and suggested next action for an evaluation report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct QualityVerdict {
    pub grade: QualityGrade,
    pub label: &'static str,
    pub summary: &'static str,
    pub next_step: &'static str,
}

const TERMS: &[GlossaryEntry] = &[
    // --- Quantization basics ---
    GlossaryEntry {
        term: "quantization",
        title: "Quantization",
        aliases: &["quant", "quantize"],
        category: "quantization",
        plain_english: "Representing neural-network weights or activations with fewer bits (such as 8, 4, or 3 bits instead of 16) to shrink memory usage and boost memory-bandwidth-bound throughput.",
        analogy: "Saving a raw WAV master as a well-encoded FLAC or high-bitrate AAC: smaller files and faster streaming with minimal audible loss when done carefully.",
        rule_of_thumb: "Always pair compression with an offline KLD check before trusting a model for real work.",
        related_command: "anvil-quant quantize --help",
    },
    GlossaryEntry {
        term: "bpw",
        title: "Bits Per Weight (BPW)",
        aliases: &[
            "bits-per-weight",
            "bits_per_weight",
            "eff_bpw",
            "effective_bpw",
            "target-bpw",
            "target_bpw",
        ],
        category: "quantization",
        plain_english: "The true average number of bits stored per parameter after counting scale factors, zero points, metadata, and any layers kept at higher precision.",
        analogy: "Disk usage measured with `du -sh` rather than just adding raw payload bytes before filesystem overhead.",
        rule_of_thumb: "4-bit weights with group_size=64 and FP16 scales cost ~4.25 bpw before unquantized keep layers.",
        related_command: "anvil-quant budget --bpw 4.25 --help",
    },
    GlossaryEntry {
        term: "bf16",
        title: "BFloat16 (BF16)",
        aliases: &["bfloat16"],
        category: "quantization",
        plain_english: "A 16-bit floating-point format with the same wide exponent range as FP32 (8 exponent bits) but fewer precision bits (7 mantissa bits).",
        analogy: "A scientific ruler that measures galaxies and atoms equally well, just rounded to fewer decimal places.",
        rule_of_thumb: "Standard reference format for modern LLM training and evaluation; rarely overflows compared to FP16.",
        related_command: "anvil-quant inspect-safetensors <path>",
    },
    GlossaryEntry {
        term: "fp16",
        title: "Float16 (FP16)",
        aliases: &["float16", "half"],
        category: "quantization",
        plain_english: "IEEE 16-bit floating-point format with 5 exponent bits and 10 mantissa bits. More precision near 1.0 than BF16, but much smaller dynamic range (max ~65,504).",
        analogy: "A fine jeweler's scale that gives sharp readings for small weights but pegs out easily on sudden spikes.",
        rule_of_thumb: "Great for storing small group scales; watch for overflow on activations if a model was trained in BF16.",
        related_command: "anvil-quant inspect-safetensors <path>",
    },
    GlossaryEntry {
        term: "fp8",
        title: "8-Bit Floating Point (FP8)",
        aliases: &["float8", "e4m3", "e5m2"],
        category: "quantization",
        plain_english: "8-bit floating-point formats (typically E4M3 for weights/activations and E5M2 for gradients) supported natively by modern tensor cores.",
        analogy: "Halving your wire protocol width while keeping floating-point exponent scaling so spikes do not clip immediately.",
        rule_of_thumb: "Safe near-lossless first step when you only need a 2x memory reduction from BF16.",
        related_command: "anvil-quant quantize --bits 8 --help",
    },
    GlossaryEntry {
        term: "mxfp4",
        title: "Microscaling FP4 (MXFP4)",
        aliases: &["mx4", "microscaling_fp4"],
        category: "quantization",
        plain_english: "An OCP standard 4-bit floating-point format that shares one power-of-two exponent scale across each block of 32 elements.",
        analogy: "Writing a whole spreadsheet column in meters instead of repeating the unit exponent inside every single cell.",
        rule_of_thumb: "Good hardware portability across newer accelerators; slightly coarser block scaling than FP8-scaled NVFP4.",
        related_command: "anvil-quant recipe validate <file>",
    },
    GlossaryEntry {
        term: "nvfp4",
        title: "NVIDIA FP4 (NVFP4)",
        aliases: &["fp4"],
        category: "quantization",
        plain_english: "A 4-bit floating-point format using smaller 16-element blocks with higher-precision FP8 (E4M3) block scales plus a global FP32 tensor scale.",
        analogy: "A finely tiled texture atlas where every tiny patch picks its own brightness range to preserve detail.",
        rule_of_thumb: "Higher fidelity than coarse block FP4 on outlier-heavy layers when native FP4 kernels are supported.",
        related_command: "anvil-quant recipe validate <file>",
    },
    GlossaryEntry {
        term: "group_size",
        title: "Group Size",
        aliases: &["block_size", "group-size", "gs"],
        category: "quantization",
        plain_english: "How many consecutive weights share one scale factor. Smaller groups adapt better to local spikes but store more scale metadata.",
        analogy: "Audio frame size in a compressor: shorter frames handle sudden drums cleanly at the cost of extra frame headers.",
        rule_of_thumb: "group_size=64 is a strong default; 32 helps aggressive 3-4 bit runs, 128 trims overhead when tensors are smooth.",
        related_command: "anvil-quant quantize --group-size 64 --help",
    },
    GlossaryEntry {
        term: "scale",
        title: "Scale Factor",
        aliases: &["scaling_factor", "quant_scale"],
        category: "quantization",
        plain_english: "The multiplier that maps tiny integer codes (for example, -7..7 at 4-bit symmetric) back to real floating-point magnitudes during dequantization.",
        analogy: "The map legend saying '1 millimeter on paper equals 10 kilometers in real life.'",
        rule_of_thumb: "A single extreme outlier inside a group inflates the scale and squashes every normal weight toward zero.",
        related_command: "anvil-quant kernel bench --bits 4 --group-size 64",
    },
    GlossaryEntry {
        term: "rtn",
        title: "Round-To-Nearest (RTN)",
        aliases: &["round-to-nearest"],
        category: "quantization",
        plain_english: "The simplest quantization method: compute a group scale from raw weight magnitudes and round each element to its nearest discrete code without calibration data.",
        analogy: "Downsampling a photo with nearest-neighbor rounding and no dithering or color profiling.",
        rule_of_thumb: "Fast and great at 8-bit or clean 4-bit layers, but degrades sharply at 2-3 bits on outlier-heavy models.",
        related_command: "anvil-quant quantize --bits 4 --format fake-quant --help",
    },
    GlossaryEntry {
        term: "ptq",
        title: "Post-Training Quantization (PTQ)",
        aliases: &["post-training-quantization"],
        category: "quantization",
        plain_english: "Compressing an already-trained checkpoint using weights alone or a small calibration dataset, without running full gradient-based retraining.",
        analogy: "Optimizing a compiled binary with profile-guided passes instead of rewriting and recompiling from scratch.",
        rule_of_thumb: "Best cost-to-quality trade-off for most self-hosted deployments before considering QAT or QAD.",
        related_command: "anvil-quant quantize --help",
    },
    GlossaryEntry {
        term: "qat",
        title: "Quantization-Aware Training (QAT)",
        aliases: &["quantization-aware-training"],
        category: "quantization",
        plain_english: "Inserting simulated quantization rounding during training or fine-tuning so model weights adapt to survive low-bit precision.",
        analogy: "Rehearsing a live show through the actual cheap PA speaker so the engineer mixes specifically for its limits.",
        rule_of_thumb: "Expensive in compute and data, but recovers major accuracy at 2-4 bits when PTQ hits a wall.",
        related_command: "anvil-quant explain qad",
    },
    GlossaryEntry {
        term: "qad",
        title: "Quantization-Aware Distillation (QAD)",
        aliases: &["quantization-aware-distillation"],
        category: "quantization",
        plain_english: "Fine-tuning a quantized student model to match the output probability distribution (logits) of a full-precision teacher model.",
        analogy: "Training a compact cover band directly against the master studio mix until every chord sounds identical.",
        rule_of_thumb: "Uses far less data than full QAT when you want to recover KLD on tough reasoning or coding prompts.",
        related_command: "anvil-quant explain opd",
    },
    GlossaryEntry {
        term: "opd",
        title: "On-Policy Distillation (OPD)",
        aliases: &["on-policy-distillation"],
        category: "quantization",
        plain_english: "Distillation where the quantized student generates its own trajectories and the teacher grades those exact steps, fixing drift where the student actually wanders.",
        analogy: "Code-reviewing the junior engineer's own PRs instead of only having them read textbook diffs.",
        rule_of_thumb: "Targets compounding generation errors and repetition loops more directly than offline teacher-forced text.",
        related_command: "anvil-quant explain kld",
    },
    GlossaryEntry {
        term: "codebook",
        title: "Codebook Quantization",
        aliases: &["lut", "lookup_table", "vector_quantization"],
        category: "quantization",
        plain_english: "Replacing groups of weights with short indices pointing into a compact lookup table of learned representative values or vectors.",
        analogy: "An indexed color palette (like GIF) where each pixel stores a small index into a carefully chosen table of colors.",
        rule_of_thumb: "Packs complex non-uniform weight distributions much tighter than uniform integer grids at 2-3 bits.",
        related_command: "anvil-quant explain trellis",
    },
    GlossaryEntry {
        term: "trellis",
        title: "Trellis Quantization",
        aliases: &["trellis_coded", "tcq"],
        category: "quantization",
        plain_english: "A sequence coding method that chooses each quantized value by optimizing a sliding state path (Viterbi search) rather than rounding weights one by one.",
        analogy: "Picking the smoothest highway route across a whole state instead of just turning onto whichever road looks best at each intersection.",
        rule_of_thumb: "Approaches information-theoretic distortion limits at 2-3.5 bpw when combined with incoherent rotation.",
        related_command: "anvil-quant explain exl3",
    },
    GlossaryEntry {
        term: "bvt",
        title: "Block Vector / Trellis (BVT)",
        aliases: &["block-vector-trellis"],
        category: "quantization",
        plain_english: "A structured low-bit representation that couples block-level scaling with vector or trellis coding to keep high fidelity per bit on modern GPU warps.",
        analogy: "Compressing aligned 4 KB disk blocks with a dictionary tuned to each block's geometry.",
        rule_of_thumb: "Verify both effective BPW (including tables) and real decode tokens/sec on your target GPU before adopting.",
        related_command: "anvil-quant explain codebook",
    },
    GlossaryEntry {
        term: "exl3",
        title: "EXL3",
        aliases: &["exllamav3"],
        category: "quantization",
        plain_english: "ExLlamaV3's trellis-coded quantization format built on Hadamard rotation and Hessian-aware calibration, supporting arbitrary fractional bitrates.",
        analogy: "Variable-bitrate audio encoding where every layer gets just the precision it needs, down to fractions of a bit.",
        rule_of_thumb: "Popular high-quality format for fitting very large checkpoints into tight multi-GPU VRAM budgets.",
        related_command: "anvil-quant explain hadamard",
    },
    GlossaryEntry {
        term: "hessian",
        title: "Hessian Matrix",
        aliases: &["hessian_weighting", "curvature"],
        category: "quantization",
        plain_english: "Second-derivative curvature information estimated from calibration activations showing how strongly a small rounding error in each weight perturbs the layer output.",
        analogy: "A terrain sensitivity map showing which bolts hold up a bridge versus decorative trim.",
        rule_of_thumb: "Weighting quantization error by activation curvature lets you spend bits where errors actually hurt outputs.",
        related_command: "anvil-quant explain dp_bit_allocation",
    },
    GlossaryEntry {
        term: "dp_bit_allocation",
        title: "DP Bit Allocation",
        aliases: &["dp-bit-allocation", "dynamic_programming_bits", "mixed_precision_dp"],
        category: "quantization",
        plain_english: "Using dynamic programming to pick the optimal bitwidth per tensor or layer so total model size stays within a hard VRAM budget while minimizing estimated loss.",
        analogy: "A knapsack solver packing the highest-value tools into a fixed-weight carry-on bag.",
        rule_of_thumb: "Beats uniform bitwidth everywhere: spend 5-6 bits on sensitive layers and 2-3 bits on resilient ones.",
        related_command: "anvil-quant budget --help",
    },
    GlossaryEntry {
        term: "hadamard",
        title: "Hadamard Rotation",
        aliases: &["hadamard_transform", "incoherence", "rotation"],
        category: "quantization",
        plain_english: "Applying a fast orthogonal sign-flipping transform before quantization to smear extreme outlier spikes evenly across many coordinates without changing the math.",
        analogy: "Spreading a single sharp point-load across a wide plank of wood so it does not crack a tile underneath.",
        rule_of_thumb: "Essential for sub-4-bit quantization; dramatically lowers crest factor and outlier distortion.",
        related_command: "anvil-quant explain crest_factor",
    },
    GlossaryEntry {
        term: "fake_quant",
        title: "Fake-Quant Output",
        aliases: &["fake-quant", "simulated_quant", "qdq"],
        category: "quantization",
        plain_english: "Quantizing weights and immediately dequantizing them back to floating-point tensors on disk. Files stay large, but any standard evaluator can load them to measure quality loss.",
        analogy: "Testing how a compressed JPEG looks by saving it as a PNG of the decoded pixels so any image diff tool can inspect it.",
        rule_of_thumb: "Use fake-quant during offline KLD evaluation and layer bisection before spending time on custom packed kernels.",
        related_command: "anvil-quant quantize --format fake-quant --help",
    },
    GlossaryEntry {
        term: "packed",
        title: "Packed Output",
        aliases: &["packed_quant", "bitpacked"],
        category: "quantization",
        plain_english: "Packing multiple low-bit integer codes tightly into bytes (for example, two 4-bit weights per byte) alongside separate scale tensors for minimal disk and VRAM size.",
        analogy: "Shipping a flat-packed binary struct instead of a pretty-printed JSON representation of the same numbers.",
        rule_of_thumb: "Use packed format once quality checks pass and you are ready to stage or serve the checkpoint.",
        related_command: "anvil-quant quantize --format packed --help",
    },
    GlossaryEntry {
        term: "keep_patterns",
        title: "Keep Patterns",
        aliases: &["keep-patterns", "extra_keep", "unquantized_layers"],
        category: "quantization",
        plain_english: "Substring filters that leave sensitive tensors (embeddings, layer norms, output heads, routers, or outlier-prone layers) at full original precision.",
        analogy: "An exclusion list in a backup compressor telling it to leave checksum headers and indexes uncompressed.",
        rule_of_thumb: "Protect outlier layers identified by `--bisect-top-k` with `--extra-keep` to rescue KLD with tiny BPW cost.",
        related_command: "anvil-quant quantize --extra-keep lm_head --help",
    },
    // --- Serving & hardware ---
    GlossaryEntry {
        term: "vram",
        title: "VRAM (Video RAM)",
        aliases: &["gpu_memory", "hbm", "gddr7"],
        category: "serving",
        plain_english: "High-bandwidth memory physically mounted on the GPU. Model weights, KV cache, activations, and runtime CUDA overhead must all fit here for full-speed inference.",
        analogy: "L1/RAM next to a CPU socket: spilling over to host RAM over PCIe turns millisecond responses into crawl speeds.",
        rule_of_thumb: "Always reserve 3-6 GiB per GPU for runtime buffers, CUDA graphs, and fragmentation overhead.",
        related_command: "anvil-quant budget --help",
    },
    GlossaryEntry {
        term: "kv_cache",
        title: "KV Cache",
        aliases: &["kv", "kv-cache", "key_value_cache"],
        category: "serving",
        plain_english: "Cached attention key and value tensors from earlier prompt and generated tokens so the model does not recompute the entire conversation on every new token.",
        analogy: "Keeping compiled object files warm in a build cache instead of recompiling all headers for every line change.",
        rule_of_thumb: "Every GiB saved by quantizing weights directly unlocks more KV headroom for long contexts and concurrency.",
        related_command: "anvil-quant budget --kv-bytes-per-tok 2048 --help",
    },
    GlossaryEntry {
        term: "tp",
        title: "Tensor Parallelism (TP)",
        aliases: &["tensor_parallel", "tensor-parallel"],
        category: "serving",
        plain_english: "Splitting individual weight matrices across multiple GPUs so each card holds `1/tp` of the weights and computes partial matrix products in lockstep.",
        analogy: "RAID-0 striping a large table across two SSDs so both drives read half of every query simultaneously.",
        rule_of_thumb: "Needs fast GPU-to-GPU interconnect (NVLink or high-bandwidth PCIe) because ranks synchronize every layer.",
        related_command: "anvil-quant budget --tp 2 --help",
    },
    GlossaryEntry {
        term: "dcp",
        title: "Decode Context Parallelism (DCP)",
        aliases: &["context_parallel", "kv_sharding"],
        category: "serving",
        plain_english: "Sharding KV cache entries across `dcp` GPUs (up to `tp`) instead of replicating the exact same KV cache on every tensor-parallel rank.",
        analogy: "Partitioning a shared Redis cache across two nodes instead of keeping two identical full mirrors.",
        rule_of_thumb: "On replicated latent caches (such as MLA) at tp=2, raising dcp from 1 to 2 doubles usable KV tokens.",
        related_command: "anvil-quant budget --tp 2 --dcp 2 --help",
    },
    GlossaryEntry {
        term: "mla",
        title: "Multi-Head Latent Attention (MLA)",
        aliases: &["latent_attention"],
        category: "serving",
        plain_english: "An attention design that compresses keys and values into a single compact shared latent vector per token, drastically shrinking KV cache bytes per token.",
        analogy: "Storing a tight compressed struct per row and expanding it only inside the CPU cache while reading.",
        rule_of_thumb: "Because MLA has no per-head split to mirror TP sharding, TP ranks replicate it unless DCP shards sequence slots.",
        related_command: "anvil-quant explain dcp",
    },
    GlossaryEntry {
        term: "gqa",
        title: "Grouped-Query Attention (GQA)",
        aliases: &["grouped_query_attention"],
        category: "serving",
        plain_english: "An attention layout where several query heads share each key/value head, cutting KV cache size compared to classic multi-head attention.",
        analogy: "Multiple reader threads sharing one read-only connection pool instead of opening separate TCP sockets per thread.",
        rule_of_thumb: "Check `num_key_value_heads` in config.json: TP divides cleanly only up to that count without KV replication.",
        related_command: "anvil-quant explain kv_cache",
    },
    GlossaryEntry {
        term: "moe",
        title: "Mixture of Experts (MoE)",
        aliases: &["mixture_of_experts", "sparse_moe"],
        category: "serving",
        plain_english: "An architecture containing many specialized feed-forward 'expert' networks where a lightweight router activates only a few experts per token.",
        analogy: "A microservices cluster holding 256 workers in RAM while only calling 8 workers to handle each incoming request.",
        rule_of_thumb: "All experts still sit in VRAM (sizing total capacity), while decode speed follows only the active parameter count.",
        related_command: "anvil-quant budget --help",
    },
    GlossaryEntry {
        term: "mtp",
        title: "Multi-Token Prediction (MTP)",
        aliases: &["speculative_head", "draft_head"],
        category: "serving",
        plain_english: "Auxiliary prediction heads trained alongside the main model to draft multiple upcoming tokens in parallel, enabling fast self-speculative decoding.",
        analogy: "CPU branch prediction that speculates ahead and commits several instructions at once when the guess is right.",
        rule_of_thumb: "Remember to budget `--mtp-gib` in VRAM estimates because extra heads sit resident next to the main weights.",
        related_command: "anvil-quant budget --mtp-gib 3.0 --help",
    },
    GlossaryEntry {
        term: "prefill",
        title: "Prefill Phase",
        aliases: &["prompt_eval", "ttft"],
        category: "serving",
        plain_english: "Processing the entire input prompt in parallel to populate the KV cache before the very first output token is emitted. Usually compute-bound.",
        analogy: "Bulk-loading a CSV batch into Postgres indexes before answering interactive lookup queries.",
        rule_of_thumb: "Prefill latency is dominated by tensor-core FLOPs and prompt length; quantization helps less here unless kernels run low-bit GEMMs.",
        related_command: "anvil-quant explain decode",
    },
    GlossaryEntry {
        term: "decode",
        title: "Decode Phase",
        aliases: &["token_gen", "itl"],
        category: "serving",
        plain_english: "Generating output tokens one step at a time while reading the full active model weights and KV cache from VRAM for each step. Usually memory-bandwidth-bound.",
        analogy: "Streaming sequential reads from memory where every token waits for the bytes to cross the memory bus.",
        rule_of_thumb: "Low-bit weights cut bytes transferred per token directly, making decode speed scale strongly with lower BPW.",
        related_command: "anvil-quant explain prefill",
    },
    GlossaryEntry {
        term: "concurrency",
        title: "Serving Concurrency",
        aliases: &["batch_size", "max_num_seqs"],
        category: "serving",
        plain_english: "How many active requests share the GPU simultaneously via continuous batching. All concurrent prompts share one copy of weights but each owns its own KV cache.",
        analogy: "Worker pool size sharing a single read-only mmap'd database while keeping separate per-connection buffers.",
        rule_of_thumb: "Divide `estimated_kv_tokens` by expected average prompt+output length to size realistic peak concurrency.",
        related_command: "anvil-quant budget --help",
    },
    GlossaryEntry {
        term: "sm120",
        title: "Blackwell Consumer (SM120)",
        aliases: &["sm_120", "blackwell_consumer"],
        category: "serving",
        plain_english: "CUDA compute capability 12.0 used on consumer Blackwell GPUs. Supports native FP4/FP8 instructions via `mma.sync` paths, not datacenter-only SM100 `tcgen05` instructions.",
        analogy: "Two CPUs from the same brand generation where one exposes AVX-512 and the other exposes a different instruction subset.",
        rule_of_thumb: "Run `anvil-quant recipe validate` to catch SM100-only `tcgen05` kernels before launching on SM120 hardware.",
        related_command: "anvil-quant gpu probe",
    },
    GlossaryEntry {
        term: "mma_sync",
        title: "mma.sync (PTX)",
        aliases: &["mma-sync", "warp_mma"],
        category: "serving",
        plain_english: "Warp-synchronous PTX matrix-multiply-accumulate instructions that execute tensor-core math directly across threads in a 32-thread warp.",
        analogy: "Portable SIMD intrinsics that target the standard matrix unit available across consumer and datacenter chips.",
        rule_of_thumb: "Prefer `mma.sync` kernels on SM120 consumer Blackwell GPUs where `tcgen05` tensor memory is absent.",
        related_command: "anvil-quant recipe validate <file>",
    },
    GlossaryEntry {
        term: "tcgen05",
        title: "tcgen05 (SM100 PTX)",
        aliases: &["wgmma_gen5", "tmem_mma"],
        category: "serving",
        plain_english: "Fifth-generation datacenter Blackwell (SM100) asynchronous tensor-core instructions backed by dedicated Tensor Memory (TMEM). Not available on SM120.",
        analogy: "A server-CPU-only hardware accelerator opcode that raises illegal-instruction faults on desktop chips.",
        rule_of_thumb: "Guard any recipe requiring `tcgen05` against running on SM120 hardware.",
        related_command: "anvil-quant recipe validate <file>",
    },
    GlossaryEntry {
        term: "cudarc",
        title: "cudarc",
        aliases: &["cuda_driver_rs"],
        category: "serving",
        plain_english: "A lightweight Rust crate that dynamically loads the CUDA driver API at runtime to probe devices, inspect compute capabilities, and launch kernels without hard build-time links.",
        analogy: "Using `dlopen` on `libcuda.so` so one binary stays runnable on CPU-only machines and GPU servers alike.",
        rule_of_thumb: "Use `anvil-quant gpu probe` to confirm device count, VRAM, SM version, and ISA class.",
        related_command: "anvil-quant gpu probe",
    },
    GlossaryEntry {
        term: "cubecl",
        title: "CubeCL",
        aliases: &["cubecl-cpu", "cubecl-cuda"],
        category: "serving",
        plain_english: "A portable Rust GPU/CPU compute kernel framework that compiles one kernel definition to CUDA, WebGPU, or CPU targets.",
        analogy: "Write-once shader/kernel source compiled to whichever execution backend the host supports.",
        rule_of_thumb: "Default to `--backend cpu` for portability; opt into `--features cubecl-cpu` or `cubecl-cuda` when built locally.",
        related_command: "anvil-quant quantize --backend cpu --help",
    },
    // --- Evaluation & debugging ---
    GlossaryEntry {
        term: "kld",
        title: "KL Divergence (KLD)",
        aliases: &["kl", "kl-divergence", "kl_divergence", "kullback-leibler", "mean_kl"],
        category: "evaluation",
        plain_english: "Measures how far the quantized student's full next-token probability distribution drifts from the unquantized teacher on the exact same text. Zero means identical predictions.",
        analogy: "A packet-by-packet diff between a proxy's response probabilities and the golden origin server — much sharper than pass/fail alone.",
        rule_of_thumb: "Aim for mean KLD < 0.02 (EXCELLENT) or < 0.15 (GOOD); investigate above 0.15 and stop if >= 1.0.",
        related_command: "anvil-quant compare <report.json>",
    },
    GlossaryEntry {
        term: "perplexity",
        title: "Perplexity (PPL)",
        aliases: &["ppl", "ppl_delta"],
        category: "evaluation",
        plain_english: "Exponentiated average negative log-likelihood showing how 'surprised' a model is by real text. Lower is better; `ppl_delta` tracks the increase caused by quantization.",
        analogy: "The effective number of guesses the model feels torn between at every token position.",
        rule_of_thumb: "Always compare `ppl_delta` against the unquantized baseline on the same corpus — small raw PPL changes can still hide bad tool-calling KLD.",
        related_command: "anvil-quant compare <report.json>",
    },
    GlossaryEntry {
        term: "sqnr",
        title: "Signal-to-Quantization-Noise Ratio (SQNR)",
        aliases: &["snr", "sqnr_db"],
        category: "evaluation",
        plain_english: "Logarithmic ratio (in decibels) comparing original tensor energy to quantization error energy. Higher dB means cleaner reconstruction; every extra bit adds roughly 6 dB.",
        analogy: "Audio signal-to-noise ratio: 25+ dB sounds clean, while single-digit dB sounds buried in static.",
        rule_of_thumb: "Useful for spotting broken layers fast, though low SQNR does not always equal bad KLD if a layer has low sensitivity.",
        related_command: "anvil-quant kernel bench --bits 4",
    },
    GlossaryEntry {
        term: "mse",
        title: "Mean Squared Error (MSE)",
        aliases: &["mean_squared_error", "l2_error"],
        category: "evaluation",
        plain_english: "Average squared difference between original weights and quantized-dequantized weights. Penalizes large outlier errors heavily because errors are squared.",
        analogy: "A latency metric that punishes one huge 10-second spike much harder than ten tiny 50-millisecond blips.",
        rule_of_thumb: "Great inner-loop metric for comparing block sizes and rounding strategies on synthetic or single-tensor tests.",
        related_command: "anvil-quant kernel bench --size 65536 --bits 4",
    },
    GlossaryEntry {
        term: "kurtosis",
        title: "Kurtosis",
        aliases: &["excess_kurtosis", "heavy_tail"],
        category: "evaluation",
        plain_english: "A statistical measure of how extreme the outlier tails of a tensor are. A Gaussian bell curve has kurtosis 3.0; values far higher signal sharp outlier spikes.",
        analogy: "Checking whether server latencies cluster neatly around the mean or include rare massive tail-latency cliffs.",
        rule_of_thumb: "High-kurtosis outlier layers are prime candidates for smaller group sizes, Hadamard rotation, or `--extra-keep`.",
        related_command: "anvil-quant quantize --help",
    },
    GlossaryEntry {
        term: "crest_factor",
        title: "Crest Factor",
        aliases: &["crest-factor", "peak_to_rms"],
        category: "evaluation",
        plain_english: "The ratio of a tensor's largest absolute outlier peak to its root-mean-square (RMS) magnitude (`max(|x|) / rms(x)`). Quantifies how harshly one spike stretches a scale.",
        analogy: "Peak power divided by average power on a circuit — a huge crest factor forces you to over-provision the breaker.",
        rule_of_thumb: "When crest factor is huge, uniform per-tensor scaling crushes normal weights; shrink group size or rotate first.",
        related_command: "anvil-quant quantize --help",
    },
    GlossaryEntry {
        term: "top1_flip",
        title: "Top-1 Flip Rate",
        aliases: &["top1-flip", "top1_flip_rate", "argmax_flip"],
        category: "evaluation",
        plain_english: "The fraction of token positions where the quantized student's #1 greedy prediction differs from the unquantized teacher's #1 choice.",
        analogy: "How often a load-balancer shadow test picks a different upstream backend than production.",
        rule_of_thumb: "Under 8% is solid; above 25% warrants category inspection; above 50% signals serious drift.",
        related_command: "anvil-quant compare <report.json>",
    },
    GlossaryEntry {
        term: "repetition_loop",
        title: "Repetition Loop",
        aliases: &["loop", "loop_detected", "degeneration"],
        category: "evaluation",
        plain_english: "A classic low-bit failure mode where greedy decoding locks into repeating the same phrase or n-gram endlessly because probabilities flattened or drifted.",
        analogy: "A stuck retry loop that keeps emitting the exact same request payload forever without making progress.",
        rule_of_thumb: "Even with modest mean KLD, a detected loop automatically forces a DEGRADED verdict in `anvil-quant compare`.",
        related_command: "anvil-quant compare <report.json>",
    },
    GlossaryEntry {
        term: "layer_attribution",
        title: "Layer Attribution (Bisection)",
        aliases: &["bisect", "bisect_top_k", "culprit_layer"],
        category: "evaluation",
        plain_english: "Temporarily restoring individual suspect layers back to teacher weights one by one to measure exactly how much KLD each quantized layer is responsible for.",
        analogy: "A `git bisect` across neural-network layers to pinpoint the exact bad commit causing drift.",
        rule_of_thumb: "Run `eval_kld.py --bisect-top-k 5`, then protect the top culprit names with `anvil-quant quantize --extra-keep`.",
        related_command: "anvil-quant wizard --step diagnose",
    },
    GlossaryEntry {
        term: "sha256sums",
        title: "SHA256SUMS",
        aliases: &["sha256", "checksum_manifest"],
        category: "evaluation",
        plain_english: "A standard text manifest pairing SHA-256 content digests with shard filenames, enabling deterministic deduplication and tamper-evident staging.",
        analogy: "Content-addressed artifact locking so two model variants share identical unchanged shards via hardlinks.",
        rule_of_thumb: "Use `anvil-quant stage plan` to hardlink unchanged shards across experiment directories safely.",
        related_command: "anvil-quant stage plan --help",
    },
    GlossaryEntry {
        term: "ed25519",
        title: "Ed25519",
        aliases: &["signature", "ed25519_signature"],
        category: "evaluation",
        plain_english: "A fast, modern public-key signature algorithm used to verify provenance of published manifests, recipes, and benchmark receipts without large key files.",
        analogy: "A lightweight cryptographic wax seal proving an artifact matches what its maintainer actually signed.",
        rule_of_thumb: "Pair signed metadata with SHA-256 shard digests so both manifest intent and binary bytes are verified.",
        related_command: "anvil-quant explain sha256sums",
    },
    GlossaryEntry {
        term: "flare",
        title: "FLARE / HyperFlare",
        aliases: &["hyperflare", "ignition"],
        category: "formats",
        plain_english: "A Rust-based local inference format and runtime optimized for Blackwell workstations, supporting TP/DCP KV sharding, MTP speculative decoding, vision towers, and microscaling formats (MXFP8/NVFP4/BVT3).",
        analogy: "An ahead-of-time compiled binary bundle specifically tuned for your GPU instead of an interpreted script.",
        rule_of_thumb: "Best choice when serving large MoE or multimodal models at high concurrency on Blackwell GPUs.",
        related_command: "anvil-quant export --target flare --help",
    },
    GlossaryEntry {
        term: "basalt",
        title: "Basalt (.basalt / NVFP4)",
        aliases: &["basalt_format", "nvfp4_basalt"],
        category: "formats",
        plain_english: "An MIT-licensed C++/CUDA local inference engine and single-file .basalt container format hard-locked to NVIDIA Blackwell (sm_120/sm_121), using native NVFP4 weights, 3-tier MoE memory tiering (VRAM hot experts, system RAM cold experts, NVMe n-gram/retrieval lookup), DFlash/MTP drafting, and dual OpenAI/Anthropic APIs.",
        analogy: "A tiered NVMe-to-RAM-to-VRAM cache engine built specifically for running huge Mixture-of-Experts models on a single Blackwell workstation.",
        rule_of_thumb: "Strong option for larger-than-VRAM MoE models on RAM-rich Blackwell systems; requires Basalt's converter and runtime instead of standard vLLM or HyperFlare.",
        related_command: "anvil-quant explain flare",
    },
    GlossaryEntry {
        term: "fitq2",
        title: "FITQ 2.0",
        aliases: &["fitq", "fitq-2", "trellis_fitq"],
        category: "formats",
        plain_english: "Fewest-Instruction Trellis Quantization (0.5-8 bpw): an open safetensors-based weight format with 128-wide rotation and lookup-free direct-to-INT8 decoding across CUDA SM120, ROCm, and Metal.",
        analogy: "A compact zip format that unpacks straight into native CPU/GPU registers without needing a big lookup dictionary.",
        rule_of_thumb: "Worth tracking for open cross-vendor low-bit deployment, though standard runtimes need a FITQ loader plugin.",
        related_command: "anvil-quant explain flare",
    },
    GlossaryEntry {
        term: "gptq",
        title: "GPTQ Error Feedback",
        aliases: &["gptq_quant", "hessian_feedback"],
        category: "quantization",
        plain_english: "A post-training quantization algorithm that uses the input activation Hessian (X^T X) so rounding error in early weight columns is compensated by adjusting remaining columns in the same matrix.",
        analogy: "Balancing a checkbook as you round each line item so the running total still lands spot-on.",
        rule_of_thumb: "Strong upgrade over naive rounding at 3-bit and below; slower than Hadamard RTN because it needs a calibration pass.",
        related_command: "anvil-quant quantize --method gptq --help",
    },
    GlossaryEntry {
        term: "compressed_tensors",
        title: "Compressed-Tensors Export",
        aliases: &["compressed-tensors", "pack-quantized"],
        category: "formats",
        plain_english: "A standard vLLM and SGLang quantization config format (`config.json` `quantization_config` + int-packed safetensors weights and per-group scales).",
        analogy: "A widely accepted shipping container that multiple inference servers can open without custom plugins.",
        rule_of_thumb: "Use `anvil-quant export --target compressed-tensors --execute` to emit a vLLM-compatible packed checkpoint.",
        related_command: "anvil-quant export --target compressed-tensors --help",
    },
    GlossaryEntry {
        term: "fused_kernel",
        title: "Fused GPU Kernel",
        aliases: &["kernel_fusion", "dequant_gemv"],
        category: "hardware",
        plain_english: "A single GPU program that unpacks quantized weights, scales them in registers, and multiplies by the input vector without writing an expanded FP16 weight matrix back to VRAM.",
        analogy: "Cooking ingredients straight from the pan instead of plating each chopped vegetable back into the fridge between steps.",
        rule_of_thumb: "Can make single-token LLM decode 2x-10x faster than naive unfused PyTorch unpacking.",
        related_command: "anvil-quant kernel list",
    },
    GlossaryEntry {
        term: "memory_bandwidth",
        title: "Memory Bandwidth Bound",
        aliases: &["vram_bandwidth", "hbm_bandwidth"],
        category: "hardware",
        plain_english: "A workload bottleneck where total speed is limited by how many bytes per second the GPU can read from VRAM, not by raw arithmetic compute.",
        analogy: "A fast chef waiting on a narrow dumbwaiter to bring ingredients from the pantry.",
        rule_of_thumb: "Single-stream LLM decode is almost always bandwidth bound; smaller bit-widths and fused kernels raise tokens/sec directly.",
        related_command: "anvil-quant kernel verify --kernel int4_dequant_gemv --device cuda --gpu-index 1",
    },
    GlossaryEntry {
        term: "triton_kernel",
        title: "Triton Kernel",
        aliases: &["triton", "openai_triton"],
        category: "hardware",
        plain_english: "A GPU kernel written in Python using Triton's `@triton.jit` decorator that compiles just-in-time straight to NVIDIA PTX/CUBIN (including Blackwell SM120) without requiring `nvcc`.",
        analogy: "Writing high-speed assembly-class GPU loops with Python syntax and zero CMake boilerplate.",
        rule_of_thumb: "Best starting point for authoring and tuning custom quantization kernels before committing to CUDA C++.",
        related_command: "anvil-quant kernel new --name my_int4 --kind int4-gemv --output ./my_int4.py",
    },
    GlossaryEntry {
        term: "speculative_drafter",
        title: "Speculative Drafter",
        aliases: &["drafter", "eagle", "mtp_drafter", "solospec"],
        category: "serving",
        plain_english: "A tiny auxiliary model or residual head (1-5% of target size) that guesses several upcoming tokens cheaply so the full target model can verify all of them in a single parallel pass.",
        analogy: "A fast assistant drafting four lines of a reply so the senior reviewer approves them in one read instead of writing one word at a time.",
        rule_of_thumb: "Mathematically lossless when verified greedily by the target model — exact same output tokens, fewer expensive forward passes.",
        related_command: "anvil-quant train-drafter --help",
    },
    GlossaryEntry {
        term: "acceptance_rate",
        title: "Draft Acceptance Rate",
        aliases: &["draft_accept", "spec_acceptance"],
        category: "serving",
        plain_english: "The percentage of speculatively guessed tokens that match what the full target model actually chooses during verification.",
        analogy: "How many autocomplete suggestions you press Tab on without having to retype them.",
        rule_of_thumb: "45%-65% acceptance on prose/code already yields big speedups; structured JSON often hits 90%+.",
        related_command: "anvil-quant train-drafter --help",
    },
    GlossaryEntry {
        term: "zero_floor_kld",
        title: "Zero-Floor KLD Check",
        aliases: &["zero_floor", "same_engine_kld"],
        category: "evaluation",
        plain_english: "Checking that comparing the teacher model against itself on the exact same engine yields 0.000000 KL divergence before trusting any student score.",
        analogy: "Zeroing a kitchen scale with the empty bowl before weighing ingredients.",
        rule_of_thumb: "Never compare KLD across different inference engines (e.g., TP=8 vs EP=16), which can show 0.06-0.08 false drift on unmodified MoEs.",
        related_command: "anvil-quant eval --teacher ./base --student ./base --zero-floor",
    },
    GlossaryEntry {
        term: "plan_signature",
        title: "Plan Signature (Crash Resume)",
        aliases: &["resume_signature"],
        category: "workflow",
        plain_english: "A path-free SHA-256 fingerprint of your quantization hyperparameters stored inside run.json so crash resume survives folder moves yet rejects changed flags.",
        analogy: "A recipe seal on a batch of paint: moving the bucket works, changing the formula stops the mix.",
        rule_of_thumb: "Refusing mismatched resume flags prevents silently combining incompatible layer checkpoints.",
        related_command: "anvil-quant runs resume <run-id>",
    },
    GlossaryEntry {
        term: "active_token_budget",
        title: "Active-Token Calibration Budget",
        aliases: &["token_budgeting"],
        category: "calibration",
        plain_english: "Balancing calibration datasets by actual non-padding tokens per style (~55% packed raw_text, 20% assistant, 25% agentic) instead of equal row counts.",
        analogy: "Measuring groceries by weight instead of counting bags.",
        rule_of_thumb: "Equal-row sampling starves short raw_text/code docs down to ~2.4% and hurts OOD KLD by +50-70%.",
        related_command: "anvil-quant calib build --output ./calib.jsonl",
    },
    GlossaryEntry {
        term: "canary_gate",
        title: "Canary Gate",
        aliases: &["layout_canary"],
        category: "evaluation",
        plain_english: "An automated head-to-head check that rejects a custom per-tensor quantization layout map if its KLD performs worse than a heuristic baseline beyond noise.",
        analogy: "A safety fuse that trips back to the proven circuit when an experiment regresses.",
        rule_of_thumb: "Never promote a custom layer map without beating the baseline curve.",
        related_command: "anvil-quant compare --explain",
    },
    GlossaryEntry {
        term: "schmitt_hysteresis",
        title: "Schmitt-Trigger Flip Hysteresis",
        aliases: &["flip_hysteresis", "hysteresis_tau"],
        category: "quantization",
        plain_english: "Requiring a weight update to cross a small dead-band threshold (tau=0.05) before flipping to a neighboring discrete quantization code during QAD.",
        analogy: "A thermostat that waits a degree past the setpoint before clicking the furnace on and off.",
        rule_of_thumb: "Cuts discrete flip ping-pong chatter from 24.1% down to 0.0% without stalling learning (tau>=0.15 goes stale).",
        related_command: "anvil-quant train-qad --hysteresis-tau 0.05 --help",
    },
    GlossaryEntry {
        term: "csf_scales",
        title: "CSF Lossless Scale Compression",
        aliases: &["csf", "palette_scales"],
        category: "formats",
        plain_english: "Lossless block-scale compression storing the two most common scale values in a 1-bit palette plus an exact exception list for rare outliers.",
        analogy: "Zipping repeated spreadsheet values with a tiny dictionary of exceptions.",
        rule_of_thumb: "Saves gigabytes of scale memory with a mandatory 0-byte-diff roundtrip check.",
        related_command: "anvil-quant export --help",
    },
    GlossaryEntry {
        term: "on_policy_distillation",
        title: "On-Policy Distillation (OPD)",
        aliases: &["opd", "student_opd"],
        category: "quantization",
        plain_english: "Distillation where the quantized student generates live T=1.0 rollouts and the full-precision teacher scores those exact tokens.",
        analogy: "Coaching a driver on the exact mistakes they actually make on the road instead of only showing perfect replays.",
        rule_of_thumb: "Fixes exposure bias that static off-policy corpora miss, especially below 3.5 bpw.",
        related_command: "anvil-quant train-qad --on-policy --help",
    },
    GlossaryEntry {
        term: "row_scale_healing",
        title: "Row-Scale Healing (+0 B)",
        aliases: &["heal", "s_row_healing"],
        category: "quantization",
        plain_english: "Distilling only existing per-row FP32 scales against teacher logits in forward KL and folding them back into the existing weights with zero added bytes.",
        analogy: "Re-calibrating the gain knobs on each speaker channel without replacing any speakers.",
        rule_of_thumb: "Cuts KLD sharply on low-bit checkpoints; always keep a bit-exact --revert sidecar.",
        related_command: "anvil-quant heal --teacher ./base --student ./out",
    },
    GlossaryEntry {
        term: "pdl_barrier",
        title: "Blackwell PDL Barrier",
        aliases: &["pdl", "griddepcontrol"],
        category: "hardware",
        plain_english: "A Programmatic Dependent Launch synchronization wait ensuring a dependent Blackwell GPU kernel waits until the previous kernel finishes writing HBM.",
        analogy: "Holding the second relay runner behind the line until the baton is actually in hand.",
        rule_of_thumb: "Missing PDL waits pass standalone kernel unit tests yet corrupt live CUDA-graph prefills.",
        related_command: "anvil-quant preflight --seconds 5",
    },
];

/// Return all built-in glossary entries compiled into the binary.
pub fn all_terms() -> &'static [GlossaryEntry] {
    TERMS
}

fn normalize_key(raw: &str) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut current = String::new();
    for ch in raw.chars() {
        if ch == '-' || ch == '_' || ch.is_whitespace() {
            if !current.is_empty() {
                parts.push(std::mem::take(&mut current));
            }
        } else {
            for lower in ch.to_lowercase() {
                current.push(lower);
            }
        }
    }
    if !current.is_empty() {
        parts.push(current);
    }
    parts.join("_")
}

/// Look up a glossary entry by exact case-insensitive match on `term` or any alias,
/// normalizing `-`, `_`, and whitespace identically.
pub fn lookup_term(query: &str) -> Option<&'static GlossaryEntry> {
    let key = normalize_key(query);
    if key.is_empty() {
        return None;
    }
    TERMS.iter().find(|entry| {
        normalize_key(entry.term) == key
            || entry.aliases.iter().any(|alias| normalize_key(alias) == key)
    })
}

/// Search glossary entries by case-insensitive substring across `term`, `title`,
/// `aliases`, `plain_english`, and `category`.
pub fn search_terms(query: &str) -> Vec<&'static GlossaryEntry> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return TERMS.iter().collect();
    }
    let needle = trimmed.to_lowercase();
    let normalized = normalize_key(trimmed);
    TERMS
        .iter()
        .filter(|entry| {
            let matches_text = |s: &str| {
                let lower = s.to_lowercase();
                lower.contains(&needle)
                    || (!normalized.is_empty() && normalize_key(s).contains(&normalized))
            };
            matches_text(entry.term)
                || matches_text(entry.title)
                || entry.aliases.iter().any(|a| matches_text(a))
                || matches_text(entry.plain_english)
                || matches_text(entry.category)
        })
        .collect()
}

/// Convert offline evaluation metrics into a plain-English quality grade and next step.
pub fn interpret_kld_grade(
    mean_kl: f64,
    top1_flip_rate: f64,
    loop_detected: bool,
) -> QualityVerdict {
    if !mean_kl.is_finite() || !top1_flip_rate.is_finite() || mean_kl >= 5.0 || top1_flip_rate >= 0.85
    {
        QualityVerdict {
            grade: QualityGrade::Collapsed,
            label: "COLLAPSED",
            summary: "Model output distribution collapsed — unusable.",
            next_step: "Raise bits or switch from uniform RTN to calibration-aware PTQ.",
        }
    } else if loop_detected || mean_kl >= 1.0 || top1_flip_rate >= 0.50 {
        QualityVerdict {
            grade: QualityGrade::Degraded,
            label: "DEGRADED",
            summary: "Severe drift or repetition loop detected.",
            next_step: "Run eval_kld.py --bisect-top-k 5 to pinpoint culprit layers, then protect them with --extra-keep.",
        }
    } else if mean_kl >= 0.15 || top1_flip_rate >= 0.25 {
        QualityVerdict {
            grade: QualityGrade::Caution,
            label: "CAUTION",
            summary: "Noticeable drift on hard tokens.",
            next_step: "Check per-category KLD (code/json_tools) and consider protecting top outlier layers.",
        }
    } else if mean_kl >= 0.02 || top1_flip_rate >= 0.08 {
        QualityVerdict {
            grade: QualityGrade::Good,
            label: "GOOD",
            summary: "Solid compression with minor drift.",
            next_step: "Spot-check real task behavior before serving.",
        }
    } else {
        QualityVerdict {
            grade: QualityGrade::Excellent,
            label: "EXCELLENT",
            summary: "Near-lossless match to the reference model.",
            next_step: "Ready for packed export and serving checks.",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contains_at_least_45_unique_terms() {
        let terms = all_terms();
        assert!(terms.len() >= 45, "expected >= 45 terms, got {}", terms.len());
        let mut seen = std::collections::HashSet::new();
        for entry in terms {
            assert!(
                seen.insert(entry.term),
                "duplicate glossary term: {}",
                entry.term
            );
        }
    }

    #[test]
    fn lookup_supports_aliases_and_separator_normalization() {
        assert_eq!(lookup_term("kl").map(|e| e.term), Some("kld"));
        assert_eq!(lookup_term("kl-divergence").map(|e| e.term), Some("kld"));
        assert_eq!(lookup_term("KL DIVERGENCE").map(|e| e.term), Some("kld"));
        assert_eq!(lookup_term("kv").map(|e| e.term), Some("kv_cache"));
        assert_eq!(
            lookup_term("bits-per-weight").map(|e| e.term),
            Some("bpw")
        );
        assert_eq!(lookup_term("nonexistent_term_xyz"), None);
    }

    #[test]
    fn search_finds_outlier_entries() {
        let hits = search_terms("outlier");
        assert!(!hits.is_empty(), "expected search_terms(\"outlier\") to match");
        let names: Vec<&str> = hits.iter().map(|e| e.term).collect();
        assert!(names.contains(&"kurtosis"));
        assert!(names.contains(&"crest_factor"));
    }

    #[test]
    fn interprets_all_five_quality_grades() {
        let exc = interpret_kld_grade(0.005, 0.02, false);
        assert_eq!(exc.grade, QualityGrade::Excellent);
        assert_eq!(exc.label, "EXCELLENT");

        let good = interpret_kld_grade(0.05, 0.03, false);
        assert_eq!(good.grade, QualityGrade::Good);
        assert_eq!(good.label, "GOOD");

        let caution = interpret_kld_grade(0.20, 0.10, false);
        assert_eq!(caution.grade, QualityGrade::Caution);
        assert_eq!(caution.label, "CAUTION");

        let degraded = interpret_kld_grade(1.2, 0.10, false);
        assert_eq!(degraded.grade, QualityGrade::Degraded);
        assert_eq!(degraded.label, "DEGRADED");

        // Loop forces Degraded even when KLD and flip rate are tiny.
        let looped = interpret_kld_grade(0.001, 0.01, true);
        assert_eq!(looped.grade, QualityGrade::Degraded);
        assert_eq!(looped.label, "DEGRADED");

        let collapsed_kl = interpret_kld_grade(5.5, 0.10, false);
        assert_eq!(collapsed_kl.grade, QualityGrade::Collapsed);
        assert_eq!(collapsed_kl.label, "COLLAPSED");

        let collapsed_flip = interpret_kld_grade(0.10, 0.90, false);
        assert_eq!(collapsed_flip.grade, QualityGrade::Collapsed);
        assert_eq!(collapsed_flip.label, "COLLAPSED");
    }
}
