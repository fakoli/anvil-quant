//! Clap CLI schema definitions for `anvil-quant` (`v0.2`).

use std::path::PathBuf;

use anvil_quant_core::QuantAlgorithm;
use clap::{Parser, Subcommand, ValueEnum};

use crate::wizard;

#[derive(Debug, Parser)]
#[command(
    name = "anvil-quant",
    version,
    about = "Offline-first Rust + CUDA quantization, verification, CAS caching, and Studio workbench"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum FormatArg {
    FakeQuant,
    Packed,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum BackendArg {
    Cpu,
    CubeclCpu,
    CubeclCuda,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum MethodArg {
    Hadamard,
    HadamardAsym,
    Gptq,
    Clip,
    Rtn,
}

impl MethodArg {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hadamard => "hadamard",
            Self::HadamardAsym => "hadamard-asym",
            Self::Gptq => "gptq",
            Self::Clip => "clip",
            Self::Rtn => "rtn",
        }
    }

    pub fn to_algorithm(self) -> QuantAlgorithm {
        match self {
            Self::Hadamard => QuantAlgorithm::Hadamard,
            Self::HadamardAsym | Self::Gptq => QuantAlgorithm::HadamardAsym,
            Self::Clip => QuantAlgorithm::Clip,
            Self::Rtn => QuantAlgorithm::Rtn,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum ExportTargetArg {
    Flare,
    FlareRebuild,
    Basalt,
    Fitq2,
    Gguf,
    CompressedTensors,
    Fp8,
    Nvfp4,
    Mxfp4,
    Mxfp8,
    Awq,
    Gptq,
}

impl ExportTargetArg {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Flare => "flare",
            Self::FlareRebuild => "flare-rebuild",
            Self::Basalt => "basalt",
            Self::Fitq2 => "fitq2",
            Self::Gguf => "gguf",
            Self::CompressedTensors => "compressed-tensors",
            Self::Fp8 => "fp8",
            Self::Nvfp4 => "nvfp4",
            Self::Mxfp4 => "mxfp4",
            Self::Mxfp8 => "mxfp8",
            Self::Awq => "awq",
            Self::Gptq => "gptq",
        }
    }

    pub fn uses_native_torch(self) -> bool {
        matches!(
            self,
            Self::CompressedTensors
                | Self::Fp8
                | Self::Nvfp4
                | Self::Mxfp4
                | Self::Mxfp8
                | Self::Awq
                | Self::Gptq
                | Self::Gguf
        )
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum DeviceArg {
    Auto,
    Cpu,
    Cuda,
}

impl DeviceArg {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum SourceArg {
    Auto,
    Archive,
    Hf,
}

#[allow(clippy::large_enum_variant)]
#[derive(Debug, Subcommand)]
pub enum Commands {
    /// One-command setup: persist offline Python, default GPU, archive roots, CAS & runs dirs.
    Setup {
        #[arg(long)]
        yes: bool,
        #[arg(long)]
        python: Option<PathBuf>,
        #[arg(long)]
        gpu_index: Option<String>,
        #[arg(long)]
        archive_root: Vec<PathBuf>,
        #[arg(long)]
        runs_dir: Option<PathBuf>,
        #[arg(long)]
        cas_dir: Option<PathBuf>,
        #[arg(long)]
        staging_dir: Option<PathBuf>,
        /// Export embedded Python adapters + default corpus to a folder for air-gapped bundling.
        #[arg(long)]
        export_bundle: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        json: bool,
    },
    /// Offline SHA-256 content-addressed checkpoint cache (put/get/list/verify/prune).
    Cache {
        #[command(subcommand)]
        action: CacheAction,
    },
    /// Unified header-only inspector for .safetensors directories/files and .basalt containers.
    Inspect {
        path: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// One-command beginner workflow: inspect -> calibrate -> allocate -> quantize -> eval -> scorecard.
    Auto {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        target_bpw: Option<f64>,
        #[arg(long)]
        fit_vram: Option<f64>,
        #[arg(long, default_value_t = 8192)]
        context: u64,
        #[arg(long, default_value_t = 1)]
        tp: u32,
        #[arg(long, default_value_t = 1)]
        dcp: u32,
        #[arg(long, default_value_t = 2.0)]
        overhead_gib: f64,
        #[arg(long, default_value_t = 2048)]
        kv_bytes_per_tok: u64,
        #[arg(long)]
        heal: bool,
        #[arg(long, default_value_t = 3)]
        heal_top_k: usize,
        #[arg(long, default_value_t = 64)]
        group_size: usize,
        #[arg(long, value_enum, default_value_t = MethodArg::Hadamard)]
        method: MethodArg,
        #[arg(long, default_value_t = 3)]
        min_bits: u8,
        #[arg(long, default_value_t = 16)]
        max_bits: u8,
        #[arg(long, value_enum, default_value_t = FormatArg::FakeQuant)]
        format: FormatArg,
        #[arg(long, value_enum, default_value_t = BackendArg::Cpu)]
        quant_backend: BackendArg,
        #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
        device: DeviceArg,
        /// GPU index or `auto` (skips busy GPUs automatically).
        #[arg(long, default_value = "auto")]
        gpu_index: String,
        /// Override the busy-GPU protection interlock.
        #[arg(long)]
        force_gpu: bool,
        #[arg(long)]
        corpus: Option<PathBuf>,
        #[arg(long)]
        python: Option<PathBuf>,
        #[arg(long)]
        sensitivity: Option<PathBuf>,
        #[arg(long)]
        run_id: Option<String>,
        #[arg(long)]
        runs_dir: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
    },
    /// Interactive guided workflow for budgets, quantization, and diagnostics.
    Wizard {
        #[arg(long, value_enum)]
        step: Option<wizard::WizardStep>,
        #[arg(long)]
        dry_run: bool,
    },
    /// Look up plain-English definitions in the built-in offline glossary.
    Explain {
        term: Option<String>,
        #[arg(long)]
        list: bool,
        #[arg(long)]
        search: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Capture one-shot activation-weighted layer sensitivity on CPU or GPU.
    Calibrate {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        corpus: Option<PathBuf>,
        #[arg(long, default_value_t = 64)]
        group_size: usize,
        #[arg(long, value_enum, default_value_t = MethodArg::Hadamard)]
        method: MethodArg,
        #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
        device: DeviceArg,
        #[arg(long, default_value = "auto")]
        gpu_index: String,
        #[arg(long)]
        force_gpu: bool,
        #[arg(long)]
        python: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
    },
    /// Solve convex DP mixed-precision per-layer bit allocation from a sensitivity profile.
    Allocate {
        #[arg(long)]
        sensitivity: PathBuf,
        #[arg(long)]
        target_bpw: f64,
        #[arg(long, default_value_t = 3)]
        min_bits: u8,
        #[arg(long, default_value_t = 16)]
        max_bits: u8,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Evaluate student vs teacher quality with category-sliced KLD and plain-English scorecard.
    Eval {
        #[arg(long)]
        teacher: PathBuf,
        #[arg(long)]
        student: PathBuf,
        #[arg(long)]
        corpus: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
        device: DeviceArg,
        #[arg(long, default_value = "auto")]
        gpu_index: String,
        #[arg(long)]
        force_gpu: bool,
        #[arg(long, default_value_t = 192)]
        max_tokens_per_category: usize,
        #[arg(long, default_value_t = 0)]
        bisect_top_k: usize,
        #[arg(long)]
        zero_floor: bool,
        #[arg(long)]
        generate_prompt: Option<String>,
        #[arg(long, default_value_t = 64)]
        max_new_tokens: usize,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        python: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        json: bool,
    },
    /// Validate quantization recipe files against hardware and ISA rules.
    Recipe {
        #[command(subcommand)]
        action: RecipeAction,
    },
    /// Estimate VRAM footprint and DCP-scaled KV capacity.
    Budget {
        #[arg(long)]
        params_b: f64,
        #[arg(long)]
        bpw: f64,
        #[arg(long)]
        tp: u32,
        #[arg(long)]
        dcp: u32,
        #[arg(long)]
        vram_gib: f64,
        #[arg(long, default_value_t = 0.0)]
        mtp_gib: f64,
        #[arg(long, default_value_t = 0.0)]
        vision_gib: f64,
        #[arg(long, default_value_t = 2048)]
        kv_bytes_per_tok: u64,
        #[arg(long, default_value_t = 4.0)]
        overhead_gib: f64,
        #[arg(long)]
        json: bool,
    },
    /// Deprecated alias for `inspect`: inspect .safetensors headers.
    #[command(hide = true)]
    InspectSafetensors {
        path: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Deprecated alias for `inspect`: inspect .basalt headers.
    #[command(hide = true)]
    InspectBasalt {
        path: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Quantize a .safetensors checkpoint directory using a pluggable backend.
    Quantize {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        bits: Option<u8>,
        #[arg(long)]
        bit_map: Option<PathBuf>,
        #[arg(long, default_value_t = 64)]
        group_size: usize,
        #[arg(long, value_enum, default_value_t = MethodArg::Hadamard)]
        method: MethodArg,
        #[arg(long, value_enum, default_value_t = FormatArg::FakeQuant)]
        format: FormatArg,
        #[arg(long, value_enum, default_value_t = BackendArg::Cpu)]
        backend: BackendArg,
        #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
        device: DeviceArg,
        #[arg(long, default_value = "auto")]
        gpu_index: String,
        #[arg(long)]
        force_gpu: bool,
        #[arg(long)]
        corpus: Option<PathBuf>,
        #[arg(long)]
        python: Option<PathBuf>,
        #[arg(long)]
        extra_keep: Vec<String>,
        #[arg(long)]
        json: bool,
    },
    /// Compare one or more offline KLD evaluation JSON reports side by side.
    Compare {
        reports: Vec<PathBuf>,
        #[arg(long)]
        explain: bool,
        #[arg(long)]
        json: bool,
    },
    /// Plan or apply SHA-256 deduplicated hardlink/copy staging.
    Stage {
        #[command(subcommand)]
        action: StageAction,
    },
    /// Manage user-level operator config (NAS/archive roots, default Python, GPU, CAS).
    Config {
        #[command(subcommand)]
        action: ConfigAction,
    },
    /// Discover and fetch models from configured NAS/local archives first, falling back to Hugging Face.
    Models {
        #[command(subcommand)]
        action: ModelsAction,
    },
    /// Chat interactively (or run a single smoke prompt) against a local model.
    Chat {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        compare_teacher: Option<PathBuf>,
        #[arg(long)]
        prompt: Option<String>,
        #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
        device: DeviceArg,
        #[arg(long, default_value = "auto")]
        gpu_index: String,
        #[arg(long)]
        force_gpu: bool,
        #[arg(long, default_value_t = 128)]
        max_new_tokens: usize,
        #[arg(long)]
        python: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        json: bool,
    },
    /// Export a checkpoint for FLARE, Basalt, FITQ 2.0, GGUF v3 (Q4_0/Q8_0/F16), compressed-tensors, FP8, MXFP4, MXFP8, NVFP4, AWQ, or GPTQ.
    Export {
        #[arg(long, value_enum, default_value_t = ExportTargetArg::Flare)]
        target: ExportTargetArg,
        #[arg(long)]
        recipe: Option<PathBuf>,
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 4)]
        bits: u8,
        #[arg(long, default_value_t = 64)]
        group_size: usize,
        #[arg(long, default_value_t = 3.0)]
        target_bpw: f64,
        #[arg(long)]
        heal: bool,
        #[arg(long)]
        external: bool,
        #[arg(long, default_value = "ignition")]
        ignition_bin: String,
        #[arg(long, default_value = "directory")]
        form: String,
        #[arg(long)]
        deployment: Option<String>,
        #[arg(long)]
        gpus: Option<String>,
        #[arg(long)]
        basalt_repo: Option<PathBuf>,
        #[arg(long, default_value_t = 16)]
        workers: usize,
        #[arg(long)]
        python: Option<PathBuf>,
        #[arg(long)]
        calibrated: bool,
        #[arg(long)]
        run_id: Option<String>,
        #[arg(long)]
        runs_dir: Option<PathBuf>,
        #[arg(long)]
        execute: bool,
        #[arg(long)]
        json: bool,
    },
    /// Active-token calibration builder, ShareAlike/13-gram firewall, and teacher trace capture.
    Calib {
        #[command(subcommand)]
        action: CalibAction,
    },
    /// Standalone +0 B forward-KL distilled FP32 row-scale healing with bit-exact --revert sidecar.
    Heal {
        #[arg(long)]
        teacher: Option<PathBuf>,
        #[arg(long)]
        student: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long, default_value_t = 25)]
        steps: usize,
        #[arg(long, default_value_t = 5e-3)]
        lr: f64,
        #[arg(long)]
        revert: bool,
        #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
        device: DeviceArg,
        #[arg(long, default_value = "auto")]
        gpu_index: String,
        #[arg(long)]
        force_gpu: bool,
        #[arg(long)]
        python: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
    },
    /// Run PyTorch Quantization-Aware Distillation (QAD / Student-OPD) with STE fake-quantization.
    TrainQad {
        #[arg(long)]
        teacher: PathBuf,
        #[arg(long)]
        student: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 3)]
        bits: u8,
        #[arg(long, default_value_t = 64)]
        group_size: usize,
        #[arg(long, default_value_t = 30)]
        steps: usize,
        #[arg(long, default_value_t = 2e-4)]
        lr: f64,
        #[arg(long, default_value = "forward")]
        kl_mode: String,
        #[arg(long)]
        on_policy: bool,
        #[arg(long, default_value_t = 0.05)]
        hysteresis_tau: f64,
        #[arg(long)]
        corpus: Option<PathBuf>,
        #[arg(long, default_value_t = 256)]
        max_seq_len: usize,
        #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
        device: DeviceArg,
        #[arg(long, default_value = "auto")]
        gpu_index: String,
        #[arg(long)]
        force_gpu: bool,
        #[arg(long)]
        python: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        json: bool,
    },
    /// Qualify a local OpenAI/Anthropic-compatible serving endpoint ($0 API spend).
    Bench {
        #[arg(long)]
        base_url: String,
        #[arg(long)]
        model: String,
        #[arg(long, default_value = "endpoint")]
        label: String,
        #[arg(long)]
        test_anthropic: bool,
        #[arg(long)]
        quick: bool,
        #[arg(long)]
        stability: bool,
        #[arg(long, default_value = "")]
        concurrency: String,
        #[arg(long)]
        only_concurrency: bool,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        run_id: Option<String>,
        #[arg(long)]
        runs_dir: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Generate reproducible PTQ calibration or cloud QAD job packets.
    Job {
        #[command(subcommand)]
        action: JobAction,
    },
    /// Probe attached GPUs or diagnose CUDA / NVRTC readiness.
    Gpu {
        #[command(subcommand)]
        action: GpuAction,
    },
    /// Run blockwise quantization microbenchmarks, scaffold custom kernels, or live-verify on GPU.
    Kernel {
        #[command(subcommand)]
        action: KernelAction,
    },
    /// Manage pinned upstream toolchains (BVT, SoloSpec).
    Deps {
        #[command(subcommand)]
        action: DepsAction,
    },
    /// Train a compact Eagle/MTP-style speculative draft head and verify lossless rollback.
    TrainDrafter {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 100)]
        steps: usize,
        #[arg(long, default_value_t = 1e-3)]
        lr: f64,
        #[arg(long, default_value_t = 4)]
        draft_k: usize,
        #[arg(long, default_value_t = 48)]
        eval_tokens: usize,
        #[arg(long)]
        verify_rollback: bool,
        #[arg(long)]
        corpus: Option<PathBuf>,
        #[arg(long, default_value_t = 192)]
        max_seq_len: usize,
        #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
        device: DeviceArg,
        #[arg(long, default_value = "auto")]
        gpu_index: String,
        #[arg(long)]
        force_gpu: bool,
        #[arg(long)]
        python: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        json: bool,
    },
    /// Interactive runnable studio cockpit (or zero-dep 127.0.0.1 web UI).
    Studio {
        #[arg(long)]
        web: bool,
        #[arg(long, default_value_t = 38765)]
        port: u16,
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
    },
    /// Manage named experiment runs and atomic plan_signature crash resume.
    Runs {
        #[command(subcommand)]
        action: RunsAction,
    },
    /// Fail-closed hardware, 1 Hz PCIe link-speed stability, AER, OS cmdline, and CUDA preflight.
    Preflight {
        #[arg(long, default_value_t = 10)]
        seconds: u64,
        #[arg(long)]
        json: bool,
    },
    /// Header-only per-architecture memory, KV-cache, and Hadamard/TP divisibility planner.
    Plan {
        model: PathBuf,
        #[arg(long, default_value_t = 96.0)]
        vram_gib: f64,
        #[arg(long, default_value_t = 1)]
        tp: u32,
        #[arg(long, default_value_t = 1)]
        dcp: u32,
        #[arg(long, default_value_t = 4.0)]
        target_bpw: f64,
        #[arg(long, default_value_t = 128)]
        hadamard_block: u64,
        #[arg(long)]
        non_sm120: bool,
        #[arg(long)]
        host_ram_tables_gib: Option<f64>,
        #[arg(long)]
        vision_gib: Option<f64>,
        #[arg(long)]
        drafter_gib: Option<f64>,
        #[arg(long)]
        json: bool,
    },
    /// Generate a reproducible, public-safe Markdown model card from a recorded run.
    Card {
        #[arg(long)]
        run: String,
        #[arg(long)]
        runs_dir: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Generate a self-contained offline HTML visual report with SVG category KLD chart.
    Report {
        #[arg(long)]
        run: String,
        #[arg(long)]
        runs_dir: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Offline pure-Rust Ed25519 signing and verification over SHA256SUMS manifests.
    Sign {
        #[command(subcommand)]
        action: SignAction,
    },
    /// Generate hardened, self-contained cloud job packets (< 5 MB, manual launch).
    Packet {
        #[command(subcommand)]
        action: PacketAction,
    },
    /// Dequantize an exported artifact (fp8/mxfp4/mxfp8/nvfp4/awq/gptq/compressed-tensors/gguf) and verify live SQNR + KLD.
    VerifyExport {
        #[arg(long)]
        teacher: PathBuf,
        #[arg(long)]
        exported: PathBuf,
        #[arg(long)]
        target: String,
        #[arg(long)]
        corpus: Option<PathBuf>,
        #[arg(long)]
        plant_fault: bool,
        #[arg(long)]
        runtime_url: Option<String>,
        #[arg(long)]
        runtime_model: Option<String>,
        #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
        device: DeviceArg,
        #[arg(long, default_value = "auto")]
        gpu_index: String,
        #[arg(long)]
        force_gpu: bool,
        #[arg(long)]
        python: Option<PathBuf>,
        #[arg(long)]
        run_id: Option<String>,
        #[arg(long)]
        runs_dir: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum CacheAction {
    Put {
        #[arg(long)]
        name: String,
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        cas_dir: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    Get {
        #[arg(long)]
        name: String,
        #[arg(long)]
        dest: PathBuf,
        #[arg(long)]
        cas_dir: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    List {
        #[arg(long)]
        cas_dir: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    Verify {
        #[arg(long)]
        name: String,
        #[arg(long)]
        cas_dir: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    Rm {
        #[arg(long)]
        name: String,
        #[arg(long)]
        cas_dir: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    Prune {
        #[arg(long)]
        cas_dir: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum RecipeAction {
    Validate {
        file: PathBuf,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum SignAction {
    Keygen {
        #[arg(long)]
        publisher: String,
        #[arg(long)]
        priv_out: PathBuf,
        #[arg(long)]
        pub_out: PathBuf,
    },
    Sign {
        #[arg(long)]
        dir: PathBuf,
        #[arg(long)]
        publisher: String,
        #[arg(long)]
        priv_key: PathBuf,
    },
    Verify {
        #[arg(long)]
        dir: PathBuf,
        #[arg(long)]
        pub_key: PathBuf,
    },
}

#[derive(Debug, Subcommand)]
pub enum PacketAction {
    Create {
        #[arg(long)]
        profile: String,
        #[arg(long)]
        model_repo: String,
        #[arg(long, default_value_t = 50.0)]
        budget_usd: f64,
        #[arg(long)]
        out: PathBuf,
    },
}

#[derive(Debug, Subcommand)]
pub enum CalibAction {
    Build {
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        include_fim: bool,
        #[arg(long)]
        include_multilingual: bool,
    },
    Audit {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        sealed_eval: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        license_audit_out: Option<PathBuf>,
        #[arg(long, default_value_t = 0.50)]
        min_raw_share: f64,
    },
    Trace {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 8)]
        max_rows: usize,
        #[arg(long, default_value_t = 32)]
        max_new_tokens: usize,
        #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
        device: DeviceArg,
        #[arg(long, default_value = "auto")]
        gpu_index: String,
        #[arg(long)]
        force_gpu: bool,
        #[arg(long)]
        python: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
pub enum RunsAction {
    List {
        #[arg(long)]
        runs_dir: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    Show {
        run_id: String,
        #[arg(long)]
        runs_dir: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    Resume {
        run_id: String,
        #[arg(long)]
        runs_dir: Option<PathBuf>,
        #[arg(long)]
        method: Option<String>,
        #[arg(long)]
        bits: Option<u8>,
        /// Actually execute missing or pending stages starting after the last completed stage.
        #[arg(long)]
        execute: bool,
        #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
        device: DeviceArg,
        #[arg(long, default_value = "auto")]
        gpu_index: String,
        #[arg(long)]
        force_gpu: bool,
        #[arg(long)]
        python: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    Clean {
        run_id: String,
        #[arg(long)]
        runs_dir: Option<PathBuf>,
        #[arg(long)]
        keep_work: bool,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum StageAction {
    Plan {
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        index: Vec<PathBuf>,
        #[arg(long)]
        auto_hash: bool,
        #[arg(long)]
        json: bool,
    },
    Apply {
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        dest: PathBuf,
        #[arg(long)]
        index: Vec<PathBuf>,
        #[arg(long)]
        auto_hash: bool,
        #[arg(long)]
        json: bool,
    },
}

#[allow(clippy::large_enum_variant)]
#[derive(Debug, Subcommand)]
pub enum ConfigAction {
    Show {
        #[arg(long)]
        json: bool,
    },
    Init {
        #[arg(long)]
        archive_root: Vec<PathBuf>,
        #[arg(long)]
        staging_dir: Option<PathBuf>,
        #[arg(long)]
        deps_dir: Option<PathBuf>,
        #[arg(long)]
        ignition_bin: Option<PathBuf>,
        #[arg(long)]
        basalt_repo: Option<PathBuf>,
        #[arg(long)]
        default_python: Option<PathBuf>,
        #[arg(long)]
        default_gpu_index: Option<String>,
        #[arg(long)]
        default_runs_dir: Option<PathBuf>,
        #[arg(long)]
        cas_dir: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum ModelsAction {
    List {
        #[arg(long)]
        search: Option<String>,
        #[arg(long)]
        archive_root: Vec<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    Fetch {
        spec: String,
        #[arg(long)]
        dest: PathBuf,
        #[arg(long, value_enum, default_value_t = SourceArg::Auto)]
        source: SourceArg,
        #[arg(long)]
        archive_root: Vec<PathBuf>,
        #[arg(long)]
        index: Vec<PathBuf>,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum JobAction {
    Ptq {
        #[arg(long)]
        recipe: PathBuf,
        #[arg(long)]
        calib_dataset: Option<String>,
        #[arg(long, default_value_t = 128)]
        samples: usize,
        #[arg(long, default_value_t = 8192)]
        seq_len: usize,
        #[arg(long)]
        bvt_repo: Option<PathBuf>,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long)]
        calib_dir: Option<PathBuf>,
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[arg(long)]
        pack_hf_dir: Option<PathBuf>,
        #[arg(long, default_value = "e4m3_pair8k")]
        codebook: String,
        #[arg(long, default_value = "balanced")]
        quality: String,
        #[arg(long, default_value = "0")]
        gpus: String,
        #[arg(long)]
        execute: bool,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    Qad {
        #[arg(long)]
        recipe: PathBuf,
        #[arg(long)]
        teacher_repo: String,
        #[arg(long)]
        student_repo: String,
        #[arg(long)]
        budget_usd: f64,
        #[arg(long, default_value_t = 3)]
        bits: u8,
        #[arg(long, default_value_t = 144)]
        steps: usize,
        #[arg(long, default_value = "forward")]
        kl_mode: String,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    Drafter {
        #[arg(long, default_value = "solospec")]
        method: String,
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        repo_dir: Option<PathBuf>,
        #[arg(long, default_value = "0")]
        gpus: String,
        #[arg(long, default_value_t = 500)]
        steps: usize,
        #[arg(long, default_value_t = 2048)]
        max_seq_len: usize,
        #[arg(long)]
        execute: bool,
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
pub enum GpuAction {
    Probe {
        #[arg(long)]
        json: bool,
    },
    Doctor {
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum DepsAction {
    List {
        #[arg(long)]
        deps_dir: Option<PathBuf>,
        #[arg(long)]
        only: Option<String>,
        #[arg(long)]
        json: bool,
    },
    Sync {
        #[arg(long)]
        deps_dir: Option<PathBuf>,
        #[arg(long)]
        only: Option<String>,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum KernelAction {
    Bench {
        #[arg(long, default_value_t = 65536)]
        size: usize,
        #[arg(long, default_value_t = 4)]
        bits: u8,
        #[arg(long, default_value_t = 64)]
        group_size: usize,
        #[arg(long)]
        json: bool,
    },
    List {
        #[arg(long)]
        json: bool,
    },
    New {
        #[arg(long)]
        name: String,
        #[arg(long, default_value = "int4-gemv")]
        kind: String,
        #[arg(long)]
        output: PathBuf,
    },
    Verify {
        #[arg(long)]
        kernel: String,
        #[arg(long, default_value_t = 4096)]
        n: usize,
        #[arg(long, default_value_t = 4096)]
        k: usize,
        #[arg(long, default_value_t = 64)]
        group_size: usize,
        #[arg(long, default_value_t = 10)]
        warmup: usize,
        #[arg(long, default_value_t = 50)]
        iters: usize,
        #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
        device: DeviceArg,
        #[arg(long, default_value = "auto")]
        gpu_index: String,
        #[arg(long)]
        force_gpu: bool,
        #[arg(long)]
        python: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        json: bool,
    },
}
