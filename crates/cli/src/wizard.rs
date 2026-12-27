//! Interactive stdlib-only guided workflow for novice ML quantization operators.

use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use anvil_quant_core::{
    BudgetRequest, GlossaryEntry, OutputFormat, QuantizeConfig, all_terms, estimate_budget,
    lookup_term, quantize_model_dir_with_backend, search_terms,
};
use clap::ValueEnum;

use crate::args::{BackendArg, FormatArg};
use crate::commands::{format_compare_reports, select_backend};

/// Steps available in the interactive wizard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum WizardStep {
    Budget,
    Quantize,
    Diagnose,
    Compare,
    Glossary,
    Auto,
    Models,
    Kernels,
    Drafters,
}

/// Run the guided interactive workflow, optionally jumping directly to a step.
pub fn run_wizard(
    step: Option<WizardStep>,
    dry_run: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();
    run_wizard_with_io(step, dry_run, &mut reader, &mut writer)
}

fn run_wizard_with_io(
    step: Option<WizardStep>,
    dry_run: bool,
    reader: &mut impl BufRead,
    writer: &mut impl Write,
) -> Result<(), Box<dyn std::error::Error>> {
    let chosen = match step {
        Some(s) => s,
        None => {
            writeln!(writer, "=== anvil-quant guided wizard ===")?;
            writeln!(
                writer,
                "Pick a task below (press Enter or Ctrl-D to exit cleanly):"
            )?;
            writeln!(writer, "  1. budget   - Check if a model fits my GPUs")?;
            writeln!(writer, "  2. quantize - Quantize a local model with safe presets")?;
            writeln!(
                writer,
                "  3. diagnose - Build an eval_kld.py command with layer bisection"
            )?;
            writeln!(
                writer,
                "  4. compare  - Compare evaluation JSON reports with grades"
            )?;
            writeln!(
                writer,
                "  5. glossary - Look up quantization & serving terms in plain English"
            )?;
            writeln!(
                writer,
                "  6. auto     - Build an end-to-end --fit-vram --heal command"
            )?;
            writeln!(
                writer,
                "  7. models   - Fetch from NAS/local archive first, else Hugging Face"
            )?;
            writeln!(
                writer,
                "  8. kernels  - List, scaffold, and live-verify custom GPU kernels"
            )?;
            writeln!(
                writer,
                "  9. drafters - Train and lossless-verify a local speculative drafter"
            )?;
            write!(writer, "Choice [1-9]: ")?;
            writer.flush()?;
            let Some(line) = read_line_opt(reader)? else {
                writeln!(writer, "\nEOF reached; exiting wizard.")?;
                return Ok(());
            };
            match line.trim().to_lowercase().as_str() {
                "" | "q" | "quit" | "exit" => {
                    writeln!(writer, "Exiting wizard.")?;
                    return Ok(());
                }
                "1" | "budget" => WizardStep::Budget,
                "2" | "quantize" => WizardStep::Quantize,
                "3" | "diagnose" => WizardStep::Diagnose,
                "4" | "compare" => WizardStep::Compare,
                "5" | "glossary" => WizardStep::Glossary,
                "6" | "auto" => WizardStep::Auto,
                "7" | "models" => WizardStep::Models,
                "8" | "kernels" => WizardStep::Kernels,
                "9" | "drafters" => WizardStep::Drafters,
                other => {
                    return Err(format!(
                        "unknown choice '{other}'; expected 1-9 or a step name"
                    )
                    .into());
                }
            }
        }
    };

    match chosen {
        WizardStep::Budget => step_budget(reader, writer),
        WizardStep::Quantize => step_quantize(dry_run, reader, writer),
        WizardStep::Diagnose => step_diagnose(reader, writer),
        WizardStep::Compare => step_compare(reader, writer),
        WizardStep::Glossary => step_glossary(reader, writer),
        WizardStep::Auto => step_auto(reader, writer),
        WizardStep::Models => step_models(reader, writer),
        WizardStep::Kernels => step_kernels(writer),
        WizardStep::Drafters => step_drafters(writer),
    }
}

fn read_line_opt(reader: &mut impl BufRead) -> io::Result<Option<String>> {
    let mut buf = String::new();
    let n = reader.read_line(&mut buf)?;
    if n == 0 {
        return Ok(None);
    }
    Ok(Some(buf))
}

fn prompt_string(
    reader: &mut impl BufRead,
    writer: &mut impl Write,
    label: &str,
    default: &str,
) -> io::Result<String> {
    if default.is_empty() {
        write!(writer, "{label}: ")?;
    } else {
        write!(writer, "{label} [{default}]: ")?;
    }
    writer.flush()?;
    match read_line_opt(reader)? {
        None => {
            writeln!(writer)?;
            Ok(default.to_string())
        }
        Some(line) => {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                Ok(default.to_string())
            } else {
                Ok(trimmed.to_string())
            }
        }
    }
}

fn prompt_parse<T>(
    reader: &mut impl BufRead,
    writer: &mut impl Write,
    label: &str,
    default: T,
) -> io::Result<T>
where
    T: std::str::FromStr + std::fmt::Display + Copy,
{
    loop {
        let def_str = default.to_string();
        write!(writer, "{label} [{def_str}]: ")?;
        writer.flush()?;
        match read_line_opt(reader)? {
            None => {
                writeln!(writer)?;
                return Ok(default);
            }
            Some(line) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    return Ok(default);
                }
                match trimmed.parse::<T>() {
                    Ok(v) => return Ok(v),
                    Err(_) => {
                        writeln!(writer, "  invalid value '{trimmed}', please try again.")?;
                    }
                }
            }
        }
    }
}

fn shell_quote(s: &str) -> String {
    if s.is_empty() {
        return "''".to_string();
    }
    let safe = s
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || "-_./:=+@,".contains(c));
    if safe {
        s.to_string()
    } else {
        let escaped = s.replace('\'', "'\\''");
        format!("'{escaped}'")
    }
}

fn step_budget(
    reader: &mut impl BufRead,
    writer: &mut impl Write,
) -> Result<(), Box<dyn std::error::Error>> {
    writeln!(writer, "\n--- Step 1: GPU Memory & KV Budget ---")?;
    writeln!(
        writer,
        "Checks whether model weights + overhead fit in VRAM and estimates KV cache token capacity."
    )?;
    let params_b = prompt_parse(reader, writer, "Model parameters in billions (params_b)", 8.0_f64)?;
    let bpw = prompt_parse(
        reader,
        writer,
        "Target effective bits per weight (bpw, e.g. 4.25 for 4-bit + scales)",
        4.25_f64,
    )?;
    let tp = prompt_parse(reader, writer, "GPU count / tensor parallel size (tp)", 1_u32)?;
    writeln!(
        writer,
        "  Tip: For replicated latent KV caches (like MLA), dcp=1 copies KV onto every GPU."
    )?;
    writeln!(
        writer,
        "       Setting dcp=tp shards KV across GPUs and doubles usable KV capacity on tp=2."
    )?;
    let dcp = prompt_parse(
        reader,
        writer,
        "Decode context parallelism / KV sharding (dcp, 1..=tp)",
        1_u32,
    )?;
    let vram_gib = prompt_parse(reader, writer, "Usable VRAM per GPU in GiB", 24.0_f64)?;
    let kv_bytes_per_tok =
        prompt_parse(reader, writer, "KV cache bytes per token (per rank)", 2048_u64)?;
    let mtp_gib = prompt_parse(
        reader,
        writer,
        "Optional MTP / draft head size in GiB",
        0.0_f64,
    )?;
    let vision_gib = prompt_parse(
        reader,
        writer,
        "Optional vision tower size in GiB",
        0.0_f64,
    )?;
    let overhead_gib = prompt_parse(
        reader,
        writer,
        "Runtime CUDA/buffer overhead per GPU in GiB",
        4.0_f64,
    )?;

    let req = BudgetRequest {
        params_b,
        bpw,
        mtp_gib,
        vision_gib,
        tp,
        dcp,
        vram_gib_per_gpu: vram_gib,
        kv_bytes_per_token: kv_bytes_per_tok,
        runtime_overhead_gib: overhead_gib,
    };
    let est = estimate_budget(&req)?;

    writeln!(writer, "\nResult:")?;
    if est.feasible {
        writeln!(
            writer,
            "  VERDICT: FITS ({:.2} GiB/GPU weights, {:.2} GiB/GPU left for KV cache -> ~{} tokens)",
            est.weights_gib_per_gpu, est.kv_headroom_gib_per_gpu, est.estimated_kv_tokens
        )?;
    } else {
        writeln!(
            writer,
            "  VERDICT: DOES NOT FIT ({:.2} GiB/GPU weights + {:.2} GiB overhead exceeds {:.2} GiB VRAM)",
            est.weights_gib_per_gpu, overhead_gib, vram_gib
        )?;
    }
    for note in &est.notes {
        writeln!(writer, "  note: {note}")?;
    }

    writeln!(writer, "\nRepeatable command:")?;
    writeln!(
        writer,
        "  anvil-quant budget --params-b {params_b} --bpw {bpw} --tp {tp} --dcp {dcp} --vram-gib {vram_gib} --kv-bytes-per-tok {kv_bytes_per_tok} --mtp-gib {mtp_gib} --vision-gib {vision_gib} --overhead-gib {overhead_gib}"
    )?;
    Ok(())
}

fn step_quantize(
    dry_run: bool,
    reader: &mut impl BufRead,
    writer: &mut impl Write,
) -> Result<(), Box<dyn std::error::Error>> {
    writeln!(writer, "\n--- Step 2: Guided Quantization ---")?;
    writeln!(writer, "Choose a precision preset:")?;
    writeln!(writer, "  1. Near-lossless 8-bit (bits=8, group_size=64)")?;
    writeln!(
        writer,
        "  2. Balanced 4-bit [Recommended] (bits=4, group_size=64)"
    )?;
    writeln!(writer, "  3. Compact 3-bit (bits=3, group_size=64)")?;
    writeln!(writer, "  4. Custom (choose bits and group_size)")?;
    let preset = prompt_string(reader, writer, "Preset [1-4]", "2")?;
    let (bits, group_size): (u8, usize) = match preset.as_str() {
        "1" => (8, 64),
        "2" => (4, 64),
        "3" => (3, 64),
        "4" => {
            let b = prompt_parse(reader, writer, "Bitwidth (2..=8)", 4_u8)?;
            let g = prompt_parse(reader, writer, "Group size (e.g. 32, 64, 128)", 64_usize)?;
            (b, g)
        }
        other => return Err(format!("unknown preset '{other}'; expected 1-4").into()),
    };

    writeln!(writer, "\nOutput format explanation:")?;
    writeln!(
        writer,
        "  fake-quant - Keeps floating-point tensor layout on disk so eval_kld.py can measure quality drift."
    )?;
    writeln!(
        writer,
        "  packed     - Writes compact bit-packed codes + scales for the smallest disk footprint."
    )?;
    let fmt_raw = prompt_string(reader, writer, "Format (fake-quant/packed)", "fake-quant")?;
    let (format_arg, format_label) = match fmt_raw.to_lowercase().as_str() {
        "fake-quant" | "fake_quant" | "fake" => (FormatArg::FakeQuant, "fake-quant"),
        "packed" => (FormatArg::Packed, "packed"),
        other => return Err(format!("unknown format '{other}'; expected fake-quant or packed").into()),
    };

    let input = prompt_string(reader, writer, "Input model directory", "./model")?;
    let output = prompt_string(reader, writer, "Output directory", "./quantized-out")?;
    let backend_raw = prompt_string(
        reader,
        writer,
        "Backend (cpu / cubecl-cpu / cubecl-cuda)",
        "cpu",
    )?;
    let (backend_arg, backend_label) = match backend_raw.to_lowercase().as_str() {
        "cpu" => (BackendArg::Cpu, "cpu"),
        "cubecl-cpu" | "cubecl_cpu" => (BackendArg::CubeclCpu, "cubecl-cpu"),
        "cubecl-cuda" | "cubecl_cuda" => (BackendArg::CubeclCuda, "cubecl-cuda"),
        other => {
            return Err(format!(
                "unknown backend '{other}'; expected cpu, cubecl-cpu, or cubecl-cuda"
            )
            .into());
        }
    };

    let extra_raw = prompt_string(
        reader,
        writer,
        "Extra keep patterns (optional, comma-separated)",
        "",
    )?;
    let extra_keep: Vec<String> = extra_raw
        .split([',', ' '])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();

    let mut cmd = format!(
        "anvil-quant quantize --input {} --output {} --bits {bits} --group-size {group_size} --format {format_label} --backend {backend_label}",
        shell_quote(&input),
        shell_quote(&output),
    );
    for pat in &extra_keep {
        cmd.push_str(&format!(" --extra-keep {}", shell_quote(pat)));
    }
    writeln!(writer, "\nRepeatable command:")?;
    writeln!(writer, "  {cmd}")?;

    if dry_run {
        writeln!(writer, "Dry-run mode enabled; skipping execution.")?;
        return Ok(());
    }

    let confirm = prompt_string(reader, writer, "Execute this command now? (y/N)", "n")?;
    if !matches!(confirm.to_lowercase().as_str(), "y" | "yes") {
        writeln!(writer, "Skipped execution.")?;
        return Ok(());
    }

    let mut cfg = QuantizeConfig {
        bits,
        group_size,
        format: match format_arg {
            FormatArg::FakeQuant => OutputFormat::FakeQuant,
            FormatArg::Packed => OutputFormat::Packed,
        },
        ..Default::default()
    };
    cfg.keep_patterns.extend(extra_keep);
    let runner = select_backend(backend_arg, 0)?;
    let report = quantize_model_dir_with_backend(
        &PathBuf::from(input),
        &PathBuf::from(output),
        &cfg,
        runner.as_ref(),
    )?;
    writeln!(
        writer,
        "Done: backend={} format={} bits={} group={} eff_bpw={:.2} sqnr={:.2}dB elapsed={:.2}s out_bytes={}",
        report.backend,
        report.format.as_str(),
        report.bits,
        report.group_size,
        report.effective_packed_bpw,
        report.overall_sqnr_db,
        report.elapsed_secs,
        report.total_output_bytes
    )?;
    Ok(())
}

fn step_diagnose(
    reader: &mut impl BufRead,
    writer: &mut impl Write,
) -> Result<(), Box<dyn std::error::Error>> {
    writeln!(writer, "\n--- Step 3: Offline Quality Diagnosis Builder ---")?;
    writeln!(
        writer,
        "Builds an eval_kld.py command to compare a teacher checkpoint against a fake-quant student:"
    )?;
    writeln!(
        writer,
        "  mean_kl      - Average probability drift from the teacher (lower is better; <0.02 is EXCELLENT)."
    )?;
    writeln!(
        writer,
        "  top1_flip    - Fraction of tokens where the #1 greedy choice changed."
    )?;
    writeln!(
        writer,
        "  ppl_delta    - Perplexity increase relative to the teacher."
    )?;
    writeln!(
        writer,
        "  --bisect-top-k 5 - Restores the 5 most suspect layers one by one to identify culprits."
    )?;

    let teacher = prompt_string(reader, writer, "Teacher (reference) model path", "./teacher")?;
    let student = prompt_string(
        reader,
        writer,
        "Student (fake-quant) model path",
        "./student",
    )?;
    let device_raw = prompt_string(reader, writer, "Device (auto / cpu / cuda)", "auto")?;
    let device = match device_raw.to_lowercase().as_str() {
        "auto" => "auto",
        "cpu" => "cpu",
        "cuda" => "cuda",
        other => return Err(format!("unknown device '{other}'; expected auto, cpu, or cuda").into()),
    };
    let corpus = prompt_string(
        reader,
        writer,
        "Corpus path",
        "profiles/eval/default-corpus.json",
    )?;
    let out_json = prompt_string(
        reader,
        writer,
        "Optional output JSON path (leave blank to skip)",
        "",
    )?;

    let mut cmd = format!(
        "python3 adapters/python/eval_kld.py --teacher {} --student {} --device {device} --corpus {} --bisect-top-k 5",
        shell_quote(&teacher),
        shell_quote(&student),
        shell_quote(&corpus),
    );
    if !out_json.is_empty() {
        cmd.push_str(&format!(" --out {}", shell_quote(&out_json)));
    }
    writeln!(writer, "\nRepeatable command:")?;
    writeln!(writer, "  {cmd}")?;
    Ok(())
}

fn step_compare(
    reader: &mut impl BufRead,
    writer: &mut impl Write,
) -> Result<(), Box<dyn std::error::Error>> {
    writeln!(writer, "\n--- Step 4: Compare Evaluation Reports ---")?;
    writeln!(
        writer,
        "Enter space-separated eval JSON report paths produced by eval_kld.py."
    )?;
    let raw = prompt_string(reader, writer, "Report JSON paths", "")?;
    let paths: Vec<PathBuf> = raw
        .split_whitespace()
        .map(PathBuf::from)
        .collect();
    if paths.is_empty() {
        writeln!(writer, "No report paths provided; nothing to compare.")?;
        return Ok(());
    }
    let rendered = format_compare_reports(&paths, false)?;
    write!(writer, "{rendered}")?;
    Ok(())
}

fn step_glossary(
    reader: &mut impl BufRead,
    writer: &mut impl Write,
) -> Result<(), Box<dyn std::error::Error>> {
    writeln!(writer, "\n--- Step 5: Built-in Plain-English Glossary ---")?;
    writeln!(
        writer,
        "Type any term (e.g. kld, dcp, bpw), 'list' to view all terms, or 'quit' to exit."
    )?;
    loop {
        write!(writer, "\nglossary> ")?;
        writer.flush()?;
        let Some(line) = read_line_opt(reader)? else {
            writeln!(writer, "\nEOF reached; exiting glossary.")?;
            break;
        };
        let query = line.trim();
        if query.is_empty() || matches!(query.to_lowercase().as_str(), "q" | "quit" | "exit") {
            break;
        }
        if query.eq_ignore_ascii_case("list") {
            for entry in all_terms() {
                writeln!(writer, "  {:<18} [{}] {}", entry.term, entry.category, entry.title)?;
            }
            continue;
        }
        if let Some(entry) = lookup_term(query) {
            write_entry(writer, entry)?;
        } else {
            let hits = search_terms(query);
            if hits.is_empty() {
                writeln!(
                    writer,
                    "No entry found for '{query}'. Type 'list' to see all {} built-in terms.",
                    all_terms().len()
                )?;
            } else {
                writeln!(writer, "No exact match for '{query}'. Related entries:")?;
                for hit in hits {
                    writeln!(writer, "  {:<18} [{}] {}", hit.term, hit.category, hit.title)?;
                }
            }
        }
    }
    Ok(())
}

fn step_auto(
    reader: &mut impl BufRead,
    writer: &mut impl Write,
) -> Result<(), Box<dyn std::error::Error>> {
    writeln!(writer, "\n--- Step 6: End-to-End Auto Builder (--fit-vram + --heal) ---")?;
    let input = prompt_string(reader, writer, "Input model directory", "./models/base")?;
    let output = prompt_string(reader, writer, "Output directory", "./models/out")?;
    let fit_vram = prompt_parse(reader, writer, "VRAM budget per GPU (GiB)", 12.0_f64)?;
    let context = prompt_parse(reader, writer, "Reserved KV context tokens", 8192_u64)?;
    let gpu_index = prompt_parse(reader, writer, "Free GPU index (from `gpu doctor`)", 0_usize)?;
    writeln!(writer, "\nRepeatable command:")?;
    writeln!(
        writer,
        "  anvil-quant auto --input {} --output {} --fit-vram {fit_vram} --context {context} --method hadamard --format packed --heal --device auto --gpu-index {gpu_index}",
        shell_quote(&input),
        shell_quote(&output),
    )?;
    Ok(())
}

fn step_models(
    reader: &mut impl BufRead,
    writer: &mut impl Write,
) -> Result<(), Box<dyn std::error::Error>> {
    writeln!(writer, "\n--- Step 7: NAS / Hugging Face Model Fetch ---")?;
    let spec = prompt_string(reader, writer, "Model repo ID (org/name or org/name@rev)", "example/model-7b")?;
    let dest = prompt_string(reader, writer, "Local staging destination", "./models/base")?;
    writeln!(writer, "\nConfigure archive roots once (outside Git):")?;
    writeln!(writer, "  anvil-quant config init --archive-root <nas-mount-path>")?;
    writeln!(writer, "\nList archived models or fetch (checks NAS/archive first, else Hugging Face):")?;
    writeln!(writer, "  anvil-quant models list")?;
    writeln!(
        writer,
        "  anvil-quant models fetch {} --dest {}",
        shell_quote(&spec),
        shell_quote(&dest),
    )?;
    Ok(())
}

fn step_kernels(writer: &mut impl Write) -> Result<(), Box<dyn std::error::Error>> {
    writeln!(writer, "\n=== Custom GPU Kernels (Triton SM120 / Rust CubeCL) ===")?;
    writeln!(writer, "Why: fused kernels unpack 4-bit weights in registers once instead of expanding to FP16 in VRAM.")?;
    writeln!(writer, "\nCopy-paste workflow:")?;
    writeln!(writer, "  anvil-quant kernel list")?;
    writeln!(writer, "  anvil-quant kernel new --name my_int4 --kind int4-gemv --output ./my_int4.py")?;
    writeln!(writer, "  anvil-quant kernel verify --kernel ./my_int4.py --n 4096 --k 4096 --device cuda --gpu-index 0")?;
    Ok(())
}

fn step_drafters(writer: &mut impl Write) -> Result<(), Box<dyn std::error::Error>> {
    writeln!(writer, "\n=== Speculative Drafters (Lossless Decode Speedup) ===")?;
    writeln!(writer, "Why: a tiny residual head drafts K tokens cheaply; the target verifies all K in one pass.")?;
    writeln!(writer, "\nCopy-paste workflow:")?;
    writeln!(writer, "  anvil-quant train-drafter --model ./models/base --output ./models/drafter --steps 100 --draft-k 4 --device cuda --gpu-index 0")?;
    writeln!(writer, "  anvil-quant deps sync   # pins BVT and SoloSpec locally")?;
    Ok(())
}

pub(crate) fn write_entry(writer: &mut impl Write, entry: &GlossaryEntry) -> io::Result<()> {
    writeln!(writer, "{} ({}) [{}]", entry.title, entry.term, entry.category)?;
    if !entry.aliases.is_empty() {
        writeln!(writer, "  Aliases:      {}", entry.aliases.join(", "))?;
    }
    writeln!(writer, "  Plain English: {}", entry.plain_english)?;
    writeln!(writer, "  Analogy:       {}", entry.analogy)?;
    writeln!(writer, "  Rule of thumb: {}", entry.rule_of_thumb)?;
    writeln!(writer, "  Try next:      {}", entry.related_command)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn budget_wizard_runs_with_defaults_on_eof() {
        let mut input = Cursor::new(b"");
        let mut out = Vec::new();
        run_wizard_with_io(Some(WizardStep::Budget), true, &mut input, &mut out)
            .expect("EOF should succeed cleanly");
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("Repeatable command:"));
        assert!(text.contains("anvil-quant budget"));
    }

    #[test]
    fn quantize_wizard_dry_run_prints_command_without_executing() {
        let mut input = Cursor::new(b"2\nfake-quant\n./in\n./out\ncpu\nlm_head,embed\n");
        let mut out = Vec::new();
        run_wizard_with_io(Some(WizardStep::Quantize), true, &mut input, &mut out)
            .expect("dry-run should succeed");
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("anvil-quant quantize"));
        assert!(text.contains("--bits 4"));
        assert!(text.contains("--extra-keep lm_head"));
        assert!(text.contains("Dry-run mode enabled"));
    }

    #[test]
    fn diagnose_wizard_builds_bisect_command() {
        let mut input = Cursor::new(b"./t\n./s\ncpu\nprofiles/eval/default-corpus.json\n./out.json\n");
        let mut out = Vec::new();
        run_wizard_with_io(Some(WizardStep::Diagnose), true, &mut input, &mut out)
            .expect("diagnose should succeed");
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("python3 adapters/python/eval_kld.py"));
        assert!(text.contains("--bisect-top-k 5"));
        assert!(text.contains("--out ./out.json"));
    }

    #[test]
    fn glossary_wizard_exits_cleanly_on_eof_after_lookup() {
        let mut input = Cursor::new(b"kld\n");
        let mut out = Vec::new();
        run_wizard_with_io(Some(WizardStep::Glossary), true, &mut input, &mut out)
            .expect("glossary should succeed on EOF");
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("KL Divergence"));
    }

    #[test]
    fn menu_exits_cleanly_on_eof() {
        let mut input = Cursor::new(b"");
        let mut out = Vec::new();
        run_wizard_with_io(None, true, &mut input, &mut out).expect("menu EOF should succeed");
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("exiting wizard"));
    }
}
