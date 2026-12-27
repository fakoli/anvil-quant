//! Calibration, allocation, quantization, evaluation, healing, QAD/OPD, and chat commands.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use anvil_quant_core::{
    OutputFormat, QuantizeConfig, format_scorecard_text, load_bit_allocation, load_sensitivity,
    quantize_model_dir_with_progress, save_bit_allocation, solve_bit_allocation,
};

use crate::args::{BackendArg, DeviceArg, FormatArg, MethodArg};
use crate::commands::{
    EvalReport, eval_report_to_scorecard, print_allocation_summary, select_backend,
};
use crate::{gpu_guard, runner};

#[allow(clippy::too_many_arguments)]
pub fn handle_calibrate(
    model: PathBuf,
    out: PathBuf,
    corpus: Option<PathBuf>,
    group_size: usize,
    method: MethodArg,
    device: DeviceArg,
    gpu_index_spec: String,
    force_gpu: bool,
    python: Option<PathBuf>,
    dry_run: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let gpu_index = if dry_run {
        gpu_guard::resolve_gpu_index(&gpu_index_spec, device.as_str(), force_gpu).unwrap_or(0)
    } else {
        gpu_guard::resolve_gpu_index(&gpu_index_spec, device.as_str(), force_gpu)?
    };
    let script = runner::resolve_adapter_script("calibrate_sensitivity.py")?;
    let corpus_path = match corpus {
        Some(c) => c,
        None => runner::resolve_default_corpus()?,
    };
    let args = vec![
        "--model".to_string(),
        model.display().to_string(),
        "--out".to_string(),
        out.display().to_string(),
        "--corpus".to_string(),
        corpus_path.display().to_string(),
        "--group-size".to_string(),
        group_size.to_string(),
        "--method".to_string(),
        method.as_str().to_string(),
        "--device".to_string(),
        device.as_str().to_string(),
    ];
    runner::run_adapter(&script, &args, device.as_str(), gpu_index, python.as_deref(), dry_run)
}

pub fn handle_allocate(
    sensitivity: PathBuf,
    target_bpw: f64,
    min_bits: u8,
    max_bits: u8,
    out: Option<PathBuf>,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let profile = load_sensitivity(&sensitivity)?;
    let plan = solve_bit_allocation(&profile, target_bpw, min_bits, max_bits)?;
    if let Some(p) = &out {
        save_bit_allocation(&plan, p)?;
    }
    if json {
        println!("{}", serde_json::to_string_pretty(&plan)?);
    } else {
        print_allocation_summary(&plan);
        if let Some(p) = &out {
            println!("Saved bit map: {}", p.display());
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn handle_eval(
    teacher: PathBuf,
    student: PathBuf,
    corpus: Option<PathBuf>,
    device: DeviceArg,
    gpu_index_spec: String,
    force_gpu: bool,
    max_tokens_per_category: usize,
    bisect_top_k: usize,
    zero_floor: bool,
    generate_prompt: Option<String>,
    max_new_tokens: usize,
    out: Option<PathBuf>,
    python: Option<PathBuf>,
    dry_run: bool,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let gpu_index = if dry_run {
        gpu_guard::resolve_gpu_index(&gpu_index_spec, device.as_str(), force_gpu).unwrap_or(0)
    } else {
        gpu_guard::resolve_gpu_index(&gpu_index_spec, device.as_str(), force_gpu)?
    };
    let script = runner::resolve_adapter_script("eval_kld.py")?;
    let corpus_path = match corpus {
        Some(c) => c,
        None => runner::resolve_default_corpus()?,
    };
    let out_path = out.unwrap_or_else(|| student.join("eval-report.json"));
    let mut args = vec![
        "--teacher".to_string(),
        teacher.display().to_string(),
        "--student".to_string(),
        student.display().to_string(),
        "--corpus".to_string(),
        corpus_path.display().to_string(),
        "--device".to_string(),
        device.as_str().to_string(),
        "--max-tokens-per-category".to_string(),
        max_tokens_per_category.to_string(),
        "--bisect-top-k".to_string(),
        bisect_top_k.to_string(),
        "--max-new-tokens".to_string(),
        max_new_tokens.to_string(),
        "--out".to_string(),
        out_path.display().to_string(),
    ];
    if zero_floor {
        args.push("--zero-floor".to_string());
    }
    if let Some(p) = generate_prompt {
        args.push("--generate-prompt".to_string());
        args.push(p);
    }
    runner::run_adapter(&script, &args, device.as_str(), gpu_index, python.as_deref(), dry_run)?;
    if !dry_run {
        let raw = fs::read_to_string(&out_path)?;
        let parsed: EvalReport = serde_json::from_str(&raw)?;
        if json {
            println!("{raw}");
        } else {
            println!();
            println!("{}", format_scorecard_text(&eval_report_to_scorecard(&parsed)));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn handle_quantize(
    input: PathBuf,
    output: PathBuf,
    bits: Option<u8>,
    bit_map: Option<PathBuf>,
    group_size: usize,
    method: MethodArg,
    format: FormatArg,
    backend: BackendArg,
    device: DeviceArg,
    gpu_index_spec: String,
    force_gpu: bool,
    corpus: Option<PathBuf>,
    python: Option<PathBuf>,
    extra_keep: Vec<String>,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let gpu_index = if method == MethodArg::Gptq || matches!(backend, BackendArg::CubeclCuda) {
        gpu_guard::resolve_gpu_index(&gpu_index_spec, device.as_str(), force_gpu)?
    } else {
        0
    };
    if method == MethodArg::Gptq {
        let script = runner::resolve_adapter_script("quantize_gptq.py")?;
        let resolved_bits = bits.unwrap_or(3);
        let corpus_path = match corpus {
            Some(c) => c,
            None => runner::resolve_default_corpus()?,
        };
        let mut args = vec![
            "--input".to_string(),
            input.display().to_string(),
            "--output".to_string(),
            output.display().to_string(),
            "--bits".to_string(),
            resolved_bits.to_string(),
            "--group-size".to_string(),
            group_size.to_string(),
            "--corpus".to_string(),
            corpus_path.display().to_string(),
            "--device".to_string(),
            device.as_str().to_string(),
        ];
        if let Some(bm) = bit_map {
            args.push("--bit-map".to_string());
            args.push(bm.display().to_string());
        }
        for pat in extra_keep {
            args.push("--extra-keep".to_string());
            args.push(pat);
        }
        if json {
            args.push("--json".to_string());
        }
        return runner::run_adapter(&script, &args, device.as_str(), gpu_index, python.as_deref(), false);
    }
    let bit_overrides = match bit_map {
        Some(path) => load_bit_allocation(&path)?.assignments,
        None => BTreeMap::new(),
    };
    let resolved_bits = bits.unwrap_or(4);
    if bits.is_none() && bit_overrides.is_empty() {
        return Err("pass either --bits <2..=8> or --bit-map <allocation.json>".into());
    }
    let mut cfg = QuantizeConfig {
        bits: resolved_bits,
        group_size,
        format: match format {
            FormatArg::FakeQuant => OutputFormat::FakeQuant,
            FormatArg::Packed => OutputFormat::Packed,
        },
        algorithm: method.to_algorithm(),
        bit_overrides,
        ..Default::default()
    };
    cfg.keep_patterns.extend(extra_keep);
    let runner_backend = select_backend(backend, gpu_index)?;
    let report = quantize_model_dir_with_progress(&input, &output, &cfg, runner_backend.as_ref(), |i, total, name| {
        if !json {
            println!("  [shard {i}/{total}] {name}");
        }
    })?;
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "backend={} method={} format={} bits={} group={} eff_bpw={:.2} sqnr={:.2}dB quantized={}/{} ({:.1}%) elapsed={:.2}s out_bytes={}",
            report.backend,
            report.method.as_str(),
            report.format.as_str(),
            report.bits,
            report.group_size,
            report.effective_packed_bpw,
            report.overall_sqnr_db,
            report.quantized_params,
            report.total_params,
            report.quantized_ratio * 100.0,
            report.elapsed_secs,
            report.total_output_bytes
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn handle_heal(
    teacher: Option<PathBuf>,
    student: PathBuf,
    output: Option<PathBuf>,
    steps: usize,
    lr: f64,
    revert: bool,
    device: DeviceArg,
    gpu_index_spec: String,
    force_gpu: bool,
    python: Option<PathBuf>,
    dry_run: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let script = runner::resolve_adapter_script("heal_scales.py")?;
    let gpu_index = if revert || dry_run {
        0
    } else {
        gpu_guard::resolve_gpu_index(&gpu_index_spec, device.as_str(), force_gpu)?
    };
    let mut args = vec![
        "--student".to_string(),
        student.display().to_string(),
        "--steps".to_string(),
        steps.to_string(),
        "--lr".to_string(),
        lr.to_string(),
        "--device".to_string(),
        device.as_str().to_string(),
        "--gpu-index".to_string(),
        gpu_index.to_string(),
    ];
    if let Some(t) = teacher {
        args.push("--teacher".to_string());
        args.push(t.display().to_string());
    }
    if let Some(o) = output {
        args.push("--output".to_string());
        args.push(o.display().to_string());
    }
    if revert {
        args.push("--revert".to_string());
        let status = std::process::Command::new("python3").arg(&script).args(&args).status()?;
        if !status.success() {
            return Err(format!("heal --revert failed ({status})").into());
        }
        Ok(())
    } else {
        runner::run_adapter(&script, &args, device.as_str(), gpu_index, python.as_deref(), dry_run)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn handle_train_qad(
    teacher: PathBuf,
    student: PathBuf,
    output: PathBuf,
    bits: u8,
    group_size: usize,
    steps: usize,
    lr: f64,
    kl_mode: String,
    on_policy: bool,
    hysteresis_tau: f64,
    corpus: Option<PathBuf>,
    max_seq_len: usize,
    device: DeviceArg,
    gpu_index_spec: String,
    force_gpu: bool,
    python: Option<PathBuf>,
    dry_run: bool,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let gpu_index = if dry_run {
        gpu_guard::resolve_gpu_index(&gpu_index_spec, device.as_str(), force_gpu).unwrap_or(0)
    } else {
        gpu_guard::resolve_gpu_index(&gpu_index_spec, device.as_str(), force_gpu)?
    };
    let script = runner::resolve_adapter_script("train_qad.py")?;
    let mut args = vec![
        "--teacher".to_string(),
        teacher.display().to_string(),
        "--student".to_string(),
        student.display().to_string(),
        "--output".to_string(),
        output.display().to_string(),
        "--bits".to_string(),
        bits.to_string(),
        "--group-size".to_string(),
        group_size.to_string(),
        "--steps".to_string(),
        steps.to_string(),
        "--lr".to_string(),
        lr.to_string(),
        "--kl-mode".to_string(),
        kl_mode,
        "--hysteresis-tau".to_string(),
        format!("{hysteresis_tau}"),
        "--max-seq-len".to_string(),
        max_seq_len.to_string(),
        "--device".to_string(),
        device.as_str().to_string(),
        "--gpu-index".to_string(),
        gpu_index.to_string(),
    ];
    if on_policy {
        args.push("--on-policy".to_string());
    }
    if let Some(c) = corpus {
        args.push("--corpus".to_string());
        args.push(c.display().to_string());
    }
    if json {
        args.push("--json".to_string());
    }
    runner::run_adapter(&script, &args, device.as_str(), gpu_index, python.as_deref(), dry_run)
}

#[allow(clippy::too_many_arguments)]
pub fn handle_chat(
    model: PathBuf,
    compare_teacher: Option<PathBuf>,
    prompt: Option<String>,
    device: DeviceArg,
    gpu_index_spec: String,
    force_gpu: bool,
    max_new_tokens: usize,
    python: Option<PathBuf>,
    dry_run: bool,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let gpu_index = if dry_run {
        gpu_guard::resolve_gpu_index(&gpu_index_spec, device.as_str(), force_gpu).unwrap_or(0)
    } else {
        gpu_guard::resolve_gpu_index(&gpu_index_spec, device.as_str(), force_gpu)?
    };
    let script = runner::resolve_adapter_script("chat_local.py")?;
    let mut args = vec![
        "--model".to_string(),
        model.display().to_string(),
        "--device".to_string(),
        device.as_str().to_string(),
        "--max-new-tokens".to_string(),
        max_new_tokens.to_string(),
    ];
    if let Some(t) = compare_teacher {
        args.push("--compare-teacher".to_string());
        args.push(t.display().to_string());
    }
    if let Some(p) = prompt {
        args.push("--prompt".to_string());
        args.push(p);
    }
    if json {
        args.push("--json".to_string());
    }
    runner::run_adapter(&script, &args, device.as_str(), gpu_index, python.as_deref(), dry_run)
}
