//! `auto` (stage-by-stage checkpointed), `runs` (true resume --execute), `card`, `report`, and `compare`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anvil_quant_core::{
    OutputFormat, PlanSignatureInput, QualityGrade, QuantizeConfig, RunRecord, RunStageRecord,
    RunStatus, clean_run_scratch, format_scorecard_text, inspect_path, list_runs, load_run,
    load_sensitivity, quantize_model_dir_with_progress, render_html_report, render_model_card,
    save_bit_allocation, save_run, solve_bit_allocation, target_bpw_for_vram,
    validate_resume_signature, validate_run_id,
};

use crate::args::{BackendArg, DeviceArg, FormatArg, MethodArg, RunsAction};
use crate::commands::{
    EvalReport, ensure_parent, eval_report_to_scorecard, hydrate_card_input,
    print_allocation_summary, print_compare_reports_ex, resolve_runs_dir, select_backend,
};
use crate::{gpu_guard, runner};

fn stage_artifact_ready(rec: &RunRecord, stage_name: &str) -> bool {
    rec.stages.iter().any(|s| {
        s.stage == stage_name
            && s.status == RunStatus::Done
            && s.artifact.as_ref().is_some_and(|p| p.exists())
    })
}

#[allow(clippy::too_many_arguments)]
pub fn handle_auto(
    input: PathBuf,
    output: PathBuf,
    target_bpw: Option<f64>,
    fit_vram: Option<f64>,
    context: u64,
    tp: u32,
    dcp: u32,
    overhead_gib: f64,
    kv_bytes_per_tok: u64,
    heal: bool,
    heal_top_k: usize,
    group_size: usize,
    method: MethodArg,
    min_bits: u8,
    max_bits: u8,
    format: FormatArg,
    quant_backend: BackendArg,
    device: DeviceArg,
    gpu_index_spec: String,
    force_gpu: bool,
    corpus: Option<PathBuf>,
    python: Option<PathBuf>,
    sensitivity: Option<PathBuf>,
    run_id: Option<String>,
    runs_dir: Option<PathBuf>,
    dry_run: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(ref id) = run_id {
        validate_run_id(id)?;
    }
    let gpu_index = if dry_run {
        gpu_guard::resolve_gpu_index(&gpu_index_spec, device.as_str(), force_gpu).unwrap_or(0)
    } else {
        gpu_guard::resolve_gpu_index(&gpu_index_spec, device.as_str(), force_gpu)?
    };
    let target_runs_dir = resolve_runs_dir(runs_dir);

    println!("=== Step 1/5: Inspect base model ===");
    let summary = inspect_path(&input)?;
    println!(
        "  Found {} file(s), {} tensors, {} params ({:.2} MiB)",
        summary.file_count,
        summary.tensor_count,
        summary.total_params,
        (summary.total_bytes as f64) / (1024.0 * 1024.0)
    );
    let resolved_bpw = match (target_bpw, fit_vram) {
        (Some(b), None) => b,
        (None, Some(vram_gib)) => {
            let params_b = (summary.total_params as f64) / 1e9;
            let solved = target_bpw_for_vram(
                params_b,
                vram_gib,
                context,
                tp,
                dcp,
                kv_bytes_per_tok,
                overhead_gib,
            )?;
            println!(
                "  VRAM goal: {:.2} GiB/GPU with {} KV tokens (tp={}, dcp={}) -> target {:.2} eff. bpw",
                vram_gib, context, tp, dcp, solved
            );
            solved
        }
        (Some(_), Some(_)) => return Err("pass either --target-bpw or --fit-vram, not both".into()),
        (None, None) => return Err("pass either --target-bpw <f64> or --fit-vram <GiB>".into()),
    };

    let sens_path = sensitivity.unwrap_or_else(|| output.join("sensitivity.json"));
    let bitmap_path = output.join("bit-allocation.json");
    let eval_out = output.join("eval-report.json");
    let corpus_path = match &corpus {
        Some(c) => c.clone(),
        None => runner::resolve_default_corpus()?,
    };

    // Persist initial run.json BEFORE Step 2 so any mid-run crash is resumable.
    let mut run_rec: Option<RunRecord> = if !dry_run
        && let Some(ref id) = run_id
    {
        let model_name = input
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("model")
            .to_string();
        let goal = if fit_vram.is_some() {
            "fit-vram".to_string()
        } else {
            "target-bpw".to_string()
        };
        let mut rec = RunRecord::new(
            id.clone(),
            model_name,
            goal,
            PlanSignatureInput {
                method: method.as_str().to_string(),
                bits: None,
                group_size: group_size as u32,
                target_bpw_milli: Some((resolved_bpw * 1000.0).round() as u32),
                min_bits,
                max_bits,
                corpus_digest: None,
                extra_keep: Vec::new(),
            },
        )?;
        rec.status = RunStatus::Running;
        rec.teacher_dir = Some(input.clone());
        rec.output_dir = Some(output.clone());
        rec.sensitivity_path = Some(sens_path.clone());
        rec.eval_report_path = Some(eval_out.clone());
        rec.metadata.insert("device".to_string(), device.as_str().to_string());
        rec.metadata.insert("corpus".to_string(), corpus_path.display().to_string());
        save_run(&target_runs_dir, &rec)?;
        Some(rec)
    } else {
        None
    };

    let cal_script = runner::resolve_adapter_script("calibrate_sensitivity.py")?;
    let t_cal = Instant::now();
    println!(
        "\n=== Step 2/5: Sensitivity calibration ({}, gpu={}, method={}) ===",
        device.as_str(),
        gpu_index,
        method.as_str()
    );
    if sens_path.is_file() {
        println!("  Reusing existing sensitivity profile: {}", sens_path.display());
    } else {
        let args = vec![
            "--model".to_string(),
            input.display().to_string(),
            "--out".to_string(),
            sens_path.display().to_string(),
            "--corpus".to_string(),
            corpus_path.display().to_string(),
            "--group-size".to_string(),
            group_size.to_string(),
            "--method".to_string(),
            if method == MethodArg::Gptq {
                "hadamard-asym".to_string()
            } else {
                method.as_str().to_string()
            },
            "--device".to_string(),
            device.as_str().to_string(),
        ];
        if let Err(e) = runner::run_adapter(
            &cal_script,
            &args,
            device.as_str(),
            gpu_index,
            python.as_deref(),
            dry_run,
        ) {
            if let Some(ref mut rec) = run_rec {
                rec.status = RunStatus::Failed;
                rec.record_stage(RunStageRecord {
                    stage: "calibrate".to_string(),
                    status: RunStatus::Failed,
                    artifact: None,
                    elapsed_secs: Some(t_cal.elapsed().as_secs_f64()),
                    note: Some(e.to_string()),
                });
                let _ = save_run(&target_runs_dir, rec);
            }
            return Err(e);
        }
    }
    if let Some(ref mut rec) = run_rec {
        rec.record_stage(RunStageRecord {
            stage: "calibrate".to_string(),
            status: RunStatus::Done,
            artifact: Some(sens_path.clone()),
            elapsed_secs: Some(t_cal.elapsed().as_secs_f64()),
            note: None,
        });
        save_run(&target_runs_dir, rec)?;
    }

    println!("\n=== Step 3/5: DP mixed-precision bit allocation ===");
    if dry_run && !sens_path.is_file() {
        println!(
            "[dry-run] anvil-quant allocate --sensitivity {} --target-bpw {:.2} --min-bits {} --max-bits {} --out {}",
            sens_path.display(),
            resolved_bpw,
            min_bits,
            max_bits,
            bitmap_path.display()
        );
        println!(
            "[dry-run] anvil-quant quantize --input {} --output {} --bit-map {} --group-size {} --method {}",
            input.display(),
            output.display(),
            bitmap_path.display(),
            group_size,
            method.as_str()
        );
        println!(
            "[dry-run] anvil-quant eval --teacher {} --student {} --device {} --gpu-index {} --out {}",
            input.display(),
            output.display(),
            device.as_str(),
            gpu_index,
            eval_out.display()
        );
        return Ok(());
    }

    let t_alloc = Instant::now();
    let profile = load_sensitivity(&sens_path)?;
    let plan = solve_bit_allocation(&profile, resolved_bpw, min_bits, max_bits)?;
    save_bit_allocation(&plan, &bitmap_path)?;
    print_allocation_summary(&plan);
    if let Some(ref mut rec) = run_rec {
        rec.record_stage(RunStageRecord {
            stage: "allocate".to_string(),
            status: RunStatus::Done,
            artifact: Some(bitmap_path.clone()),
            elapsed_secs: Some(t_alloc.elapsed().as_secs_f64()),
            note: Some(format!("achieved {:.2} bpw", plan.achieved_bpw)),
        });
        save_run(&target_runs_dir, rec)?;
    }

    println!("\n=== Step 4/5: Quantize model (method={}) ===", method.as_str());
    let t_quant = Instant::now();
    let fq_cfg = QuantizeConfig {
        bits: 4,
        group_size,
        format: OutputFormat::FakeQuant,
        algorithm: method.to_algorithm(),
        bit_overrides: plan.assignments.clone(),
        ..Default::default()
    };
    let runner_backend = select_backend(quant_backend, gpu_index)?;
    let mut quant_eff_bpw: f64 = plan.achieved_bpw;
    if method == MethodArg::Gptq {
        let gptq_script = runner::resolve_adapter_script("quantize_gptq.py")?;
        let args = vec![
            "--input".to_string(),
            input.display().to_string(),
            "--output".to_string(),
            output.display().to_string(),
            "--bit-map".to_string(),
            bitmap_path.display().to_string(),
            "--group-size".to_string(),
            group_size.to_string(),
            "--corpus".to_string(),
            corpus_path.display().to_string(),
            "--device".to_string(),
            device.as_str().to_string(),
        ];
        runner::run_adapter(&gptq_script, &args, device.as_str(), gpu_index, python.as_deref(), false)?;
    } else {
        let qrep = quantize_model_dir_with_progress(
            &input,
            &output,
            &fq_cfg,
            runner_backend.as_ref(),
            |i, total, name| println!("  [shard {i}/{total}] {name}"),
        )?;
        quant_eff_bpw = qrep.effective_packed_bpw;
        println!(
            "  Quantized {} tensors in {:.2}s -> method={}, eff_bpw={:.2}, sqnr={:.2} dB",
            qrep.tensors.iter().filter(|t| t.quantized).count(),
            qrep.elapsed_secs,
            qrep.method.as_str(),
            qrep.effective_packed_bpw,
            qrep.overall_sqnr_db
        );
    }
    if matches!(format, FormatArg::Packed) {
        let packed_dir = PathBuf::from(format!("{}-packed", output.display()));
        let pk_cfg = QuantizeConfig {
            bits: 4,
            group_size,
            format: OutputFormat::Packed,
            algorithm: method.to_algorithm(),
            bit_overrides: plan.assignments.clone(),
            ..Default::default()
        };
        let pk_rep = quantize_model_dir_with_progress(
            &input,
            &packed_dir,
            &pk_cfg,
            runner_backend.as_ref(),
            |i, total, name| println!("  [packed shard {i}/{total}] {name}"),
        )?;
        println!(
            "  Also wrote bit-packed checkpoint to {} ({:.1} MiB)",
            packed_dir.display(),
            (pk_rep.total_output_bytes as f64) / (1024.0 * 1024.0)
        );
    }
    if let Some(ref mut rec) = run_rec {
        rec.effective_bpw = Some(quant_eff_bpw);
        rec.record_stage(RunStageRecord {
            stage: "quantize".to_string(),
            status: RunStatus::Done,
            artifact: Some(output.clone()),
            elapsed_secs: Some(t_quant.elapsed().as_secs_f64()),
            note: Some(format!("eff_bpw={quant_eff_bpw:.2}")),
        });
        save_run(&target_runs_dir, rec)?;
    }

    let outcome = run_eval_and_optional_heal(
        &input,
        &output,
        &eval_out,
        &corpus_path,
        device.as_str(),
        gpu_index,
        python.as_deref(),
        heal,
        heal_top_k,
        group_size,
        method,
        &plan.assignments,
        runner_backend.as_ref(),
        quant_eff_bpw,
    )?;

    if let Some(ref mut rec) = run_rec {
        rec.status = RunStatus::Done;
        rec.output_dir = Some(outcome.final_output_dir);
        rec.eval_report_path = Some(outcome.final_eval_path.clone());
        rec.effective_bpw = Some(outcome.final_eff_bpw);
        rec.grade = Some(outcome.final_grade);
        rec.record_stage(RunStageRecord {
            stage: "eval".to_string(),
            status: RunStatus::Done,
            artifact: Some(outcome.final_eval_path),
            elapsed_secs: None,
            note: None,
        });
        if let Some(note) = outcome.healed_note {
            rec.record_stage(RunStageRecord {
                stage: "auto_heal".to_string(),
                status: RunStatus::Done,
                artifact: rec.output_dir.clone(),
                elapsed_secs: None,
                note: Some(note),
            });
        }
        let run_path = save_run(&target_runs_dir, rec)?;
        println!("\nSaved run record: {}", run_path.display());
        println!("Next steps:");
        println!("  anvil-quant card --run {} --runs-dir {}", rec.run_id, target_runs_dir.display());
        println!("  anvil-quant report --run {} --runs-dir {} --out report.html", rec.run_id, target_runs_dir.display());
    }
    Ok(())
}

struct EvalHealOutcome {
    final_output_dir: PathBuf,
    final_eval_path: PathBuf,
    final_eff_bpw: f64,
    final_grade: String,
    healed_note: Option<String>,
}

#[allow(clippy::too_many_arguments)]
fn run_eval_and_optional_heal(
    input: &Path,
    output: &Path,
    eval_out: &Path,
    corpus_path: &Path,
    device: &str,
    gpu_index: usize,
    python: Option<&Path>,
    heal: bool,
    heal_top_k: usize,
    group_size: usize,
    method: MethodArg,
    assignments: &std::collections::BTreeMap<String, u8>,
    backend: &dyn anvil_quant_core::QuantBackend,
    base_eff_bpw: f64,
) -> Result<EvalHealOutcome, Box<dyn std::error::Error>> {
    println!("\n=== Step 5/5: Evaluate & plain-English tradeoff scorecard ===");
    let eval_script = runner::resolve_adapter_script("eval_kld.py")?;
    let eval_args = vec![
        "--teacher".to_string(),
        input.display().to_string(),
        "--student".to_string(),
        output.display().to_string(),
        "--corpus".to_string(),
        corpus_path.display().to_string(),
        "--device".to_string(),
        device.to_string(),
        "--generate-prompt".to_string(),
        "Write a Python function to compute the nth Fibonacci number iteratively:\n\ndef fib(n):".to_string(),
        "--max-new-tokens".to_string(),
        "64".to_string(),
        "--out".to_string(),
        eval_out.display().to_string(),
    ];
    runner::run_adapter(&eval_script, &eval_args, device, gpu_index, python, false)?;
    let raw = fs::read_to_string(eval_out)?;
    let parsed: EvalReport = serde_json::from_str(&raw)?;
    let card = eval_report_to_scorecard(&parsed);
    println!();
    println!("{}", format_scorecard_text(&card));
    println!("\nSaved full report: {}", eval_out.display());

    let mut final_output_dir = output.to_path_buf();
    let mut final_eval_path = eval_out.to_path_buf();
    let mut final_eff_bpw = base_eff_bpw;
    let mut final_grade = card.label.clone();
    let mut healed_note: Option<String> = None;

    if heal
        && heal_top_k > 0
        && !matches!(card.grade, QualityGrade::Excellent | QualityGrade::Good)
    {
        println!("\n=== Auto-Heal: bisecting culprit layers (grade={}) ===", card.label);
        let bisect_out = output.join("eval-bisect.json");
        let bisect_args = vec![
            "--teacher".to_string(),
            input.display().to_string(),
            "--student".to_string(),
            output.display().to_string(),
            "--corpus".to_string(),
            corpus_path.display().to_string(),
            "--device".to_string(),
            device.to_string(),
            "--bisect-top-k".to_string(),
            "5".to_string(),
            "--out".to_string(),
            bisect_out.display().to_string(),
        ];
        runner::run_adapter(&eval_script, &bisect_args, device, gpu_index, python, false)?;
        let bisect_val: serde_json::Value = serde_json::from_str(&fs::read_to_string(&bisect_out)?)?;
        let mut promoted: Vec<String> = Vec::new();
        if let Some(arr) = bisect_val["layer_attribution"].as_array() {
            for item in arr {
                if item["kld_reduction"].as_f64().unwrap_or(0.0) > 0.0
                    && let Some(layer) = item["layer"].as_str()
                {
                    promoted.push(layer.to_string());
                    if promoted.len() >= heal_top_k {
                        break;
                    }
                }
            }
        }
        if !promoted.is_empty() {
            let healed_dir = PathBuf::from(format!("{}-healed", output.display()));
            let mut healed_overrides = assignments.clone();
            for layer in &promoted {
                println!("  Protecting culprit layer at 16-bit: {layer}");
                healed_overrides.insert(layer.clone(), 16);
            }
            let h_cfg = QuantizeConfig {
                bits: 4,
                group_size,
                format: OutputFormat::FakeQuant,
                algorithm: method.to_algorithm(),
                bit_overrides: healed_overrides,
                ..Default::default()
            };
            let h_qrep = quantize_model_dir_with_progress(
                input,
                &healed_dir,
                &h_cfg,
                backend,
                |i, total, name| println!("  [heal shard {i}/{total}] {name}"),
            )?;
            let h_eval_out = healed_dir.join("eval-report.json");
            let h_eval_args = vec![
                "--teacher".to_string(),
                input.display().to_string(),
                "--student".to_string(),
                healed_dir.display().to_string(),
                "--corpus".to_string(),
                corpus_path.display().to_string(),
                "--device".to_string(),
                device.to_string(),
                "--generate-prompt".to_string(),
                "Write a Python function to compute the nth Fibonacci number iteratively:\n\ndef fib(n):".to_string(),
                "--max-new-tokens".to_string(),
                "64".to_string(),
                "--out".to_string(),
                h_eval_out.display().to_string(),
            ];
            runner::run_adapter(&eval_script, &h_eval_args, device, gpu_index, python, false)?;
            let h_parsed: EvalReport = serde_json::from_str(&fs::read_to_string(&h_eval_out)?)?;
            let h_card = eval_report_to_scorecard(&h_parsed);
            final_output_dir = healed_dir;
            final_eval_path = h_eval_out.clone();
            final_eff_bpw = h_qrep.effective_packed_bpw;
            final_grade = h_card.label;
            healed_note = Some(format!("promoted {} layer(s)", promoted.len()));
            print_compare_reports_ex(&[eval_out.to_path_buf(), h_eval_out], true, false)?;
        }
    }
    Ok(EvalHealOutcome {
        final_output_dir,
        final_eval_path,
        final_eff_bpw,
        final_grade,
        healed_note,
    })
}

pub fn handle_runs(action: RunsAction) -> Result<(), Box<dyn std::error::Error>> {
    match action {
        RunsAction::List { runs_dir, json } => {
            let dir = resolve_runs_dir(runs_dir);
            let runs = list_runs(&dir)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&runs)?);
            } else if runs.is_empty() {
                println!("No runs recorded under {}", dir.display());
            } else {
                println!("{:<28} {:<24} {:<10} {:<10}", "RUN_ID", "MODEL", "STATUS", "GRADE");
                for r in runs {
                    println!(
                        "{:<28} {:<24} {:<10} {:<10}",
                        r.run_id,
                        r.model_name,
                        format!("{:?}", r.status).to_ascii_lowercase(),
                        r.grade.as_deref().unwrap_or("-")
                    );
                }
            }
        }
        RunsAction::Show { run_id, runs_dir, json } => {
            let dir = resolve_runs_dir(runs_dir);
            let rec = load_run(&dir, &run_id)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&rec)?);
            } else {
                println!(
                    "Run: {} | Model: {} | Goal: {} | Status: {:?}",
                    rec.run_id, rec.model_name, rec.goal, rec.status
                );
                println!("Plan signature: {}", rec.plan_signature);
                println!("Last completed stage: {}", rec.last_completed_stage().unwrap_or("none"));
                for st in &rec.stages {
                    println!(
                        "  - {:<12} status={:?} elapsed={}",
                        st.stage,
                        st.status,
                        st.elapsed_secs.map(|v| format!("{v:.2}s")).unwrap_or_else(|| "-".to_string())
                    );
                }
            }
        }
        RunsAction::Resume {
            run_id,
            runs_dir,
            method,
            bits,
            execute,
            device,
            gpu_index,
            force_gpu,
            python,
            json,
        } => {
            let dir = resolve_runs_dir(runs_dir);
            let mut rec = load_run(&dir, &run_id)?;
            let mut candidate = rec.plan_params.clone();
            if let Some(m) = method {
                candidate.method = m;
            }
            if let Some(b) = bits {
                candidate.bits = Some(b);
            }
            validate_resume_signature(&rec, &candidate)?;

            if !execute {
                let out = serde_json::json!({
                    "run_id": rec.run_id,
                    "plan_signature": rec.plan_signature,
                    "resume_from": rec.last_completed_stage().unwrap_or("start"),
                    "status": "signature_verified",
                });
                if json {
                    println!("{}", serde_json::to_string_pretty(&out)?);
                } else {
                    println!(
                        "Signature verified for `{}` ({}); resume after stage: {} (pass --execute to run remaining stages)",
                        rec.run_id,
                        &rec.plan_signature[..12],
                        rec.last_completed_stage().unwrap_or("start")
                    );
                }
                return Ok(());
            }

            let resolved_gpu = gpu_guard::resolve_gpu_index(&gpu_index, device.as_str(), force_gpu)?;
            let teacher = rec.teacher_dir.clone().ok_or("run.json missing teacher_dir; cannot resume")?;
            let output_dir = rec.output_dir.clone().ok_or("run.json missing output_dir; cannot resume")?;
            let sens_path = rec.sensitivity_path.clone().unwrap_or_else(|| output_dir.join("sensitivity.json"));
            let bitmap_path = output_dir.join("bit-allocation.json");
            let eval_out = rec.eval_report_path.clone().unwrap_or_else(|| output_dir.join("eval-report.json"));
            let corpus_path = rec
                .metadata
                .get("corpus")
                .map(PathBuf::from)
                .filter(|p| p.is_file())
                .map(Ok)
                .unwrap_or_else(runner::resolve_default_corpus)?;
            let method_arg = match rec.plan_params.method.as_str() {
                "hadamard-asym" => MethodArg::HadamardAsym,
                "gptq" => MethodArg::Gptq,
                "clip" => MethodArg::Clip,
                "rtn" => MethodArg::Rtn,
                _ => MethodArg::Hadamard,
            };
            let mut skipped = Vec::new();
            let mut ran = Vec::new();

            if stage_artifact_ready(&rec, "calibrate") {
                skipped.push("calibrate");
            } else {
                let cal_script = runner::resolve_adapter_script("calibrate_sensitivity.py")?;
                let args = vec![
                    "--model".to_string(),
                    teacher.display().to_string(),
                    "--out".to_string(),
                    sens_path.display().to_string(),
                    "--corpus".to_string(),
                    corpus_path.display().to_string(),
                    "--group-size".to_string(),
                    rec.plan_params.group_size.to_string(),
                    "--method".to_string(),
                    method_arg.as_str().to_string(),
                    "--device".to_string(),
                    device.as_str().to_string(),
                ];
                let t = Instant::now();
                runner::run_adapter(&cal_script, &args, device.as_str(), resolved_gpu, python.as_deref(), false)?;
                rec.record_stage(RunStageRecord {
                    stage: "calibrate".to_string(),
                    status: RunStatus::Done,
                    artifact: Some(sens_path.clone()),
                    elapsed_secs: Some(t.elapsed().as_secs_f64()),
                    note: Some("resumed".to_string()),
                });
                save_run(&dir, &rec)?;
                ran.push("calibrate");
            }

            if stage_artifact_ready(&rec, "allocate") {
                skipped.push("allocate");
            } else {
                let target_bpw = rec.plan_params.target_bpw_milli.unwrap_or(4000) as f64 / 1000.0;
                let t = Instant::now();
                let profile = load_sensitivity(&sens_path)?;
                let plan = solve_bit_allocation(&profile, target_bpw, rec.plan_params.min_bits, rec.plan_params.max_bits)?;
                save_bit_allocation(&plan, &bitmap_path)?;
                rec.record_stage(RunStageRecord {
                    stage: "allocate".to_string(),
                    status: RunStatus::Done,
                    artifact: Some(bitmap_path.clone()),
                    elapsed_secs: Some(t.elapsed().as_secs_f64()),
                    note: Some("resumed".to_string()),
                });
                save_run(&dir, &rec)?;
                ran.push("allocate");
            }

            if stage_artifact_ready(&rec, "quantize") {
                skipped.push("quantize");
            } else {
                let plan = anvil_quant_core::load_bit_allocation(&bitmap_path)?;
                let t = Instant::now();
                let cfg = QuantizeConfig {
                    bits: 4,
                    group_size: rec.plan_params.group_size as usize,
                    format: OutputFormat::FakeQuant,
                    algorithm: method_arg.to_algorithm(),
                    bit_overrides: plan.assignments,
                    ..Default::default()
                };
                let backend = select_backend(BackendArg::Cpu, resolved_gpu)?;
                let qrep = quantize_model_dir_with_progress(&teacher, &output_dir, &cfg, backend.as_ref(), |_, _, _| {})?;
                rec.effective_bpw = Some(qrep.effective_packed_bpw);
                rec.record_stage(RunStageRecord {
                    stage: "quantize".to_string(),
                    status: RunStatus::Done,
                    artifact: Some(output_dir.clone()),
                    elapsed_secs: Some(t.elapsed().as_secs_f64()),
                    note: Some("resumed".to_string()),
                });
                save_run(&dir, &rec)?;
                ran.push("quantize");
            }

            if stage_artifact_ready(&rec, "eval") {
                skipped.push("eval");
            } else {
                let t = Instant::now();
                let eval_script = runner::resolve_adapter_script("eval_kld.py")?;
                let args = vec![
                    "--teacher".to_string(),
                    teacher.display().to_string(),
                    "--student".to_string(),
                    output_dir.display().to_string(),
                    "--corpus".to_string(),
                    corpus_path.display().to_string(),
                    "--device".to_string(),
                    device.as_str().to_string(),
                    "--generate-prompt".to_string(),
                    "Write a Python function to compute the nth Fibonacci number iteratively:\n\ndef fib(n):".to_string(),
                    "--max-new-tokens".to_string(),
                    "64".to_string(),
                    "--out".to_string(),
                    eval_out.display().to_string(),
                ];
                runner::run_adapter(&eval_script, &args, device.as_str(), resolved_gpu, python.as_deref(), false)?;
                let parsed: EvalReport = serde_json::from_str(&fs::read_to_string(&eval_out)?)?;
                let card = eval_report_to_scorecard(&parsed);
                rec.grade = Some(card.label);
                rec.eval_report_path = Some(eval_out.clone());
                rec.record_stage(RunStageRecord {
                    stage: "eval".to_string(),
                    status: RunStatus::Done,
                    artifact: Some(eval_out),
                    elapsed_secs: Some(t.elapsed().as_secs_f64()),
                    note: Some("resumed".to_string()),
                });
                ran.push("eval");
            }
            rec.status = RunStatus::Done;
            save_run(&dir, &rec)?;
            let summary = serde_json::json!({
                "run_id": rec.run_id,
                "status": "done",
                "skipped_stages": skipped,
                "executed_stages": ran,
                "grade": rec.grade,
            });
            if json {
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                println!(
                    "Resumed `{}`: skipped={:?} executed={:?} grade={}",
                    rec.run_id,
                    skipped,
                    ran,
                    rec.grade.as_deref().unwrap_or("-")
                );
            }
        }
        RunsAction::Clean {
            run_id,
            runs_dir,
            keep_work,
            json,
        } => {
            let dir = resolve_runs_dir(runs_dir);
            let receipt = clean_run_scratch(&dir, &run_id, keep_work)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&receipt)?);
            } else {
                println!(
                    "Cleaned {} scratch item(s) for `{}` (keep_work={}).",
                    receipt.removed_paths.len(),
                    receipt.run_id,
                    receipt.kept_work
                );
            }
        }
    }
    Ok(())
}

pub fn handle_card(
    run: String,
    runs_dir: Option<PathBuf>,
    out: Option<PathBuf>,
) -> Result<(), Box<dyn std::error::Error>> {
    let dir = resolve_runs_dir(runs_dir);
    let rec = load_run(&dir, &run)?;
    let (card_input, _) = hydrate_card_input(&rec);
    let md = render_model_card(&card_input);
    if let Some(out_path) = out {
        ensure_parent(&out_path)?;
        fs::write(&out_path, &md)?;
        println!("Wrote model card: {}", out_path.display());
    } else {
        print!("{md}");
    }
    Ok(())
}

pub fn handle_report(
    run: String,
    runs_dir: Option<PathBuf>,
    out: Option<PathBuf>,
) -> Result<(), Box<dyn std::error::Error>> {
    let dir = resolve_runs_dir(runs_dir);
    let rec = load_run(&dir, &run)?;
    let (card_input, eval_val) = hydrate_card_input(&rec);
    let html = render_html_report(&card_input, eval_val.as_ref());
    if let Some(out_path) = out {
        ensure_parent(&out_path)?;
        fs::write(&out_path, &html)?;
        println!("Wrote offline HTML report: {}", out_path.display());
    } else {
        print!("{html}");
    }
    Ok(())
}

pub fn handle_compare(
    reports: Vec<PathBuf>,
    explain: bool,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    print_compare_reports_ex(&reports, explain, json)
}
