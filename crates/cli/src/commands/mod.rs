//! Shared helpers and domain command handlers for `anvil-quant`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anvil_quant_core::{
    BitAllocationPlan, CpuRayonBackend, ModelCardInput, QuantBackend, RunRecord, ScorecardInput,
    build_tradeoff_scorecard, default_runs_dir, format_scorecard_text, interpret_kld_grade,
    load_operator_config,
};
use serde::Deserialize;

use crate::args::BackendArg;

pub mod auto_flow;
pub mod cloud_ops;
pub mod export_stage;
pub mod inspect_plan;
pub mod kernel_drafter;
pub mod quant_eval;
pub mod setup_ops;

#[derive(Debug, Deserialize)]
pub struct EvalCategoryMetrics {
    pub mean_kl_divergence: f64,
}

#[derive(Debug, Deserialize)]
pub struct EvalMetrics {
    pub mean_kl_divergence: f64,
    pub p95_kl_divergence: f64,
    pub top1_flip_rate: f64,
    #[serde(default)]
    pub teacher_perplexity: Option<f64>,
    pub student_perplexity: f64,
    pub perplexity_delta: f64,
    #[serde(default)]
    pub by_category: BTreeMap<String, EvalCategoryMetrics>,
}

#[derive(Debug, Deserialize)]
pub struct EvalGeneration {
    #[serde(default)]
    pub loop_detected: bool,
    #[serde(default)]
    pub teacher_text: Option<String>,
    #[serde(default)]
    pub student_text: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct EvalReport {
    pub name: String,
    pub backend: Option<String>,
    #[serde(default)]
    pub method: Option<String>,
    pub bits: Option<u8>,
    #[serde(default)]
    pub mixed_precision: bool,
    pub effective_packed_bpw: Option<f64>,
    pub overall_sqnr_db: Option<f64>,
    pub metrics: EvalMetrics,
    pub generation: Option<EvalGeneration>,
}

pub fn resolve_runs_dir(explicit: Option<PathBuf>) -> PathBuf {
    if let Some(d) = explicit {
        return d;
    }
    if let Ok(cfg) = load_operator_config()
        && let Some(d) = cfg.default_runs_dir
    {
        return d;
    }
    default_runs_dir()
}

pub fn hydrate_card_input(rec: &RunRecord) -> (ModelCardInput, Option<serde_json::Value>) {
    let mut card_input = ModelCardInput::from_run(rec);
    if let Some(corpus_val) = card_input.metadata.get("corpus").cloned()
        && let Some(base) = Path::new(&corpus_val).file_name().and_then(|n| n.to_str())
    {
        card_input.metadata.insert("corpus".to_string(), base.to_string());
    }
    let mut eval_val: Option<serde_json::Value> = None;
    if let Some(eval_path) = &rec.eval_report_path
        && let Ok(raw) = fs::read_to_string(eval_path)
    {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
            eval_val = Some(v);
        }
        if let Ok(parsed) = serde_json::from_str::<EvalReport>(&raw) {
            card_input.mean_kl = Some(parsed.metrics.mean_kl_divergence);
            card_input.top1_pct = Some((1.0 - parsed.metrics.top1_flip_rate) * 100.0);
            card_input.ppl = Some(parsed.metrics.student_perplexity);
        }
    }
    if let Some(verified) = rec.metadata.get("verify_export_passed") {
        let label = format!(
            "Export verification ({}) -> {}",
            rec.export_target.as_deref().unwrap_or("export"),
            if verified == "true" { "PASS" } else { "FAIL" }
        );
        if verified == "true" {
            card_input.tested_checks.push(label);
            card_input
                .pending_checks
                .retain(|p| !p.contains("Runtime export"));
        } else {
            card_input.pending_checks.push(label);
        }
    }
    if let Some(rt) = rec.metadata.get("runtime_smoke_passed") {
        let label = format!(
            "Live endpoint smoke -> {}",
            if rt == "true" { "PASS" } else { "FAIL" }
        );
        if rt == "true" {
            card_input.tested_checks.push(label);
        } else {
            card_input.pending_checks.push(label);
        }
    }
    (card_input, eval_val)
}

pub fn eval_report_to_scorecard(r: &EvalReport) -> anvil_quant_core::TradeoffScorecard {
    let by_category_kl: BTreeMap<String, f64> = r
        .metrics
        .by_category
        .iter()
        .map(|(k, v)| (k.clone(), v.mean_kl_divergence))
        .collect();
    build_tradeoff_scorecard(&ScorecardInput {
        name: r.name.clone(),
        backend: r.backend.clone(),
        bits: r.bits,
        effective_packed_bpw: r.effective_packed_bpw,
        overall_sqnr_db: r.overall_sqnr_db,
        mean_kl_divergence: r.metrics.mean_kl_divergence,
        p95_kl_divergence: r.metrics.p95_kl_divergence,
        top1_flip_rate: r.metrics.top1_flip_rate,
        teacher_perplexity: r.metrics.teacher_perplexity,
        student_perplexity: r.metrics.student_perplexity,
        perplexity_delta: r.metrics.perplexity_delta,
        by_category_kl,
        loop_detected: r
            .generation
            .as_ref()
            .map(|g| g.loop_detected)
            .unwrap_or(false),
    })
}

pub fn print_compare_reports_ex(
    reports: &[PathBuf],
    explain: bool,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut out = String::new();
    format_compare_reports_ex(reports, explain, json, &mut out)?;
    print!("{out}");
    Ok(())
}

pub fn format_compare_reports_ex(
    reports: &[PathBuf],
    explain: bool,
    json: bool,
    out: &mut impl std::fmt::Write,
) -> Result<(), Box<dyn std::error::Error>> {
    if reports.is_empty() {
        return Err("provide at least one eval report JSON path".into());
    }
    let mut rows = Vec::with_capacity(reports.len());
    for path in reports {
        let raw = fs::read_to_string(path)?;
        let parsed: EvalReport = serde_json::from_str(&raw)?;
        rows.push(parsed);
    }
    if json {
        let data: Vec<serde_json::Value> = rows
            .iter()
            .map(|r| {
                let loop_detected = r
                    .generation
                    .as_ref()
                    .map(|g| g.loop_detected)
                    .unwrap_or(false);
                let verdict = interpret_kld_grade(
                    r.metrics.mean_kl_divergence,
                    r.metrics.top1_flip_rate,
                    loop_detected,
                );
                let scorecard = eval_report_to_scorecard(r);
                serde_json::json!({
                    "name": r.name,
                    "backend": r.backend,
                    "method": r.method,
                    "bits": r.bits,
                    "effective_packed_bpw": r.effective_packed_bpw,
                    "overall_sqnr_db": r.overall_sqnr_db,
                    "mean_kl_divergence": r.metrics.mean_kl_divergence,
                    "p95_kl_divergence": r.metrics.p95_kl_divergence,
                    "top1_flip_rate": r.metrics.top1_flip_rate,
                    "student_perplexity": r.metrics.student_perplexity,
                    "perplexity_delta": r.metrics.perplexity_delta,
                    "code_kl": r.metrics.by_category.get("code").map(|c| c.mean_kl_divergence),
                    "json_tools_kl": r.metrics.by_category.get("json_tools").map(|c| c.mean_kl_divergence),
                    "reasoning_kl": r.metrics.by_category.get("reasoning").map(|c| c.mean_kl_divergence),
                    "prose_kl": r.metrics.by_category.get("prose").map(|c| c.mean_kl_divergence),
                    "loop_detected": loop_detected,
                    "verdict": verdict,
                    "scorecard": scorecard,
                })
            })
            .collect();
        writeln!(out, "{}", serde_json::to_string_pretty(&data)?)?;
    } else {
        writeln!(
            out,
            "{:<18} {:<10} {:<8} {:>4} {:>6} {:>7} {:>9} {:>9} {:>7} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>5} {:<9}",
            "name", "backend", "method", "bits", "bpw", "sqnr", "mean_kl", "p95_kl", "flip%",
            "ppl", "ppl_dlt", "code_kl", "json_kl", "reas_kl", "pros_kl", "loop", "grade"
        )?;
        let mut next_steps = Vec::new();
        for r in &rows {
            let loop_detected = r
                .generation
                .as_ref()
                .map(|g| g.loop_detected)
                .unwrap_or(false);
            let verdict = interpret_kld_grade(
                r.metrics.mean_kl_divergence,
                r.metrics.top1_flip_rate,
                loop_detected,
            );
            let cat_kl = |k: &str| {
                r.metrics
                    .by_category
                    .get(k)
                    .map(|c| format!("{:.4}", c.mean_kl_divergence))
                    .unwrap_or_else(|| "-".to_string())
            };
            writeln!(
                out,
                "{:<18} {:<10} {:<8} {:>4} {:>6} {:>7} {:>9.5} {:>9.5} {:>7.2} {:>8.3} {:>+8.3} {:>8} {:>8} {:>8} {:>8} {:>5} {:<9}",
                r.name,
                r.backend.as_deref().unwrap_or("-"),
                r.method.as_deref().unwrap_or("-"),
                if r.mixed_precision {
                    "mix".to_string()
                } else {
                    r.bits.map(|b| b.to_string()).unwrap_or_else(|| "-".to_string())
                },
                r.effective_packed_bpw.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".to_string()),
                r.overall_sqnr_db.map(|v| format!("{v:.1}")).unwrap_or_else(|| "-".to_string()),
                r.metrics.mean_kl_divergence,
                r.metrics.p95_kl_divergence,
                r.metrics.top1_flip_rate * 100.0,
                r.metrics.student_perplexity,
                r.metrics.perplexity_delta,
                cat_kl("code"),
                cat_kl("json_tools"),
                cat_kl("reasoning"),
                cat_kl("prose"),
                if loop_detected { "YES" } else { "no" },
                verdict.label
            )?;
            if verdict.grade != anvil_quant_core::QualityGrade::Excellent {
                next_steps.push((r.name.as_str(), verdict.next_step));
            }
        }
        if explain {
            writeln!(
                out,
                "\nLegend: bpw=avg bits/weight (smaller=less VRAM)  sqnr=weight fidelity dB (higher=better)  mean_kl/p95_kl=drift vs original (lower=better)  flip%=top-1 word changes  ppl=perplexity (lower=better)  loop=stuck repeating"
            )?;
            for r in &rows {
                writeln!(out)?;
                writeln!(out, "{}", format_scorecard_text(&eval_report_to_scorecard(r)))?;
                if let Some(generation) = &r.generation
                    && let (Some(t), Some(s)) = (&generation.teacher_text, &generation.student_text)
                {
                    let t_snip: String = t.replace('\n', " ").chars().take(110).collect();
                    let s_snip: String = s.replace('\n', " ").chars().take(110).collect();
                    writeln!(out, "  Teacher sample:   {t_snip}")?;
                    writeln!(out, "  Student sample:   {s_snip}")?;
                }
            }
            writeln!(
                out,
                "\nTip: run `anvil-quant explain <term>` (e.g. kld, bpw, sqnr, kurtosis) anytime offline."
            )?;
        } else if !next_steps.is_empty() {
            writeln!(out)?;
            for (name, step) in next_steps {
                writeln!(out, "Next step ({name}): {step}")?;
            }
        }
    }
    Ok(())
}

pub fn select_backend(
    backend: BackendArg,
    gpu_index: usize,
) -> Result<Box<dyn QuantBackend>, Box<dyn std::error::Error>> {
    match backend {
        BackendArg::Cpu => Ok(Box::new(CpuRayonBackend)),
        BackendArg::CubeclCpu => {
            #[cfg(feature = "cubecl-cpu")]
            {
                let _ = gpu_index;
                Ok(Box::new(anvil_quant_cuda_lab::cube_kernels::CubeClCpuBackend))
            }
            #[cfg(not(feature = "cubecl-cpu"))]
            {
                let _ = gpu_index;
                Err("backend 'cubecl-cpu' requires rebuilding with --features cubecl-cpu".into())
            }
        }
        BackendArg::CubeclCuda => {
            #[cfg(feature = "cubecl-cuda")]
            {
                Ok(Box::new(
                    anvil_quant_cuda_lab::cube_kernels::CubeClCudaBackend {
                        device_index: gpu_index,
                    },
                ))
            }
            #[cfg(not(feature = "cubecl-cuda"))]
            {
                let _ = gpu_index;
                Err("backend 'cubecl-cuda' requires rebuilding with --features cubecl-cuda".into())
            }
        }
    }
}

pub fn print_allocation_summary(plan: &BitAllocationPlan) {
    println!(
        "DP bit allocation: target={:.2} bpw -> achieved={:.2} bpw ({} eligible layers)",
        plan.target_bpw,
        plan.achieved_bpw,
        plan.assignments.len()
    );
    let hist: Vec<String> = plan
        .bit_histogram
        .iter()
        .map(|(b, c)| format!("{b}-bit: {c}"))
        .collect();
    println!("  Layer mix: {}", hist.join(", "));
    if plan.hit_floor {
        println!(
            "  Note: requested {:.2} bpw is below the {:.2} bpw floor for --min-bits and kept BF16 layers; clamped safely to {:.2} bpw.",
            plan.target_bpw, plan.min_achievable_bpw, plan.achieved_bpw
        );
    }
    if let (Some(ub), Some(pct)) = (plan.baseline_uniform_bits, plan.error_reduction_pct) {
        println!(
            "  Weighted error vs uniform {ub}-bit: {:.1}% lower activation-weighted distortion",
            pct
        );
    }
    for top in plan.promoted_layers.iter().take(5) {
        println!(
            "  Promoted: {} -> {}-bit ({})",
            top.name, top.bits, top.reason
        );
    }
}

pub fn ensure_parent(path: &Path) -> Result<(), std::io::Error> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

pub fn format_compare_reports(
    reports: &[PathBuf],
    json: bool,
) -> Result<String, Box<dyn std::error::Error>> {
    let mut out = String::new();
    format_compare_reports_ex(reports, false, json, &mut out)?;
    Ok(out)
}
