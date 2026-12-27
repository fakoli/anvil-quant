//! Reproducible, public-safe model card generator (`anvil-quant card`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::runs::RunRecord;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelCardInput {
    pub model_name: String,
    pub base_model: String,
    pub target_format: String,
    pub effective_bpw: Option<f64>,
    pub mean_kl: Option<f64>,
    pub top1_pct: Option<f64>,
    pub ppl: Option<f64>,
    pub grade: Option<String>,
    pub weights_gib_per_gpu: Option<f64>,
    pub kv_tokens_int8: Option<u64>,
    pub min_engine_version: String,
    pub serve_command: String,
    pub tested_checks: Vec<String>,
    pub pending_checks: Vec<String>,
    pub calibration_recipe: String,
    pub metadata: BTreeMap<String, String>,
}

impl ModelCardInput {
    pub fn from_run(run: &RunRecord) -> Self {
        let fmt = run
            .export_target
            .clone()
            .unwrap_or_else(|| run.plan_params.method.clone());
        let mut tested = vec!["Plan signature recorded".to_string()];
        let mut pending = Vec::new();
        for st in &run.stages {
            if matches!(st.status, crate::runs::RunStatus::Done) {
                tested.push(format!("Stage `{}` completed", st.stage));
            } else {
                pending.push(format!("Stage `{}` pending", st.stage));
            }
        }
        if run.export_target.is_none() {
            pending.push("Runtime export & live serving smoke".to_string());
        }
        let mut metadata = run.metadata.clone();
        metadata.insert("run_id".to_string(), run.run_id.clone());
        metadata.insert("plan_signature".to_string(), run.plan_signature.clone());
        metadata.insert("method".to_string(), run.plan_params.method.clone());
        metadata.insert(
            "group_size".to_string(),
            run.plan_params.group_size.to_string(),
        );
        Self {
            model_name: run.model_name.clone(),
            base_model: run.model_name.clone(),
            target_format: fmt,
            effective_bpw: run.effective_bpw,
            mean_kl: None,
            top1_pct: None,
            ppl: None,
            grade: run.grade.clone(),
            weights_gib_per_gpu: None,
            kv_tokens_int8: None,
            min_engine_version: "specify serving engine version".to_string(),
            serve_command: format!("# Serve exported `{}` checkpoint with your target runtime", run.model_name),
            tested_checks: tested,
            pending_checks: pending,
            calibration_recipe: "active-token stratified (default)".to_string(),
            metadata,
        }
    }
}

pub fn render_model_card(input: &ModelCardInput) -> String {
    let bpw = input
        .effective_bpw
        .map(|v| format!("{v:.2} bpw"))
        .unwrap_or_else(|| "pending".to_string());
    let kl = input
        .mean_kl
        .map(|v| format!("{v:.5}"))
        .unwrap_or_else(|| "pending".to_string());
    let top1 = input
        .top1_pct
        .map(|v| format!("{v:.2}%"))
        .unwrap_or_else(|| "pending".to_string());
    let ppl = input
        .ppl
        .map(|v| format!("{v:.3}"))
        .unwrap_or_else(|| "pending".to_string());
    let grade = input.grade.as_deref().unwrap_or("UNGRADED");
    let vram = input
        .weights_gib_per_gpu
        .map(|v| format!("{v:.2} GiB/GPU"))
        .unwrap_or_else(|| "pending".to_string());
    let kv = input
        .kv_tokens_int8
        .map(|v| format!("{v} tokens"))
        .unwrap_or_else(|| "pending".to_string());

    let meta_json = serde_json::to_string_pretty(&serde_json::json!({
        "schema": "anvil-quant-model-card/v1",
        "base_model": input.base_model,
        "format": input.target_format,
        "calibration_recipe": input.calibration_recipe,
        "min_engine_version": input.min_engine_version,
        "metadata": input.metadata,
    }))
    .unwrap_or_else(|_| "{}".to_string());

    let mut out = String::new();
    out.push_str(&format!("# {} — Quantized Model Card\n\n", input.model_name));
    out.push_str("Generated offline by `anvil-quant card`. Keep local host paths out of published cards.\n\n");
    out.push_str("## Summary Metrics\n\n");
    out.push_str("| Metric | Value |\n| --- | --- |\n");
    out.push_str(&format!("| Base Model | `{}` |\n", input.base_model));
    out.push_str(&format!("| Export Format | `{}` |\n", input.target_format));
    out.push_str(&format!("| Effective Bits / Weight | `{bpw}` |\n"));
    out.push_str(&format!("| Weights / GPU | `{vram}` |\n"));
    out.push_str(&format!("| Estimated int8 KV Capacity | `{kv}` |\n"));
    out.push_str(&format!("| Mean KLD (vs. teacher) | `{kl}` |\n"));
    out.push_str(&format!("| Top-1 Token Match | `{top1}` |\n"));
    out.push_str(&format!("| Perplexity | `{ppl}` |\n"));
    out.push_str(&format!("| Grade | `{grade}` |\n\n"));

    out.push_str("## Tested vs. Pending Checks\n\n");
    for item in &input.tested_checks {
        out.push_str(&format!("- [x] {item}\n"));
    }
    for item in &input.pending_checks {
        out.push_str(&format!("- [~] {item}\n"));
    }
    out.push_str("\n## Minimum Runtime & Serve Command\n\n");
    out.push_str(&format!("Minimum engine version: `{}`\n\n", input.min_engine_version));
    out.push_str(&format!("```bash\n{}\n```\n\n", input.serve_command));
    out.push_str("## Provenance & Recipe Metadata\n\n");
    out.push_str(&format!("```json\n{meta_json}\n```\n"));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runs::PlanSignatureInput;

    #[test]
    fn renders_complete_public_safe_model_card() {
        let run = RunRecord::new(
            "smoke-q4".to_string(),
            "SmolLM2-135M".to_string(),
            "fit-vram".to_string(),
            PlanSignatureInput {
                method: "hadamard".to_string(),
                bits: Some(4),
                group_size: 64,
                target_bpw_milli: None,
                min_bits: 3,
                max_bits: 16,
                corpus_digest: None,
                extra_keep: vec![],
            },
        )
        .unwrap();
        let md = render_model_card(&ModelCardInput::from_run(&run));
        assert!(md.contains("## Summary Metrics"));
        assert!(md.contains("## Tested vs. Pending Checks"));
        assert!(md.contains("## Provenance & Recipe Metadata"));
        assert!(!md.contains("/home/"));
        assert!(!md.contains("/data/"));
    }
}
