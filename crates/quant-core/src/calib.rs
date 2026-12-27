//! Active-token calibration hygiene firewall, ShareAlike rejection, 13-gram decontamination,
//! dead-column zeroing, and pre-encode MoE `allocation_qc.json` checks.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const CALIB_AUDIT_SCHEMA_V1: &str = "anvil-quant-calib-audit/v1";
pub const ALLOCATION_QC_SCHEMA_V1: &str = "anvil-quant-allocation-qc/v1";

#[derive(Debug, Error)]
pub enum CalibError {
    #[error("ShareAlike/copyleft license rejected in row `{row_id}`: {license}")]
    DisallowedLicense { row_id: String, license: String },
    #[error("disproved option blocked: {0}")]
    DisprovedOption(String),
    #[error("invalid allocation QC input: {0}")]
    InvalidQc(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalibRow {
    pub row_id: String,
    pub style: String, // "raw_text", "assistant", "agentic_reasoning", "fim", "multilingual"
    pub license: String,
    pub text: String,
    pub token_count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibAuditReport {
    pub schema: String,
    pub total_rows: usize,
    pub kept_rows: usize,
    pub sharealike_rejected: usize,
    pub duplicate_rejected: usize,
    pub contaminated_13gram_rejected: usize,
    pub repetition_rejected: usize,
    pub active_tokens_by_style: BTreeMap<String, usize>,
    pub raw_text_share: f64,
    pub ok: bool,
    pub warnings: Vec<String>,
}

pub fn is_disallowed_license(license: &str) -> bool {
    let l = license.to_ascii_lowercase();
    l.contains("sa") && (l.contains("cc-by-sa") || l.contains("sharealike"))
        || l.contains("gpl")
        || l.contains("agpl")
        || l.contains("gfdl")
}

pub fn extract_ngrams(text: &str, n: usize) -> BTreeSet<String> {
    let toks: Vec<&str> = text.split_whitespace().collect();
    if toks.len() < n {
        return BTreeSet::new();
    }
    toks.windows(n)
        .map(|w| w.join(" ").to_ascii_lowercase())
        .collect()
}

/// Computes maximum 4-gram repetition fraction (`0.0` = clean, `> 0.35` = repetitive rollout).
pub fn repetition_ratio_4gram(text: &str) -> f64 {
    let toks: Vec<&str> = text.split_whitespace().collect();
    if toks.len() < 8 {
        return 0.0;
    }
    let total = toks.len() - 3;
    let unique: BTreeSet<String> = toks.windows(4).map(|w| w.join(" ")).collect();
    1.0 - (unique.len() as f64 / total as f64)
}

pub fn audit_calibration_rows(
    rows: &[CalibRow],
    sealed_eval_texts: &[String],
    boilerplate_13grams: &BTreeSet<String>,
    max_repeat_ratio: f64,
    min_raw_text_share: f64,
) -> CalibAuditReport {
    let mut sealed_13: BTreeSet<String> = BTreeSet::new();
    for t in sealed_eval_texts {
        for ng in extract_ngrams(t, 13) {
            if !boilerplate_13grams.contains(&ng) {
                sealed_13.insert(ng);
            }
        }
    }

    let mut seen_prompts: BTreeSet<String> = BTreeSet::new();
    let mut active_tokens_by_style: BTreeMap<String, usize> = BTreeMap::new();
    let mut sharealike_rejected = 0usize;
    let mut duplicate_rejected = 0usize;
    let mut contaminated_13gram_rejected = 0usize;
    let mut repetition_rejected = 0usize;
    let mut kept_rows = 0usize;
    let mut total_kept_tokens = 0usize;

    for row in rows {
        if is_disallowed_license(&row.license) {
            sharealike_rejected += 1;
            continue;
        }
        let norm_key = row.text.trim().to_ascii_lowercase();
        if !seen_prompts.insert(norm_key) {
            duplicate_rejected += 1;
            continue;
        }
        if repetition_ratio_4gram(&row.text) > max_repeat_ratio {
            repetition_rejected += 1;
            continue;
        }
        let row_13 = extract_ngrams(&row.text, 13);
        if row_13.iter().any(|ng| sealed_13.contains(ng)) {
            contaminated_13gram_rejected += 1;
            continue;
        }
        kept_rows += 1;
        total_kept_tokens += row.token_count;
        *active_tokens_by_style.entry(row.style.clone()).or_insert(0) += row.token_count;
    }

    let raw_toks = *active_tokens_by_style.get("raw_text").unwrap_or(&0);
    let raw_text_share = if total_kept_tokens > 0 {
        raw_toks as f64 / total_kept_tokens as f64
    } else {
        0.0
    };

    let mut warnings = Vec::new();
    if sharealike_rejected > 0 {
        warnings.push(format!("Rejected {sharealike_rejected} ShareAlike/copyleft row(s)."));
    }
    if contaminated_13gram_rejected > 0 {
        warnings.push(format!(
            "Rejected {contaminated_13gram_rejected} row(s) overlapping sealed eval 13-grams."
        ));
    }
    if total_kept_tokens > 0 && raw_text_share < min_raw_text_share {
        warnings.push(format!(
            "Active raw_text token share ({:.1}%) is below {:.1}% — risk of OOD generalization collapse.",
            raw_text_share * 100.0,
            min_raw_text_share * 100.0
        ));
    }

    let ok = kept_rows > 0 && raw_text_share >= min_raw_text_share;
    CalibAuditReport {
        schema: CALIB_AUDIT_SCHEMA_V1.to_string(),
        total_rows: rows.len(),
        kept_rows,
        sharealike_rejected,
        duplicate_rejected,
        contaminated_13gram_rejected,
        repetition_rejected,
        active_tokens_by_style,
        raw_text_share,
        ok,
        warnings,
    }
}

/// Auto-selects `w2_importance_mult` from activation type (`SwiGLU` = 0.70, `ReLU²`/`clamped_relu2` = 0.35).
pub fn recommended_w2_importance_mult(activation: &str) -> f64 {
    let a = activation.to_ascii_lowercase();
    if a.contains("relu2") || a.contains("relu_sq") || a.contains("squared_relu") {
        0.35
    } else {
        0.70
    }
}

/// Computes `eff_rank`-adaptive ridge damping (avoids low-rank OOD blowup on rarely routed experts).
pub fn adaptive_hessian_damping(eff_rank: f64) -> f64 {
    if eff_rank < 5.0 {
        0.25
    } else if eff_rank < 10.0 {
        0.20
    } else if eff_rank < 32.0 {
        0.05
    } else {
        0.03
    }
}

/// Effective sample size (`(sum w)^2 / sum w^2`) for KL-weighted Hessians.
pub fn effective_sample_size(weights: &[f64]) -> f64 {
    let sum: f64 = weights.iter().copied().filter(|w| w.is_finite() && *w > 0.0).sum();
    let sq: f64 = weights
        .iter()
        .copied()
        .filter(|w| w.is_finite() && *w > 0.0)
        .map(|w| w * w)
        .sum();
    if sq > 0.0 { (sum * sum) / sq } else { 0.0 }
}

/// Lossless dead-column cleanup: exact `±0.0` `w2` columns imply paired `w1` rows have zero output effect;
/// zeroing them prevents Hadamard regularization from amplifying noise (`0.0` numerical diff).
pub fn zero_dead_w2_paired_w1(w1_rows: &mut [Vec<f32>], w2_cols: &[Vec<f32>]) -> usize {
    let mut zeroed = 0usize;
    for (i, col) in w2_cols.iter().enumerate() {
        if i < w1_rows.len() && col.iter().all(|&v| v == 0.0)
            && w1_rows[i].iter().any(|&v| v != 0.0) {
                w1_rows[i].fill(0.0);
                zeroed += 1;
            }
    }
    zeroed
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoeAllocationQc {
    pub schema: String,
    pub zero_hit_experts: usize,
    pub low_hit_experts: usize,
    pub p99_p10_skew: f64,
    pub gini: f64,
    pub w2_importance_mult: f64,
    pub ok: bool,
    pub warnings: Vec<String>,
}

pub fn gini_coefficient(counts: &[u64]) -> f64 {
    if counts.is_empty() {
        return 0.0;
    }
    let mut sorted = counts.to_vec();
    sorted.sort_unstable();
    let sum: f64 = sorted.iter().map(|&c| c as f64).sum();
    if sum <= 0.0 {
        return 1.0;
    }
    let n = sorted.len() as f64;
    let weighted: f64 = sorted
        .iter()
        .enumerate()
        .map(|(i, &c)| (i as f64 + 1.0) * c as f64)
        .sum();
    ((2.0 * weighted) / (n * sum) - (n + 1.0) / n).clamp(0.0, 1.0)
}

pub fn audit_moe_routing(expert_hits: &[u64], activation: &str) -> MoeAllocationQc {
    let mut sorted = expert_hits.to_vec();
    sorted.sort_unstable();
    let zero_hit_experts = sorted.iter().filter(|&&c| c == 0).count();
    let low_hit_experts = sorted.iter().filter(|&&c| c > 0 && c < 100).count();
    let p10 = sorted
        .get(sorted.len() / 10)
        .copied()
        .unwrap_or(0)
        .max(1) as f64;
    let p99_idx = ((sorted.len() as f64) * 0.99).floor() as usize;
    let p99 = sorted
        .get(p99_idx.min(sorted.len().saturating_sub(1)))
        .copied()
        .unwrap_or(0) as f64;
    let p99_p10_skew = p99 / p10;
    let gini = gini_coefficient(expert_hits);
    let mut warnings = Vec::new();
    if zero_hit_experts > 0 {
        warnings.push(format!(
            "{zero_hit_experts} expert(s) received 0 calibration tokens — add raw_text/code/tool slices or apply 16-token layer-mean prior."
        ));
    }
    if low_hit_experts > 0 {
        warnings.push(format!("{low_hit_experts} expert(s) received < 100 tokens."));
    }
    if p99_p10_skew > 22.0 {
        warnings.push(format!(
            "Routing skew p99/p10={p99_p10_skew:.1}x exceeds 22x threshold — pack raw_text to 4096 and balance active tokens."
        ));
    }
    if gini > 0.42 {
        warnings.push(format!(
            "Routing Gini={gini:.3} exceeds 0.42 threshold."
        ));
    }
    let ok = zero_hit_experts == 0 && p99_p10_skew <= 22.0 && gini <= 0.42;
    MoeAllocationQc {
        schema: ALLOCATION_QC_SCHEMA_V1.to_string(),
        zero_hit_experts,
        low_hit_experts,
        p99_p10_skew,
        gini,
        w2_importance_mult: recommended_w2_importance_mult(activation),
        ok,
        warnings,
    }
}

/// Blocks FITQ/BVT empirically disproved flags unless intentionally bypassed.
pub fn reject_disproved_flag(flag: &str) -> Result<(), CalibError> {
    match flag {
        "--sequential-xq" => Err(CalibError::DisprovedOption(
            "--sequential-xq causes MoE routing collapse (+26.4% KLD); use parallel clean-teacher X_0 activations.".to_string(),
        )),
        "--g2-router-weight" => Err(CalibError::DisprovedOption(
            "--g2-router-weight degraded routed experts in FITQ tests; use unweighted routed activations.".to_string(),
        )),
        "--analytical-scale-refit" => Err(CalibError::DisprovedOption(
            "--analytical-scale-refit regressed GSM8K; use KL-distilled `anvil-quant heal` instead.".to_string(),
        )),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audit_rejects_sharealike_dups_and_13gram_contamination() {
        let shared = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen";
        let rows = vec![
            CalibRow {
                row_id: "r1".into(),
                style: "raw_text".into(),
                license: "MIT".into(),
                text: "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu".into(),
                token_count: 600,
            },
            CalibRow {
                row_id: "r2".into(),
                style: "raw_text".into(),
                license: "CC-BY-SA-4.0".into(),
                text: "some copyleft content".into(),
                token_count: 200,
            },
            CalibRow {
                row_id: "r3".into(),
                style: "assistant".into(),
                license: "Apache-2.0".into(),
                text: shared.into(),
                token_count: 200,
            },
            CalibRow {
                row_id: "r4".into(),
                style: "raw_text".into(),
                license: "MIT".into(),
                text: "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu".into(),
                token_count: 200,
            },
        ];
        let rep = audit_calibration_rows(&rows, &[shared.into()], &BTreeSet::new(), 0.35, 0.50);
        assert_eq!(rep.kept_rows, 1);
        assert_eq!(rep.sharealike_rejected, 1);
        assert_eq!(rep.contaminated_13gram_rejected, 1);
        assert_eq!(rep.duplicate_rejected, 1);
        assert!(rep.ok);
    }

    #[test]
    fn moe_audit_catches_dead_experts_and_skew() {
        let hits = vec![0, 50, 120, 140, 150, 160, 170, 5000, 6000, 7000];
        let qc = audit_moe_routing(&hits, "clamped_relu2");
        assert!(!qc.ok);
        assert_eq!(qc.zero_hit_experts, 1);
        assert_eq!(qc.low_hit_experts, 1);
        assert!((qc.w2_importance_mult - 0.35).abs() < 1e-6);
        assert!((recommended_w2_importance_mult("swiglu") - 0.70).abs() < 1e-6);
    }

    #[test]
    fn dead_w2_column_zeroes_paired_w1_row_losslessly() {
        let mut w1 = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let w2_cols = vec![vec![0.0, 0.0], vec![0.5, -0.5]];
        let count = zero_dead_w2_paired_w1(&mut w1, &w2_cols);
        assert_eq!(count, 1);
        assert_eq!(w1[0], vec![0.0, 0.0]);
        assert_eq!(w1[1], vec![3.0, 4.0]);
    }

    #[test]
    fn damping_and_disproved_flags_work() {
        assert_eq!(adaptive_hessian_damping(3.0), 0.25);
        assert_eq!(adaptive_hessian_damping(8.0), 0.20);
        assert_eq!(adaptive_hessian_damping(64.0), 0.03);
        assert!(reject_disproved_flag("--sequential-xq").is_err());
        assert!(reject_disproved_flag("--analytical-scale-refit").is_err());
        assert!(effective_sample_size(&[1.0, 1.0, 1.0, 1.0]) == 4.0);
    }
}
