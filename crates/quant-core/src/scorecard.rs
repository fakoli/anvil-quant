//! Plain-English tradeoff scorecard translating quantization metrics into
//! clear "what you gained / what you gave up / what to do next" guidance.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::glossary::{QualityGrade, interpret_kld_grade};

/// Inputs distilled from an `anvil-quant-eval-kld/v1` report.
#[derive(Debug, Clone)]
pub struct ScorecardInput {
    pub name: String,
    pub backend: Option<String>,
    pub bits: Option<u8>,
    pub effective_packed_bpw: Option<f64>,
    pub overall_sqnr_db: Option<f64>,
    pub mean_kl_divergence: f64,
    pub p95_kl_divergence: f64,
    pub top1_flip_rate: f64,
    pub teacher_perplexity: Option<f64>,
    pub student_perplexity: f64,
    pub perplexity_delta: f64,
    pub by_category_kl: BTreeMap<String, f64>,
    pub loop_detected: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TradeoffScorecard {
    pub name: String,
    pub grade: QualityGrade,
    pub label: String,
    pub headline: String,
    pub what_you_gained: String,
    pub kld_plain_english: String,
    pub flip_plain_english: String,
    pub weakest_skill: Option<String>,
    pub behavior_warning: Option<String>,
    pub recommended_action: String,
}

fn friendly_category(cat: &str) -> &'static str {
    match cat {
        "code" => "Coding",
        "json_tools" => "JSON / Tool Calling",
        "reasoning" => "Step-by-Step Reasoning",
        "prose" => "General Writing",
        _ => "Other Text",
    }
}

/// Build a novice-friendly plain-English tradeoff scorecard from eval metrics.
pub fn build_tradeoff_scorecard(input: &ScorecardInput) -> TradeoffScorecard {
    let verdict = interpret_kld_grade(
        input.mean_kl_divergence,
        input.top1_flip_rate,
        input.loop_detected,
    );

    let what_you_gained = match input.effective_packed_bpw {
        Some(bpw) if bpw > 0.0 => {
            let ratio = 16.0 / bpw;
            let savings_pct = ((1.0 - (bpw / 16.0)) * 100.0).clamp(0.0, 99.0);
            format!(
                "{ratio:.2}x smaller weights vs BF16 (~{savings_pct:.0}% weight memory saved at {bpw:.2} effective bits/weight), leaving more VRAM for long context & concurrent users."
            )
        }
        _ => "Compressed weights save VRAM relative to BF16, freeing headroom for longer context."
            .to_string(),
    };

    let kld_plain_english = if input.mean_kl_divergence < 0.02 {
        format!(
            "Nearly identical brain output (mean KLD {:.4}): the model assigns almost the exact same probabilities as the original.",
            input.mean_kl_divergence
        )
    } else if input.mean_kl_divergence < 0.15 {
        format!(
            "Small drift (mean KLD {:.4}, p95 {:.4}): everyday phrasing holds up well with minor differences on subtle choices.",
            input.mean_kl_divergence, input.p95_kl_divergence
        )
    } else if input.mean_kl_divergence < 1.0 {
        format!(
            "Noticeable drift (mean KLD {:.4}, p95 {:.4}): hard coding, strict JSON, or nuanced reasoning may occasionally slip.",
            input.mean_kl_divergence, input.p95_kl_divergence
        )
    } else if input.mean_kl_divergence < 5.0 {
        format!(
            "Heavy drift (mean KLD {:.4}, p95 {:.4}): the model frequently picks worse words and makes logic errors compared to the original.",
            input.mean_kl_divergence, input.p95_kl_divergence
        )
    } else {
        format!(
            "Severe collapse (mean KLD {:.4}): output probabilities no longer resemble the original model — do not serve this checkpoint.",
            input.mean_kl_divergence
        )
    };

    let match_pct = ((1.0 - input.top1_flip_rate).clamp(0.0, 1.0)) * 100.0;
    let flip_pct = input.top1_flip_rate.clamp(0.0, 1.0) * 100.0;
    let flip_plain_english = format!(
        "Matches the original model's #1 next-word choice {match_pct:.1}% of the time ({flip_pct:.1}% token flips)."
    );

    let weakest_skill = if input.by_category_kl.len() >= 2 {
        let worst = input
            .by_category_kl
            .iter()
            .max_by(|a, b| a.1.total_cmp(b.1));
        let best = input
            .by_category_kl
            .iter()
            .min_by(|a, b| a.1.total_cmp(b.1));
        if let (Some((wk, wv)), Some((bk, bv))) = (worst, best) {
            Some(format!(
                "{} took the biggest hit (KLD {:.4}), while {} held up best (KLD {:.4}).",
                friendly_category(wk),
                wv,
                friendly_category(bk),
                bv
            ))
        } else {
            None
        }
    } else {
        None
    };

    let behavior_warning = if input.loop_detected {
        Some(
            "Repetition loop detected during generation — the model got stuck repeating phrases."
                .to_string(),
        )
    } else if input.student_perplexity > 1000.0 {
        Some(format!(
            "Perplexity exploded to {:.1} (delta {:+.1}) — coherent output has broken down.",
            input.student_perplexity, input.perplexity_delta
        ))
    } else if input.perplexity_delta > 25.0 {
        Some(format!(
            "Perplexity jumped sharply by {:+.1} (to {:.1}) — expect noticeably weaker accuracy.",
            input.perplexity_delta, input.student_perplexity
        ))
    } else {
        None
    };

    let is_mixed = input.bits.is_none();
    let cur_bpw = input.effective_packed_bpw.unwrap_or(4.5);
    let bump_bpw = cur_bpw + 0.5;
    let recommended_action = match verdict.grade {
        QualityGrade::Excellent => {
            format!(
                "Safe to pack for storage/serving (`--format packed`), or try lowering `--target-bpw {:.2}` if you need more VRAM.",
                (cur_bpw - 0.5).max(3.5)
            )
        }
        QualityGrade::Good => {
            "Solid everyday compression. Spot-check your real coding/tool prompts before serving."
                .to_string()
        }
        QualityGrade::Caution => {
            if is_mixed {
                format!(
                    "Try raising `--target-bpw {bump_bpw:.2}` with `anvil-quant auto`, or inspect fragile layers via `anvil-quant eval --teacher <base> --student <dir> --bisect-top-k 5`."
                )
            } else {
                format!(
                    "Try `anvil-quant auto --input <base> --output <out> --target-bpw {cur_bpw:.2}` to protect sensitive layers, or run `anvil-quant quantize --extra-keep <layer>`."
                )
            }
        }
        QualityGrade::Degraded => {
            if is_mixed {
                format!(
                    "Do not serve as-is. Raise `--target-bpw {bump_bpw:.2}` (or higher) in `anvil-quant auto`, or run `anvil-quant eval --teacher <base> --student <dir> --bisect-top-k 5` to find culprit layers."
                )
            } else {
                format!(
                    "Do not serve as-is. Run `anvil-quant eval --teacher <base> --student <dir> --bisect-top-k 5` to find culprit layers, or try `anvil-quant auto --input <base> --output <out> --target-bpw {bump_bpw:.2}`."
                )
            }
        }
        QualityGrade::Collapsed => {
            format!(
                "Do not serve as-is. Raise `--target-bpw {:.2}` (remember effective BPW includes unquantized embeddings/scales) and run `anvil-quant auto --input <base> --output <out> --target-bpw {:.2}`.",
                bump_bpw.max(6.5),
                bump_bpw.max(6.5)
            )
        }
    };

    let headline = format!("{} — {}", verdict.label, verdict.summary);

    TradeoffScorecard {
        name: input.name.clone(),
        grade: verdict.grade,
        label: verdict.label.to_string(),
        headline,
        what_you_gained,
        kld_plain_english,
        flip_plain_english,
        weakest_skill,
        behavior_warning,
        recommended_action,
    }
}

/// Format a [`TradeoffScorecard`] as clean, scannable plain-English prose.
pub fn format_scorecard_text(card: &TradeoffScorecard) -> String {
    let mut lines = Vec::new();
    lines.push(format!("Scorecard: {} — {}", card.name, card.headline));
    lines.push(format!("  What you gained:  {}", card.what_you_gained));
    lines.push(format!("  Brain drift:      {}", card.kld_plain_english));
    lines.push(format!("  Word agreement:   {}", card.flip_plain_english));
    if let Some(skill) = &card.weakest_skill {
        lines.push(format!("  Weakest skill:    {skill}"));
    }
    if let Some(warn) = &card.behavior_warning {
        lines.push(format!("  WARNING:          {warn}"));
    }
    lines.push(format!("  What to do next:  {}", card.recommended_action));
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_input() -> ScorecardInput {
        let mut by_cat = BTreeMap::new();
        by_cat.insert("code".to_string(), 0.001);
        by_cat.insert("prose".to_string(), 0.002);
        ScorecardInput {
            name: "q8".to_string(),
            backend: Some("cpu-rayon".to_string()),
            bits: Some(8),
            effective_packed_bpw: Some(9.88),
            overall_sqnr_db: Some(44.1),
            mean_kl_divergence: 0.0014,
            p95_kl_divergence: 0.0045,
            top1_flip_rate: 0.03,
            teacher_perplexity: Some(16.84),
            student_perplexity: 16.85,
            perplexity_delta: 0.01,
            by_category_kl: by_cat,
            loop_detected: false,
        }
    }

    #[test]
    fn builds_excellent_scorecard() {
        let card = build_tradeoff_scorecard(&base_input());
        assert_eq!(card.grade, QualityGrade::Excellent);
        assert!(card.behavior_warning.is_none());
        let txt = format_scorecard_text(&card);
        assert!(txt.contains("EXCELLENT"));
        assert!(txt.contains("97.0%"));
    }

    #[test]
    fn flags_loop_and_weakest_skill_on_degraded_model() {
        let mut inp = base_input();
        inp.name = "q3".to_string();
        inp.mean_kl_divergence = 2.52;
        inp.top1_flip_rate = 0.72;
        inp.student_perplexity = 183.5;
        inp.perplexity_delta = 166.7;
        inp.loop_detected = true;
        inp.by_category_kl.insert("code".to_string(), 3.25);
        inp.by_category_kl.insert("json_tools".to_string(), 1.87);

        let card = build_tradeoff_scorecard(&inp);
        assert_eq!(card.grade, QualityGrade::Degraded);
        assert!(card.behavior_warning.as_deref().unwrap().contains("Repetition loop"));
        assert!(card.weakest_skill.as_deref().unwrap().contains("Coding"));
    }

    #[test]
    fn builds_collapsed_scorecard() {
        let mut inp = base_input();
        inp.mean_kl_divergence = 13.3;
        inp.top1_flip_rate = 1.0;
        inp.student_perplexity = 6_466_774.0;
        let card = build_tradeoff_scorecard(&inp);
        assert_eq!(card.grade, QualityGrade::Collapsed);
        assert!(card.behavior_warning.is_some());
    }
}
