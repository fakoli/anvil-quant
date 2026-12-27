//! Statistical evaluation helpers: deterministic source-cluster bootstrap 95% CIs,
//! exact two-sided McNemar p-values, plain-English A-vs-B verdicts, and Canary Gate.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BootstrapCi {
    pub mean: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    pub clusters: usize,
    pub resamples: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedMcNemarVerdict {
    pub a_only_correct: usize,
    pub b_only_correct: usize,
    pub p_value: f64,
    pub significant: bool,
    pub verdict: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanaryGateResult {
    pub candidate_kl: f64,
    pub heuristic_kl: f64,
    pub tolerance: f64,
    pub accepted: bool,
    pub reason: String,
}

/// Deterministic xorshift64 PRNG so bootstrap CIs are 100% reproducible offline.
struct XorShift64(u64);
impl XorShift64 {
    fn next_usize(&mut self, upper: usize) -> usize {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x as usize) % upper.max(1)
    }
}

/// Source-cluster / conversation-level bootstrap 95% confidence interval.
pub fn cluster_bootstrap_ci(cluster_means: &[f64], resamples: usize, seed: u64) -> BootstrapCi {
    let valid: Vec<f64> = cluster_means.iter().copied().filter(|v| v.is_finite()).collect();
    let n = valid.len();
    if n == 0 {
        return BootstrapCi {
            mean: 0.0,
            ci_low: 0.0,
            ci_high: 0.0,
            clusters: 0,
            resamples: 0,
        };
    }
    let mean = valid.iter().sum::<f64>() / n as f64;
    if n == 1 || resamples == 0 {
        return BootstrapCi {
            mean,
            ci_low: mean,
            ci_high: mean,
            clusters: n,
            resamples: 0,
        };
    }
    let mut rng = XorShift64(if seed == 0 { 0x9e3779b97f4a7c15 } else { seed });
    let mut means = Vec::with_capacity(resamples);
    for _ in 0..resamples {
        let mut s = 0.0;
        for _ in 0..n {
            s += valid[rng.next_usize(n)];
        }
        means.push(s / n as f64);
    }
    means.sort_by(|a, b| a.total_cmp(b));
    let lo_idx = ((resamples as f64) * 0.025).floor() as usize;
    let hi_idx = (((resamples as f64) * 0.975).ceil() as usize).min(resamples - 1);
    BootstrapCi {
        mean,
        ci_low: means[lo_idx],
        ci_high: means[hi_idx],
        clusters: n,
        resamples,
    }
}

fn log_binom_pmf(n: usize, k: usize) -> f64 {
    // Log-gamma via Stirling/direct sum (exact for typical discordant counts <= 2000).
    let mut log_c = 0.0;
    let kk = k.min(n - k);
    for i in 1..=kk {
        log_c += ((n - kk + i) as f64).ln() - (i as f64).ln();
    }
    log_c - (n as f64) * std::f64::consts::LN_2
}

/// Exact two-sided McNemar binomial p-value and plain-English A-vs-B verdict.
pub fn exact_mcnemar(a_only_correct: usize, b_only_correct: usize) -> PairedMcNemarVerdict {
    let n = a_only_correct + b_only_correct;
    let p_value = if n == 0 {
        1.0
    } else {
        let k = a_only_correct.min(b_only_correct);
        let mut tail = 0.0;
        for i in 0..=k {
            tail += log_binom_pmf(n, i).exp();
        }
        (2.0 * tail).min(1.0)
    };
    let significant = p_value < 0.05;
    let verdict = if !significant {
        format!(
            "Statistically tied (p={p_value:.4}; A-only={a_only_correct}, B-only={b_only_correct})."
        )
    } else if b_only_correct > a_only_correct {
        format!(
            "Candidate B is measurably better than A (p={p_value:.4}; B wins {b_only_correct} vs {a_only_correct})."
        )
    } else {
        format!(
            "Candidate A is measurably better than B (p={p_value:.4}; A wins {a_only_correct} vs {b_only_correct})."
        )
    };
    PairedMcNemarVerdict {
        a_only_correct,
        b_only_correct,
        p_value,
        significant,
        verdict,
    }
}

/// Canary Gate: rejects a mapped layout if its KLD exceeds the heuristic baseline
/// by more than `tolerance` (e.g., 0.005 KL noise margin).
pub fn evaluate_canary_gate(candidate_kl: f64, heuristic_kl: f64, tolerance: f64) -> CanaryGateResult {
    let accepted = candidate_kl <= heuristic_kl + tolerance;
    let reason = if accepted {
        format!(
            "Canary PASS: candidate KL {candidate_kl:.5} <= heuristic {heuristic_kl:.5} + tol {tolerance:.5}."
        )
    } else {
        format!(
            "Canary REJECT: candidate KL {candidate_kl:.5} exceeds heuristic {heuristic_kl:.5} + tol {tolerance:.5}; falling back to heuristic map."
        )
    };
    CanaryGateResult {
        candidate_kl,
        heuristic_kl,
        tolerance,
        accepted,
        reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bootstrap_ci_brackets_mean_deterministically() {
        let vals = vec![0.02, 0.03, 0.04, 0.05, 0.06];
        let a = cluster_bootstrap_ci(&vals, 500, 42);
        let b = cluster_bootstrap_ci(&vals, 500, 42);
        assert_eq!(a, b);
        assert!(a.ci_low <= a.mean && a.mean <= a.ci_high);
    }

    #[test]
    fn exact_mcnemar_distinguishes_ties_and_wins() {
        let tie = exact_mcnemar(5, 5);
        assert!(!tie.significant);
        let win = exact_mcnemar(1, 14);
        assert!(win.significant);
        assert!(win.verdict.contains("Candidate B"));
    }

    #[test]
    fn canary_gate_rejects_regressive_layout_map() {
        assert!(evaluate_canary_gate(0.042, 0.045, 0.005).accepted);
        assert!(!evaluate_canary_gate(0.061, 0.045, 0.005).accepted);
    }
}
