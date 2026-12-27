//! Convex marginal-gain / Lagrange DP mixed-precision bit allocation.
//!
//! Takes an `anvil-quant-sensitivity/v1` profile (typically produced by
//! `calibrate_sensitivity.py`) and allocates discrete bit-widths per layer to
//! minimize activation-weighted reconstruction error within a target average
//! effective bits-per-weight (`bpw`) budget.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const SENSITIVITY_SCHEMA_V1: &str = "anvil-quant-sensitivity/v1";
pub const BITMAP_SCHEMA_V1: &str = "anvil-quant-bitmap/v1";

#[derive(Debug, Error)]
pub enum AllocateError {
    #[error("io error at {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported sensitivity schema '{found}', expected '{SENSITIVITY_SCHEMA_V1}'")]
    UnsupportedSchema { found: String },
    #[error("sensitivity profile has no layers")]
    EmptyProfile,
    #[error("target_bpw must be positive and finite, got {0}")]
    InvalidTargetBpw(f64),
    #[error("invalid bit bounds: min_bits={min_bits}, max_bits={max_bits}")]
    InvalidBitBounds { min_bits: u8, max_bits: u8 },
    #[error("layer '{layer}' has no candidate bit options within {min_bits}..={max_bits}")]
    NoViableOptions {
        layer: String,
        min_bits: u8,
        max_bits: u8,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BitOption {
    pub bits: u8,
    pub effective_bpw: f64,
    pub weighted_error: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerSensitivity {
    pub name: String,
    pub elements: u64,
    pub orig_bits: u8,
    #[serde(default)]
    pub kurtosis: f64,
    #[serde(default)]
    pub activation_rms: f64,
    pub options: Vec<BitOption>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SensitivityProfile {
    pub schema: String,
    pub model_name: String,
    pub calibration_tokens: usize,
    pub group_size: usize,
    #[serde(default)]
    pub total_model_params: u64,
    #[serde(default)]
    pub kept_params: u64,
    #[serde(default)]
    pub kept_avg_bits: f64,
    pub layers: Vec<LayerSensitivity>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromotedLayerSummary {
    pub name: String,
    pub bits: u8,
    pub effective_bpw: f64,
    pub kurtosis: f64,
    pub activation_rms: f64,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BitAllocationPlan {
    pub schema: String,
    pub model_name: String,
    pub target_bpw: f64,
    pub achieved_bpw: f64,
    #[serde(default)]
    pub min_achievable_bpw: f64,
    #[serde(default)]
    pub hit_floor: bool,
    pub total_model_params: u64,
    pub eligible_params: u64,
    pub baseline_uniform_bits: Option<u8>,
    pub baseline_uniform_error: Option<f64>,
    pub optimized_error: f64,
    pub error_reduction_pct: Option<f64>,
    pub bit_histogram: BTreeMap<u8, usize>,
    pub assignments: BTreeMap<String, u8>,
    pub promoted_layers: Vec<PromotedLayerSummary>,
}

pub fn load_sensitivity(path: &Path) -> Result<SensitivityProfile, AllocateError> {
    let raw = fs::read_to_string(path).map_err(|source| AllocateError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let profile: SensitivityProfile = serde_json::from_str(&raw)?;
    if profile.schema != SENSITIVITY_SCHEMA_V1 {
        return Err(AllocateError::UnsupportedSchema {
            found: profile.schema,
        });
    }
    Ok(profile)
}

pub fn save_bit_allocation(plan: &BitAllocationPlan, path: &Path) -> Result<(), AllocateError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| AllocateError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }
    let json = serde_json::to_string_pretty(plan)?;
    fs::write(path, json).map_err(|source| AllocateError::Io {
        path: path.display().to_string(),
        source,
    })?;
    Ok(())
}

pub fn load_bit_allocation(path: &Path) -> Result<BitAllocationPlan, AllocateError> {
    let raw = fs::read_to_string(path).map_err(|source| AllocateError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let plan: BitAllocationPlan = serde_json::from_str(&raw)?;
    Ok(plan)
}

/// Compute the upper-convex marginal-gain frontier of bit options ordered by
/// increasing `effective_bpw` so every greedy upgrade equals exact Lagrangian
/// relaxation on the per-layer rate-distortion curve.
fn build_convex_frontier(mut opts: Vec<BitOption>) -> Vec<BitOption> {
    opts.sort_by(|a, b| a.effective_bpw.total_cmp(&b.effective_bpw));
    // Keep strictly decreasing weighted_error as bpw increases.
    let mut mono: Vec<BitOption> = Vec::with_capacity(opts.len());
    for opt in opts {
        if let Some(last) = mono.last() {
            if (opt.effective_bpw - last.effective_bpw).abs() < 1e-9 {
                if opt.weighted_error < last.weighted_error {
                    *mono.last_mut().expect("non-empty") = opt;
                }
                continue;
            }
            if opt.weighted_error >= last.weighted_error {
                continue;
            }
        }
        mono.push(opt);
    }

    // Prune non-convex dominated points where slope does not strictly decrease.
    let mut hull: Vec<BitOption> = Vec::with_capacity(mono.len());
    for opt in mono {
        while hull.len() >= 2 {
            let a = &hull[hull.len() - 2];
            let b = &hull[hull.len() - 1];
            let slope_ab = (a.weighted_error - b.weighted_error)
                / (b.effective_bpw - a.effective_bpw);
            let slope_bc = (b.weighted_error - opt.weighted_error)
                / (opt.effective_bpw - b.effective_bpw);
            if slope_bc >= slope_ab {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push(opt);
    }
    hull
}

/// Compute the minimum and maximum achievable effective BPW for a sensitivity
/// profile under `[min_bits, max_bits]`.
pub fn bpw_bounds(
    profile: &SensitivityProfile,
    min_bits: u8,
    max_bits: u8,
) -> Result<(f64, f64), AllocateError> {
    if profile.layers.is_empty() {
        return Err(AllocateError::EmptyProfile);
    }
    if min_bits < 2 || min_bits > max_bits || max_bits > 16 {
        return Err(AllocateError::InvalidBitBounds { min_bits, max_bits });
    }
    let eligible_params: u64 = profile.layers.iter().map(|l| l.elements).sum();
    let total_model_params = if profile.total_model_params >= eligible_params {
        profile.total_model_params
    } else {
        eligible_params + profile.kept_params
    };
    let kept_bits = if total_model_params > eligible_params {
        let kept_p = total_model_params - eligible_params;
        let k_bpw = if profile.kept_avg_bits > 0.0 {
            profile.kept_avg_bits
        } else {
            16.0
        };
        (kept_p as f64) * k_bpw
    } else {
        0.0
    };
    let mut min_bits_sum = kept_bits;
    let mut max_bits_sum = kept_bits;
    for layer in &profile.layers {
        let viable: Vec<&BitOption> = layer
            .options
            .iter()
            .filter(|o| o.bits >= min_bits && o.bits <= max_bits)
            .collect();
        if viable.is_empty() {
            return Err(AllocateError::NoViableOptions {
                layer: layer.name.clone(),
                min_bits,
                max_bits,
            });
        }
        let lo = viable
            .iter()
            .map(|o| o.effective_bpw)
            .fold(f64::INFINITY, f64::min);
        let hi = viable
            .iter()
            .map(|o| o.effective_bpw)
            .fold(0.0_f64, f64::max);
        min_bits_sum += (layer.elements as f64) * lo;
        max_bits_sum += (layer.elements as f64) * hi;
    }
    let denom = total_model_params.max(1) as f64;
    Ok((min_bits_sum / denom, max_bits_sum / denom))
}

/// Solve per-layer mixed-precision bit allocation using convex marginal-gain
/// Lagrangian optimization.
///
/// `target_bpw` is the desired **overall model average** effective bits per
/// weight when `total_model_params` and `kept_params` are provided in the
/// profile (otherwise it applies directly to the eligible calibrated layers).
pub fn solve_bit_allocation(
    profile: &SensitivityProfile,
    target_bpw: f64,
    min_bits: u8,
    max_bits: u8,
) -> Result<BitAllocationPlan, AllocateError> {
    if profile.schema != SENSITIVITY_SCHEMA_V1 {
        return Err(AllocateError::UnsupportedSchema {
            found: profile.schema.clone(),
        });
    }
    if profile.layers.is_empty() {
        return Err(AllocateError::EmptyProfile);
    }
    if !target_bpw.is_finite() || target_bpw <= 0.0 {
        return Err(AllocateError::InvalidTargetBpw(target_bpw));
    }
    if min_bits < 2 || min_bits > max_bits || max_bits > 16 {
        return Err(AllocateError::InvalidBitBounds { min_bits, max_bits });
    }

    let eligible_params: u64 = profile.layers.iter().map(|l| l.elements).sum();
    let total_model_params = if profile.total_model_params >= eligible_params {
        profile.total_model_params
    } else {
        eligible_params + profile.kept_params
    };
    let kept_bits = if total_model_params > eligible_params {
        let kept_p = total_model_params - eligible_params;
        let k_bpw = if profile.kept_avg_bits > 0.0 {
            profile.kept_avg_bits
        } else {
            16.0
        };
        (kept_p as f64) * k_bpw
    } else {
        0.0
    };

    let target_total_bits = target_bpw * (total_model_params as f64);
    let eligible_budget_bits = (target_total_bits - kept_bits).max(0.0);

    let mut frontiers: Vec<Vec<BitOption>> = Vec::with_capacity(profile.layers.len());
    for layer in &profile.layers {
        let viable: Vec<BitOption> = layer
            .options
            .iter()
            .filter(|o| o.bits >= min_bits && o.bits <= max_bits)
            .cloned()
            .collect();
        if viable.is_empty() {
            return Err(AllocateError::NoViableOptions {
                layer: layer.name.clone(),
                min_bits,
                max_bits,
            });
        }
        frontiers.push(build_convex_frontier(viable));
    }

    // Start every layer at its lowest-bpw frontier option.
    let mut chosen: Vec<usize> = vec![0; profile.layers.len()];
    let mut used_bits: f64 = profile
        .layers
        .iter()
        .zip(&frontiers)
        .map(|(l, f)| (l.elements as f64) * f[0].effective_bpw)
        .sum();

    // Greedy Lagrangian upgrades: always pick highest error reduction per extra bit.
    loop {
        let mut best: Option<(usize, f64, f64)> = None; // (layer_idx, gain_per_bit, delta_bits)
        for (idx, (layer, f)) in profile.layers.iter().zip(&frontiers).enumerate() {
            let cur = chosen[idx];
            if cur + 1 >= f.len() {
                continue;
            }
            let a = &f[cur];
            let b = &f[cur + 1];
            let delta_bits = (layer.elements as f64) * (b.effective_bpw - a.effective_bpw);
            if delta_bits <= 0.0 || used_bits + delta_bits > eligible_budget_bits + 1e-6 {
                continue;
            }
            let delta_err = (a.weighted_error - b.weighted_error).max(0.0);
            let gain = delta_err / delta_bits;
            match best {
                None => best = Some((idx, gain, delta_bits)),
                Some((_, best_gain, _)) if gain > best_gain => {
                    best = Some((idx, gain, delta_bits));
                }
                _ => {}
            }
        }
        if let Some((idx, _, delta_bits)) = best {
            chosen[idx] += 1;
            used_bits += delta_bits;
        } else {
            break;
        }
    }

    // Optional single-step polish: if budget remains, upgrade any layer whose next step
    // fits within the remaining slack (handles small discrete step leftovers).
    loop {
        let mut best: Option<(usize, f64, f64)> = None;
        for (idx, (layer, f)) in profile.layers.iter().zip(&frontiers).enumerate() {
            let cur = chosen[idx];
            if cur + 1 >= f.len() {
                continue;
            }
            let a = &f[cur];
            let b = &f[cur + 1];
            let delta_bits = (layer.elements as f64) * (b.effective_bpw - a.effective_bpw);
            if delta_bits > 0.0 && used_bits + delta_bits <= eligible_budget_bits {
                let delta_err = (a.weighted_error - b.weighted_error).max(0.0);
                if best.is_none_or(|(_, g, _)| delta_err > g) {
                    best = Some((idx, delta_err, delta_bits));
                }
            }
        }
        if let Some((idx, _, delta_bits)) = best {
            chosen[idx] += 1;
            used_bits += delta_bits;
        } else {
            break;
        }
    }

    let mut assignments = BTreeMap::new();
    let mut bit_histogram: BTreeMap<u8, usize> = BTreeMap::new();
    let mut optimized_error = 0.0f64;
    let mut promoted_candidates: Vec<(f64, PromotedLayerSummary)> = Vec::new();

    for (idx, (layer, f)) in profile.layers.iter().zip(&frontiers).enumerate() {
        let opt = &f[chosen[idx]];
        assignments.insert(layer.name.clone(), opt.bits);
        *bit_histogram.entry(opt.bits).or_insert(0) += 1;
        optimized_error += opt.weighted_error;

        if opt.bits > f[0].bits {
            let err_saved = (f[0].weighted_error - opt.weighted_error).max(0.0);
            let reason = if layer.kurtosis >= 10.0 && layer.activation_rms > 0.0 {
                format!(
                    "heavy outlier tail (kurtosis {:.1}) + high activation sensitivity",
                    layer.kurtosis
                )
            } else if layer.kurtosis >= 10.0 {
                format!("heavy outlier tail (kurtosis {:.1})", layer.kurtosis)
            } else {
                "high activation-weighted error reduction per extra bit".to_string()
            };
            promoted_candidates.push((
                err_saved,
                PromotedLayerSummary {
                    name: layer.name.clone(),
                    bits: opt.bits,
                    effective_bpw: opt.effective_bpw,
                    kurtosis: layer.kurtosis,
                    activation_rms: layer.activation_rms,
                    reason,
                },
            ));
        }
    }

    promoted_candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let promoted_layers: Vec<PromotedLayerSummary> = promoted_candidates
        .into_iter()
        .take(10)
        .map(|(_, item)| item)
        .collect();

    let achieved_bpw = if total_model_params == 0 {
        0.0
    } else {
        (used_bits + kept_bits) / (total_model_params as f64)
    };

    // Compare against the closest uniform bit-width whose total bpw <= achieved_bpw + 0.05.
    let mut uniform_candidates: BTreeMap<u8, (f64, f64)> = BTreeMap::new(); // bits -> (total_bits, total_err)
    for layer in &profile.layers {
        for opt in &layer.options {
            if opt.bits >= min_bits && opt.bits <= max_bits {
                let entry = uniform_candidates.entry(opt.bits).or_insert((0.0, 0.0));
                entry.0 += (layer.elements as f64) * opt.effective_bpw;
                entry.1 += opt.weighted_error;
            }
        }
    }
    let baseline = uniform_candidates
        .into_iter()
        .filter(|(_, (tb, _))| {
            let bpw = (tb + kept_bits) / (total_model_params.max(1) as f64);
            bpw <= target_bpw + 0.05
        })
        .max_by_key(|(b, _)| *b);

    let (baseline_uniform_bits, baseline_uniform_error, error_reduction_pct) = match baseline {
        Some((b, (_, err))) if err > 0.0 => (
            Some(b),
            Some(err),
            Some(((err - optimized_error) / err) * 100.0),
        ),
        Some((b, (_, err))) => (Some(b), Some(err), Some(0.0)),
        None => (None, None, None),
    };

    let min_achievable_bpw = if total_model_params == 0 {
        0.0
    } else {
        let start_bits: f64 = profile
            .layers
            .iter()
            .zip(&frontiers)
            .map(|(l, f)| (l.elements as f64) * f[0].effective_bpw)
            .sum();
        (start_bits + kept_bits) / (total_model_params as f64)
    };
    let hit_floor = target_bpw < min_achievable_bpw - 1e-4;

    Ok(BitAllocationPlan {
        schema: BITMAP_SCHEMA_V1.to_string(),
        model_name: profile.model_name.clone(),
        target_bpw,
        achieved_bpw,
        min_achievable_bpw,
        hit_floor,
        total_model_params,
        eligible_params,
        baseline_uniform_bits,
        baseline_uniform_error,
        optimized_error,
        error_reduction_pct,
        bit_histogram,
        assignments,
        promoted_layers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_profile() -> SensitivityProfile {
        let make_opts = |scale: f64| {
            vec![
                BitOption {
                    bits: 2,
                    effective_bpw: 2.25,
                    weighted_error: 100.0 * scale,
                },
                BitOption {
                    bits: 3,
                    effective_bpw: 3.25,
                    weighted_error: 25.0 * scale,
                },
                BitOption {
                    bits: 4,
                    effective_bpw: 4.25,
                    weighted_error: 6.0 * scale,
                },
                BitOption {
                    bits: 8,
                    effective_bpw: 8.25,
                    weighted_error: 0.2 * scale,
                },
                BitOption {
                    bits: 16,
                    effective_bpw: 16.0,
                    weighted_error: 0.0,
                },
            ]
        };

        SensitivityProfile {
            schema: SENSITIVITY_SCHEMA_V1.to_string(),
            model_name: "toy-mixed".to_string(),
            calibration_tokens: 512,
            group_size: 64,
            total_model_params: 4000,
            kept_params: 0,
            kept_avg_bits: 16.0,
            layers: vec![
                LayerSensitivity {
                    name: "layer.0.sensitive".to_string(),
                    elements: 1000,
                    orig_bits: 16,
                    kurtosis: 25.0,
                    activation_rms: 3.2,
                    options: make_opts(20.0),
                },
                LayerSensitivity {
                    name: "layer.1.medium".to_string(),
                    elements: 1000,
                    orig_bits: 16,
                    kurtosis: 4.0,
                    activation_rms: 1.0,
                    options: make_opts(2.0),
                },
                LayerSensitivity {
                    name: "layer.2.easy_a".to_string(),
                    elements: 1000,
                    orig_bits: 16,
                    kurtosis: 1.2,
                    activation_rms: 0.4,
                    options: make_opts(0.3),
                },
                LayerSensitivity {
                    name: "layer.3.easy_b".to_string(),
                    elements: 1000,
                    orig_bits: 16,
                    kurtosis: 1.0,
                    activation_rms: 0.3,
                    options: make_opts(0.2),
                },
            ],
        }
    }

    #[test]
    fn dp_allocation_promotes_sensitive_layers_and_beats_uniform() {
        let profile = sample_profile();
        let plan = solve_bit_allocation(&profile, 3.25, 2, 16).expect("allocate");
        assert!(plan.achieved_bpw <= 3.25 + 1e-6);
        assert!(
            plan.assignments["layer.0.sensitive"] > plan.assignments["layer.3.easy_b"],
            "sensitive layer must receive more bits than easy layer: {:?}",
            plan.assignments
        );
        let uniform_err = plan.baseline_uniform_error.expect("uniform baseline");
        assert!(
            plan.optimized_error < uniform_err,
            "mixed precision ({}) must beat uniform ({})",
            plan.optimized_error,
            uniform_err
        );
        assert!(plan.error_reduction_pct.unwrap_or(0.0) > 20.0);
        assert_eq!(plan.promoted_layers[0].name, "layer.0.sensitive");
    }

    #[test]
    fn flags_hit_floor_when_target_below_min_bits() {
        let profile = sample_profile();
        let (lo, hi) = bpw_bounds(&profile, 3, 16).expect("bounds");
        assert!(lo > 3.0 && hi >= 16.0 - 1e-6);
        let plan = solve_bit_allocation(&profile, 2.5, 3, 16).expect("clamped");
        assert!(plan.hit_floor);
        assert!((plan.achieved_bpw - plan.min_achievable_bpw).abs() < 1e-6);
    }
}
