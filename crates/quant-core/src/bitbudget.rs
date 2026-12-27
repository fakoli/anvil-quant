//! Deterministic VRAM and KV-cache bit-budget estimation.

use serde::{Deserialize, Serialize};
use thiserror::Error;

const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Debug, Error)]
pub enum BudgetError {
    #[error("tp must be >= 1, got {0}")]
    InvalidTp(u32),
    #[error("dcp must be >= 1, got {0}")]
    InvalidDcp(u32),
    #[error("dcp ({dcp}) cannot exceed tp ({tp})")]
    DcpExceedsTp { dcp: u32, tp: u32 },
    #[error("bpw must be positive and finite, got {0}")]
    InvalidBpw(f64),
    #[error("params_b must be positive and finite, got {0}")]
    InvalidParams(f64),
    #[error("vram_gib_per_gpu must be positive and finite, got {0}")]
    InvalidVram(f64),
    #[error("auxiliary sizes and overhead must be non-negative and finite")]
    InvalidAuxiliarySize,
    #[error("insufficient VRAM: {reason}")]
    InsufficientVram { reason: String },
}

/// Inputs for estimating per-GPU weight footprint and usable KV capacity.
///
/// `kv_bytes_per_token` represents the per-token KV cache footprint stored on a
/// single rank when `dcp == 1` (replicated KV, such as MLA latent caches across
/// tensor-parallel ranks). Setting `dcp > 1` (up to `tp`) shards KV entries
/// across `dcp` ranks, multiplying usable token capacity by `dcp`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BudgetRequest {
    pub params_b: f64,
    pub bpw: f64,
    pub mtp_gib: f64,
    pub vision_gib: f64,
    pub tp: u32,
    pub dcp: u32,
    pub vram_gib_per_gpu: f64,
    pub kv_bytes_per_token: u64,
    pub runtime_overhead_gib: f64,
}

/// Result of a VRAM/KV bit-budget calculation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BudgetEstimate {
    pub weights_gib_total: f64,
    pub weights_gib_per_gpu: f64,
    pub kv_headroom_gib_per_gpu: f64,
    pub estimated_kv_tokens: u64,
    pub feasible: bool,
    pub notes: Vec<String>,
}

/// Estimate total weights, per-GPU KV headroom, and effective KV token capacity.
pub fn estimate_budget(req: &BudgetRequest) -> Result<BudgetEstimate, BudgetError> {
    if req.tp == 0 {
        return Err(BudgetError::InvalidTp(req.tp));
    }
    if req.dcp == 0 {
        return Err(BudgetError::InvalidDcp(req.dcp));
    }
    if req.dcp > req.tp {
        return Err(BudgetError::DcpExceedsTp {
            dcp: req.dcp,
            tp: req.tp,
        });
    }
    if !req.bpw.is_finite() || req.bpw <= 0.0 {
        return Err(BudgetError::InvalidBpw(req.bpw));
    }
    if !req.params_b.is_finite() || req.params_b <= 0.0 {
        return Err(BudgetError::InvalidParams(req.params_b));
    }
    if !req.vram_gib_per_gpu.is_finite() || req.vram_gib_per_gpu <= 0.0 {
        return Err(BudgetError::InvalidVram(req.vram_gib_per_gpu));
    }
    for v in [req.mtp_gib, req.vision_gib, req.runtime_overhead_gib] {
        if !v.is_finite() || v < 0.0 {
            return Err(BudgetError::InvalidAuxiliarySize);
        }
    }

    let core_weights_bytes = (req.params_b * 1e9 * req.bpw) / 8.0;
    let core_weights_gib = core_weights_bytes / BYTES_PER_GIB;
    let weights_gib_total = core_weights_gib + req.mtp_gib + req.vision_gib;
    let weights_gib_per_gpu = weights_gib_total / f64::from(req.tp);
    let kv_headroom_gib_per_gpu = req.vram_gib_per_gpu - weights_gib_per_gpu - req.runtime_overhead_gib;

    let mut notes = Vec::new();
    let (feasible, estimated_kv_tokens) = if kv_headroom_gib_per_gpu <= 0.0 {
        notes.push(format!(
            "weights + overhead ({:.2} GiB/GPU) exceed VRAM ({:.2} GiB/GPU)",
            weights_gib_per_gpu + req.runtime_overhead_gib,
            req.vram_gib_per_gpu
        ));
        (false, 0)
    } else if req.kv_bytes_per_token == 0 {
        notes.push("kv_bytes_per_token is 0; token capacity cannot be estimated".to_string());
        (true, 0)
    } else {
        let kv_headroom_bytes_per_gpu = kv_headroom_gib_per_gpu * BYTES_PER_GIB;
        // DCP shards KV entries across `dcp` ranks instead of replicating them,
        // increasing effective capacity by `dcp` relative to `dcp == 1`.
        let effective_tokens =
            (kv_headroom_bytes_per_gpu * f64::from(req.dcp)) / (req.kv_bytes_per_token as f64);
        if req.tp > 1 && req.dcp == 1 {
            notes.push(
                "dcp=1 replicates per-rank KV across TP ranks; raising dcp up to tp multiplies usable KV capacity"
                    .to_string(),
            );
        }
        (true, effective_tokens.floor().max(0.0) as u64)
    };

    Ok(BudgetEstimate {
        weights_gib_total,
        weights_gib_per_gpu,
        kv_headroom_gib_per_gpu,
        estimated_kv_tokens,
        feasible,
        notes,
    })
}

/// Compute the maximum average model bits-per-weight (`bpw`) that fits within
/// `vram_gib_per_gpu` while reserving `target_kv_tokens` and `overhead_gib`.
pub fn target_bpw_for_vram(
    params_b: f64,
    vram_gib_per_gpu: f64,
    target_kv_tokens: u64,
    tp: u32,
    dcp: u32,
    kv_bytes_per_token: u64,
    overhead_gib: f64,
) -> Result<f64, BudgetError> {
    if tp == 0 {
        return Err(BudgetError::InvalidTp(tp));
    }
    if dcp == 0 {
        return Err(BudgetError::InvalidDcp(dcp));
    }
    if dcp > tp {
        return Err(BudgetError::DcpExceedsTp { dcp, tp });
    }
    if !params_b.is_finite() || params_b <= 0.0 {
        return Err(BudgetError::InvalidParams(params_b));
    }
    if !vram_gib_per_gpu.is_finite() || vram_gib_per_gpu <= 0.0 {
        return Err(BudgetError::InvalidVram(vram_gib_per_gpu));
    }
    if !overhead_gib.is_finite() || overhead_gib < 0.0 {
        return Err(BudgetError::InvalidAuxiliarySize);
    }
    let kv_gib_per_gpu =
        ((target_kv_tokens as f64) * (kv_bytes_per_token as f64) / f64::from(dcp)) / BYTES_PER_GIB;
    let avail_weight_gib_per_gpu = vram_gib_per_gpu - overhead_gib - kv_gib_per_gpu;
    if avail_weight_gib_per_gpu <= 0.0 {
        return Err(BudgetError::InsufficientVram {
            reason: format!(
                "overhead ({overhead_gib:.2} GiB) + KV ({kv_gib_per_gpu:.2} GiB) already meet/exceed {vram_gib_per_gpu:.2} GiB/GPU"
            ),
        });
    }
    let avail_weight_bytes_total = avail_weight_gib_per_gpu * f64::from(tp) * BYTES_PER_GIB;
    let bpw = (avail_weight_bytes_total * 8.0) / (params_b * 1e9);
    Ok(bpw.clamp(2.5, 16.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_req() -> BudgetRequest {
        BudgetRequest {
            params_b: 543.6,
            bpw: 2.42,
            mtp_gib: 3.0,
            vision_gib: 1.5,
            tp: 2,
            dcp: 2,
            vram_gib_per_gpu: 95.6,
            kv_bytes_per_token: 2048,
            runtime_overhead_gib: 4.0,
        }
    }

    #[test]
    fn dcp_doubles_usable_kv_tokens_on_tp2() {
        let dcp2 = estimate_budget(&sample_req()).expect("dcp=2 estimate");
        assert!(dcp2.feasible);
        let mut req_dcp1 = sample_req();
        req_dcp1.dcp = 1;
        let dcp1 = estimate_budget(&req_dcp1).expect("dcp=1 estimate");
        assert!(dcp1.feasible);
        assert_eq!(dcp2.weights_gib_total, dcp1.weights_gib_total);
        assert_eq!(dcp2.kv_headroom_gib_per_gpu, dcp1.kv_headroom_gib_per_gpu);
        // Exact doubling (within 1 token from floor).
        assert!((dcp2.estimated_kv_tokens as i128 - (dcp1.estimated_kv_tokens as i128 * 2)).abs() <= 1);
    }

    #[test]
    fn detects_infeasible_vram_budget() {
        let mut req = sample_req();
        req.bpw = 4.0;
        let est = estimate_budget(&req).expect("estimate should succeed with feasible=false");
        assert!(!est.feasible);
        assert_eq!(est.estimated_kv_tokens, 0);
        assert!(est.kv_headroom_gib_per_gpu < 0.0);
        assert!(!est.notes.is_empty());
    }

    #[test]
    fn rejects_invalid_dcp_greater_than_tp() {
        let mut req = sample_req();
        req.tp = 2;
        req.dcp = 4;
        assert!(matches!(
            estimate_budget(&req),
            Err(BudgetError::DcpExceedsTp { dcp: 4, tp: 2 })
        ));
    }

    #[test]
    fn target_bpw_for_vram_produces_feasible_budget() {
        let bpw = target_bpw_for_vram(7.3, 12.0, 32_768, 1, 1, 2048, 2.0)
            .expect("solve bpw for 12 GiB");
        assert!(bpw > 3.0 && bpw < 16.0, "unexpected bpw: {bpw}");
        let est = estimate_budget(&BudgetRequest {
            params_b: 7.3,
            bpw,
            mtp_gib: 0.0,
            vision_gib: 0.0,
            tp: 1,
            dcp: 1,
            vram_gib_per_gpu: 12.0,
            kv_bytes_per_token: 2048,
            runtime_overhead_gib: 2.0,
        })
        .expect("estimate");
        assert!(est.feasible);
        assert!(est.estimated_kv_tokens + 1 >= 32_768);
    }
}
