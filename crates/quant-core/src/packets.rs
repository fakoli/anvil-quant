//! Hardened cloud job packet generator (`anvil-quant packet create`).
//!
//! Emits `< 5 MB` self-contained dry-run bundles encoding stability invariants
//! for PTQ, QAD/OPD, and speculative drafter training jobs.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

pub const PACKET_SCHEMA_V1: &str = "anvil-quant-cloud-packet/v1";

#[derive(Debug, Error)]
pub enum PacketError {
    #[error("invalid packet profile `{0}` (use: ptq-sub1hr, qad-opd, localspark, solospec)")]
    UnknownProfile(String),
    #[error("budget_usd must be > 0")]
    InvalidBudget,
    #[error("io error at {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CloudPacketManifest {
    pub schema: String,
    pub profile: String,
    pub model_repo: String,
    pub budget_usd: f64,
    pub launch_mode: String,
    pub invariants: Vec<String>,
    pub pinned_upstreams: Vec<String>,
    pub files: Vec<String>,
}

fn profile_invariants(profile: &str) -> Result<(Vec<String>, Vec<String>, &'static str), PacketError> {
    match profile {
        "ptq-sub1hr" => Ok((
            vec![
                "Active-token stratified calibration mix (never row-count sampling)".into(),
                "Parallel clean-teacher activations X_0 -> Y_0 (never sequential X_q)".into(),
                "Pre-encode allocation_qc.json gate (p99/p10 <= 22x, Gini <= 0.42)".into(),
                "eff_rank-adaptive ridge damping + uncoupled H_mid".into(),
                "Standalone HF safetensors output preserving non-expert shards + HF_XET_HIGH_PERFORMANCE=1".into(),
            ],
            vec!["bvt@79cfe4bfc696d9ea0228d05cbf6b9ae25ff1bed7".into()],
            "#!/usr/bin/env bash\nset -euo pipefail\nexport HF_XET_HIGH_PERFORMANCE=1\necho \"[dry-run] Phase 1: 2xTP4 DP clean-teacher activation capture + LayerSensitivityRecorder\"\necho \"[dry-run] Phase 2: 8-GPU BVT v3.3 PAIR8K encode (--quality balanced --scale-iters 1)\"\necho \"[dry-run] Phase 3: pack_hf_bvt_checkpoint.py + SHA256SUMS + Ed25519 sign\"\n",
        )),
        "qad-opd" => Ok((
            vec![
                "_DeterministicSlotTokenSumFn (zero non-deterministic atomicAdd MoE scatter)".into(),
                "Pageable exact-byte host buffers + longest-first microbatching + malloc_trim(0)".into(),
                "Differentiable sparse indexer cap S <= 4096 (prevents 32 GiB H100 OOM)".into(),
                "Frozen s0_dense, norms, and e_score_correction_bias (--aux-bias-gamma 0.0)".into(),
                "Dual spike guards (grad_norm <= 250 && hmse <= 50)".into(),
                "Step-20 save/reload 0.0 parity gate + Step-5a fail-closed discrete flip gate".into(),
            ],
            vec!["bvt@79cfe4bfc696d9ea0228d05cbf6b9ae25ff1bed7".into()],
            "#!/usr/bin/env bash\nset -euo pipefail\nexport HF_XET_HIGH_PERFORMANCE=1\nexport PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\necho \"[dry-run] Wave 1: 8xH100 EP=8 continuous QAD (KL + 0.15*SNTV + 4.0*HMSE)\"\necho \"[dry-run] Gate Step-20: save -> perturb -> reload 0.0 parity check\"\necho \"[dry-run] Gate Step-5a: discrete flip A/B (keep continuous only if unstable)\"\necho \"[dry-run] Wave 2: Student-OPD T=1.0 rollouts (--aux-bias-gamma 0.0)\"\n",
        )),
        "localspark" => Ok((
            vec![
                "GlobalKVTap injected at pre_mtp1_ffn / pre_attn (never post_mtp2)".into(),
                "L36_widen8 score-ranked right-widening to 512 slots".into(),
                "Mode B --mtp-local-window 256 continuation ring buffer".into(),
                "T=1.0 production acceptance + forced mid-block rejection rollback test".into(),
            ],
            vec!["NVlabs/SoloSpec@da016f3991ee90392d6876de5abee8eaa7bd7219".into()],
            "#!/usr/bin/env bash\nset -euo pipefail\necho \"[dry-run] Stage-0 PCA + NoPE Value-Decoder warm-start\"\necho \"[dry-run] Stage-1 98%-TV online distillation + 1x32 MXFP8 QAT\"\necho \"[dry-run] Verify T=1.0 acceptance and recurrent/KV rollback parity\"\n",
        )),
        "solospec" => Ok((
            vec![
                "grouped_sdpa memory optimization (~39 GiB activation savings)".into(),
                "Loss L = 2.7*L_EL + 0.3*L_CE with exact TV acceptance".into(),
                "EOS-inside-block clipping + hybrid Mamba/GDN/Conv mid-block rollback test".into(),
            ],
            vec!["NVlabs/SoloSpec@da016f3991ee90392d6876de5abee8eaa7bd7219".into()],
            "#!/usr/bin/env bash\nset -euo pipefail\necho \"[dry-run] Generate offline greedy continuations + fit SoloSpec LoRA\"\necho \"[dry-run] Run solospec_tools/measure_acceptance.py + rollback test\"\n",
        )),
        _ => Err(PacketError::UnknownProfile(profile.to_string())),
    }
}

pub fn create_cloud_packet(
    profile: &str,
    model_repo: &str,
    budget_usd: f64,
    out_dir: &Path,
) -> Result<(PathBuf, CloudPacketManifest), PacketError> {
    if !(budget_usd.is_finite() && budget_usd > 0.0) {
        return Err(PacketError::InvalidBudget);
    }
    let (invariants, pinned_upstreams, run_sh) = profile_invariants(profile)?;
    fs::create_dir_all(out_dir).map_err(|source| PacketError::Io {
        path: out_dir.display().to_string(),
        source,
    })?;

    let preflight_sh = "#!/usr/bin/env bash\nset -euo pipefail\necho \"Run: anvil-quant preflight --seconds 10\"\necho \"Verify budget cap before manual launch.\"\n";
    let verify_sh = "#!/usr/bin/env bash\nset -euo pipefail\nsha256sum -c SHA256SUMS\necho \"Run: anvil-quant eval --zero-floor --assistant-mask\"\n";

    let files = vec![
        "manifest.json".to_string(),
        "preflight.sh".to_string(),
        "run.sh".to_string(),
        "verify.sh".to_string(),
    ];
    let manifest = CloudPacketManifest {
        schema: PACKET_SCHEMA_V1.to_string(),
        profile: profile.to_string(),
        model_repo: model_repo.to_string(),
        budget_usd,
        launch_mode: "manual_approval_required".to_string(),
        invariants,
        pinned_upstreams,
        files: files.clone(),
    };

    fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap_or_else(|_| "{}".to_string()) + "\n",
    )
    .map_err(|source| PacketError::Io {
        path: out_dir.join("manifest.json").display().to_string(),
        source,
    })?;
    fs::write(out_dir.join("preflight.sh"), preflight_sh).map_err(|source| PacketError::Io {
        path: out_dir.join("preflight.sh").display().to_string(),
        source,
    })?;
    fs::write(out_dir.join("run.sh"), run_sh).map_err(|source| PacketError::Io {
        path: out_dir.join("run.sh").display().to_string(),
        source,
    })?;
    fs::write(out_dir.join("verify.sh"), verify_sh).map_err(|source| PacketError::Io {
        path: out_dir.join("verify.sh").display().to_string(),
        source,
    })?;

    let mut sums = String::new();
    for name in &files {
        let bytes = fs::read(out_dir.join(name)).map_err(|source| PacketError::Io {
            path: out_dir.join(name).display().to_string(),
            source,
        })?;
        sums.push_str(&format!("{}  {name}\n", hex::encode(Sha256::digest(&bytes))));
    }
    fs::write(out_dir.join("SHA256SUMS"), sums).map_err(|source| PacketError::Io {
        path: out_dir.join("SHA256SUMS").display().to_string(),
        source,
    })?;

    Ok((out_dir.to_path_buf(), manifest))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn creates_all_four_hardened_packet_profiles_cleanly() {
        let tmp = TempDir::new().unwrap();
        for profile in ["ptq-sub1hr", "qad-opd", "localspark", "solospec"] {
            let out = tmp.path().join(profile);
            let (_, m) = create_cloud_packet(profile, "example/model", 50.0, &out).unwrap();
            assert_eq!(m.launch_mode, "manual_approval_required");
            assert!(out.join("SHA256SUMS").is_file());
            let raw = fs::read_to_string(out.join("manifest.json")).unwrap();
            assert!(!raw.contains("/home/") && !raw.contains("/data/"));
        }
        assert!(create_cloud_packet("bad", "example/m", 10.0, tmp.path()).is_err());
    }
}
