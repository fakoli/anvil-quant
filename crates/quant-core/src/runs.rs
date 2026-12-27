//! Named experiment run ledger and path-free `plan_signature` crash-resume guards.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

pub const RUN_SCHEMA_V1: &str = "anvil-quant-run/v1";

#[derive(Debug, Error)]
pub enum RunError {
    #[error("io error at {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("json error at {path}: {source}")]
    Json {
        path: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("run not found: {0}")]
    NotFound(String),
    #[error("invalid run id `{0}` (use letters, digits, '-', '_', '.')")]
    InvalidRunId(String),
    #[error(
        "plan_signature mismatch for run `{run_id}`: expected {expected}, got {actual} (refusing to resume with incompatible parameters)"
    )]
    PlanSignatureMismatch {
        run_id: String,
        expected: String,
        actual: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    Pending,
    Running,
    Failed,
    Done,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanSignatureInput {
    pub method: String,
    pub bits: Option<u8>,
    pub group_size: u32,
    pub target_bpw_milli: Option<u32>,
    pub min_bits: u8,
    pub max_bits: u8,
    pub corpus_digest: Option<String>,
    pub extra_keep: Vec<String>,
}

/// Computes a deterministic, **path-free** SHA-256 signature over quantization parameters.
/// Moving model directories never invalidates resume, while changing bits/method/corpus fails closed.
pub fn compute_plan_signature(input: &PlanSignatureInput) -> String {
    let mut normalized_keep = input.extra_keep.clone();
    normalized_keep.sort();
    normalized_keep.dedup();
    let canonical = serde_json::json!({
        "schema": RUN_SCHEMA_V1,
        "method": input.method.to_ascii_lowercase(),
        "bits": input.bits,
        "group_size": input.group_size,
        "target_bpw_milli": input.target_bpw_milli,
        "min_bits": input.min_bits,
        "max_bits": input.max_bits,
        "corpus_digest": input.corpus_digest,
        "extra_keep": normalized_keep,
    });
    let mut hasher = Sha256::new();
    hasher.update(canonical.to_string().as_bytes());
    hex::encode(hasher.finalize())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunStageRecord {
    pub stage: String,
    pub status: RunStatus,
    pub artifact: Option<PathBuf>,
    pub elapsed_secs: Option<f64>,
    pub note: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunRecord {
    pub schema: String,
    pub run_id: String,
    pub model_name: String,
    pub goal: String,
    pub status: RunStatus,
    pub plan_signature: String,
    pub plan_params: PlanSignatureInput,
    pub created_unix: u64,
    pub updated_unix: u64,
    pub teacher_dir: Option<PathBuf>,
    pub output_dir: Option<PathBuf>,
    pub sensitivity_path: Option<PathBuf>,
    pub eval_report_path: Option<PathBuf>,
    pub exported_path: Option<PathBuf>,
    pub export_target: Option<String>,
    pub effective_bpw: Option<f64>,
    pub grade: Option<String>,
    pub stages: Vec<RunStageRecord>,
    pub scratch_paths: Vec<PathBuf>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

impl RunRecord {
    pub fn new(
        run_id: String,
        model_name: String,
        goal: String,
        plan_params: PlanSignatureInput,
    ) -> Result<Self, RunError> {
        validate_run_id(&run_id)?;
        let now = now_unix();
        let sig = compute_plan_signature(&plan_params);
        Ok(Self {
            schema: RUN_SCHEMA_V1.to_string(),
            run_id,
            model_name,
            goal,
            status: RunStatus::Pending,
            plan_signature: sig,
            plan_params,
            created_unix: now,
            updated_unix: now,
            teacher_dir: None,
            output_dir: None,
            sensitivity_path: None,
            eval_report_path: None,
            exported_path: None,
            export_target: None,
            effective_bpw: None,
            grade: None,
            stages: Vec::new(),
            scratch_paths: Vec::new(),
            metadata: BTreeMap::new(),
        })
    }

    pub fn record_stage(&mut self, stage: RunStageRecord) {
        if let Some(existing) = self.stages.iter_mut().find(|s| s.stage == stage.stage) {
            *existing = stage;
        } else {
            self.stages.push(stage);
        }
        self.updated_unix = now_unix();
    }

    pub fn last_completed_stage(&self) -> Option<&str> {
        self.stages
            .iter()
            .rev()
            .find(|s| s.status == RunStatus::Done)
            .map(|s| s.stage.as_str())
    }
}

pub fn validate_run_id(run_id: &str) -> Result<(), RunError> {
    if run_id.is_empty()
        || run_id.contains("..")
        || !run_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(RunError::InvalidRunId(run_id.to_string()));
    }
    Ok(())
}

pub fn default_runs_dir() -> PathBuf {
    if let Ok(explicit) = std::env::var("ANVIL_QUANT_RUNS_DIR") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("anvil-quant").join("runs");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("anvil-quant")
            .join("runs");
    }
    PathBuf::from(".anvil-quant-runs")
}

pub fn run_file_path(runs_dir: &Path, run_id: &str) -> Result<PathBuf, RunError> {
    validate_run_id(run_id)?;
    Ok(runs_dir.join(run_id).join("run.json"))
}

pub fn save_run(runs_dir: &Path, record: &RunRecord) -> Result<PathBuf, RunError> {
    let path = run_file_path(runs_dir, &record.run_id)?;
    let parent = path.parent().expect("run.json has parent dir");
    fs::create_dir_all(parent).map_err(|source| RunError::Io {
        path: parent.display().to_string(),
        source,
    })?;
    let json = serde_json::to_string_pretty(record).map_err(|source| RunError::Json {
        path: path.display().to_string(),
        source,
    })?;
    let tmp = parent.join("run.json.tmp");
    fs::write(&tmp, json).map_err(|source| RunError::Io {
        path: tmp.display().to_string(),
        source,
    })?;
    fs::rename(&tmp, &path).map_err(|source| RunError::Io {
        path: path.display().to_string(),
        source,
    })?;
    Ok(path)
}

pub fn load_run(runs_dir: &Path, run_id: &str) -> Result<RunRecord, RunError> {
    let path = run_file_path(runs_dir, run_id)?;
    if !path.exists() {
        return Err(RunError::NotFound(run_id.to_string()));
    }
    let raw = fs::read_to_string(&path).map_err(|source| RunError::Io {
        path: path.display().to_string(),
        source,
    })?;
    serde_json::from_str(&raw).map_err(|source| RunError::Json {
        path: path.display().to_string(),
        source,
    })
}

pub fn list_runs(runs_dir: &Path) -> Result<Vec<RunRecord>, RunError> {
    if !runs_dir.exists() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let entries = fs::read_dir(runs_dir).map_err(|source| RunError::Io {
        path: runs_dir.display().to_string(),
        source,
    })?;
    for entry in entries.flatten() {
        let p = entry.path().join("run.json");
        if p.is_file()
            && let Ok(raw) = fs::read_to_string(&p)
                && let Ok(rec) = serde_json::from_str::<RunRecord>(&raw) {
                    out.push(rec);
                }
    }
    out.sort_by(|a, b| b.updated_unix.cmp(&a.updated_unix).then_with(|| a.run_id.cmp(&b.run_id)));
    Ok(out)
}

/// Fail-closed check ensuring resume flags match the recorded `plan_signature`.
pub fn validate_resume_signature(
    record: &RunRecord,
    candidate_params: &PlanSignatureInput,
) -> Result<(), RunError> {
    let actual = compute_plan_signature(candidate_params);
    if actual != record.plan_signature {
        return Err(RunError::PlanSignatureMismatch {
            run_id: record.run_id.clone(),
            expected: record.plan_signature.clone(),
            actual,
        });
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanReceipt {
    pub run_id: String,
    pub removed_paths: Vec<PathBuf>,
    pub kept_work: bool,
}

/// Removes recorded temporary scratch files while always keeping `run.json`, eval receipts,
/// and (when `keep_work` is true) sensitivity/Hessian files for multi-size sweeps.
pub fn clean_run_scratch(
    runs_dir: &Path,
    run_id: &str,
    keep_work: bool,
) -> Result<CleanReceipt, RunError> {
    let mut rec = load_run(runs_dir, run_id)?;
    let mut removed = Vec::new();
    let mut remaining = Vec::new();
    for p in rec.scratch_paths.drain(..) {
        let name = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_receipt = name.contains("report")
            || name.contains("manifest")
            || name.contains("receipt")
            || name == "run.json"
            || name == "sha256sums";
        let is_work = name.contains("sensitivity") || name.contains("hessian") || name.contains("h_out");
        if is_receipt || (keep_work && is_work) {
            remaining.push(p);
            continue;
        }
        if p.exists() {
            let res = if p.is_dir() {
                fs::remove_dir_all(&p)
            } else {
                fs::remove_file(&p)
            };
            res.map_err(|source| RunError::Io {
                path: p.display().to_string(),
                source,
            })?;
            removed.push(p);
        }
    }
    rec.scratch_paths = remaining;
    rec.updated_unix = now_unix();
    save_run(runs_dir, &rec)?;
    Ok(CleanReceipt {
        run_id: rec.run_id,
        removed_paths: removed,
        kept_work: keep_work,
    })
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn sample_params() -> PlanSignatureInput {
        PlanSignatureInput {
            method: "hadamard".to_string(),
            bits: Some(4),
            group_size: 64,
            target_bpw_milli: Some(4250),
            min_bits: 3,
            max_bits: 16,
            corpus_digest: Some("abc123".to_string()),
            extra_keep: vec!["o_proj".to_string(), "down_proj".to_string()],
        }
    }

    #[test]
    fn signature_is_order_independent_and_rejects_changes() {
        let a = sample_params();
        let mut b = sample_params();
        b.extra_keep.reverse();
        assert_eq!(compute_plan_signature(&a), compute_plan_signature(&b));

        let mut c = sample_params();
        c.bits = Some(3);
        assert_ne!(compute_plan_signature(&a), compute_plan_signature(&c));
    }

    #[test]
    fn save_load_resume_and_clean_roundtrip() {
        let tmp = TempDir::new().unwrap();
        let runs_dir = tmp.path().join("runs");
        let mut rec = RunRecord::new(
            "demo-q4".to_string(),
            "SmolLM2-135M".to_string(),
            "fit-vram".to_string(),
            sample_params(),
        )
        .unwrap();
        let scratch = tmp.path().join("tmp-activations.bin");
        let sens = tmp.path().join("sensitivity.json");
        let report = tmp.path().join("eval-report.json");
        fs::write(&scratch, b"scratch").unwrap();
        fs::write(&sens, b"{}").unwrap();
        fs::write(&report, b"{}").unwrap();
        rec.scratch_paths = vec![scratch.clone(), sens.clone(), report.clone()];
        rec.record_stage(RunStageRecord {
            stage: "calibrate".to_string(),
            status: RunStatus::Done,
            artifact: Some(sens.clone()),
            elapsed_secs: Some(1.2),
            note: None,
        });
        save_run(&runs_dir, &rec).unwrap();

        let loaded = load_run(&runs_dir, "demo-q4").unwrap();
        assert_eq!(loaded.last_completed_stage(), Some("calibrate"));
        assert!(validate_resume_signature(&loaded, &sample_params()).is_ok());

        let mut bad = sample_params();
        bad.method = "rtn".to_string();
        assert!(matches!(
            validate_resume_signature(&loaded, &bad),
            Err(RunError::PlanSignatureMismatch { .. })
        ));

        let receipt = clean_run_scratch(&runs_dir, "demo-q4", true).unwrap();
        assert_eq!(receipt.removed_paths, vec![scratch]);
        assert!(sens.exists());
        assert!(report.exists());

        let listed = list_runs(&runs_dir).unwrap();
        assert_eq!(listed.len(), 1);
    }

    #[test]
    fn rejects_traversal_run_id() {
        assert!(matches!(
            validate_run_id("../escape"),
            Err(RunError::InvalidRunId(_))
        ));
    }
}
