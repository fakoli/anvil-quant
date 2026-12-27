//! SHA-256 deduplicated hardlink/copy staging planner and executor.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StagingError {
    #[error("io error at {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid SHA256SUMS line {line_no}: {reason}")]
    MalformedLine { line_no: usize, reason: String },
    #[error("unsafe relative path in SHA256SUMS: {0}")]
    UnsafePath(String),
    #[error("missing SHA256SUMS file at {0}")]
    MissingManifest(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sha256Entry {
    pub digest: String,
    pub rel_path: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum StageAction {
    Hardlink {
        existing_source: PathBuf,
        rel_path: String,
        digest: String,
    },
    Copy {
        source: PathBuf,
        rel_path: String,
        digest: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagePlan {
    pub actions: Vec<StageAction>,
    pub hardlinked_files: usize,
    pub copied_files: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageReceipt {
    pub target_dir: PathBuf,
    pub hardlinked_files: usize,
    pub copied_files: usize,
    pub total_files: usize,
}

/// Validate that a manifest path is relative and contains no traversal (`..`).
fn validate_rel_path(rel: &str) -> Result<(), StagingError> {
    if rel.is_empty() {
        return Err(StagingError::UnsafePath(rel.to_string()));
    }
    let path = Path::new(rel);
    if path.is_absolute() {
        return Err(StagingError::UnsafePath(rel.to_string()));
    }
    for comp in path.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(StagingError::UnsafePath(rel.to_string()));
            }
        }
    }
    Ok(())
}

/// Parse standard `sha256sum` formatted text (`<64-hex>  <relative-path>`).
pub fn parse_sha256sums(content: &str) -> Result<Vec<Sha256Entry>, StagingError> {
    let mut entries = Vec::new();
    for (idx, raw_line) in content.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(2, |c: char| c.is_ascii_whitespace());
        let digest = parts
            .next()
            .ok_or_else(|| StagingError::MalformedLine {
                line_no: idx + 1,
                reason: "missing digest".to_string(),
            })?
            .to_ascii_lowercase();
        let rest = parts.next().ok_or_else(|| StagingError::MalformedLine {
            line_no: idx + 1,
            reason: "missing file path".to_string(),
        })?;
        // Strip leading spaces and optional binary-mode '*' marker.
        let rel_path = rest.trim_start().strip_prefix('*').unwrap_or(rest.trim_start());
        if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(StagingError::MalformedLine {
                line_no: idx + 1,
                reason: "digest must be 64 hexadecimal characters".to_string(),
            });
        }
        validate_rel_path(rel_path)?;
        entries.push(Sha256Entry {
            digest,
            rel_path: rel_path.to_string(),
        });
    }
    Ok(entries)
}

/// Index existing staged roots by reading each root's `SHA256SUMS` manifest.
pub fn index_sha256_roots(roots: &[PathBuf]) -> Result<HashMap<String, PathBuf>, StagingError> {
    let mut index = HashMap::new();
    for root in roots {
        let manifest_path = root.join("SHA256SUMS");
        if !manifest_path.is_file() {
            continue;
        }
        let content = fs::read_to_string(&manifest_path).map_err(|source| StagingError::Io {
            path: manifest_path.display().to_string(),
            source,
        })?;
        for entry in parse_sha256sums(&content)? {
            let candidate = root.join(&entry.rel_path);
            if candidate.is_file() {
                index.entry(entry.digest).or_insert(candidate);
            }
        }
    }
    Ok(index)
}

/// Build a deduplicated staging plan for `source_dir` against `index_roots`.
pub fn plan_dedup_stage(source_dir: &Path, index_roots: &[PathBuf]) -> Result<StagePlan, StagingError> {
    let manifest_path = source_dir.join("SHA256SUMS");
    if !manifest_path.is_file() {
        return Err(StagingError::MissingManifest(manifest_path.display().to_string()));
    }
    let content = fs::read_to_string(&manifest_path).map_err(|source| StagingError::Io {
        path: manifest_path.display().to_string(),
        source,
    })?;
    let entries = parse_sha256sums(&content)?;
    let existing = index_sha256_roots(index_roots)?;
    build_stage_plan_from_entries(source_dir, entries, &existing)
}

/// Build a deduplicated staging plan, optionally hashing `--source` **in memory**
/// without modifying the source directory when `SHA256SUMS` is missing.
pub fn plan_dedup_stage_with_options(
    source_dir: &Path,
    index_roots: &[PathBuf],
    auto_hash: bool,
) -> Result<StagePlan, StagingError> {
    let manifest_path = source_dir.join("SHA256SUMS");
    if manifest_path.is_file() || !auto_hash {
        return plan_dedup_stage(source_dir, index_roots);
    }
    let mut rels = Vec::new();
    collect_non_hidden_files(source_dir, source_dir, &mut rels)?;
    rels.sort();
    let mut buf = vec![0u8; 1024 * 1024];
    let mut entries = Vec::with_capacity(rels.len());
    for rel in &rels {
        let full = source_dir.join(rel);
        let mut f = File::open(&full).map_err(|source| StagingError::Io {
            path: full.display().to_string(),
            source,
        })?;
        let mut hasher = Sha256::new();
        loop {
            let n = f.read(&mut buf).map_err(|source| StagingError::Io {
                path: full.display().to_string(),
                source,
            })?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        validate_rel_path(&rel_str)?;
        entries.push(Sha256Entry {
            digest: hex::encode(hasher.finalize()),
            rel_path: rel_str,
        });
    }
    let existing = index_sha256_roots(index_roots)?;
    build_stage_plan_from_entries(source_dir, entries, &existing)
}

fn build_stage_plan_from_entries(
    source_dir: &Path,
    entries: Vec<Sha256Entry>,
    existing: &HashMap<String, PathBuf>,
) -> Result<StagePlan, StagingError> {
    let mut actions = Vec::with_capacity(entries.len());
    let mut hardlinked_files = 0usize;
    let mut copied_files = 0usize;

    for entry in entries {
        if let Some(existing_source) = existing.get(&entry.digest) {
            hardlinked_files += 1;
            actions.push(StageAction::Hardlink {
                existing_source: existing_source.clone(),
                rel_path: entry.rel_path,
                digest: entry.digest,
            });
        } else {
            copied_files += 1;
            actions.push(StageAction::Copy {
                source: source_dir.join(&entry.rel_path),
                rel_path: entry.rel_path,
                digest: entry.digest,
            });
        }
    }

    Ok(StagePlan {
        actions,
        hardlinked_files,
        copied_files,
    })
}

/// Execute a staging plan into `target_dir` using hardlinks for matches and copies otherwise.
pub fn execute_stage_plan(plan: &StagePlan, target_dir: &Path) -> Result<StageReceipt, StagingError> {
    fs::create_dir_all(target_dir).map_err(|source| StagingError::Io {
        path: target_dir.display().to_string(),
        source,
    })?;

    let mut hardlinked_files = 0usize;
    let mut copied_files = 0usize;

    for action in &plan.actions {
        match action {
            StageAction::Hardlink {
                existing_source,
                rel_path,
                ..
            } => {
                validate_rel_path(rel_path)?;
                let dst = target_dir.join(rel_path);
                if let Some(parent) = dst.parent() {
                    fs::create_dir_all(parent).map_err(|source| StagingError::Io {
                        path: parent.display().to_string(),
                        source,
                    })?;
                }
                fs::hard_link(existing_source, &dst).map_err(|source| StagingError::Io {
                    path: dst.display().to_string(),
                    source,
                })?;
                hardlinked_files += 1;
            }
            StageAction::Copy {
                source, rel_path, ..
            } => {
                validate_rel_path(rel_path)?;
                let dst = target_dir.join(rel_path);
                if let Some(parent) = dst.parent() {
                    fs::create_dir_all(parent).map_err(|source| StagingError::Io {
                        path: parent.display().to_string(),
                        source,
                    })?;
                }
                fs::copy(source, &dst).map_err(|err| StagingError::Io {
                    path: dst.display().to_string(),
                    source: err,
                })?;
                // Ensure copied files from restrictive SMB/NAS ACLs remain world-readable.
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let perms = fs::Permissions::from_mode(0o644);
                    fs::set_permissions(&dst, perms).map_err(|err| StagingError::Io {
                        path: dst.display().to_string(),
                        source: err,
                    })?;
                }
                copied_files += 1;
            }
        }
    }

    // Write SHA256SUMS into target_dir if missing so the staged directory is immediately
    // self-verifiable and reusable as an `--index` root for subsequent stages.
    let sums_path = target_dir.join("SHA256SUMS");
    if !sums_path.exists() {
        let mut lines = Vec::with_capacity(plan.actions.len());
        for action in &plan.actions {
            let (digest, rel_path) = match action {
                StageAction::Hardlink {
                    digest, rel_path, ..
                }
                | StageAction::Copy {
                    digest, rel_path, ..
                } => (digest, rel_path),
            };
            lines.push(format!("{digest}  {rel_path}"));
        }
        lines.sort();
        let content = if lines.is_empty() {
            String::new()
        } else {
            format!("{}\n", lines.join("\n"))
        };
        fs::write(&sums_path, content).map_err(|source| StagingError::Io {
            path: sums_path.display().to_string(),
            source,
        })?;
    }

    Ok(StageReceipt {
        target_dir: target_dir.to_path_buf(),
        hardlinked_files,
        copied_files,
        total_files: hardlinked_files + copied_files,
    })
}

fn collect_non_hidden_files(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), StagingError> {
    let entries = fs::read_dir(dir).map_err(|source| StagingError::Io {
        path: dir.display().to_string(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| StagingError::Io {
            path: dir.display().to_string(),
            source,
        })?;
        let name = entry.file_name();
        if let Some(s) = name.to_str()
            && (s.starts_with('.') || s == "SHA256SUMS")
        {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            collect_non_hidden_files(root, &path, out)?;
        } else if path.is_file()
            && let Ok(rel) = path.strip_prefix(root)
        {
            out.push(rel.to_path_buf());
        }
    }
    Ok(())
}

/// Generate a sorted `SHA256SUMS` manifest for every non-hidden file under `dir`.
pub fn generate_sha256sums(dir: &Path) -> Result<usize, StagingError> {
    let mut rels = Vec::new();
    collect_non_hidden_files(dir, dir, &mut rels)?;
    rels.sort();

    let mut manifest = String::new();
    let mut buf = vec![0u8; 1024 * 1024];
    for rel in &rels {
        let full = dir.join(rel);
        let mut f = File::open(&full).map_err(|source| StagingError::Io {
            path: full.display().to_string(),
            source,
        })?;
        let mut hasher = Sha256::new();
        loop {
            let n = f.read(&mut buf).map_err(|source| StagingError::Io {
                path: full.display().to_string(),
                source,
            })?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        let rel_slash = rel.to_string_lossy().replace('\\', "/");
        manifest.push_str(&format!("{}  {rel_slash}\n", hex::encode(hasher.finalize())));
    }

    let sums_path = dir.join("SHA256SUMS");
    fs::write(&sums_path, manifest).map_err(|source| StagingError::Io {
        path: sums_path.display().to_string(),
        source,
    })?;
    Ok(rels.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIGEST_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const DIGEST_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    #[test]
    fn rejects_path_traversal_and_absolute_paths() {
        let bad_parent = format!("{DIGEST_A}  ../escape.bin\n");
        assert!(matches!(
            parse_sha256sums(&bad_parent),
            Err(StagingError::UnsafePath(_))
        ));

        let bad_abs = format!("{DIGEST_A}  /etc/passwd\n");
        assert!(matches!(
            parse_sha256sums(&bad_abs),
            Err(StagingError::UnsafePath(_))
        ));
    }

    #[test]
    fn plans_and_executes_hardlink_and_copy() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let existing = tmp.path().join("existing");
        let source = tmp.path().join("source");
        let target = tmp.path().join("target");
        fs::create_dir_all(&existing).expect("mkdir existing");
        fs::create_dir_all(&source).expect("mkdir source");

        fs::write(existing.join("shared.bin"), b"shared-bytes").expect("write existing shared");
        fs::write(existing.join("SHA256SUMS"), format!("{DIGEST_A}  shared.bin\n"))
            .expect("write existing manifest");

        fs::write(source.join("shared.bin"), b"shared-bytes").expect("write source shared");
        fs::write(source.join("unique.bin"), b"unique-bytes").expect("write source unique");
        fs::write(
            source.join("SHA256SUMS"),
            format!("{DIGEST_A}  shared.bin\n{DIGEST_B} *unique.bin\n"),
        )
        .expect("write source manifest");

        let plan = plan_dedup_stage(&source, &[existing]).expect("plan");
        assert_eq!(plan.hardlinked_files, 1);
        assert_eq!(plan.copied_files, 1);

        let receipt = execute_stage_plan(&plan, &target).expect("execute");
        assert_eq!(receipt.hardlinked_files, 1);
        assert_eq!(receipt.copied_files, 1);
        assert_eq!(receipt.total_files, 2);
        assert_eq!(
            fs::read(target.join("shared.bin")).expect("read shared"),
            b"shared-bytes"
        );
        assert_eq!(
            fs::read(target.join("unique.bin")).expect("read unique"),
            b"unique-bytes"
        );
        let staged_sums =
            fs::read_to_string(target.join("SHA256SUMS")).expect("read staged SHA256SUMS");
        assert!(staged_sums.contains(&format!("{DIGEST_A}  shared.bin")));
        assert!(staged_sums.contains(&format!("{DIGEST_B}  unique.bin")));
    }

    #[test]
    fn generates_sha256sums_and_stages_manifestless_dir() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let src = tmp.path().join("src");
        let dst = tmp.path().join("dst");
        fs::create_dir_all(src.join(".cache")).expect("mkdir .cache");
        fs::write(src.join(".cache/skip.bin"), b"ignored").expect("write skip");
        fs::write(src.join("config.json"), b"{}").expect("write cfg");
        fs::write(src.join("model.safetensors"), b"weights").expect("write weights");

        let count = generate_sha256sums(&src).expect("generate sums");
        assert_eq!(count, 2);
        let plan = plan_dedup_stage(&src, &[]).expect("plan");
        assert_eq!(plan.copied_files, 2);
        let receipt = execute_stage_plan(&plan, &dst).expect("execute");
        assert_eq!(receipt.total_files, 2);
        assert!(dst.join("SHA256SUMS").is_file());
        assert!(!dst.join(".cache").exists());
    }
}
