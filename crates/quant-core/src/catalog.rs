//! Operator config and dual-source model catalog (local archive / NAS + Hugging Face).

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CatalogError {
    #[error("io error at {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("toml parse error at {path}: {message}")]
    TomlRead { path: String, message: String },
    #[error("toml encode error: {0}")]
    TomlWrite(#[from] toml::ser::Error),
}

/// Persistent user-level operator config stored outside Git repositories
/// (default: `$XDG_CONFIG_HOME/anvil-quant/config.toml` or `$HOME/.config/anvil-quant/config.toml`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperatorConfig {
    /// Local directories or mounted NAS archive roots searched before Hugging Face.
    #[serde(default)]
    pub archive_roots: Vec<PathBuf>,
    /// Optional default local NVMe staging directory.
    #[serde(default)]
    pub default_staging_dir: Option<PathBuf>,
    /// Optional directory holding pinned upstream clones (`bvt`, `solospec`).
    #[serde(default)]
    pub deps_dir: Option<PathBuf>,
    /// Optional path to a local `ignition` executable.
    #[serde(default)]
    pub ignition_bin: Option<PathBuf>,
    /// Optional path to a local Basalt checkout.
    #[serde(default)]
    pub basalt_repo: Option<PathBuf>,
    /// Optional default Python interpreter for air-gapped adapter execution.
    #[serde(default)]
    pub default_python: Option<PathBuf>,
    /// Optional default GPU selection (`"auto"` or integer index string such as `"1"`).
    #[serde(default)]
    pub default_gpu_index: Option<String>,
    /// Optional default run ledger directory.
    #[serde(default)]
    pub default_runs_dir: Option<PathBuf>,
    /// Optional default content-addressed store directory (`anvil-quant cache`).
    #[serde(default)]
    pub cas_dir: Option<PathBuf>,
}

fn default_model_format() -> String {
    "safetensors".to_string()
}

/// Metadata for a `.safetensors` or `.basalt` checkpoint discovered inside an archive root.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchivedModel {
    pub repo_id: String,
    pub revision: Option<String>,
    pub path: PathBuf,
    #[serde(default = "default_model_format")]
    pub format: String,
    pub shard_count: usize,
    pub total_bytes: u64,
    pub has_sha256sums: bool,
}

/// Resolution result for a model specifier passed by the operator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum ModelSourceResolution {
    LocalDir { path: PathBuf },
    ArchiveHit { model: ArchivedModel },
    HuggingFace { repo_id: String, revision: Option<String> },
}

/// Determine the operator config file path using env overrides or XDG/HOME defaults.
pub fn default_config_path() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("ANVIL_QUANT_CONFIG") {
        let p = explicit.trim();
        if !p.is_empty() {
            return Some(PathBuf::from(p));
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        let p = xdg.trim();
        if !p.is_empty() {
            return Some(PathBuf::from(p).join("anvil-quant/config.toml"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = home.trim();
        if !p.is_empty() {
            return Some(PathBuf::from(p).join(".config/anvil-quant/config.toml"));
        }
    }
    #[cfg(windows)]
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let p = profile.trim();
        if !p.is_empty() {
            return Some(PathBuf::from(p).join(".config/anvil-quant/config.toml"));
        }
    }
    None
}

/// Load operator config from `path` (or default path), returning empty defaults if absent.
/// Also merges any entries from `ANVIL_QUANT_ARCHIVE_DIRS` (path-list separator delimited).
pub fn load_operator_config() -> Result<OperatorConfig, CatalogError> {
    let mut cfg = if let Some(path) = default_config_path() {
        load_operator_config_from(&path)?
    } else {
        OperatorConfig::default()
    };
    if let Ok(extra) = std::env::var("ANVIL_QUANT_ARCHIVE_DIRS") {
        for p in std::env::split_paths(&extra) {
            if !p.as_os_str().is_empty() && !cfg.archive_roots.contains(&p) {
                cfg.archive_roots.push(p);
            }
        }
    }
    Ok(cfg)
}

/// Load operator config from an explicit TOML file (defaults if missing).
pub fn load_operator_config_from(path: &Path) -> Result<OperatorConfig, CatalogError> {
    if !path.is_file() {
        return Ok(OperatorConfig::default());
    }
    let raw = fs::read_to_string(path).map_err(|source| CatalogError::Io {
        path: path.display().to_string(),
        source,
    })?;
    toml::from_str(&raw).map_err(|err| CatalogError::TomlRead {
        path: path.display().to_string(),
        message: err.to_string(),
    })
}

/// Write operator config TOML to `path`, creating parent directories as needed.
pub fn save_operator_config(cfg: &OperatorConfig, path: &Path) -> Result<(), CatalogError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| CatalogError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }
    let rendered = toml::to_string_pretty(cfg)?;
    fs::write(path, rendered).map_err(|source| CatalogError::Io {
        path: path.display().to_string(),
        source,
    })?;
    Ok(())
}

fn inspect_model_dir(dir: &Path) -> Option<(&'static str, usize, u64, bool)> {
    let entries = fs::read_dir(dir).ok()?;
    let mut st_count = 0usize;
    let mut st_bytes = 0u64;
    let mut basalt_count = 0usize;
    let mut basalt_bytes = 0u64;
    let mut has_sha256sums = false;
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if name_str == "SHA256SUMS" {
            has_sha256sums = true;
            continue;
        }
        if name_str.starts_with('.') || !path.is_file() {
            continue;
        }
        match path.extension().and_then(|e| e.to_str()) {
            Some("safetensors") => {
                st_count += 1;
                st_bytes = st_bytes.saturating_add(entry.metadata().map(|m| m.len()).unwrap_or(0));
            }
            Some("basalt") => {
                basalt_count += 1;
                basalt_bytes =
                    basalt_bytes.saturating_add(entry.metadata().map(|m| m.len()).unwrap_or(0));
            }
            _ => {}
        }
    }
    if st_count > 0 {
        Some(("safetensors", st_count, st_bytes, has_sha256sums))
    } else if basalt_count > 0 {
        Some(("basalt", basalt_count, basalt_bytes, has_sha256sums))
    } else {
        None
    }
}

fn is_skippable_dir_name(name: &str) -> bool {
    name.starts_with('.') || name.starts_with('_')
}

/// Discover archived `.safetensors` checkpoints inside `roots`.
///
/// Supports both:
/// - Hugging Face archive layout: `<root>/<org>/<repo>/<rev>`
/// - Flat model directory layout: `<root>/<model-name>`
pub fn discover_archived_models(roots: &[PathBuf]) -> Vec<ArchivedModel> {
    let mut found = Vec::new();
    for root in roots {
        let Ok(top_entries) = fs::read_dir(root) else {
            continue;
        };
        for top in top_entries.flatten() {
            let top_path = top.path();
            if !top_path.is_dir() {
                continue;
            }
            let Some(top_name) = top.file_name().to_str().map(str::to_string) else {
                continue;
            };
            if is_skippable_dir_name(&top_name) {
                continue;
            }
            // Case 1: flat directory containing safetensors or basalt directly.
            if let Some((format, shard_count, total_bytes, has_sha256sums)) =
                inspect_model_dir(&top_path)
            {
                found.push(ArchivedModel {
                    repo_id: top_name,
                    revision: None,
                    path: top_path,
                    format: format.to_string(),
                    shard_count,
                    total_bytes,
                    has_sha256sums,
                });
                continue;
            }
            // Case 2: <org>/<repo>/<rev> Hugging Face snapshot layout.
            let Ok(repo_entries) = fs::read_dir(&top_path) else {
                continue;
            };
            for repo in repo_entries.flatten() {
                let repo_path = repo.path();
                if !repo_path.is_dir() {
                    continue;
                }
                let Some(repo_name) = repo.file_name().to_str().map(str::to_string) else {
                    continue;
                };
                if is_skippable_dir_name(&repo_name) {
                    continue;
                }
                let repo_id = format!("{top_name}/{repo_name}");
                // Direct <org>/<repo> checkpoint without revision subdir.
                if let Some((format, shard_count, total_bytes, has_sha256sums)) =
                    inspect_model_dir(&repo_path)
                {
                    found.push(ArchivedModel {
                        repo_id,
                        revision: None,
                        path: repo_path,
                        format: format.to_string(),
                        shard_count,
                        total_bytes,
                        has_sha256sums,
                    });
                    continue;
                }
                // Standard <org>/<repo>/<rev>.
                let Ok(rev_entries) = fs::read_dir(&repo_path) else {
                    continue;
                };
                for rev in rev_entries.flatten() {
                    let rev_path = rev.path();
                    if !rev_path.is_dir() {
                        continue;
                    }
                    let Some(rev_name) = rev.file_name().to_str().map(str::to_string) else {
                        continue;
                    };
                    if is_skippable_dir_name(&rev_name) {
                        continue;
                    }
                    if let Some((format, shard_count, total_bytes, has_sha256sums)) =
                        inspect_model_dir(&rev_path)
                    {
                        found.push(ArchivedModel {
                            repo_id: repo_id.clone(),
                            revision: Some(rev_name),
                            path: rev_path,
                            format: format.to_string(),
                            shard_count,
                            total_bytes,
                            has_sha256sums,
                        });
                    }
                }
            }
        }
    }
    found.sort_by(|a, b| {
        a.repo_id
            .cmp(&b.repo_id)
            .then_with(|| a.revision.cmp(&b.revision))
            .then_with(|| a.path.cmp(&b.path))
    });
    found
}

/// Split an optional `@revision` suffix from a repo specifier (`org/repo@rev`).
pub fn split_repo_spec(spec: &str) -> (String, Option<String>) {
    if let Some((repo, rev)) = spec.split_once('@') {
        let rev_trim = rev.trim();
        let rev_opt = if rev_trim.is_empty() {
            None
        } else {
            Some(rev_trim.to_string())
        };
        (repo.trim().to_string(), rev_opt)
    } else {
        (spec.trim().to_string(), None)
    }
}

/// Resolve a model specifier checking local path first, then configured archive roots,
/// and falling back to Hugging Face repo download.
pub fn resolve_model_source(spec: &str, archive_roots: &[PathBuf]) -> ModelSourceResolution {
    let local = Path::new(spec);
    if local.is_dir() {
        return ModelSourceResolution::LocalDir {
            path: local.to_path_buf(),
        };
    }

    let (repo_id, revision) = split_repo_spec(spec);
    let repo_lower = repo_id.to_ascii_lowercase();
    let rev_lower = revision.as_deref().map(str::to_ascii_lowercase);

    let candidates: Vec<ArchivedModel> = discover_archived_models(archive_roots)
        .into_iter()
        .filter(|m| m.repo_id.to_ascii_lowercase() == repo_lower)
        .filter(|m| match (&rev_lower, &m.revision) {
            (None, _) => true,
            (Some(want), Some(have)) => have.to_ascii_lowercase().starts_with(want),
            (Some(_), None) => false,
        })
        .collect();

    if let Some(best) = candidates.into_iter().last() {
        return ModelSourceResolution::ArchiveHit { model: best };
    }

    ModelSourceResolution::HuggingFace { repo_id, revision }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saves_and_loads_operator_config_roundtrip() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let cfg_path = tmp.path().join("anvil-quant/config.toml");
        let cfg = OperatorConfig {
            archive_roots: vec![PathBuf::from("/mnt/archive-a"), PathBuf::from("/mnt/archive-b")],
            default_staging_dir: Some(PathBuf::from("/var/cache/anvil-quant")),
            deps_dir: Some(PathBuf::from("/var/cache/anvil-quant-deps")),
            ignition_bin: Some(PathBuf::from("/usr/local/bin/ignition")),
            basalt_repo: Some(PathBuf::from("/opt/basalt")),
            default_python: Some(PathBuf::from("/opt/venv/bin/python3")),
            default_gpu_index: Some("auto".to_string()),
            default_runs_dir: Some(PathBuf::from("/var/lib/anvil-quant/runs")),
            cas_dir: Some(PathBuf::from("/var/cache/anvil-quant/cas")),
        };
        save_operator_config(&cfg, &cfg_path).expect("save");
        let loaded = load_operator_config_from(&cfg_path).expect("load");
        assert_eq!(loaded, cfg);
    }

    #[test]
    fn discovers_hf_and_flat_layouts_and_prefers_archive_over_hf() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path().join("archive");

        // HF nested layout: org/repo/rev
        let hf_dir = root.join("example-org/tiny-7b/abc12345");
        fs::create_dir_all(&hf_dir).expect("mkdir hf");
        fs::write(hf_dir.join("model.safetensors"), b"123456").expect("write shard");
        fs::write(hf_dir.join("SHA256SUMS"), "").expect("write sums");

        // Flat layout: root/my-local-model
        let flat_dir = root.join("my-local-model");
        fs::create_dir_all(&flat_dir).expect("mkdir flat");
        fs::write(flat_dir.join("model-00001-of-00001.safetensors"), b"abcd").expect("write flat");

        // Hidden / _recovery dirs must be ignored
        let hidden = root.join("_recovery/ignored-model");
        fs::create_dir_all(&hidden).expect("mkdir hidden");
        fs::write(hidden.join("model.safetensors"), b"ignored").expect("write hidden");

        let models = discover_archived_models(std::slice::from_ref(&root));
        assert_eq!(models.len(), 2);

        let hit = resolve_model_source("example-org/tiny-7b@abc12", std::slice::from_ref(&root));
        match hit {
            ModelSourceResolution::ArchiveHit { model } => {
                assert_eq!(model.repo_id, "example-org/tiny-7b");
                assert_eq!(model.revision.as_deref(), Some("abc12345"));
                assert!(model.has_sha256sums);
                assert_eq!(model.total_bytes, 6);
            }
            other => panic!("expected ArchiveHit, got {other:?}"),
        }

        let miss = resolve_model_source("other-org/missing-model", &[root]);
        assert!(matches!(miss, ModelSourceResolution::HuggingFace { .. }));
    }

    #[test]
    fn discovers_basalt_archived_models() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path().join("archive");
        let basalt_dir = root.join("example-org/sample-basalt/deadbeef");
        fs::create_dir_all(&basalt_dir).expect("mkdir basalt");
        fs::write(basalt_dir.join("model.basalt"), b"BASALTMF").expect("write basalt");

        let models = discover_archived_models(&[root]);
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].repo_id, "example-org/sample-basalt");
        assert_eq!(models[0].format, "basalt");
        assert_eq!(models[0].shard_count, 1);
        assert_eq!(models[0].total_bytes, 8);
    }
}
