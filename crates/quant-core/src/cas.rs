//! Offline SHA-256 Content-Addressed Store (`anvil-quant cache`).
//!
//! Stores immutable file blobs under `blobs/sha256/<prefix>/<hash>` using zero-copy
//! hardlinks when on the same filesystem (atomic copy otherwise) and named JSON
//! manifests under `refs/<name>.json`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

pub const CAS_SCHEMA_V1: &str = "anvil-quant-cas/v1";

#[derive(Debug, Error)]
pub enum CasError {
    #[error("io error at {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: io::Error,
    },
    #[error("json error at {path}: {source}")]
    Json {
        path: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("invalid CAS ref name `{0}` (use letters, digits, '-', '_', '.')")]
    InvalidRefName(String),
    #[error("CAS ref not found: {0}")]
    RefNotFound(String),
    #[error("unsafe relative path in manifest: {0}")]
    UnsafePath(String),
    #[error("source directory does not exist: {0}")]
    SourceNotFound(String),
    #[error("blob integrity mismatch for `{rel_path}`: expected {expected}, got {actual}")]
    DigestMismatch {
        rel_path: String,
        expected: String,
        actual: String,
    },
    #[error("missing blob `{hash}` referenced by `{ref_name}` ({rel_path})")]
    MissingBlob {
        ref_name: String,
        rel_path: String,
        hash: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CasBlobEntry {
    pub rel_path: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CasRefManifest {
    pub schema: String,
    pub name: String,
    pub created_unix: u64,
    pub total_bytes: u64,
    pub files: Vec<CasBlobEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CasPutReceipt {
    pub name: String,
    pub manifest_path: PathBuf,
    pub file_count: usize,
    pub new_blobs: usize,
    pub dedup_blobs: usize,
    pub new_bytes: u64,
    pub dedup_bytes: u64,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CasGetReceipt {
    pub name: String,
    pub dest_dir: PathBuf,
    pub files_materialized: usize,
    pub hardlinked: usize,
    pub copied: usize,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CasVerifyReceipt {
    pub name: String,
    pub verified_files: usize,
    pub verified_bytes: u64,
    pub ok: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CasPruneReceipt {
    pub removed_blobs: usize,
    pub reclaimed_bytes: u64,
    pub kept_blobs: usize,
}

pub struct CasStore;

impl CasStore {
    pub fn default_cas_dir() -> PathBuf {
        if let Ok(explicit) = std::env::var("ANVIL_QUANT_CAS_DIR") {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
        if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
            let trimmed = xdg.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join("anvil-quant").join("cas");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join(".cache")
                .join("anvil-quant")
                .join("cas");
        }
        PathBuf::from(".anvil-quant-cas")
    }

    pub fn put_dir(cas_dir: &Path, name: &str, src_dir: &Path) -> Result<CasPutReceipt, CasError> {
        validate_ref_name(name)?;
        if !src_dir.is_dir() {
            return Err(CasError::SourceNotFound(src_dir.display().to_string()));
        }
        let mut rel_files = Vec::new();
        collect_files_sorted(src_dir, src_dir, &mut rel_files)?;

        let mut entries = Vec::with_capacity(rel_files.len());
        let mut new_blobs = 0usize;
        let mut dedup_blobs = 0usize;
        let mut new_bytes = 0u64;
        let mut dedup_bytes = 0u64;
        let mut total_bytes = 0u64;

        for rel in rel_files {
            let src_file = src_dir.join(&rel);
            let rel_str = rel_to_unix(&rel)?;
            let (digest, size) = sha256_file(&src_file)?;
            let blob_path = blob_path_for(cas_dir, &digest);
            if blob_path.is_file() {
                dedup_blobs += 1;
                dedup_bytes += size;
            } else {
                store_blob(&src_file, &blob_path)?;
                new_blobs += 1;
                new_bytes += size;
            }
            total_bytes += size;
            entries.push(CasBlobEntry {
                rel_path: rel_str,
                sha256: digest,
                bytes: size,
            });
        }

        let refs_dir = cas_dir.join("refs");
        fs::create_dir_all(&refs_dir).map_err(|source| CasError::Io {
            path: refs_dir.display().to_string(),
            source,
        })?;
        let manifest_path = refs_dir.join(format!("{name}.json"));
        let manifest = CasRefManifest {
            schema: CAS_SCHEMA_V1.to_string(),
            name: name.to_string(),
            created_unix: now_unix(),
            total_bytes,
            files: entries,
        };
        let encoded = serde_json::to_string_pretty(&manifest).map_err(|source| CasError::Json {
            path: manifest_path.display().to_string(),
            source,
        })?;
        let tmp = refs_dir.join(format!("{name}.json.tmp"));
        fs::write(&tmp, encoded).map_err(|source| CasError::Io {
            path: tmp.display().to_string(),
            source,
        })?;
        fs::rename(&tmp, &manifest_path).map_err(|source| CasError::Io {
            path: manifest_path.display().to_string(),
            source,
        })?;

        Ok(CasPutReceipt {
            name: name.to_string(),
            manifest_path,
            file_count: manifest.files.len(),
            new_blobs,
            dedup_blobs,
            new_bytes,
            dedup_bytes,
            total_bytes,
        })
    }

    pub fn load_manifest(cas_dir: &Path, name: &str) -> Result<CasRefManifest, CasError> {
        validate_ref_name(name)?;
        let path = cas_dir.join("refs").join(format!("{name}.json"));
        if !path.is_file() {
            return Err(CasError::RefNotFound(name.to_string()));
        }
        let raw = fs::read_to_string(&path).map_err(|source| CasError::Io {
            path: path.display().to_string(),
            source,
        })?;
        serde_json::from_str(&raw).map_err(|source| CasError::Json {
            path: path.display().to_string(),
            source,
        })
    }

    pub fn list_refs(cas_dir: &Path) -> Result<Vec<CasRefManifest>, CasError> {
        let refs_dir = cas_dir.join("refs");
        if !refs_dir.is_dir() {
            return Ok(Vec::new());
        }
        let mut by_name: BTreeMap<String, CasRefManifest> = BTreeMap::new();
        for entry in fs::read_dir(&refs_dir).map_err(|source| CasError::Io {
            path: refs_dir.display().to_string(),
            source,
        })? {
            let entry = entry.map_err(|source| CasError::Io {
                path: refs_dir.display().to_string(),
                source,
            })?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let raw = fs::read_to_string(&path).map_err(|source| CasError::Io {
                path: path.display().to_string(),
                source,
            })?;
            let manifest: CasRefManifest =
                serde_json::from_str(&raw).map_err(|source| CasError::Json {
                    path: path.display().to_string(),
                    source,
                })?;
            by_name.insert(manifest.name.clone(), manifest);
        }
        Ok(by_name.into_values().collect())
    }

    pub fn verify_ref(cas_dir: &Path, name: &str) -> Result<CasVerifyReceipt, CasError> {
        let manifest = Self::load_manifest(cas_dir, name)?;
        let mut verified_bytes = 0u64;
        for f in &manifest.files {
            validate_rel_path(&f.rel_path)?;
            let blob = blob_path_for(cas_dir, &f.sha256);
            if !blob.is_file() {
                return Err(CasError::MissingBlob {
                    ref_name: name.to_string(),
                    rel_path: f.rel_path.clone(),
                    hash: f.sha256.clone(),
                });
            }
            let (actual, size) = sha256_file(&blob)?;
            if actual != f.sha256 {
                return Err(CasError::DigestMismatch {
                    rel_path: f.rel_path.clone(),
                    expected: f.sha256.clone(),
                    actual,
                });
            }
            verified_bytes += size;
        }
        Ok(CasVerifyReceipt {
            name: name.to_string(),
            verified_files: manifest.files.len(),
            verified_bytes,
            ok: true,
        })
    }

    pub fn get_ref(cas_dir: &Path, name: &str, dest_dir: &Path) -> Result<CasGetReceipt, CasError> {
        let manifest = Self::load_manifest(cas_dir, name)?;
        Self::verify_ref(cas_dir, name)?;
        fs::create_dir_all(dest_dir).map_err(|source| CasError::Io {
            path: dest_dir.display().to_string(),
            source,
        })?;
        let mut hardlinked = 0usize;
        let mut copied = 0usize;
        let mut total_bytes = 0u64;
        for f in &manifest.files {
            let rel = validate_rel_path(&f.rel_path)?;
            let blob = blob_path_for(cas_dir, &f.sha256);
            let dst = dest_dir.join(rel);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent).map_err(|source| CasError::Io {
                    path: parent.display().to_string(),
                    source,
                })?;
            }
            if dst.exists() {
                fs::remove_file(&dst).map_err(|source| CasError::Io {
                    path: dst.display().to_string(),
                    source,
                })?;
            }
            match fs::hard_link(&blob, &dst) {
                Ok(()) => hardlinked += 1,
                Err(_) => {
                    fs::copy(&blob, &dst).map_err(|source| CasError::Io {
                        path: dst.display().to_string(),
                        source,
                    })?;
                    copied += 1;
                }
            }
            total_bytes += f.bytes;
        }
        Ok(CasGetReceipt {
            name: name.to_string(),
            dest_dir: dest_dir.to_path_buf(),
            files_materialized: manifest.files.len(),
            hardlinked,
            copied,
            total_bytes,
        })
    }

    pub fn remove_ref(cas_dir: &Path, name: &str) -> Result<bool, CasError> {
        validate_ref_name(name)?;
        let path = cas_dir.join("refs").join(format!("{name}.json"));
        if !path.is_file() {
            return Ok(false);
        }
        fs::remove_file(&path).map_err(|source| CasError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Ok(true)
    }

    pub fn prune_unreferenced(cas_dir: &Path) -> Result<CasPruneReceipt, CasError> {
        let manifests = Self::list_refs(cas_dir)?;
        let mut live: BTreeSet<String> = BTreeSet::new();
        for m in manifests {
            for f in m.files {
                live.insert(f.sha256);
            }
        }
        let blobs_root = cas_dir.join("blobs").join("sha256");
        if !blobs_root.is_dir() {
            return Ok(CasPruneReceipt {
                removed_blobs: 0,
                reclaimed_bytes: 0,
                kept_blobs: 0,
            });
        }
        let mut files = Vec::new();
        collect_files_sorted(&blobs_root, &blobs_root, &mut files)?;
        let mut removed_blobs = 0usize;
        let mut reclaimed_bytes = 0u64;
        let mut kept_blobs = 0usize;
        for rel in files {
            let hash = rel
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_string();
            let full = blobs_root.join(&rel);
            if live.contains(&hash) {
                kept_blobs += 1;
            } else {
                let sz = fs::metadata(&full).map(|m| m.len()).unwrap_or(0);
                fs::remove_file(&full).map_err(|source| CasError::Io {
                    path: full.display().to_string(),
                    source,
                })?;
                removed_blobs += 1;
                reclaimed_bytes += sz;
            }
        }
        Ok(CasPruneReceipt {
            removed_blobs,
            reclaimed_bytes,
            kept_blobs,
        })
    }
}

pub fn validate_ref_name(name: &str) -> Result<(), CasError> {
    if name.is_empty()
        || name.contains("..")
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(CasError::InvalidRefName(name.to_string()));
    }
    Ok(())
}

fn validate_rel_path(rel: &str) -> Result<PathBuf, CasError> {
    let p = Path::new(rel);
    if rel.is_empty() || p.is_absolute() {
        return Err(CasError::UnsafePath(rel.to_string()));
    }
    for comp in p.components() {
        if matches!(comp, Component::ParentDir | Component::RootDir | Component::Prefix(_)) {
            return Err(CasError::UnsafePath(rel.to_string()));
        }
    }
    Ok(p.to_path_buf())
}

fn blob_path_for(cas_dir: &Path, digest: &str) -> PathBuf {
    let prefix = if digest.len() >= 2 { &digest[..2] } else { "xx" };
    cas_dir.join("blobs").join("sha256").join(prefix).join(digest)
}

fn store_blob(src: &Path, dst: &Path) -> Result<(), CasError> {
    let parent = dst.parent().expect("blob path has parent");
    fs::create_dir_all(parent).map_err(|source| CasError::Io {
        path: parent.display().to_string(),
        source,
    })?;
    let tmp = parent.join(format!(
        ".{}.tmp",
        dst.file_name().and_then(|n| n.to_str()).unwrap_or("blob")
    ));
    if tmp.exists() {
        let _ = fs::remove_file(&tmp);
    }
    if fs::hard_link(src, &tmp).is_err() {
        fs::copy(src, &tmp).map_err(|source| CasError::Io {
            path: tmp.display().to_string(),
            source,
        })?;
    }
    fs::rename(&tmp, dst).map_err(|source| CasError::Io {
        path: dst.display().to_string(),
        source,
    })?;
    Ok(())
}

fn collect_files_sorted(root: &Path, cur: &Path, out: &mut Vec<PathBuf>) -> Result<(), CasError> {
    let mut entries = fs::read_dir(cur)
        .map_err(|source| CasError::Io {
            path: cur.display().to_string(),
            source,
        })?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|source| CasError::Io {
            path: cur.display().to_string(),
            source,
        })?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        let meta = fs::symlink_metadata(&path).map_err(|source| CasError::Io {
            path: path.display().to_string(),
            source,
        })?;
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            collect_files_sorted(root, &path, out)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|_| CasError::UnsafePath(path.display().to_string()))?
                .to_path_buf();
            out.push(rel);
        }
    }
    Ok(())
}

fn rel_to_unix(rel: &Path) -> Result<String, CasError> {
    let mut parts = Vec::new();
    for c in rel.components() {
        match c {
            Component::Normal(s) => {
                let text = s
                    .to_str()
                    .ok_or_else(|| CasError::UnsafePath(rel.display().to_string()))?;
                parts.push(text);
            }
            _ => return Err(CasError::UnsafePath(rel.display().to_string())),
        }
    }
    Ok(parts.join("/"))
}

fn sha256_file(path: &Path) -> Result<(String, u64), CasError> {
    let mut file = File::open(path).map_err(|source| CasError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf).map_err(|source| CasError::Io {
            path: path.display().to_string(),
            source,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((hex::encode(hasher.finalize()), total))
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

    #[test]
    fn put_dedup_get_verify_tamper_and_prune() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let cas = tmp.path().join("cas");
        let src = tmp.path().join("model-a");
        let dst = tmp.path().join("restored");
        fs::create_dir_all(src.join("sub")).unwrap();
        fs::write(src.join("config.json"), r#"{"ok":true}"#).unwrap();
        fs::write(src.join("sub/weights.bin"), vec![42u8; 2048]).unwrap();

        let p1 = CasStore::put_dir(&cas, "model-a", &src).unwrap();
        assert_eq!(p1.file_count, 2);
        assert_eq!(p1.new_blobs, 2);
        assert_eq!(p1.dedup_blobs, 0);

        let p2 = CasStore::put_dir(&cas, "model-b", &src).unwrap();
        assert_eq!(p2.new_blobs, 0);
        assert_eq!(p2.dedup_blobs, 2);
        assert_eq!(p2.new_bytes, 0);
        assert_eq!(p2.dedup_bytes, p1.total_bytes);

        assert_eq!(CasStore::list_refs(&cas).unwrap().len(), 2);
        let vr = CasStore::verify_ref(&cas, "model-a").unwrap();
        assert!(vr.ok);
        assert_eq!(vr.verified_files, 2);

        let gr = CasStore::get_ref(&cas, "model-a", &dst).unwrap();
        assert_eq!(gr.files_materialized, 2);
        assert_eq!(fs::read(dst.join("sub/weights.bin")).unwrap().len(), 2048);

        // Corrupt a stored blob and confirm verify fails closed.
        let manifest = CasStore::load_manifest(&cas, "model-a").unwrap();
        let blob = blob_path_for(&cas, &manifest.files[0].sha256);
        let mut bytes = fs::read(&blob).unwrap();
        bytes[0] ^= 0xFF;
        fs::write(&blob, bytes).unwrap();
        assert!(matches!(
            CasStore::verify_ref(&cas, "model-a"),
            Err(CasError::DigestMismatch { .. })
        ));

        // Remove both refs and prune unreferenced blobs.
        assert!(CasStore::remove_ref(&cas, "model-a").unwrap());
        assert!(CasStore::remove_ref(&cas, "model-b").unwrap());
        let pr = CasStore::prune_unreferenced(&cas).unwrap();
        assert_eq!(pr.removed_blobs, 2);
        assert_eq!(pr.kept_blobs, 0);
    }

    #[test]
    fn rejects_traversal_ref_name() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(matches!(
            CasStore::put_dir(tmp.path(), "../escape", tmp.path()),
            Err(CasError::InvalidRefName(_))
        ));
    }
}
