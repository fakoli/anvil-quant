//! Header-only `.safetensors` inspection without loading tensor payloads.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use safetensors::tensor::Dtype;
use serde::{Deserialize, Serialize};
use thiserror::Error;

const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Deserialize)]
struct RawTensorInfo {
    dtype: Dtype,
    shape: Vec<usize>,
    #[allow(dead_code)]
    data_offsets: [usize; 2],
}

#[derive(Debug, Error)]
pub enum InspectError {
    #[error("path does not exist: {0}")]
    NotFound(String),
    #[error("io error reading {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("safetensors header in {path} is too large ({bytes} bytes)")]
    HeaderTooLarge { path: String, bytes: u64 },
    #[error("failed to parse safetensors metadata in {path}: {message}")]
    Parse { path: String, message: String },
    #[error("no .safetensors files found under {0}")]
    NoSafetensorsFiles(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafetensorsSummary {
    pub file_count: usize,
    pub tensor_count: usize,
    pub total_bytes: u64,
    pub total_params: u64,
    pub dtypes: BTreeMap<String, usize>,
}

/// Inspect a single `.safetensors` file or recursively scan a directory.
///
/// Only the 8-byte header length and JSON metadata header are read per file;
/// tensor weights remain untouched on disk.
pub fn inspect_path(path: &Path) -> Result<SafetensorsSummary, InspectError> {
    if !path.exists() {
        return Err(InspectError::NotFound(path.display().to_string()));
    }

    let mut files = Vec::new();
    collect_safetensors_files(path, &mut files)?;
    if files.is_empty() {
        return Err(InspectError::NoSafetensorsFiles(path.display().to_string()));
    }
    files.sort();

    let mut summary = SafetensorsSummary {
        file_count: 0,
        tensor_count: 0,
        total_bytes: 0,
        total_params: 0,
        dtypes: BTreeMap::new(),
    };

    for file_path in files {
        let meta_fs = fs::metadata(&file_path).map_err(|source| InspectError::Io {
            path: file_path.display().to_string(),
            source,
        })?;
        summary.total_bytes = summary.total_bytes.saturating_add(meta_fs.len());
        summary.file_count += 1;

        let mut file = File::open(&file_path).map_err(|source| InspectError::Io {
            path: file_path.display().to_string(),
            source,
        })?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf).map_err(|source| InspectError::Io {
            path: file_path.display().to_string(),
            source,
        })?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len > MAX_HEADER_BYTES {
            return Err(InspectError::HeaderTooLarge {
                path: file_path.display().to_string(),
                bytes: header_len,
            });
        }

        let mut header_bytes = vec![0u8; header_len as usize];
        file.read_exact(&mut header_bytes).map_err(|source| InspectError::Io {
            path: file_path.display().to_string(),
            source,
        })?;

        let raw_header: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(&header_bytes).map_err(|err| InspectError::Parse {
                path: file_path.display().to_string(),
                message: err.to_string(),
            })?;

        for (name, value) in raw_header {
            if name == "__metadata__" {
                continue;
            }
            let tensor: RawTensorInfo =
                serde_json::from_value(value).map_err(|err| InspectError::Parse {
                    path: file_path.display().to_string(),
                    message: format!("tensor '{name}': {err}"),
                })?;
            summary.tensor_count += 1;
            let params: u64 = tensor
                .shape
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
                .unwrap_or(0);
            summary.total_params = summary.total_params.saturating_add(params);
            let dtype_name = format!("{:?}", tensor.dtype);
            *summary.dtypes.entry(dtype_name).or_insert(0) += 1;
        }
    }

    Ok(summary)
}

fn collect_safetensors_files(path: &Path, out: &mut Vec<PathBuf>) -> Result<(), InspectError> {
    if path.is_file() {
        if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            out.push(path.to_path_buf());
        }
        return Ok(());
    }
    let entries = fs::read_dir(path).map_err(|source| InspectError::Io {
        path: path.display().to_string(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| InspectError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let p = entry.path();
        if p.is_dir() {
            collect_safetensors_files(&p, out)?;
        } else if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            out.push(p);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{Dtype, TensorView, serialize};

    #[test]
    fn inspects_synthetic_safetensors_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let file_path = dir.path().join("model.safetensors");

        let w_bytes: Vec<u8> = (0..12u32).flat_map(|v| (v as f32).to_le_bytes()).collect();
        let b_bytes: Vec<u8> = (0..6u16).flat_map(|v| v.to_le_bytes()).collect();

        let tensors = vec![
            ("weight", TensorView::new(Dtype::F32, vec![3, 4], &w_bytes).expect("weight")),
            ("bias", TensorView::new(Dtype::BF16, vec![6], &b_bytes).expect("bias")),
        ];
        let encoded = serialize(tensors, None).expect("serialize");
        fs::write(&file_path, &encoded).expect("write");

        let summary = inspect_path(&file_path).expect("inspect");
        assert_eq!(summary.file_count, 1);
        assert_eq!(summary.tensor_count, 2);
        assert_eq!(summary.total_params, 18);
        assert_eq!(summary.total_bytes, encoded.len() as u64);
        assert_eq!(summary.dtypes.get("F32"), Some(&1));
        assert_eq!(summary.dtypes.get("BF16"), Some(&1));
    }
}
