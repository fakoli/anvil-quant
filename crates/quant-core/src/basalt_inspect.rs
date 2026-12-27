//! Header-only `.basalt` (`BASALTMF` v2/v3) binary container inspection without loading tensor payloads.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

const BASALT_MAGIC: [u8; 8] = *b"BASALTMF";
const FILE_HEADER_BYTES: usize = 64;
const SECTION_ENTRY_BYTES: usize = 128;
const PART_ENTRY_BYTES: usize = 40;
const HEADER_REGION_BYTES: usize = 64 * 1024;
const MAX_SECTIONS: u32 = ((HEADER_REGION_BYTES - FILE_HEADER_BYTES) / SECTION_ENTRY_BYTES) as u32;
const MAX_META_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum BasaltInspectError {
    #[error("path does not exist: {0}")]
    NotFound(String),
    #[error("io error reading {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid .basalt magic in {path} (expected BASALTMF)")]
    InvalidMagic { path: String },
    #[error("unsupported .basalt format version {version} in {path} (supported: 2, 3)")]
    UnsupportedVersion { path: String, version: u32 },
    #[error("invalid section count {count} in {path} (max {MAX_SECTIONS})")]
    TooManySections { path: String, count: u32 },
    #[error("no .basalt files found under {0}")]
    NoBasaltFiles(String),
    #[error("failed to parse .basalt metadata in {path}: {message}")]
    Parse { path: String, message: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BasaltSectionInfo {
    pub name: String,
    pub offset: u64,
    pub bytes: u64,
    pub sha256: String,
    pub part: u8,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BasaltCapabilities {
    pub has_experts: bool,
    pub has_mtp: bool,
    pub has_dspark: bool,
    pub has_engram: bool,
    pub has_vision: bool,
    pub has_hc8: bool,
    pub has_tokenizer: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BasaltFileSummary {
    pub path: PathBuf,
    pub format_version: u32,
    pub part: u8,
    pub extra_parts: u8,
    pub file_bytes_declared: u64,
    pub file_bytes_actual: u64,
    pub truncated: bool,
    pub section_count: usize,
    pub sections: Vec<BasaltSectionInfo>,
    pub capabilities: BasaltCapabilities,
    pub model_name: Option<String>,
    pub architecture: Option<String>,
    pub tensor_count: Option<usize>,
    pub dtypes: BTreeMap<String, usize>,
    pub license: Option<String>,
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

fn parse_cstr(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{head}...")
    } else {
        head
    }
}

fn extract_tensor_dtype(entry: &Value) -> Option<String> {
    if let Some(t) = entry.get("type").or_else(|| entry.get("dtype")) {
        match t {
            Value::String(s) => return Some(s.clone()),
            Value::Number(n) => return Some(n.to_string()),
            _ => {}
        }
    }
    None
}

fn apply_meta_json(summary: &mut BasaltFileSummary, meta: &Value) {
    let gguf_kv = meta.get("gguf_kv");
    summary.model_name = meta
        .get("name")
        .and_then(Value::as_str)
        .or_else(|| gguf_kv.and_then(|kv| kv.get("general.name")).and_then(Value::as_str))
        .map(str::to_string);

    summary.architecture = gguf_kv
        .and_then(|kv| kv.get("general.architecture"))
        .and_then(Value::as_str)
        .map(str::to_string);

    summary.license = meta.get("license").and_then(|v| match v {
        Value::String(s) => Some(truncate_chars(s.trim(), 120)),
        Value::Object(obj) => obj
            .get("name")
            .or_else(|| obj.get("spdx"))
            .or_else(|| obj.get("license"))
            .and_then(Value::as_str)
            .map(|s| truncate_chars(s.trim(), 120)),
        _ => None,
    });

    if let Some(tensors) = meta.get("tensors") {
        match tensors {
            Value::Object(map) => {
                summary.tensor_count = Some(map.len());
                for (name, val) in map {
                    if name.starts_with("v.") {
                        summary.capabilities.has_vision = true;
                    }
                    if let Some(dt) = extract_tensor_dtype(val) {
                        *summary.dtypes.entry(dt).or_insert(0) += 1;
                    }
                }
            }
            Value::Array(arr) => {
                summary.tensor_count = Some(arr.len());
                for val in arr {
                    if val
                        .get("name")
                        .and_then(Value::as_str)
                        .is_some_and(|n| n.starts_with("v."))
                    {
                        summary.capabilities.has_vision = true;
                    }
                    if let Some(dt) = extract_tensor_dtype(val) {
                        *summary.dtypes.entry(dt).or_insert(0) += 1;
                    }
                }
            }
            _ => {}
        }
    }
}

/// Inspect a single `.basalt` container file by reading only its header, section table,
/// and (when present in this part and bounded) its `meta` JSON section.
pub fn inspect_basalt_file(path: &Path) -> Result<BasaltFileSummary, BasaltInspectError> {
    if !path.exists() {
        return Err(BasaltInspectError::NotFound(path.display().to_string()));
    }
    let path_str = path.display().to_string();
    let file_bytes_actual = fs::metadata(path)
        .map_err(|source| BasaltInspectError::Io {
            path: path_str.clone(),
            source,
        })?
        .len();

    let mut file = File::open(path).map_err(|source| BasaltInspectError::Io {
        path: path_str.clone(),
        source,
    })?;

    let mut header = [0u8; FILE_HEADER_BYTES];
    file.read_exact(&mut header)
        .map_err(|source| BasaltInspectError::Io {
            path: path_str.clone(),
            source,
        })?;

    if header[..8] != BASALT_MAGIC {
        return Err(BasaltInspectError::InvalidMagic { path: path_str });
    }

    let format_version = read_u32_le(&header, 8);
    if format_version != 2 && format_version != 3 {
        return Err(BasaltInspectError::UnsupportedVersion {
            path: path_str,
            version: format_version,
        });
    }

    let n_sections = read_u32_le(&header, 12);
    if n_sections > MAX_SECTIONS {
        return Err(BasaltInspectError::TooManySections {
            path: path_str,
            count: n_sections,
        });
    }

    let file_bytes_declared = read_u64_le(&header, 16);
    let part = header[24];
    let extra_parts = header[25];

    let table_bytes = (n_sections as usize) * SECTION_ENTRY_BYTES;
    let mut table_buf = vec![0u8; table_bytes];
    if table_bytes > 0 {
        file.read_exact(&mut table_buf)
            .map_err(|source| BasaltInspectError::Io {
                path: path_str.clone(),
                source,
            })?;
    }

    // Consume PartEntry table when present on part 0 of a multi-part pack to verify bounds.
    let mut extra_parts_truncated = false;
    if part == 0 && extra_parts > 0 {
        let part_table_bytes = (extra_parts as u64) * (PART_ENTRY_BYTES as u64);
        let needed = (FILE_HEADER_BYTES as u64) + (table_bytes as u64) + part_table_bytes;
        if file_bytes_actual < needed {
            extra_parts_truncated = true;
        }
    }

    let mut sections = Vec::with_capacity(n_sections as usize);
    let mut capabilities = BasaltCapabilities::default();
    let mut meta_section: Option<(u64, u64)> = None;

    for i in 0..(n_sections as usize) {
        let entry = &table_buf[i * SECTION_ENTRY_BYTES..(i + 1) * SECTION_ENTRY_BYTES];
        let name = parse_cstr(&entry[0..64]);
        let offset = read_u64_le(entry, 64);
        let bytes = read_u64_le(entry, 72);
        let sha256 = hex_encode(&entry[80..112]);
        let sec_part = entry[112];

        if name == "experts" {
            capabilities.has_experts = true;
        } else if name.starts_with("mtp/") {
            capabilities.has_mtp = true;
        } else if name.starts_with("dspark/") {
            capabilities.has_dspark = true;
        } else if name == "engram" {
            capabilities.has_engram = true;
        } else if name.starts_with("vision/") {
            capabilities.has_vision = true;
        } else if name == "hc8" {
            capabilities.has_hc8 = true;
        } else if name.starts_with("tokenizer/") {
            capabilities.has_tokenizer = true;
        }

        if name == "meta" && sec_part == part {
            meta_section = Some((offset, bytes));
        }

        sections.push(BasaltSectionInfo {
            name,
            offset,
            bytes,
            sha256,
            part: sec_part,
        });
    }

    let truncated = file_bytes_actual < file_bytes_declared || extra_parts_truncated;

    let mut summary = BasaltFileSummary {
        path: path.to_path_buf(),
        format_version,
        part,
        extra_parts,
        file_bytes_declared,
        file_bytes_actual,
        truncated,
        section_count: sections.len(),
        sections,
        capabilities,
        model_name: None,
        architecture: None,
        tensor_count: None,
        dtypes: BTreeMap::new(),
        license: None,
    };

    if let Some((offset, bytes)) = meta_section
        && bytes <= MAX_META_BYTES
        && offset
            .checked_add(bytes)
            .is_some_and(|end| end <= file_bytes_actual)
    {
        file.seek(SeekFrom::Start(offset))
            .map_err(|source| BasaltInspectError::Io {
                path: path_str.clone(),
                source,
            })?;
        let mut meta_buf = vec![0u8; bytes as usize];
        file.read_exact(&mut meta_buf)
            .map_err(|source| BasaltInspectError::Io {
                path: path_str.clone(),
                source,
            })?;
        let meta: Value =
            serde_json::from_slice(&meta_buf).map_err(|err| BasaltInspectError::Parse {
                path: path_str,
                message: format!("meta JSON: {err}"),
            })?;
        apply_meta_json(&mut summary, &meta);
    }

    Ok(summary)
}

/// Inspect a single `.basalt` file or recursively scan a directory (skipping hidden dot-dirs).
pub fn inspect_basalt_path(path: &Path) -> Result<Vec<BasaltFileSummary>, BasaltInspectError> {
    if !path.exists() {
        return Err(BasaltInspectError::NotFound(path.display().to_string()));
    }
    let mut files = Vec::new();
    collect_basalt_files(path, &mut files)?;
    if files.is_empty() {
        return Err(BasaltInspectError::NoBasaltFiles(path.display().to_string()));
    }
    files.sort();

    let mut out = Vec::with_capacity(files.len());
    for file in files {
        out.push(inspect_basalt_file(&file)?);
    }
    Ok(out)
}

fn collect_basalt_files(path: &Path, out: &mut Vec<PathBuf>) -> Result<(), BasaltInspectError> {
    if path.is_file() {
        if path.extension().and_then(|e| e.to_str()) == Some("basalt") {
            out.push(path.to_path_buf());
        }
        return Ok(());
    }
    let entries = fs::read_dir(path).map_err(|source| BasaltInspectError::Io {
        path: path.display().to_string(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| BasaltInspectError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let name = entry.file_name();
        if name.to_str().is_some_and(|s| s.starts_with('.')) {
            continue;
        }
        let p = entry.path();
        if p.is_dir() {
            collect_basalt_files(&p, out)?;
        } else if p.extension().and_then(|e| e.to_str()) == Some("basalt") {
            out.push(p);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_basalt(version: u32, declare_extra_bytes: u64) -> Vec<u8> {
        let meta_json = serde_json::json!({
            "name": "Synthetic-MoE-NVFP4",
            "license": "MIT",
            "gguf_kv": {
                "general.architecture": "qwen4exp",
                "general.name": "Synthetic MoE"
            },
            "tensors": {
                "tok_embd.weight": { "type": "BF16", "shape": [16, 16] },
                "blk.0.attn_q.weight": { "type": "MXFP8", "shape": [16, 16] },
                "v.patch_embd.weight": { "type": "BF16", "shape": [8, 8] }
            }
        });
        let meta_bytes = serde_json::to_vec(&meta_json).expect("meta json");
        let meta_offset: u64 = HEADER_REGION_BYTES as u64;
        let experts_offset: u64 = meta_offset + 4096;
        let experts_bytes: u64 = 128;
        let mtp_offset: u64 = experts_offset + 4096;
        let mtp_bytes: u64 = 64;
        let actual_total = mtp_offset + mtp_bytes;
        let declared_total = actual_total + declare_extra_bytes;

        let mut buf = vec![0u8; actual_total as usize];
        // FileHeader (64 bytes)
        buf[0..8].copy_from_slice(&BASALT_MAGIC);
        buf[8..12].copy_from_slice(&version.to_le_bytes());
        buf[12..16].copy_from_slice(&3u32.to_le_bytes());
        buf[16..24].copy_from_slice(&declared_total.to_le_bytes());
        buf[24] = 0; // part
        buf[25] = 0; // extra_parts

        let write_sec = |buf: &mut [u8], idx: usize, name: &str, off: u64, len: u64, fill: u8| {
            let base = FILE_HEADER_BYTES + idx * SECTION_ENTRY_BYTES;
            let nb = name.as_bytes();
            buf[base..base + nb.len()].copy_from_slice(nb);
            buf[base + 64..base + 72].copy_from_slice(&off.to_le_bytes());
            buf[base + 72..base + 80].copy_from_slice(&len.to_le_bytes());
            buf[base + 80..base + 112].fill(fill);
            buf[base + 112] = 0;
        };

        write_sec(&mut buf, 0, "meta", meta_offset, meta_bytes.len() as u64, 0xaa);
        write_sec(&mut buf, 1, "experts", experts_offset, experts_bytes, 0xbb);
        write_sec(&mut buf, 2, "mtp/dense", mtp_offset, mtp_bytes, 0xcc);

        buf[meta_offset as usize..meta_offset as usize + meta_bytes.len()]
            .copy_from_slice(&meta_bytes);
        buf
    }

    #[test]
    fn inspects_valid_v2_basalt_with_meta_and_capabilities() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let file = tmp.path().join("synth.basalt");
        fs::write(&file, build_synthetic_basalt(2, 0)).expect("write");

        let summary = inspect_basalt_file(&file).expect("inspect");
        assert_eq!(summary.format_version, 2);
        assert_eq!(summary.section_count, 3);
        assert!(!summary.truncated);
        assert_eq!(summary.model_name.as_deref(), Some("Synthetic-MoE-NVFP4"));
        assert_eq!(summary.architecture.as_deref(), Some("qwen4exp"));
        assert_eq!(summary.license.as_deref(), Some("MIT"));
        assert_eq!(summary.tensor_count, Some(3));
        assert_eq!(summary.dtypes.get("BF16"), Some(&2));
        assert_eq!(summary.dtypes.get("MXFP8"), Some(&1));
        assert!(summary.capabilities.has_experts);
        assert!(summary.capabilities.has_mtp);
        assert!(summary.capabilities.has_vision);
        assert!(!summary.capabilities.has_engram);
    }

    #[test]
    fn flags_truncated_basalt_file() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let file = tmp.path().join("short.basalt");
        fs::write(&file, build_synthetic_basalt(3, 8192)).expect("write");

        let summary = inspect_basalt_file(&file).expect("inspect");
        assert_eq!(summary.format_version, 3);
        assert!(summary.truncated);
        assert_eq!(summary.file_bytes_declared - summary.file_bytes_actual, 8192);
    }

    #[test]
    fn rejects_invalid_magic() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let file = tmp.path().join("bad.basalt");
        fs::write(&file, vec![0u8; 128]).expect("write");

        let err = inspect_basalt_file(&file).expect_err("should fail");
        assert!(matches!(err, BasaltInspectError::InvalidMagic { .. }));
    }
}
