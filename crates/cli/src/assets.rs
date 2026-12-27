//! Embedded Python adapter scripts and default evaluation corpus.
//!
//! When `anvil-quant` runs outside a repository checkout (e.g. copied as a standalone
//! binary into `/usr/local/bin` or `/tmp`), assets extract deterministically into
//! `$XDG_CACHE_HOME/anvil-quant/assets/<sha16>/` with zero network access or `ANVIL_QUANT_HOME`.

use std::fs;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

const EMBEDDED_ADAPTERS: &[(&str, &str)] = &[
    ("_model_loader.py", include_str!("../../../adapters/python/_model_loader.py")),
    ("bench_endpoint.py", include_str!("../../../adapters/python/bench_endpoint.py")),
    ("bvt_ptq_job.py", include_str!("../../../adapters/python/bvt_ptq_job.py")),
    ("calib_builder.py", include_str!("../../../adapters/python/calib_builder.py")),
    ("calibrate_sensitivity.py", include_str!("../../../adapters/python/calibrate_sensitivity.py")),
    ("chat_local.py", include_str!("../../../adapters/python/chat_local.py")),
    ("deps_manager.py", include_str!("../../../adapters/python/deps_manager.py")),
    ("drafter_job.py", include_str!("../../../adapters/python/drafter_job.py")),
    ("eval_kld.py", include_str!("../../../adapters/python/eval_kld.py")),
    ("export_model.py", include_str!("../../../adapters/python/export_model.py")),
    ("heal_scales.py", include_str!("../../../adapters/python/heal_scales.py")),
    ("ignition_export.py", include_str!("../../../adapters/python/ignition_export.py")),
    ("kernel_workbench.py", include_str!("../../../adapters/python/kernel_workbench.py")),
    ("qad_cloud_packet.py", include_str!("../../../adapters/python/qad_cloud_packet.py")),
    ("quantize_gptq.py", include_str!("../../../adapters/python/quantize_gptq.py")),
    ("train_drafter.py", include_str!("../../../adapters/python/train_drafter.py")),
    ("train_qad.py", include_str!("../../../adapters/python/train_qad.py")),
    ("verify_exports.py", include_str!("../../../adapters/python/verify_exports.py")),
    ("kernels/int4_dequant_gemv.py", include_str!("../../../adapters/python/kernels/int4_dequant_gemv.py")),
    ("kernels/nvfp4_dequant_gemv.py", include_str!("../../../adapters/python/kernels/nvfp4_dequant_gemv.py")),
];

const EMBEDDED_DEFAULT_CORPUS: &str =
    include_str!("../../../profiles/eval/default-corpus.json");

fn bundle_hash() -> String {
    let mut hasher = Sha256::new();
    for (name, body) in EMBEDDED_ADAPTERS {
        hasher.update(name.as_bytes());
        hasher.update(b"\0");
        hasher.update(body.as_bytes());
        hasher.update(b"\0");
    }
    hasher.update(b"default-corpus.json\0");
    hasher.update(EMBEDDED_DEFAULT_CORPUS.as_bytes());
    let digest = hex::encode(hasher.finalize());
    digest[..16].to_string()
}

fn cache_root() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join("anvil-quant")
                .join("assets")
                .join(bundle_hash());
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join(".cache")
            .join("anvil-quant")
            .join("assets")
            .join(bundle_hash());
    }
    std::env::temp_dir()
        .join("anvil-quant-assets")
        .join(bundle_hash())
}

fn ensure_extracted() -> Result<PathBuf, Box<dyn std::error::Error>> {
    let root = cache_root();
    let marker = root.join(".extracted-ok");
    if marker.is_file() {
        return Ok(root);
    }
    let adapters_dir = root.join("adapters/python");
    fs::create_dir_all(adapters_dir.join("kernels"))?;
    for (rel, content) in EMBEDDED_ADAPTERS {
        let dst = adapters_dir.join(rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        write_if_changed(&dst, content)?;
    }
    let corpus_path = root.join("profiles/eval/default-corpus.json");
    if let Some(parent) = corpus_path.parent() {
        fs::create_dir_all(parent)?;
    }
    write_if_changed(&corpus_path, EMBEDDED_DEFAULT_CORPUS)?;
    fs::write(&marker, bundle_hash())?;
    Ok(root)
}

fn write_if_changed(path: &Path, content: &str) -> Result<(), std::io::Error> {
    if path.is_file()
        && let Ok(existing) = fs::read_to_string(path)
        && existing == content
    {
        return Ok(());
    }
    fs::write(path, content)
}

pub fn extract_adapter_script(filename: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let root = ensure_extracted()?;
    let path = root.join("adapters/python").join(filename);
    if !path.is_file() {
        return Err(format!("embedded adapter script not found: {filename}").into());
    }
    Ok(path)
}

pub fn extract_default_corpus() -> Result<PathBuf, Box<dyn std::error::Error>> {
    let root = ensure_extracted()?;
    Ok(root.join("profiles/eval/default-corpus.json"))
}

pub fn export_bundle_to(dest: &Path) -> Result<usize, Box<dyn std::error::Error>> {
    let adapters_dir = dest.join("adapters/python");
    fs::create_dir_all(adapters_dir.join("kernels"))?;
    let mut count = 0usize;
    for (rel, content) in EMBEDDED_ADAPTERS {
        let dst = adapters_dir.join(rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&dst, content)?;
        count += 1;
    }
    let corpus_path = dest.join("profiles/eval/default-corpus.json");
    if let Some(parent) = corpus_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&corpus_path, EMBEDDED_DEFAULT_CORPUS)?;
    count += 1;
    Ok(count)
}
