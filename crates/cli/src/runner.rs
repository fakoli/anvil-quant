//! Automatic Python / `uv` adapter runner with embedded fallback, strict GPU isolation,
//! and actionable error diagnostics.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anvil_quant_core::load_operator_config;

use crate::assets;
use crate::diagnostics;

/// Locate an adapter script under `adapters/python/` using:
/// 1. `ANVIL_QUANT_HOME`
/// 2. Current working directory
/// 3. Relative to the running executable
/// 4. Embedded binary extraction (`assets.rs`) — works anywhere offline
pub fn resolve_adapter_script(filename: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let mut candidates = Vec::new();
    if let Ok(home) = std::env::var("ANVIL_QUANT_HOME") {
        candidates.push(PathBuf::from(home).join("adapters/python").join(filename));
    }
    candidates.push(PathBuf::from("adapters/python").join(filename));
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("../../adapters/python").join(filename));
        candidates.push(dir.join("../../../adapters/python").join(filename));
    }
    for c in &candidates {
        if c.is_file() {
            return Ok(c.canonicalize().unwrap_or_else(|_| c.clone()));
        }
    }
    assets::extract_adapter_script(filename)
}

/// Locate the default categorized eval corpus JSON (falling back to embedded copy).
pub fn resolve_default_corpus() -> Result<PathBuf, Box<dyn std::error::Error>> {
    let mut candidates = Vec::new();
    if let Ok(home) = std::env::var("ANVIL_QUANT_HOME") {
        candidates.push(PathBuf::from(home).join("profiles/eval/default-corpus.json"));
    }
    candidates.push(PathBuf::from("profiles/eval/default-corpus.json"));
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("../../profiles/eval/default-corpus.json"));
        candidates.push(dir.join("../../../profiles/eval/default-corpus.json"));
    }
    for c in &candidates {
        if c.is_file() {
            return Ok(c.canonicalize().unwrap_or_else(|_| c.clone()));
        }
    }
    assets::extract_default_corpus()
}

fn effective_python(python_override: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = python_override {
        return Some(p.to_path_buf());
    }
    if let Ok(cfg) = load_operator_config()
        && let Some(p) = cfg.default_python
        && p.is_file()
    {
        return Some(p);
    }
    None
}

/// Build a `Command` executing `script` via either `--python` / `OperatorConfig.default_python`
/// or `uv run --no-project --python 3.12`.
pub fn build_adapter_command(
    script: &Path,
    script_args: &[String],
    device: &str,
    gpu_index: usize,
    python_override: Option<&Path>,
) -> (Command, String) {
    let cuda_visible = if device == "cpu" {
        String::new()
    } else {
        gpu_index.to_string()
    };

    if let Some(py) = effective_python(python_override) {
        let mut cmd = Command::new(&py);
        cmd.env("CUDA_VISIBLE_DEVICES", &cuda_visible)
            .arg(script)
            .args(script_args);
        let desc = format!(
            "CUDA_VISIBLE_DEVICES=\"{cuda_visible}\" {} {} {}",
            py.display(),
            script.display(),
            script_args.join(" ")
        );
        return (cmd, desc);
    }

    let mut cmd = Command::new("uv");
    cmd.env("CUDA_VISIBLE_DEVICES", &cuda_visible)
        .args(["run", "--no-project", "--python", "3.12"]);

    let desc = if device == "cpu" {
        cmd.args([
            "--default-index",
            "https://pypi.org/simple",
            "--index",
            "pytorch-cpu=https://download.pytorch.org/whl/cpu",
            "--with",
            "torch==2.16.0+cpu",
            "--with",
            "numpy",
            "--with",
            "transformers",
            "--with",
            "safetensors",
            "python3",
        ]);
        format!(
            "CUDA_VISIBLE_DEVICES=\"\" uv run --no-project --python 3.12 [cpu torch] python3 {} {}",
            script.display(),
            script_args.join(" ")
        )
    } else {
        cmd.args([
            "--with",
            "torch",
            "--with",
            "numpy",
            "--with",
            "transformers",
            "--with",
            "safetensors",
            "python3",
        ]);
        format!(
            "CUDA_VISIBLE_DEVICES=\"{cuda_visible}\" uv run --no-project --python 3.12 [cuda torch] python3 {} {}",
            script.display(),
            script_args.join(" ")
        )
    };

    cmd.arg(script).args(script_args);
    (cmd, desc)
}

pub fn run_adapter(
    script: &Path,
    script_args: &[String],
    device: &str,
    gpu_index: usize,
    python_override: Option<&Path>,
    dry_run: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let (mut cmd, desc) =
        build_adapter_command(script, script_args, device, gpu_index, python_override);
    if dry_run {
        println!("[dry-run] {desc}");
        return Ok(());
    }
    cmd.stderr(Stdio::piped());
    let mut child = cmd.spawn()?;
    let mut stderr_buf = String::new();
    if let Some(mut err_pipe) = child.stderr.take() {
        let mut raw = Vec::new();
        let _ = err_pipe.read_to_end(&mut raw);
        stderr_buf = String::from_utf8_lossy(&raw).to_string();
        if !stderr_buf.is_empty() {
            eprint!("{stderr_buf}");
        }
    }
    let status = child.wait()?;
    if !status.success() {
        if let Some(diag) = diagnostics::classify_adapter_error(&stderr_buf) {
            return Err(format!(
                "{}: {}\n  Recovery: {}\n  Command: {desc}",
                diag.category, diag.explanation, diag.recovery
            )
            .into());
        }
        return Err(format!("adapter failed ({status}): {desc}").into());
    }
    Ok(())
}
