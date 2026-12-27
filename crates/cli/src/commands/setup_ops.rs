//! Setup, operator config, CAS cache, model catalog, and upstream deps commands.

use std::path::PathBuf;

use anvil_quant_core::{
    ArchivedModel, CasStore, ModelSourceResolution, OperatorConfig, default_config_path,
    discover_archived_models, execute_stage_plan, generate_sha256sums, load_operator_config,
    plan_dedup_stage, resolve_model_source, save_operator_config, split_repo_spec,
};

use crate::args::{CacheAction, ConfigAction, DepsAction, ModelsAction, SourceArg};
use crate::{assets, runner};

#[allow(clippy::too_many_arguments)]
pub fn handle_setup(
    _yes: bool,
    python: Option<PathBuf>,
    gpu_index: Option<String>,
    archive_root: Vec<PathBuf>,
    runs_dir: Option<PathBuf>,
    cas_dir: Option<PathBuf>,
    staging_dir: Option<PathBuf>,
    export_bundle: Option<PathBuf>,
    dry_run: bool,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let cfg_path = default_config_path()
        .ok_or("could not determine operator config path (set HOME or ANVIL_QUANT_CONFIG)")?;
    let mut cfg = load_operator_config().unwrap_or_default();
    if let Some(py) = python {
        cfg.default_python = Some(py);
    }
    if let Some(g) = gpu_index {
        cfg.default_gpu_index = Some(g);
    } else if cfg.default_gpu_index.is_none() {
        cfg.default_gpu_index = Some("auto".to_string());
    }
    if !archive_root.is_empty() {
        cfg.archive_roots = archive_root;
    }
    if let Some(r) = runs_dir {
        cfg.default_runs_dir = Some(r);
    }
    if let Some(c) = cas_dir {
        cfg.cas_dir = Some(c);
    } else if cfg.cas_dir.is_none() {
        cfg.cas_dir = Some(CasStore::default_cas_dir());
    }
    if let Some(s) = staging_dir {
        cfg.default_staging_dir = Some(s);
    }

    let exported_count = if let Some(dest) = &export_bundle {
        if dry_run {
            None
        } else {
            Some(assets::export_bundle_to(dest)?)
        }
    } else {
        None
    };

    if !dry_run {
        save_operator_config(&cfg, &cfg_path)?;
    }

    let payload = serde_json::json!({
        "dry_run": dry_run,
        "config_path": cfg_path,
        "config": cfg,
        "exported_bundle_dir": export_bundle,
        "exported_bundle_files": exported_count,
    });
    if json {
        println!("{}", serde_json::to_string_pretty(&payload)?);
    } else {
        println!(
            "{} operator config: {}",
            if dry_run { "[dry-run] Would save" } else { "Saved" },
            cfg_path.display()
        );
        println!(
            "  default_gpu_index={}",
            cfg.default_gpu_index.as_deref().unwrap_or("auto")
        );
        if let Some(py) = &cfg.default_python {
            println!("  default_python={}", py.display());
        } else {
            println!("  default_python=(auto via uv; pass --python <path> for air-gapped hosts)");
        }
        if let Some(cas) = &cfg.cas_dir {
            println!("  cas_dir={}", cas.display());
        }
        if let Some(runs) = &cfg.default_runs_dir {
            println!("  default_runs_dir={}", runs.display());
        }
        if let Some(cnt) = exported_count
            && let Some(dest) = &export_bundle
        {
            println!(
                "  exported offline adapter bundle ({cnt} file(s)) -> {}",
                dest.display()
            );
        }
    }
    Ok(())
}

fn effective_cas_dir(explicit: Option<PathBuf>) -> PathBuf {
    if let Some(d) = explicit {
        return d;
    }
    if let Ok(cfg) = load_operator_config()
        && let Some(d) = cfg.cas_dir
    {
        return d;
    }
    CasStore::default_cas_dir()
}

pub fn handle_cache(action: CacheAction) -> Result<(), Box<dyn std::error::Error>> {
    match action {
        CacheAction::Put {
            name,
            source,
            cas_dir,
            json,
        } => {
            let dir = effective_cas_dir(cas_dir);
            let receipt = CasStore::put_dir(&dir, &name, &source)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&receipt)?);
            } else {
                println!(
                    "cas put `{}`: {} file(s) ({} new / {} dedup blobs, {} new bytes, {} dedup bytes)",
                    receipt.name,
                    receipt.file_count,
                    receipt.new_blobs,
                    receipt.dedup_blobs,
                    receipt.new_bytes,
                    receipt.dedup_bytes
                );
            }
        }
        CacheAction::Get {
            name,
            dest,
            cas_dir,
            json,
        } => {
            let dir = effective_cas_dir(cas_dir);
            let receipt = CasStore::get_ref(&dir, &name, &dest)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&receipt)?);
            } else {
                println!(
                    "cas get `{}` -> {}: {} file(s) ({} hardlinked, {} copied)",
                    receipt.name,
                    receipt.dest_dir.display(),
                    receipt.files_materialized,
                    receipt.hardlinked,
                    receipt.copied
                );
            }
        }
        CacheAction::List { cas_dir, json } => {
            let dir = effective_cas_dir(cas_dir);
            let refs = CasStore::list_refs(&dir)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&refs)?);
            } else if refs.is_empty() {
                println!("No CAS refs stored under {}", dir.display());
            } else {
                println!("{:<32} {:>6} {:>12}", "NAME", "FILES", "BYTES");
                for r in refs {
                    println!("{:<32} {:>6} {:>12}", r.name, r.files.len(), r.total_bytes);
                }
            }
        }
        CacheAction::Verify {
            name,
            cas_dir,
            json,
        } => {
            let dir = effective_cas_dir(cas_dir);
            let receipt = CasStore::verify_ref(&dir, &name)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&receipt)?);
            } else {
                println!(
                    "cas verify `{}`: OK ({} file(s), {} bytes)",
                    receipt.name, receipt.verified_files, receipt.verified_bytes
                );
            }
        }
        CacheAction::Rm {
            name,
            cas_dir,
            json,
        } => {
            let dir = effective_cas_dir(cas_dir);
            let removed = CasStore::remove_ref(&dir, &name)?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "name": name,
                        "removed": removed,
                    }))?
                );
            } else {
                println!("cas rm `{name}`: removed={removed}");
            }
        }
        CacheAction::Prune { cas_dir, json } => {
            let dir = effective_cas_dir(cas_dir);
            let receipt = CasStore::prune_unreferenced(&dir)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&receipt)?);
            } else {
                println!(
                    "cas prune: removed {} blob(s) ({} bytes reclaimed), kept {} blob(s)",
                    receipt.removed_blobs, receipt.reclaimed_bytes, receipt.kept_blobs
                );
            }
        }
    }
    Ok(())
}

pub fn handle_config(action: ConfigAction) -> Result<(), Box<dyn std::error::Error>> {
    match action {
        ConfigAction::Show { json } => {
            let path = default_config_path();
            let cfg = load_operator_config()?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "config_path": path,
                        "archive_roots": cfg.archive_roots,
                        "default_staging_dir": cfg.default_staging_dir,
                        "deps_dir": cfg.deps_dir,
                        "default_python": cfg.default_python,
                        "default_gpu_index": cfg.default_gpu_index,
                        "default_runs_dir": cfg.default_runs_dir,
                        "cas_dir": cfg.cas_dir,
                    }))?
                );
            } else {
                println!(
                    "config_path={}",
                    path.as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "(none)".to_string())
                );
                if cfg.archive_roots.is_empty() {
                    println!("archive_roots=(none; set via `anvil-quant setup --archive-root <dir>`)");
                } else {
                    for r in &cfg.archive_roots {
                        println!("archive_root={}", r.display());
                    }
                }
                if let Some(st) = &cfg.default_staging_dir {
                    println!("default_staging_dir={}", st.display());
                }
                if let Some(py) = &cfg.default_python {
                    println!("default_python={}", py.display());
                }
                if let Some(g) = &cfg.default_gpu_index {
                    println!("default_gpu_index={g}");
                }
                if let Some(rd) = &cfg.default_runs_dir {
                    println!("default_runs_dir={}", rd.display());
                }
                if let Some(cd) = &cfg.cas_dir {
                    println!("cas_dir={}", cd.display());
                }
            }
        }
        ConfigAction::Init {
            archive_root,
            staging_dir,
            deps_dir,
            ignition_bin,
            basalt_repo,
            default_python,
            default_gpu_index,
            default_runs_dir,
            cas_dir,
            json,
        } => {
            let path = default_config_path()
                .ok_or("could not determine operator config path (set HOME or ANVIL_QUANT_CONFIG)")?;
            let existing = load_operator_config().unwrap_or_default();
            let cfg = OperatorConfig {
                archive_roots: if archive_root.is_empty() {
                    existing.archive_roots
                } else {
                    archive_root
                },
                default_staging_dir: staging_dir.or(existing.default_staging_dir),
                deps_dir: deps_dir.or(existing.deps_dir),
                ignition_bin: ignition_bin.or(existing.ignition_bin),
                basalt_repo: basalt_repo.or(existing.basalt_repo),
                default_python: default_python.or(existing.default_python),
                default_gpu_index: default_gpu_index.or(existing.default_gpu_index),
                default_runs_dir: default_runs_dir.or(existing.default_runs_dir),
                cas_dir: cas_dir.or(existing.cas_dir),
            };
            save_operator_config(&cfg, &path)?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "saved": path,
                        "config": cfg,
                    }))?
                );
            } else {
                println!("Saved operator config: {}", path.display());
            }
        }
    }
    Ok(())
}

pub fn handle_models(action: ModelsAction) -> Result<(), Box<dyn std::error::Error>> {
    match action {
        ModelsAction::List {
            search,
            archive_root,
            json,
        } => {
            let mut roots = load_operator_config()?.archive_roots;
            for r in archive_root {
                if !roots.contains(&r) {
                    roots.push(r);
                }
            }
            let needle = search.as_deref().map(str::to_ascii_lowercase);
            let models: Vec<_> = discover_archived_models(&roots)
                .into_iter()
                .filter(|m| {
                    needle
                        .as_deref()
                        .is_none_or(|q| m.repo_id.to_ascii_lowercase().contains(q))
                })
                .collect();
            if json {
                println!("{}", serde_json::to_string_pretty(&models)?);
            } else if models.is_empty() {
                println!("No archived models found. Configure roots with `anvil-quant setup --archive-root <dir>`.");
            } else {
                for m in &models {
                    let rev = m.revision.as_deref().unwrap_or("-");
                    let gb = (m.total_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
                    println!(
                        "{:<52} rev={:<10} format={:<11} shards={:<2} size={:>6.2}GiB sha256={} path={}",
                        m.repo_id,
                        &rev[..rev.len().min(8)],
                        m.format,
                        m.shard_count,
                        gb,
                        if m.has_sha256sums { "yes" } else { "no" },
                        m.path.display()
                    );
                }
            }
        }
        ModelsAction::Fetch {
            spec,
            dest,
            source,
            archive_root,
            index,
            dry_run,
            json,
        } => {
            let mut roots = load_operator_config()?.archive_roots;
            for r in archive_root {
                if !roots.contains(&r) {
                    roots.push(r);
                }
            }
            let resolved = match source {
                SourceArg::Hf => {
                    let (repo_id, revision) = split_repo_spec(&spec);
                    ModelSourceResolution::HuggingFace { repo_id, revision }
                }
                SourceArg::Archive => {
                    let r = resolve_model_source(&spec, &roots);
                    if matches!(r, ModelSourceResolution::HuggingFace { .. }) {
                        return Err(format!("model '{spec}' was not found in configured archive roots").into());
                    }
                    r
                }
                SourceArg::Auto => resolve_model_source(&spec, &roots),
            };
            match resolved {
                ModelSourceResolution::LocalDir { path }
                | ModelSourceResolution::ArchiveHit {
                    model: ArchivedModel { path, .. },
                } => {
                    if dry_run {
                        let msg = serde_json::json!({
                            "dry_run": true,
                            "source": "archive",
                            "source_path": path,
                            "dest": dest,
                            "has_sha256sums": path.join("SHA256SUMS").is_file(),
                        });
                        if json {
                            println!("{}", serde_json::to_string_pretty(&msg)?);
                        } else {
                            println!(
                                "[dry-run] source=archive path={} -> dest={}",
                                path.display(),
                                dest.display()
                            );
                        }
                    } else {
                        if !path.join("SHA256SUMS").is_file() {
                            generate_sha256sums(&path)?;
                        }
                        let plan = plan_dedup_stage(&path, &index)?;
                        let receipt = execute_stage_plan(&plan, &dest)?;
                        if json {
                            println!("{}", serde_json::to_string_pretty(&receipt)?);
                        } else {
                            println!(
                                "fetched=archive source={} dest={} total_files={} hardlinked={} copied={}",
                                path.display(),
                                receipt.target_dir.display(),
                                receipt.total_files,
                                receipt.hardlinked_files,
                                receipt.copied_files
                            );
                        }
                    }
                }
                ModelSourceResolution::HuggingFace { repo_id, revision } => {
                    let mut cmd = std::process::Command::new("hf");
                    cmd.args(["download", &repo_id]);
                    if let Some(ref rev) = revision {
                        cmd.args(["--revision", rev]);
                    }
                    cmd.args(["--local-dir", &dest.display().to_string()]);
                    let desc = format!(
                        "hf download {}{} --local-dir {}",
                        repo_id,
                        revision
                            .as_deref()
                            .map(|r| format!(" --revision {r}"))
                            .unwrap_or_default(),
                        dest.display()
                    );
                    if dry_run {
                        if json {
                            println!(
                                "{}",
                                serde_json::to_string_pretty(&serde_json::json!({
                                    "dry_run": true,
                                    "source": "huggingface",
                                    "command": desc,
                                }))?
                            );
                        } else {
                            println!("[dry-run] source=huggingface cmd=\"{desc}\"");
                        }
                    } else {
                        let status = cmd.status()?;
                        if !status.success() {
                            return Err(format!("Hugging Face download failed ({status}): {desc}").into());
                        }
                        let hashed = generate_sha256sums(&dest)?;
                        if json {
                            println!(
                                "{}",
                                serde_json::to_string_pretty(&serde_json::json!({
                                    "source": "huggingface",
                                    "repo_id": repo_id,
                                    "revision": revision,
                                    "dest": dest,
                                    "sha256sums_files": hashed,
                                }))?
                            );
                        } else {
                            println!(
                                "fetched=huggingface repo={} dest={} sha256sums_files={}",
                                repo_id,
                                dest.display(),
                                hashed
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

pub fn handle_deps(action: DepsAction) -> Result<(), Box<dyn std::error::Error>> {
    let script = runner::resolve_adapter_script("deps_manager.py")?;
    let manifest = script
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .map(|r| r.join("profiles/upstreams.toml"))
        .unwrap_or_else(|| PathBuf::from("profiles/upstreams.toml"));
    let op_cfg = load_operator_config().unwrap_or_default();
    let (verb, deps_dir, only, json) = match action {
        DepsAction::List {
            deps_dir,
            only,
            json,
        } => ("list", deps_dir, only, json),
        DepsAction::Sync {
            deps_dir,
            only,
            json,
        } => ("sync", deps_dir, only, json),
    };
    let resolved_dir = deps_dir
        .or(op_cfg.deps_dir)
        .unwrap_or_else(|| PathBuf::from("./deps"));
    let mut cmd = std::process::Command::new("python3");
    cmd.arg(script).args([
        verb,
        "--manifest",
        &manifest.display().to_string(),
        "--deps-dir",
        &resolved_dir.display().to_string(),
    ]);
    if let Some(o) = only {
        cmd.args(["--only", &o]);
    }
    if json {
        cmd.arg("--json");
    }
    let status = cmd.status()?;
    if !status.success() {
        return Err(format!("deps {verb} failed ({status})").into());
    }
    Ok(())
}
