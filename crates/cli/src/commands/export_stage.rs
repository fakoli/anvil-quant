//! Export, verify-export, deduplicated staging, and Ed25519 manifest signing commands.

use std::path::PathBuf;

use anvil_quant_core::{
    execute_stage_plan, generate_ed25519_keypair, generate_sha256sums, load_run,
    plan_dedup_stage, plan_dedup_stage_with_options, save_run, sign_directory_manifest,
    verify_directory_signature,
};

use crate::args::{DeviceArg, ExportTargetArg, SignAction, StageAction};
use crate::commands::resolve_runs_dir;
use crate::{gpu_guard, runner};

#[allow(clippy::too_many_arguments)]
pub fn handle_export(
    target: ExportTargetArg,
    recipe: Option<PathBuf>,
    source: PathBuf,
    output: PathBuf,
    bits: u8,
    group_size: usize,
    target_bpw: f64,
    heal: bool,
    external: bool,
    ignition_bin: String,
    form: String,
    deployment: Option<String>,
    gpus: Option<String>,
    basalt_repo: Option<PathBuf>,
    workers: usize,
    python: Option<PathBuf>,
    calibrated: bool,
    run_id: Option<String>,
    runs_dir: Option<PathBuf>,
    execute: bool,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let script = runner::resolve_adapter_script("export_model.py")?;
    let mut args = vec![
        "--target".to_string(),
        target.as_str().to_string(),
        "--source".to_string(),
        source.display().to_string(),
        "--output".to_string(),
        output.display().to_string(),
        "--bits".to_string(),
        bits.to_string(),
        "--group-size".to_string(),
        group_size.to_string(),
        "--target-bpw".to_string(),
        format!("{target_bpw:.2}"),
        "--ignition-bin".to_string(),
        ignition_bin,
        "--form".to_string(),
        form,
        "--workers".to_string(),
        workers.to_string(),
    ];
    if heal {
        args.push("--heal".to_string());
    }
    if calibrated {
        args.push("--calibrated".to_string());
    }
    if external {
        args.push("--external".to_string());
    }
    if let Some(r) = recipe {
        args.push("--recipe".to_string());
        args.push(r.display().to_string());
    }
    if let Some(d) = deployment {
        args.push("--deployment".to_string());
        args.push(d);
    }
    if let Some(g) = gpus {
        args.push("--gpus".to_string());
        args.push(g);
    }
    if let Some(b) = basalt_repo {
        args.push("--basalt-repo".to_string());
        args.push(b.display().to_string());
    }
    if execute {
        args.push("--execute".to_string());
    }
    if json {
        args.push("--json".to_string());
    }
    if execute && target.uses_native_torch() && !external {
        runner::run_adapter(&script, &args, "cpu", 0, python.as_deref(), false)?;
    } else {
        let status = std::process::Command::new("python3").arg(script).args(&args).status()?;
        if !status.success() {
            return Err(format!("export failed ({status})").into());
        }
    }
    if execute
        && let Some(id) = run_id
    {
        let dir = resolve_runs_dir(runs_dir);
        if let Ok(mut rec) = load_run(&dir, &id) {
            rec.exported_path = Some(output);
            rec.export_target = Some(target.as_str().to_string());
            save_run(&dir, &rec)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn handle_verify_export(
    teacher: PathBuf,
    exported: PathBuf,
    target: String,
    corpus: Option<PathBuf>,
    plant_fault: bool,
    runtime_url: Option<String>,
    runtime_model: Option<String>,
    device: DeviceArg,
    gpu_index_spec: String,
    force_gpu: bool,
    python: Option<PathBuf>,
    run_id: Option<String>,
    runs_dir: Option<PathBuf>,
    dry_run: bool,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let gpu_index = if dry_run {
        gpu_guard::resolve_gpu_index(&gpu_index_spec, device.as_str(), force_gpu).unwrap_or(0)
    } else {
        gpu_guard::resolve_gpu_index(&gpu_index_spec, device.as_str(), force_gpu)?
    };
    let script = runner::resolve_adapter_script("verify_exports.py")?;
    let mut args = vec![
        "--teacher".to_string(),
        teacher.display().to_string(),
        "--exported".to_string(),
        exported.display().to_string(),
        "--target".to_string(),
        target.clone(),
        "--device".to_string(),
        device.as_str().to_string(),
        "--gpu-index".to_string(),
        gpu_index.to_string(),
    ];
    if plant_fault {
        args.push("--plant-fault".to_string());
    }
    if let Some(u) = runtime_url {
        args.push("--runtime-url".to_string());
        args.push(u);
    }
    if let Some(m) = runtime_model {
        args.push("--runtime-model".to_string());
        args.push(m);
    }
    if let Some(c) = corpus {
        args.push("--corpus".to_string());
        args.push(c.display().to_string());
    }
    if json {
        args.push("--json".to_string());
    }
    let res = runner::run_adapter(&script, &args, device.as_str(), gpu_index, python.as_deref(), dry_run);
    if !dry_run
        && !plant_fault
        && let Some(id) = run_id
    {
        let dir = resolve_runs_dir(runs_dir);
        if let Ok(mut rec) = load_run(&dir, &id) {
            rec.export_target.get_or_insert(target);
            rec.exported_path.get_or_insert(exported);
            rec.metadata.insert(
                "verify_export_passed".to_string(),
                if res.is_ok() { "true" } else { "false" }.to_string(),
            );
            let _ = save_run(&dir, &rec);
        }
    }
    res
}

pub fn handle_stage(action: StageAction) -> Result<(), Box<dyn std::error::Error>> {
    match action {
        StageAction::Plan {
            source,
            index,
            auto_hash,
            json,
        } => {
            let plan = plan_dedup_stage_with_options(&source, &index, auto_hash)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&plan)?);
            } else {
                println!(
                    "total_files={} hardlinked={} copied={}",
                    plan.actions.len(),
                    plan.hardlinked_files,
                    plan.copied_files
                );
            }
        }
        StageAction::Apply {
            source,
            dest,
            index,
            auto_hash,
            json,
        } => {
            if auto_hash && !source.join("SHA256SUMS").is_file() {
                let hashed = generate_sha256sums(&source)?;
                if !json {
                    println!("Generated SHA256SUMS ({hashed} file(s)) in {}", source.display());
                }
            }
            let plan = plan_dedup_stage(&source, &index)?;
            let receipt = execute_stage_plan(&plan, &dest)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&receipt)?);
            } else {
                println!(
                    "staged={} total_files={} hardlinked={} copied={}",
                    receipt.target_dir.display(),
                    receipt.total_files,
                    receipt.hardlinked_files,
                    receipt.copied_files
                );
            }
        }
    }
    Ok(())
}

pub fn handle_sign(action: SignAction) -> Result<(), Box<dyn std::error::Error>> {
    match action {
        SignAction::Keygen {
            publisher,
            priv_out,
            pub_out,
        } => {
            let profile = generate_ed25519_keypair(&publisher, &priv_out, &pub_out)?;
            println!("{}", serde_json::to_string_pretty(&profile)?);
        }
        SignAction::Sign {
            dir,
            publisher,
            priv_key,
        } => {
            let (path, env) = sign_directory_manifest(&dir, &publisher, &priv_key)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "signature_file": path,
                    "envelope": env,
                }))?
            );
        }
        SignAction::Verify { dir, pub_key } => {
            let env = verify_directory_signature(&dir, &pub_key)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "verified": true,
                    "publisher": env.publisher,
                    "key_sha256": env.key_sha256,
                }))?
            );
        }
    }
    Ok(())
}
