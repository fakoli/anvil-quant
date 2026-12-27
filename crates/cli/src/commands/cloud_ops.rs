//! Calibration builder/firewall, cloud job manifests, packets, and endpoint benchmarking.

use std::path::PathBuf;

use anvil_quant_core::{create_cloud_packet, load_run, save_run};

use crate::args::{CalibAction, JobAction, PacketAction};
use crate::commands::resolve_runs_dir;
use crate::{gpu_guard, runner};

pub fn handle_calib(action: CalibAction) -> Result<(), Box<dyn std::error::Error>> {
    let script = runner::resolve_adapter_script("calib_builder.py")?;
    match action {
        CalibAction::Build {
            input,
            output,
            include_fim,
            include_multilingual,
        } => {
            let mut args = vec![
                "build".to_string(),
                "--output".to_string(),
                output.display().to_string(),
            ];
            if let Some(i) = input {
                args.push("--input".to_string());
                args.push(i.display().to_string());
            }
            if include_fim {
                args.push("--include-fim".to_string());
            }
            if include_multilingual {
                args.push("--include-multilingual".to_string());
            }
            let status = std::process::Command::new("python3").arg(&script).args(&args).status()?;
            if !status.success() {
                return Err(format!("calib build failed ({status})").into());
            }
        }
        CalibAction::Audit {
            input,
            sealed_eval,
            out,
            license_audit_out,
            min_raw_share,
        } => {
            let mut args = vec![
                "audit".to_string(),
                "--input".to_string(),
                input.display().to_string(),
                "--min-raw-share".to_string(),
                format!("{min_raw_share}"),
            ];
            if let Some(s) = sealed_eval {
                args.push("--sealed-eval".to_string());
                args.push(s.display().to_string());
            }
            if let Some(o) = out {
                args.push("--out".to_string());
                args.push(o.display().to_string());
            }
            if let Some(lo) = license_audit_out {
                args.push("--license-audit-out".to_string());
                args.push(lo.display().to_string());
            }
            let status = std::process::Command::new("python3").arg(&script).args(&args).status()?;
            if !status.success() {
                return Err(format!("calib audit rejected corpus ({status})").into());
            }
        }
        CalibAction::Trace {
            model,
            input,
            output,
            max_rows,
            max_new_tokens,
            device,
            gpu_index,
            force_gpu,
            python,
        } => {
            let resolved_gpu = gpu_guard::resolve_gpu_index(&gpu_index, device.as_str(), force_gpu)?;
            let args = vec![
                "trace".to_string(),
                "--model".to_string(),
                model.display().to_string(),
                "--input".to_string(),
                input.display().to_string(),
                "--output".to_string(),
                output.display().to_string(),
                "--max-rows".to_string(),
                max_rows.to_string(),
                "--max-new-tokens".to_string(),
                max_new_tokens.to_string(),
                "--device".to_string(),
                device.as_str().to_string(),
                "--gpu-index".to_string(),
                resolved_gpu.to_string(),
            ];
            runner::run_adapter(&script, &args, device.as_str(), resolved_gpu, python.as_deref(), false)?;
        }
    }
    Ok(())
}

pub fn handle_job(action: JobAction) -> Result<(), Box<dyn std::error::Error>> {
    match action {
        JobAction::Ptq {
            recipe,
            calib_dataset,
            samples,
            seq_len,
            bvt_repo,
            model_dir,
            calib_dir,
            out_dir,
            pack_hf_dir,
            codebook,
            quality,
            gpus,
            execute,
            out,
        } => {
            let script = runner::resolve_adapter_script("bvt_ptq_job.py")?;
            let mut cmd = std::process::Command::new("python3");
            cmd.arg(script).args([
                "--recipe",
                &recipe.display().to_string(),
                "--samples",
                &samples.to_string(),
                "--seq-len",
                &seq_len.to_string(),
                "--codebook",
                &codebook,
                "--quality",
                &quality,
                "--gpus",
                &gpus,
            ]);
            if let Some(ds) = calib_dataset {
                cmd.args(["--calib-dataset", &ds]);
            }
            if let Some(r) = bvt_repo {
                cmd.args(["--bvt-repo", &r.display().to_string()]);
            }
            if let Some(m) = model_dir {
                cmd.args(["--model-dir", &m.display().to_string()]);
            }
            if let Some(c) = calib_dir {
                cmd.args(["--calib-dir", &c.display().to_string()]);
            }
            if let Some(d) = out_dir {
                cmd.args(["--out-dir", &d.display().to_string()]);
            }
            if let Some(p) = pack_hf_dir {
                cmd.args(["--pack-hf-dir", &p.display().to_string()]);
            }
            if execute {
                cmd.arg("--execute");
            }
            if let Some(o) = out {
                cmd.args(["--out", &o.display().to_string()]);
            }
            let status = cmd.status()?;
            if !status.success() {
                return Err(format!("job ptq failed ({status})").into());
            }
        }
        JobAction::Qad {
            recipe,
            teacher_repo,
            student_repo,
            budget_usd,
            bits,
            steps,
            kl_mode,
            out,
        } => {
            let script = runner::resolve_adapter_script("qad_cloud_packet.py")?;
            let mut cmd = std::process::Command::new("python3");
            cmd.arg(script).args([
                "--recipe",
                &recipe.display().to_string(),
                "--teacher-repo",
                &teacher_repo,
                "--student-repo",
                &student_repo,
                "--budget-usd",
                &budget_usd.to_string(),
                "--bits",
                &bits.to_string(),
                "--steps",
                &steps.to_string(),
                "--kl-mode",
                &kl_mode,
            ]);
            if let Some(o) = out {
                cmd.args(["--out", &o.display().to_string()]);
            }
            let status = cmd.status()?;
            if !status.success() {
                return Err(format!("job qad failed ({status})").into());
            }
        }
        JobAction::Drafter {
            method,
            model,
            output,
            repo_dir,
            gpus,
            steps,
            max_seq_len,
            execute,
            out,
        } => {
            let script = runner::resolve_adapter_script("drafter_job.py")?;
            let mut cmd = std::process::Command::new("python3");
            cmd.arg(script).args([
                "--method",
                &method,
                "--model",
                &model.display().to_string(),
                "--output",
                &output.display().to_string(),
                "--gpus",
                &gpus,
                "--steps",
                &steps.to_string(),
                "--max-seq-len",
                &max_seq_len.to_string(),
            ]);
            if let Some(r) = repo_dir {
                cmd.args(["--repo-dir", &r.display().to_string()]);
            }
            if execute {
                cmd.arg("--execute");
            }
            if let Some(o) = out {
                cmd.args(["--out", &o.display().to_string()]);
            }
            let status = cmd.status()?;
            if !status.success() {
                return Err(format!("job drafter failed ({status})").into());
            }
        }
    }
    Ok(())
}

pub fn handle_packet(action: PacketAction) -> Result<(), Box<dyn std::error::Error>> {
    match action {
        PacketAction::Create {
            profile,
            model_repo,
            budget_usd,
            out,
        } => {
            let (dir, manifest) = create_cloud_packet(&profile, &model_repo, budget_usd, &out)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "packet_dir": dir,
                    "manifest": manifest,
                }))?
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn handle_bench(
    base_url: String,
    model: String,
    label: String,
    test_anthropic: bool,
    quick: bool,
    stability: bool,
    concurrency: String,
    only_concurrency: bool,
    out: Option<PathBuf>,
    run_id: Option<String>,
    runs_dir: Option<PathBuf>,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let script = runner::resolve_adapter_script("bench_endpoint.py")?;
    let mut cmd = std::process::Command::new("python3");
    cmd.arg(script).args([
        "--base-url",
        &base_url,
        "--model",
        &model,
        "--label",
        &label,
        "--concurrency",
        &concurrency,
    ]);
    if test_anthropic {
        cmd.arg("--test-anthropic");
    }
    if quick {
        cmd.arg("--quick");
    }
    if stability {
        cmd.arg("--stability");
    }
    if only_concurrency {
        cmd.arg("--only-concurrency");
    }
    if let Some(o) = out {
        cmd.args(["--out", &o.display().to_string()]);
    }
    if json {
        cmd.arg("--json");
    }
    let status = cmd.status()?;
    if let Some(id) = run_id {
        let dir = resolve_runs_dir(runs_dir);
        if let Ok(mut rec) = load_run(&dir, &id) {
            rec.metadata.insert(
                "runtime_smoke_passed".to_string(),
                if status.success() { "true" } else { "false" }.to_string(),
            );
            let _ = save_run(&dir, &rec);
        }
    }
    if !status.success() {
        return Err(format!("bench failed ({status})").into());
    }
    Ok(())
}
