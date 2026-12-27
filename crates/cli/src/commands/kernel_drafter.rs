//! Custom GPU kernel workbench and speculative drafter training commands.

use std::path::PathBuf;

use anvil_quant_cuda_lab::{quantize_dequantize_blockwise_cpu, synthetic_signal};

use crate::args::{DeviceArg, KernelAction};
use crate::{gpu_guard, runner};

pub fn handle_kernel(action: KernelAction) -> Result<(), Box<dyn std::error::Error>> {
    match action {
        KernelAction::Bench {
            size,
            bits,
            group_size,
            json,
        } => {
            let input = synthetic_signal(size);
            let (_out, report) = quantize_dequantize_blockwise_cpu(&input, bits, group_size)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "backend={} elements={} bits={} group={} mse={:.6e} max_err={:.6e} sqnr={:.2}dB elapsed={:.3}ms",
                    report.backend,
                    report.elements,
                    report.bits,
                    report.group_size,
                    report.mse,
                    report.max_abs_err,
                    report.sqnr_db,
                    report.elapsed_ms
                );
            }
        }
        KernelAction::List { json } => {
            let script = runner::resolve_adapter_script("kernel_workbench.py")?;
            let mut cmd = std::process::Command::new("python3");
            cmd.arg(script).arg("list");
            if json {
                cmd.arg("--json");
            }
            let status = cmd.status()?;
            if !status.success() {
                return Err(format!("kernel list failed ({status})").into());
            }
        }
        KernelAction::New {
            name,
            kind,
            output,
        } => {
            let script = runner::resolve_adapter_script("kernel_workbench.py")?;
            let status = std::process::Command::new("python3")
                .arg(script)
                .args([
                    "new",
                    "--name",
                    &name,
                    "--kind",
                    &kind,
                    "--output",
                    &output.display().to_string(),
                ])
                .status()?;
            if !status.success() {
                return Err(format!("kernel new failed ({status})").into());
            }
        }
        KernelAction::Verify {
            kernel,
            n,
            k,
            group_size,
            warmup,
            iters,
            device,
            gpu_index,
            force_gpu,
            python,
            dry_run,
            json,
        } => {
            let resolved_gpu = if dry_run {
                gpu_guard::resolve_gpu_index(&gpu_index, device.as_str(), force_gpu).unwrap_or(0)
            } else {
                gpu_guard::resolve_gpu_index(&gpu_index, device.as_str(), force_gpu)?
            };
            let script = runner::resolve_adapter_script("kernel_workbench.py")?;
            let mut args = vec![
                "verify".to_string(),
                "--kernel".to_string(),
                kernel,
                "--n".to_string(),
                n.to_string(),
                "--k".to_string(),
                k.to_string(),
                "--group-size".to_string(),
                group_size.to_string(),
                "--warmup".to_string(),
                warmup.to_string(),
                "--iters".to_string(),
                iters.to_string(),
                "--device".to_string(),
                device.as_str().to_string(),
                "--gpu-index".to_string(),
                resolved_gpu.to_string(),
            ];
            if json {
                args.push("--json".to_string());
            }
            runner::run_adapter(&script, &args, device.as_str(), resolved_gpu, python.as_deref(), dry_run)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn handle_train_drafter(
    model: PathBuf,
    output: PathBuf,
    steps: usize,
    lr: f64,
    draft_k: usize,
    eval_tokens: usize,
    verify_rollback: bool,
    corpus: Option<PathBuf>,
    max_seq_len: usize,
    device: DeviceArg,
    gpu_index_spec: String,
    force_gpu: bool,
    python: Option<PathBuf>,
    dry_run: bool,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let gpu_index = if dry_run {
        gpu_guard::resolve_gpu_index(&gpu_index_spec, device.as_str(), force_gpu).unwrap_or(0)
    } else {
        gpu_guard::resolve_gpu_index(&gpu_index_spec, device.as_str(), force_gpu)?
    };
    let script = runner::resolve_adapter_script("train_drafter.py")?;
    let mut args = vec![
        "--model".to_string(),
        model.display().to_string(),
        "--output".to_string(),
        output.display().to_string(),
        "--steps".to_string(),
        steps.to_string(),
        "--lr".to_string(),
        lr.to_string(),
        "--draft-k".to_string(),
        draft_k.to_string(),
        "--eval-tokens".to_string(),
        eval_tokens.to_string(),
        "--max-seq-len".to_string(),
        max_seq_len.to_string(),
        "--device".to_string(),
        device.as_str().to_string(),
        "--gpu-index".to_string(),
        gpu_index.to_string(),
    ];
    if verify_rollback {
        args.push("--verify-rollback".to_string());
    }
    if let Some(c) = corpus {
        args.push("--corpus".to_string());
        args.push(c.display().to_string());
    }
    if json {
        args.push("--json".to_string());
    }
    runner::run_adapter(&script, &args, device.as_str(), gpu_index, python.as_deref(), dry_run)
}
