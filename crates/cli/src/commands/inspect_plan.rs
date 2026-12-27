//! Inspection, planning, budgeting, recipe validation, preflight, GPU doctor, and glossary commands.

use std::path::{Path, PathBuf};

use anvil_quant_core::{
    BudgetRequest, GlossaryEntry, PlanRequest, all_terms, estimate_budget, format_plan_text,
    inspect_basalt_path, inspect_path, load_and_validate_recipe, lookup_term, plan_model_dir,
    run_preflight, search_terms,
};
use anvil_quant_cuda_lab::probe_devices;

use crate::args::{GpuAction, RecipeAction};
use crate::gpu_guard;

fn format_glossary_entry(entry: &GlossaryEntry) -> String {
    let aliases = if entry.aliases.is_empty() {
        "-".to_string()
    } else {
        entry.aliases.join(", ")
    };
    format!(
        "{} ({}) [{}]\n  Aliases:      {}\n  Plain English: {}\n  Analogy:       {}\n  Rule of thumb: {}\n  Try next:      {}",
        entry.title,
        entry.term,
        entry.category,
        aliases,
        entry.plain_english,
        entry.analogy,
        entry.rule_of_thumb,
        entry.related_command
    )
}

pub fn handle_explain(
    term: Option<String>,
    list: bool,
    search: Option<String>,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if list || (term.is_none() && search.is_none()) {
        let terms = all_terms();
        if json {
            println!("{}", serde_json::to_string_pretty(terms)?);
        } else {
            for entry in terms {
                println!("{:<20} [{}] {}", entry.term, entry.category, entry.title);
            }
        }
    } else if let Some(query) = search {
        let matches = search_terms(&query);
        if json {
            println!("{}", serde_json::to_string_pretty(&matches)?);
        } else if matches.is_empty() {
            println!("No glossary entries matched '{query}'. Run `anvil-quant explain --list` to browse all terms.");
        } else {
            for (idx, entry) in matches.iter().enumerate() {
                if idx > 0 {
                    println!();
                }
                println!("{}", format_glossary_entry(entry));
            }
        }
    } else if let Some(raw_term) = term {
        if let Some(entry) = lookup_term(&raw_term) {
            if json {
                println!("{}", serde_json::to_string_pretty(entry)?);
            } else {
                println!("{}", format_glossary_entry(entry));
            }
        } else {
            let suggestions = search_terms(&raw_term);
            if json {
                return Err(format!("unknown term '{raw_term}'").into());
            }
            eprintln!("No exact glossary entry for '{raw_term}'.");
            if suggestions.is_empty() {
                eprintln!("Run `anvil-quant explain --list` to see all available terms.");
            } else {
                eprintln!("Did you mean:");
                for entry in suggestions.iter().take(5) {
                    eprintln!("  - {} ({})", entry.term, entry.title);
                }
            }
            return Err(format!("unknown glossary term '{raw_term}'").into());
        }
    }
    Ok(())
}

pub fn handle_recipe(action: RecipeAction) -> Result<(), Box<dyn std::error::Error>> {
    match action {
        RecipeAction::Validate { file, json } => {
            let report = load_and_validate_recipe(&file)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "recipe={} target={:?} resolved_isa={:?} valid={} weights_per_gpu={:.2}GiB kv_tokens={}",
                    report.name,
                    report.target_arch,
                    report.resolved_isa,
                    report.valid,
                    report.budget.weights_gib_per_gpu,
                    report.budget.estimated_kv_tokens
                );
                for w in &report.warnings {
                    println!("warning: {w}");
                }
            }
            if !report.valid {
                return Err("recipe VRAM budget is infeasible".into());
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn handle_budget(
    params_b: f64,
    bpw: f64,
    tp: u32,
    dcp: u32,
    vram_gib: f64,
    mtp_gib: f64,
    vision_gib: f64,
    kv_bytes_per_tok: u64,
    overhead_gib: f64,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let est = estimate_budget(&BudgetRequest {
        params_b,
        bpw,
        mtp_gib,
        vision_gib,
        tp,
        dcp,
        vram_gib_per_gpu: vram_gib,
        kv_bytes_per_token: kv_bytes_per_tok,
        runtime_overhead_gib: overhead_gib,
    })?;
    if json {
        println!("{}", serde_json::to_string_pretty(&est)?);
    } else {
        println!(
            "feasible={} weights_total={:.2}GiB weights_per_gpu={:.2}GiB kv_headroom={:.2}GiB/GPU est_kv_tokens={}",
            est.feasible,
            est.weights_gib_total,
            est.weights_gib_per_gpu,
            est.kv_headroom_gib_per_gpu,
            est.estimated_kv_tokens
        );
        for note in &est.notes {
            println!("note: {note}");
        }
    }
    Ok(())
}

fn is_basalt_target(path: &Path) -> bool {
    if path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("basalt")) {
        return true;
    }
    if path.is_dir()
        && let Ok(entries) = std::fs::read_dir(path)
    {
        for e in entries.flatten() {
            if e.path()
                .extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| x.eq_ignore_ascii_case("basalt"))
            {
                return true;
            }
        }
    }
    false
}

pub fn handle_inspect(path: &Path, json: bool) -> Result<(), Box<dyn std::error::Error>> {
    if is_basalt_target(path) {
        handle_inspect_basalt(path, json)
    } else {
        handle_inspect_safetensors(path, json)
    }
}

pub fn handle_inspect_safetensors(path: &Path, json: bool) -> Result<(), Box<dyn std::error::Error>> {
    let summary = inspect_path(path)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        println!(
            "files={} tensors={} total_bytes={} total_params={} dtypes={:?}",
            summary.file_count,
            summary.tensor_count,
            summary.total_bytes,
            summary.total_params,
            summary.dtypes
        );
    }
    Ok(())
}

pub fn handle_inspect_basalt(path: &Path, json: bool) -> Result<(), Box<dyn std::error::Error>> {
    let summaries = inspect_basalt_path(path)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&summaries)?);
    } else {
        for s in &summaries {
            let gib = (s.file_bytes_actual as f64) / (1024.0 * 1024.0 * 1024.0);
            println!(
                "file={} version={} part={}/{} size={:.2}GiB truncated={} sections={}",
                s.path.display(),
                s.format_version,
                s.part + 1,
                u16::from(s.extra_parts) + 1,
                gib,
                s.truncated,
                s.section_count
            );
            println!(
                "  model={} arch={} tensors={} license={}",
                s.model_name.as_deref().unwrap_or("-"),
                s.architecture.as_deref().unwrap_or("-"),
                s.tensor_count
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| "-".to_string()),
                s.license.as_deref().unwrap_or("-"),
            );
        }
    }
    Ok(())
}

fn check_nvrtc_available() -> bool {
    std::process::Command::new("ldconfig")
        .arg("-p")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .is_some_and(|o| String::from_utf8_lossy(&o.stdout).contains("libnvrtc.so"))
}

pub fn handle_gpu(action: GpuAction) -> Result<(), Box<dyn std::error::Error>> {
    match action {
        GpuAction::Probe { json } => {
            let devices = probe_devices()?;
            if json {
                println!("{}", serde_json::to_string_pretty(&devices)?);
            } else {
                for d in &devices {
                    println!(
                        "gpu={} name=\"{}\" sm={}.{} vram={}MiB sms={} shmem={}B isa={:?}",
                        d.index,
                        d.name,
                        d.compute_major,
                        d.compute_minor,
                        d.total_vram_mib,
                        d.sm_count,
                        d.max_shared_mem_per_block_bytes,
                        d.isa_class
                    );
                }
            }
        }
        GpuAction::Doctor { json } => {
            let devices = probe_devices();
            let nvrtc_ok = check_nvrtc_available();
            let mem_list = gpu_guard::query_gpus();
            match devices {
                Ok(list) => {
                    let entries: Vec<serde_json::Value> = list
                        .iter()
                        .map(|d| {
                            let info = mem_list.iter().find(|m| m.index == d.index);
                            let (used_mib, free_mib) = info
                                .map(|m| (m.used_mib, m.free_mib))
                                .unwrap_or((0, d.total_vram_mib));
                            let busy = free_mib < 4096;
                            serde_json::json!({
                                "index": d.index,
                                "name": d.name,
                                "sm": format!("{}.{}", d.compute_major, d.compute_minor),
                                "isa_class": d.isa_class,
                                "used_mib": used_mib,
                                "free_mib": free_mib,
                                "recommended_for_quant": !busy,
                                "status": if busy { "BUSY (protected)" } else { "FREE (ready)" },
                            })
                        })
                        .collect();
                    let first_free = entries
                        .iter()
                        .find(|e| e["recommended_for_quant"].as_bool().unwrap_or(false))
                        .and_then(|e| e["index"].as_u64());
                    let recommended_flag = match first_free {
                        Some(idx) => format!("--device cuda --gpu-index {idx}"),
                        None => "--device cpu".to_string(),
                    };
                    let payload = serde_json::json!({
                        "driver_ok": true,
                        "nvrtc_available": nvrtc_ok,
                        "recommended_flags": recommended_flag,
                        "gpus": entries,
                    });
                    if json {
                        println!("{}", serde_json::to_string_pretty(&payload)?);
                    } else {
                        println!("GPU Doctor: CUDA driver OK ({} device(s))", list.len());
                        for e in &entries {
                            println!(
                                "  gpu={} sm={} used={}MiB free={}MiB status={}",
                                e["index"],
                                e["sm"],
                                e["used_mib"],
                                e["free_mib"],
                                e["status"].as_str().unwrap_or("")
                            );
                        }
                        println!("  Recommended flags: {recommended_flag} (default --gpu-index auto picks the freest GPU)");
                        println!(
                            "  NVRTC (optional): {}",
                            if nvrtc_ok { "AVAILABLE" } else { "NOT FOUND (safe to ignore)" }
                        );
                    }
                }
                Err(err) => {
                    if json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&serde_json::json!({
                                "driver_ok": false,
                                "nvrtc_available": nvrtc_ok,
                                "error": err.to_string(),
                            }))?
                        );
                    } else {
                        println!("GPU Doctor: CUDA driver probe unavailable ({err})");
                    }
                }
            }
        }
    }
    Ok(())
}

pub fn handle_preflight(seconds: u64, json: bool) -> Result<(), Box<dyn std::error::Error>> {
    let caps: Vec<(u32, u32)> = probe_devices()
        .map(|devs| {
            devs.into_iter()
                .map(|d| (d.compute_major.max(0) as u32, d.compute_minor.max(0) as u32))
                .collect()
        })
        .unwrap_or_default();
    let cuda_ver = std::process::Command::new("nvcc")
        .arg("--version")
        .output()
        .ok()
        .and_then(|o| {
            let s = String::from_utf8_lossy(&o.stdout);
            s.split("release ")
                .nth(1)?
                .split(',')
                .next()
                .map(|v| v.trim().to_string())
        });
    let report = run_preflight(seconds, &caps, cuda_ver);
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "Preflight: ok={} page_size={}B pcie_devices={} flapping={} aer_fatal+={} aer_nonfatal+={}",
            report.ok,
            report.os_page_size_bytes,
            report.pcie_stability.devices_checked,
            report.pcie_stability.flapping_devices.len(),
            report.pcie_stability.aer_fatal_delta,
            report.pcie_stability.aer_nonfatal_delta,
        );
        for w in &report.warnings {
            println!("  ! {w}");
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn handle_plan(
    model: PathBuf,
    vram_gib: f64,
    tp: u32,
    dcp: u32,
    target_bpw: f64,
    hadamard_block: u64,
    non_sm120: bool,
    host_ram_tables_gib: Option<f64>,
    vision_gib: Option<f64>,
    drafter_gib: Option<f64>,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let req = PlanRequest {
        vram_gib_per_gpu: vram_gib,
        tp,
        dcp,
        target_bpw,
        hadamard_block,
        is_sm120: !non_sm120,
        runtime_overhead_gib: 2.0,
        host_ram_tables_gib: host_ram_tables_gib.unwrap_or(0.0),
        vision_gib: vision_gib.unwrap_or(0.0),
        drafter_gib: drafter_gib.unwrap_or(0.0),
    };
    let report = plan_model_dir(&model, &req)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", format_plan_text(&report));
    }
    Ok(())
}
