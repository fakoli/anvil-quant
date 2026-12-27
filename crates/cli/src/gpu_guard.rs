//! Safe GPU auto-selection and busy-GPU interlock (`--gpu-index auto`, `--force-gpu`).

use std::process::Command;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuMemInfo {
    pub index: usize,
    pub used_mib: u64,
    pub free_mib: u64,
    pub total_mib: u64,
}

impl GpuMemInfo {
    pub fn used_pct(&self) -> f64 {
        if self.total_mib == 0 {
            return 0.0;
        }
        (self.used_mib as f64 / self.total_mib as f64) * 100.0
    }
}

pub fn parse_nvidia_smi_csv(raw: &str) -> Vec<GpuMemInfo> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() >= 4
            && let (Ok(idx), Ok(used), Ok(free), Ok(total)) = (
                parts[0].parse::<usize>(),
                parts[1].parse::<u64>(),
                parts[2].parse::<u64>(),
                parts[3].parse::<u64>(),
            )
        {
            out.push(GpuMemInfo {
                index: idx,
                used_mib: used,
                free_mib: free,
                total_mib: total,
            });
        }
    }
    out
}

pub fn query_gpus() -> Vec<GpuMemInfo> {
    let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,memory.used,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    parse_nvidia_smi_csv(&String::from_utf8_lossy(&out.stdout))
}

/// Core pure decision function (unit-tested without hardware).
pub fn resolve_gpu_from_list(
    spec: &str,
    device: &str,
    force_gpu: bool,
    gpus: &[GpuMemInfo],
) -> Result<usize, String> {
    if device == "cpu" {
        return Ok(0);
    }
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        if gpus.is_empty() {
            if device == "auto" {
                return Ok(0);
            }
            return Err(
                "no NVIDIA GPUs detected via nvidia-smi. Use --device cpu or verify driver installation."
                    .to_string(),
            );
        }
        let best = gpus
            .iter()
            .filter(|g| g.free_mib >= 2048 && g.used_pct() < 50.0)
            .max_by_key(|g| (g.free_mib, std::cmp::Reverse(g.index)));
        if let Some(g) = best {
            return Ok(g.index);
        }
        if force_gpu {
            return Ok(gpus
                .iter()
                .max_by_key(|g| g.free_mib)
                .map(|g| g.index)
                .unwrap_or(0));
        }
        let summary = gpus
            .iter()
            .map(|g| format!("gpu{} ({} MiB used / {} MiB free)", g.index, g.used_mib, g.free_mib))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!(
            "all GPUs are currently busy: {summary}. Refusing to allocate to protect live workloads. Pass --device cpu or --force-gpu to override."
        ));
    }

    let explicit: usize = trimmed
        .parse()
        .map_err(|_| format!("invalid --gpu-index `{trimmed}` (use `auto` or a non-negative integer)"))?;
    if !force_gpu
        && let Some(info) = gpus.iter().find(|g| g.index == explicit)
        && (info.free_mib < 1024 || info.used_pct() > 80.0)
    {
        let free_hint = gpus
            .iter()
            .find(|g| g.index != explicit && g.free_mib >= 2048 && g.used_pct() < 50.0)
            .map(|g| format!(" Try --gpu-index {} (or --gpu-index auto).", g.index))
            .unwrap_or_else(|| " Pass --device cpu or --force-gpu to override.".to_string());
        return Err(format!(
            "refusing to run on busy gpu{explicit} ({} MiB used / {} MiB free, {:.1}% occupied) to protect active workloads.{free_hint}",
            info.used_mib,
            info.free_mib,
            info.used_pct()
        ));
    }
    Ok(explicit)
}

pub fn resolve_gpu_index(spec: &str, device: &str, force_gpu: bool) -> Result<usize, String> {
    let gpus = if device == "cpu" {
        Vec::new()
    } else {
        query_gpus()
    };
    resolve_gpu_from_list(spec, device, force_gpu, &gpus)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dual_gpu_host() -> Vec<GpuMemInfo> {
        parse_nvidia_smi_csv(
            "0, 97215, 96, 97311\n1, 3, 97308, 97311\n",
        )
    }

    #[test]
    fn auto_skips_busy_gpu0_and_picks_gpu1() {
        let idx = resolve_gpu_from_list("auto", "cuda", false, &dual_gpu_host()).unwrap();
        assert_eq!(idx, 1);
    }

    #[test]
    fn explicit_busy_gpu_fails_closed_without_force() {
        let err = resolve_gpu_from_list("0", "cuda", false, &dual_gpu_host()).unwrap_err();
        assert!(err.contains("refusing to run on busy gpu0"));
        assert!(err.contains("--gpu-index 1"));
    }

    #[test]
    fn force_gpu_overrides_busy_check() {
        assert_eq!(
            resolve_gpu_from_list("0", "cuda", true, &dual_gpu_host()).unwrap(),
            0
        );
    }

    #[test]
    fn all_busy_auto_fails_closed() {
        let gpus = parse_nvidia_smi_csv("0, 95000, 500, 95500\n1, 94000, 1500, 95500\n");
        let err = resolve_gpu_from_list("auto", "cuda", false, &gpus).unwrap_err();
        assert!(err.contains("all GPUs are currently busy"));
    }
}
