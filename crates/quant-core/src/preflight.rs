//! Hardware, PCIe link-speed stability, AER, OS cmdline, and runtime preflight checks.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::thread;
use std::time::Duration;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PcieSample {
    pub bdf: String,
    pub link_speed: String,
    pub aer_correctable: u64,
    pub aer_nonfatal: u64,
    pub aer_fatal: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PcieStabilityReport {
    pub seconds_sampled: u64,
    pub devices_checked: usize,
    pub flapping_devices: Vec<String>,
    pub aer_fatal_delta: u64,
    pub aer_nonfatal_delta: u64,
    pub aer_correctable_delta: u64,
    pub ok: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelFlagsReport {
    pub pcie_aspm_off: bool,
    pub pcie_port_pm_off: bool,
    pub iommu_off: bool,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightReport {
    pub schema: String,
    pub os_page_size_bytes: u64,
    pub page_size_warning: Option<String>,
    pub dev_shm_total_mib: Option<u64>,
    pub dev_shm_free_mib: Option<u64>,
    pub kernel_flags: KernelFlagsReport,
    pub pcie_stability: PcieStabilityReport,
    pub cuda_version: Option<String>,
    pub sm_notes: Vec<String>,
    pub ok: bool,
    pub warnings: Vec<String>,
}

pub fn parse_kernel_cmdline(cmdline: &str) -> KernelFlagsReport {
    let tokens: BTreeSet<&str> = cmdline.split_whitespace().collect();
    let pcie_aspm_off = tokens.contains("pcie_aspm=off");
    let pcie_port_pm_off = tokens.contains("pcie_port_pm=off");
    let iommu_off = tokens.contains("iommu=off") || tokens.contains("intel_iommu=off") || tokens.contains("amd_iommu=off");
    let mut warnings = Vec::new();
    if !pcie_aspm_off {
        warnings.push("Kernel cmdline lacks pcie_aspm=off (multi-GPU PCIe links may flap under load).".to_string());
    }
    if !pcie_port_pm_off {
        warnings.push("Kernel cmdline lacks pcie_port_pm=off (risk of runtime PM link drops on workstation risers).".to_string());
    }
    KernelFlagsReport {
        pcie_aspm_off,
        pcie_port_pm_off,
        iommu_off,
        warnings,
    }
}

/// Evaluates a series of 1 Hz PCIe link-speed / AER snapshots to detect flapping or fatal deltas.
pub fn analyze_pcie_samples(snapshots: &[Vec<PcieSample>], seconds_sampled: u64) -> PcieStabilityReport {
    let mut speeds_by_bdf: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut first_aer: BTreeMap<String, (u64, u64, u64)> = BTreeMap::new();
    let mut last_aer: BTreeMap<String, (u64, u64, u64)> = BTreeMap::new();

    for snap in snapshots {
        for s in snap {
            speeds_by_bdf
                .entry(s.bdf.clone())
                .or_default()
                .insert(s.link_speed.clone());
            let tuple = (s.aer_correctable, s.aer_nonfatal, s.aer_fatal);
            first_aer.entry(s.bdf.clone()).or_insert(tuple);
            last_aer.insert(s.bdf.clone(), tuple);
        }
    }

    let flapping_devices: Vec<String> = speeds_by_bdf
        .iter()
        .filter(|(_, speeds)| speeds.len() > 1)
        .map(|(bdf, speeds)| {
            let list: Vec<&str> = speeds.iter().map(String::as_str).collect();
            format!("{bdf} ({})", list.join(" <-> "))
        })
        .collect();

    let mut corr_delta = 0u64;
    let mut nf_delta = 0u64;
    let mut fatal_delta = 0u64;
    for (bdf, first) in &first_aer {
        if let Some(last) = last_aer.get(bdf) {
            corr_delta = corr_delta.saturating_add(last.0.saturating_sub(first.0));
            nf_delta = nf_delta.saturating_add(last.1.saturating_sub(first.1));
            fatal_delta = fatal_delta.saturating_add(last.2.saturating_sub(first.2));
        }
    }

    let ok = flapping_devices.is_empty() && fatal_delta == 0 && nf_delta == 0;
    PcieStabilityReport {
        seconds_sampled,
        devices_checked: speeds_by_bdf.len(),
        flapping_devices,
        aer_fatal_delta: fatal_delta,
        aer_nonfatal_delta: nf_delta,
        aer_correctable_delta: corr_delta,
        ok,
    }
}

pub fn check_cuda_version_notes(compute_caps: &[(u32, u32)], cuda_version: Option<&str>) -> Vec<String> {
    let mut notes = Vec::new();
    let parsed_minor = cuda_version.and_then(|v| {
        let mut it = v.split('.');
        let maj: u32 = it.next()?.trim().parse().ok()?;
        let min: u32 = it.next()?.trim().parse().ok()?;
        Some((maj, min))
    });
    for &(maj, min) in compute_caps {
        if maj == 12 && min == 1
            && let Some((cmaj, cmin)) = parsed_minor
                && (cmaj, cmin) < (13, 2) {
                    notes.push(format!(
                        "sm_121a detected with CUDA {cmaj}.{cmin} (< 13.2): known SwiGLU codegen bug at M >= 32; upgrade to CUDA 13.2+."
                    ));
                }
    }
    notes
}

fn read_aer_sum(dev_path: &Path, filename: &str) -> u64 {
    let raw = match fs::read_to_string(dev_path.join(filename)) {
        Ok(s) => s,
        Err(_) => return 0,
    };
    raw.lines()
        .filter_map(|line| line.split_whitespace().last()?.parse::<u64>().ok())
        .sum()
}

fn sample_sysfs_pcie() -> Vec<PcieSample> {
    let root = Path::new("/sys/bus/pci/devices");
    let entries = match fs::read_dir(root) {
        Ok(e) => e,
        Err(_) => return Vec::new(),
    };
    let mut samples = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        // Filter to NVIDIA display/3D controllers (vendor 0x10de, class 0x03xxxx)
        let vendor = fs::read_to_string(p.join("vendor")).unwrap_or_default();
        let class = fs::read_to_string(p.join("class")).unwrap_or_default();
        if !vendor.trim().eq_ignore_ascii_case("0x10de") || !class.trim().starts_with("0x03") {
            continue;
        }
        let speed = fs::read_to_string(p.join("current_link_speed"))
            .unwrap_or_else(|_| "unknown".to_string())
            .trim()
            .to_string();
        let bdf = entry.file_name().to_string_lossy().into_owned();
        samples.push(PcieSample {
            bdf,
            link_speed: speed,
            aer_correctable: read_aer_sum(&p, "aer_dev_correctable"),
            aer_nonfatal: read_aer_sum(&p, "aer_dev_nonfatal"),
            aer_fatal: read_aer_sum(&p, "aer_dev_fatal"),
        });
    }
    samples
}

fn read_os_page_size() -> u64 {
    #[cfg(unix)]
    {
        if let Ok(out) = std::process::Command::new("getconf").arg("PAGESIZE").output()
            && let Ok(v) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>() {
                return v;
            }
    }
    4096
}

fn read_dev_shm_mib() -> (Option<u64>, Option<u64>) {
    #[cfg(unix)]
    {
        if let Ok(out) = std::process::Command::new("df")
            .args(["-m", "/dev/shm"])
            .output()
        {
            let text = String::from_utf8_lossy(&out.stdout);
            if let Some(line) = text.lines().nth(1) {
                let cols: Vec<&str> = line.split_whitespace().collect();
                if cols.len() >= 4 {
                    let total = cols[1].parse::<u64>().ok();
                    let free = cols[3].parse::<u64>().ok();
                    return (total, free);
                }
            }
        }
    }
    (None, None)
}

pub fn run_preflight(seconds: u64, compute_caps: &[(u32, u32)], cuda_version: Option<String>) -> PreflightReport {
    let clamped_secs = seconds.min(60);
    let mut snapshots = Vec::new();
    let iterations = clamped_secs.max(1);
    for i in 0..iterations {
        snapshots.push(sample_sysfs_pcie());
        if i + 1 < iterations {
            thread::sleep(Duration::from_secs(1));
        }
    }
    let pcie_stability = analyze_pcie_samples(&snapshots, clamped_secs);
    let cmdline = fs::read_to_string("/proc/cmdline").unwrap_or_default();
    let kernel_flags = parse_kernel_cmdline(&cmdline);
    let os_page_size_bytes = read_os_page_size();
    let page_size_warning = if os_page_size_bytes != 4096 {
        Some(format!(
            "Non-4KiB host page size ({os_page_size_bytes} bytes): cores exported on 4KiB hosts may fail mmap with EINVAL on 64KiB ARM64 hosts."
        ))
    } else {
        None
    };
    let (dev_shm_total_mib, dev_shm_free_mib) = read_dev_shm_mib();
    let sm_notes = check_cuda_version_notes(compute_caps, cuda_version.as_deref());

    let mut warnings = kernel_flags.warnings.clone();
    if let Some(ref w) = page_size_warning {
        warnings.push(w.clone());
    }
    warnings.extend(sm_notes.clone());
    if !pcie_stability.flapping_devices.is_empty() {
        warnings.push(format!(
            "PCIe link-speed flapping detected: {}",
            pcie_stability.flapping_devices.join(", ")
        ));
    }
    if pcie_stability.aer_fatal_delta > 0 || pcie_stability.aer_nonfatal_delta > 0 {
        warnings.push(format!(
            "PCIe AER errors increased during check (fatal+{}, nonfatal+{}).",
            pcie_stability.aer_fatal_delta, pcie_stability.aer_nonfatal_delta
        ));
    }
    if let Some(free) = dev_shm_free_mib
        && free < 1024 {
            warnings.push(format!(
                "/dev/shm free space is low ({free} MiB); multi-process loaders may hit SIGBUS."
            ));
        }

    let ok = pcie_stability.ok && sm_notes.is_empty();
    PreflightReport {
        schema: "anvil-quant-preflight/v1".to_string(),
        os_page_size_bytes,
        page_size_warning,
        dev_shm_total_mib,
        dev_shm_free_mib,
        kernel_flags,
        pcie_stability,
        cuda_version,
        sm_notes,
        ok,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_pcie_flapping_and_aer_delta() {
        let s1 = vec![PcieSample {
            bdf: "0000:01:00.0".to_string(),
            link_speed: "32.0 GT/s PCIe".to_string(),
            aer_correctable: 1,
            aer_nonfatal: 0,
            aer_fatal: 0,
        }];
        let s2 = vec![PcieSample {
            bdf: "0000:01:00.0".to_string(),
            link_speed: "16.0 GT/s PCIe".to_string(),
            aer_correctable: 2,
            aer_nonfatal: 1,
            aer_fatal: 0,
        }];
        let rep = analyze_pcie_samples(&[s1, s2], 2);
        assert!(!rep.ok);
        assert_eq!(rep.flapping_devices.len(), 1);
        assert_eq!(rep.aer_nonfatal_delta, 1);
        assert_eq!(rep.aer_correctable_delta, 1);
    }

    #[test]
    fn warns_on_sm121a_with_old_cuda() {
        let notes = check_cuda_version_notes(&[(12, 1)], Some("13.0"));
        assert_eq!(notes.len(), 1);
        assert!(notes[0].contains("SwiGLU"));
        assert!(check_cuda_version_notes(&[(12, 1)], Some("13.2")).is_empty());
    }

    #[test]
    fn parses_cmdline_flags() {
        let kf = parse_kernel_cmdline("quiet pcie_aspm=off pcie_port_pm=off iommu=off");
        assert!(kf.pcie_aspm_off && kf.pcie_port_pm_off && kf.iommu_off);
        assert!(kf.warnings.is_empty());
    }
}
