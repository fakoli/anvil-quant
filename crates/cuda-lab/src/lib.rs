//! SM120-aware CUDA discovery and quantization microkernel lab.
//!
//! Default builds stay CPU-only so CI and developer laptops can run `cargo test`
//! without a CUDA runtime. Enable optional features on GPU hosts:
//!
//! - `cuda-driver`: dynamic `libcuda.so.1` device probing via `cudarc` (no `nvcc` required)
//! - `cubecl-cpu`: compiles and tests `#[cube]` quantization kernels on the CPU backend
//! - `cubecl-cuda`: targets CUDA via CubeCL (typically inside a CUDA toolkit container)

use std::time::Instant;

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[cfg(feature = "cuda-driver")]
pub mod driver;

#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-cuda"))]
pub mod cube_kernels;

#[derive(Debug, Error)]
pub enum CudaLabError {
    #[error("CUDA driver feature is not enabled; rebuild with --features cuda-driver")]
    FeatureDisabled,
    #[error("CUDA driver error: {0}")]
    Driver(String),
    #[error("CubeCL kernel error: {0}")]
    Kernel(String),
    #[error("invalid quantization parameters: {0}")]
    InvalidParams(String),
}

/// Tensor-core ISA classification distinguishing workstation Blackwell (SM120)
/// from datacenter Blackwell (SM100/SM103).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlackwellIsaClass {
    Sm120MmaSync,
    Sm100Tcgen05,
    Other,
}

/// Classify a CUDA compute capability `(major, minor)` into its tensor-core ISA track.
pub fn classify_compute_capability(major: i32, minor: i32) -> BlackwellIsaClass {
    let _ = minor;
    match major {
        12 => BlackwellIsaClass::Sm120MmaSync,
        10 => BlackwellIsaClass::Sm100Tcgen05,
        _ => BlackwellIsaClass::Other,
    }
}

/// Runtime metadata for a single CUDA device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDeviceInfo {
    pub index: usize,
    pub name: String,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub total_vram_mib: u64,
    pub sm_count: i32,
    pub max_shared_mem_per_block_bytes: i32,
    pub isa_class: BlackwellIsaClass,
}

/// Accuracy and timing summary for a quantization-dequantization microbenchmark.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantBenchReport {
    pub elements: usize,
    pub bits: u8,
    pub group_size: usize,
    pub mse: f64,
    pub max_abs_err: f64,
    pub sqnr_db: f64,
    pub elapsed_ms: f64,
    pub backend: String,
}

/// Enumerate attached CUDA devices via `cudarc` when `feature = "cuda-driver"` is enabled.
pub fn probe_devices() -> Result<Vec<GpuDeviceInfo>, CudaLabError> {
    #[cfg(feature = "cuda-driver")]
    {
        driver::probe_cuda_devices()
    }
    #[cfg(not(feature = "cuda-driver"))]
    {
        Err(CudaLabError::FeatureDisabled)
    }
}

/// Compute symmetric per-group quantization scales for `2..=8` bit integer levels.
pub fn compute_symmetric_scales(
    input: &[f32],
    bits: u8,
    group_size: usize,
) -> Result<Vec<f32>, CudaLabError> {
    if !(2..=8).contains(&bits) {
        return Err(CudaLabError::InvalidParams(format!(
            "bits must be in 2..=8, got {bits}"
        )));
    }
    if group_size == 0 {
        return Err(CudaLabError::InvalidParams(
            "group_size must be >= 1".to_string(),
        ));
    }
    let qmax = ((1i32 << (bits - 1)) - 1) as f32;
    let scales = input
        .chunks(group_size)
        .map(|chunk| {
            let max_abs = chunk
                .iter()
                .copied()
                .map(f32::abs)
                .fold(0.0f32, f32::max);
            if max_abs == 0.0 {
                1.0
            } else {
                max_abs / qmax
            }
        })
        .collect();
    Ok(scales)
}

/// Compute error metrics comparing reconstructed values against the original input.
pub fn compute_quant_metrics(
    original: &[f32],
    reconstructed: &[f32],
    bits: u8,
    group_size: usize,
    elapsed_ms: f64,
    backend: &str,
) -> QuantBenchReport {
    let n = original.len();
    let mut signal_energy = 0.0f64;
    let mut noise_energy = 0.0f64;
    let mut max_abs_err = 0.0f64;

    for (&x, &y) in original.iter().zip(reconstructed.iter()) {
        let xf = f64::from(x);
        let diff = xf - f64::from(y);
        signal_energy += xf * xf;
        noise_energy += diff * diff;
        let abs_diff = diff.abs();
        if abs_diff > max_abs_err {
            max_abs_err = abs_diff;
        }
    }

    let mse = if n == 0 { 0.0 } else { noise_energy / (n as f64) };
    let sqnr_db = if noise_energy == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (signal_energy / noise_energy).log10()
    };

    QuantBenchReport {
        elements: n,
        bits,
        group_size,
        mse,
        max_abs_err,
        sqnr_db,
        elapsed_ms,
        backend: backend.to_string(),
    }
}

/// Deterministic golden reference symmetric blockwise quantizer/dequantizer on CPU.
pub fn quantize_dequantize_blockwise_cpu(
    input: &[f32],
    bits: u8,
    group_size: usize,
) -> Result<(Vec<f32>, QuantBenchReport), CudaLabError> {
    let start = Instant::now();
    let scales = compute_symmetric_scales(input, bits, group_size)?;
    let qmax = ((1i32 << (bits - 1)) - 1) as f32;
    let qmin = -qmax;

    let mut out = Vec::with_capacity(input.len());
    for (g_idx, chunk) in input.chunks(group_size).enumerate() {
        let scale = scales[g_idx];
        for &val in chunk {
            let q = (val / scale).round().clamp(qmin, qmax);
            out.push(q * scale);
        }
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let report = compute_quant_metrics(input, &out, bits, group_size, elapsed_ms, "cpu-reference");
    Ok((out, report))
}

/// Deterministic synthetic activation/weight vector for repeatable microbenchmarks.
pub fn synthetic_signal(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let t = i as f32;
            (t * 0.0137).sin() * 0.75 + (t * 0.0713).cos() * 0.25
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_blackwell_tracks_correctly() {
        assert_eq!(
            classify_compute_capability(12, 0),
            BlackwellIsaClass::Sm120MmaSync
        );
        assert_eq!(
            classify_compute_capability(10, 0),
            BlackwellIsaClass::Sm100Tcgen05
        );
        assert_eq!(classify_compute_capability(9, 0), BlackwellIsaClass::Other);
    }

    #[test]
    fn cpu_reference_improves_sqnr_with_more_bits() {
        let data = synthetic_signal(4096);
        let (_, r2) = quantize_dequantize_blockwise_cpu(&data, 2, 64).expect("2-bit");
        let (_, r4) = quantize_dequantize_blockwise_cpu(&data, 4, 64).expect("4-bit");
        let (_, r8) = quantize_dequantize_blockwise_cpu(&data, 8, 64).expect("8-bit");
        assert!(r4.sqnr_db > r2.sqnr_db);
        assert!(r8.sqnr_db > r4.sqnr_db);
        assert!(r4.mse < r2.mse);
    }
}
