//! Streaming `.safetensors` quantizer with pluggable `QuantBackend`,
//! outlier/kurtosis profiling, and `FakeQuant` / bit-`Packed` export modes.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use half::{bf16, f16};
use rayon::prelude::*;
use safetensors::tensor::{Dtype, SafeTensors, TensorView, serialize};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

pub const QUANT_REPORT_SCHEMA_V1: &str = "anvil-quant-report/v1";

/// Default substrings matched case-insensitively to keep sensitive tensors unquantized.
///
/// Intentionally omits bare `"gate"` because SwiGLU MLP projections are named `gate_proj`
/// and account for a large fraction of model parameters.
pub const DEFAULT_KEEP_PATTERNS: &[&str] = &[
    "embed",
    "lm_head",
    "norm",
    "router",
    "wte",
    "wpe",
    "vision",
    "visual",
    "mm_projector",
    "multi_modal",
    "merger",
    "mtp",
    "shared_expert_gate",
];

#[derive(Debug, Error)]
pub enum QuantizeError {
    #[error("bits must be in 2..=8, got {0}")]
    InvalidBits(u8),
    #[error("group_size must be >= 1, got {0}")]
    InvalidGroupSize(usize),
    #[error("input directory does not exist: {0}")]
    InputNotFound(String),
    #[error("no .safetensors files found under {0}")]
    NoSafetensorsFiles(String),
    #[error("io error at {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("safetensors error at {path}: {message}")]
    Safetensors { path: String, message: String },
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("backend '{backend}' error: {message}")]
    Backend { backend: String, message: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputFormat {
    FakeQuant,
    Packed,
}

impl OutputFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FakeQuant => "fake_quant",
            Self::Packed => "packed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantAlgorithm {
    /// Classic symmetric round-to-nearest (max-abs scale).
    #[default]
    Rtn,
    /// Symmetric groupwise quantization with MSE-optimal scale clipping.
    Clip,
    /// Randomized blockwise Walsh-Hadamard rotation (D*H) + MSE-optimal clipping.
    Hadamard,
    /// Randomized blockwise Walsh-Hadamard rotation (D*H) + asymmetric `[0, 2^b-1]` MSE clipping.
    HadamardAsym,
}

impl QuantAlgorithm {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rtn => "rtn",
            Self::Clip => "clip",
            Self::Hadamard => "hadamard",
            Self::HadamardAsym => "hadamard_asym",
        }
    }
}

/// Candidate clipping multipliers searched per group for `Clip` and `Hadamard`.
const CLIP_ALPHAS: &[f32] = &[0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00];

/// Configuration controlling symmetric per-group quantization and tensor protection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantizeConfig {
    pub bits: u8,
    pub group_size: usize,
    pub format: OutputFormat,
    #[serde(default)]
    pub algorithm: QuantAlgorithm,
    pub min_tensor_elements: usize,
    pub keep_patterns: Vec<String>,
    /// Optional per-tensor bit-width overrides (e.g. from `anvil-quant allocate`).
    /// Values `>= 16` preserve the tensor unquantized in its original dtype;
    /// values in `2..=8` quantize that tensor at the specified bit-width.
    #[serde(default)]
    pub bit_overrides: BTreeMap<String, u8>,
}

impl Default for QuantizeConfig {
    fn default() -> Self {
        Self {
            bits: 4,
            group_size: 64,
            format: OutputFormat::FakeQuant,
            algorithm: QuantAlgorithm::Rtn,
            min_tensor_elements: 1024,
            keep_patterns: DEFAULT_KEEP_PATTERNS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            bit_overrides: BTreeMap::new(),
        }
    }
}

/// Result produced by a [`QuantBackend`] for a single flattened float tensor.
#[derive(Debug, Clone)]
pub struct QuantizedTensorOutput {
    pub dequantized: Vec<f32>,
    pub scales: Vec<f32>,
    /// Optional per-group asymmetric minimum (`lo`) offsets (`Some` for `HadamardAsym`).
    pub zeros: Option<Vec<f32>>,
    /// Shifted unsigned quantization codes in `0..(1 << bits)` (`q + qmax` or asymmetric `q`).
    pub shifted_codes: Vec<u8>,
    pub mse: f64,
    pub max_abs_err: f64,
    pub sqnr_db: f64,
}

/// Pluggable backend seam so CPU (`rayon`), `CubeCL` CPU, and `CubeCL` CUDA
/// share the exact same shard loader, profiler, packer, and reporting pipeline.
pub trait QuantBackend: Sync {
    fn name(&self) -> &'static str;
    fn quantize_groupwise(
        &self,
        input: &[f32],
        bits: u8,
        group_size: usize,
    ) -> Result<QuantizedTensorOutput, QuantizeError>;

    fn quantize_groupwise_with_algorithm(
        &self,
        input: &[f32],
        bits: u8,
        group_size: usize,
        algorithm: QuantAlgorithm,
    ) -> Result<QuantizedTensorOutput, QuantizeError> {
        match algorithm {
            QuantAlgorithm::Rtn => self.quantize_groupwise(input, bits, group_size),
            _ => Err(QuantizeError::Backend {
                backend: self.name().to_string(),
                message: format!(
                    "algorithm '{}' is not implemented on backend '{}' yet; use --backend cpu or --method rtn",
                    algorithm.as_str(),
                    self.name()
                ),
            }),
        }
    }
}

/// Per-tensor outlier statistics and quantization error telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorQuantStats {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub quantized: bool,
    pub elements: usize,
    pub bits: u8,
    pub rms: f64,
    pub max_abs: f64,
    pub crest_factor: f64,
    pub kurtosis: f64,
    pub mse: f64,
    pub max_abs_err: f64,
    pub sqnr_db: f64,
}

/// Full report emitted to `quant-report.json` after quantizing a checkpoint directory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantizeReport {
    pub schema: String,
    pub backend: String,
    pub format: OutputFormat,
    #[serde(default)]
    pub method: QuantAlgorithm,
    pub bits: u8,
    #[serde(default)]
    pub mixed_precision: bool,
    pub group_size: usize,
    pub elapsed_secs: f64,
    pub total_params: u64,
    pub quantized_params: u64,
    pub kept_params: u64,
    pub quantized_ratio: f64,
    pub original_avg_bpw: f64,
    pub effective_packed_bpw: f64,
    pub overall_mse: f64,
    pub overall_sqnr_db: f64,
    pub worst_sqnr_layers: Vec<TensorQuantStats>,
    pub top_outlier_layers: Vec<TensorQuantStats>,
    pub recommended_overrides: Vec<String>,
    pub tensors: Vec<TensorQuantStats>,
    pub output_files: usize,
    pub total_output_bytes: u64,
}

/// Portable parallel CPU backend powered by `rayon`.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuRayonBackend;

impl QuantBackend for CpuRayonBackend {
    fn name(&self) -> &'static str {
        "cpu-rayon"
    }

    fn quantize_groupwise(
        &self,
        input: &[f32],
        bits: u8,
        group_size: usize,
    ) -> Result<QuantizedTensorOutput, QuantizeError> {
        self.quantize_groupwise_with_algorithm(input, bits, group_size, QuantAlgorithm::Rtn)
    }

    fn quantize_groupwise_with_algorithm(
        &self,
        input: &[f32],
        bits: u8,
        group_size: usize,
        algorithm: QuantAlgorithm,
    ) -> Result<QuantizedTensorOutput, QuantizeError> {
        validate_quant_params(bits, group_size)?;
        let qmax = qmax_for_bits(bits);
        let qmax_f = qmax as f32;
        let qmin_f = -qmax_f;
        let num_groups = input.len().div_ceil(group_size);
        let is_asym = algorithm == QuantAlgorithm::HadamardAsym;
        let qmax_u_f = ((1i32 << bits) - 1) as f32;
        let signs = if matches!(
            algorithm,
            QuantAlgorithm::Hadamard | QuantAlgorithm::HadamardAsym
        ) && group_size.is_power_of_two()
        {
            hadamard_signs(group_size)
        } else {
            Vec::new()
        };

        let mut dequantized = vec![0.0f32; input.len()];
        let mut scales = vec![1.0f32; num_groups];
        let mut zeros = if is_asym {
            vec![0.0f32; num_groups]
        } else {
            Vec::new()
        };
        let mut shifted_codes = vec![0u8; input.len()];

        if is_asym {
            dequantized
                .par_chunks_mut(group_size)
                .zip(shifted_codes.par_chunks_mut(group_size))
                .zip(scales.par_iter_mut().zip(zeros.par_iter_mut()))
                .enumerate()
                .for_each(|(g_idx, ((dq_chunk, code_chunk), (scale_slot, zero_slot)))| {
                    let start = g_idx * group_size;
                    let in_chunk = &input[start..start + dq_chunk.len()];
                    if in_chunk.len() == group_size && group_size.is_power_of_two() {
                        let mut rot = Vec::with_capacity(group_size);
                        for i in 0..group_size {
                            rot.push(in_chunk[i] * signs[i]);
                        }
                        fwht_in_place(&mut rot);
                        let (scale, lo) = find_asym_mse_optimal_scale_zero(&rot, qmax_u_f);
                        *scale_slot = scale;
                        *zero_slot = lo;
                        for i in 0..group_size {
                            let q = ((rot[i] - lo) / scale).round().clamp(0.0, qmax_u_f);
                            rot[i] = lo + q * scale;
                            code_chunk[i] = q as u8;
                        }
                        fwht_in_place(&mut rot);
                        for i in 0..group_size {
                            dq_chunk[i] = rot[i] * signs[i];
                        }
                    } else {
                        let (scale, lo) = find_asym_mse_optimal_scale_zero(in_chunk, qmax_u_f);
                        *scale_slot = scale;
                        *zero_slot = lo;
                        for i in 0..in_chunk.len() {
                            let q = ((in_chunk[i] - lo) / scale).round().clamp(0.0, qmax_u_f);
                            dq_chunk[i] = lo + q * scale;
                            code_chunk[i] = q as u8;
                        }
                    }
                });

            let (mse, max_abs_err, sqnr_db) = compute_error_stats(input, &dequantized);
            return Ok(QuantizedTensorOutput {
                dequantized,
                scales,
                zeros: Some(zeros),
                shifted_codes,
                mse,
                max_abs_err,
                sqnr_db,
            });
        }

        dequantized
            .par_chunks_mut(group_size)
            .zip(shifted_codes.par_chunks_mut(group_size))
            .zip(scales.par_iter_mut())
            .enumerate()
            .for_each(|(g_idx, ((dq_chunk, code_chunk), scale_slot))| {
                let start = g_idx * group_size;
                let in_chunk = &input[start..start + dq_chunk.len()];
                match algorithm {
                    QuantAlgorithm::Rtn => {
                        let max_abs = in_chunk
                            .iter()
                            .copied()
                            .map(f32::abs)
                            .fold(0.0f32, f32::max);
                        let scale = if max_abs == 0.0 { 1.0 } else { max_abs / qmax_f };
                        *scale_slot = scale;
                        for i in 0..in_chunk.len() {
                            let q = (in_chunk[i] / scale).round().clamp(qmin_f, qmax_f);
                            dq_chunk[i] = q * scale;
                            code_chunk[i] = (q as i32 + qmax) as u8;
                        }
                    }
                    QuantAlgorithm::Clip => {
                        let scale = find_mse_optimal_scale(in_chunk, qmax_f);
                        *scale_slot = scale;
                        for i in 0..in_chunk.len() {
                            let q = (in_chunk[i] / scale).round().clamp(qmin_f, qmax_f);
                            dq_chunk[i] = q * scale;
                            code_chunk[i] = (q as i32 + qmax) as u8;
                        }
                    }
                    QuantAlgorithm::Hadamard | QuantAlgorithm::HadamardAsym => {
                        if in_chunk.len() == group_size && group_size.is_power_of_two() {
                            let mut rot = Vec::with_capacity(group_size);
                            for i in 0..group_size {
                                rot.push(in_chunk[i] * signs[i]);
                            }
                            fwht_in_place(&mut rot);
                            let scale = find_mse_optimal_scale(&rot, qmax_f);
                            *scale_slot = scale;
                            for i in 0..group_size {
                                let q = (rot[i] / scale).round().clamp(qmin_f, qmax_f);
                                rot[i] = q * scale;
                                code_chunk[i] = (q as i32 + qmax) as u8;
                            }
                            fwht_in_place(&mut rot);
                            for i in 0..group_size {
                                dq_chunk[i] = rot[i] * signs[i];
                            }
                        } else {
                            // Fall back cleanly to optimal clipping on a non-power-of-two tail.
                            let scale = find_mse_optimal_scale(in_chunk, qmax_f);
                            *scale_slot = scale;
                            for i in 0..in_chunk.len() {
                                let q = (in_chunk[i] / scale).round().clamp(qmin_f, qmax_f);
                                dq_chunk[i] = q * scale;
                                code_chunk[i] = (q as i32 + qmax) as u8;
                            }
                        }
                    }
                }
            });

        let (mse, max_abs_err, sqnr_db) = compute_error_stats(input, &dequantized);
        Ok(QuantizedTensorOutput {
            dequantized,
            scales,
            zeros: None,
            shifted_codes,
            mse,
            max_abs_err,
            sqnr_db,
        })
    }
}

/// Deterministic Rademacher sign vector (`+1.0` / `-1.0`) shared bit-identically
/// with Python calibration tooling.
pub fn hadamard_signs(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let h = (i as u32).wrapping_mul(0x9E37_79B1);
            if (h >> 31) == 0 { 1.0f32 } else { -1.0f32 }
        })
        .collect()
}

/// In-place orthonormal Fast Walsh-Hadamard Transform (`H * H = I`).
///
/// # Panics
/// Panics if `buf.len()` is not a power of two.
pub fn fwht_in_place(buf: &mut [f32]) {
    let n = buf.len();
    assert!(
        n > 0 && n.is_power_of_two(),
        "fwht_in_place requires a non-zero power-of-two length, got {n}"
    );
    let mut h = 1usize;
    while h < n {
        let step = h * 2;
        let mut i = 0usize;
        while i < n {
            for j in i..(i + h) {
                let x = buf[j];
                let y = buf[j + h];
                buf[j] = x + y;
                buf[j + h] = x - y;
            }
            i += step;
        }
        h = step;
    }
    let norm = 1.0f32 / (n as f32).sqrt();
    for v in buf.iter_mut() {
        *v *= norm;
    }
}

/// Grid-search symmetric clip ratios to minimize per-group squared error.
fn find_mse_optimal_scale(chunk: &[f32], qmax_f: f32) -> f32 {
    let max_abs = chunk
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0f32, f32::max);
    if max_abs == 0.0 {
        return 1.0;
    }
    let qmin_f = -qmax_f;
    let mut best_scale = max_abs / qmax_f;
    let mut best_err = f32::INFINITY;
    for &alpha in CLIP_ALPHAS {
        let scale = (max_abs * alpha) / qmax_f;
        let mut err = 0.0f32;
        for &x in chunk {
            let q = (x / scale).round().clamp(qmin_f, qmax_f);
            let d = x - q * scale;
            err += d * d;
        }
        if err < best_err {
            best_err = err;
            best_scale = scale;
        }
    }
    best_scale
}

/// Grid-search asymmetric clip ratios around group midpoint to minimize MSE
/// over the full `0..=(2^bits - 1)` integer range.
fn find_asym_mse_optimal_scale_zero(chunk: &[f32], qmax_u_f: f32) -> (f32, f32) {
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &x in chunk {
        if x < min_v {
            min_v = x;
        }
        if x > max_v {
            max_v = x;
        }
    }
    if !min_v.is_finite() || !max_v.is_finite() || max_v <= min_v {
        return (1.0, if min_v.is_finite() { min_v } else { 0.0 });
    }
    let mid = 0.5 * (min_v + max_v);
    let half_base = 0.5 * (max_v - min_v);
    let mut best_scale = (2.0 * half_base) / qmax_u_f;
    let mut best_lo = min_v;
    let mut best_err = f32::INFINITY;
    for &alpha in CLIP_ALPHAS {
        let half = half_base * alpha;
        let lo = mid - half;
        let scale = (2.0 * half) / qmax_u_f;
        let mut err = 0.0f32;
        for &x in chunk {
            let q = ((x - lo) / scale).round().clamp(0.0, qmax_u_f);
            let d = x - (lo + q * scale);
            err += d * d;
        }
        if err < best_err {
            best_err = err;
            best_scale = scale;
            best_lo = lo;
        }
    }
    (best_scale, best_lo)
}

/// Validate `bits` and `group_size`.
pub fn validate_quant_params(bits: u8, group_size: usize) -> Result<(), QuantizeError> {
    if !(2..=8).contains(&bits) {
        return Err(QuantizeError::InvalidBits(bits));
    }
    if group_size == 0 {
        return Err(QuantizeError::InvalidGroupSize(group_size));
    }
    Ok(())
}

/// Maximum positive symmetric integer magnitude for `bits` (`2^(bits-1) - 1`).
#[inline]
pub fn qmax_for_bits(bits: u8) -> i32 {
    (1i32 << (bits - 1)) - 1
}

/// Compute symmetric per-group quantization scales for `input`.
pub fn compute_group_scales(
    input: &[f32],
    bits: u8,
    group_size: usize,
) -> Result<Vec<f32>, QuantizeError> {
    validate_quant_params(bits, group_size)?;
    let qmax = qmax_for_bits(bits) as f32;
    let scales = input
        .par_chunks(group_size)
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

/// Build a complete [`QuantizedTensorOutput`] from a backend's dequantized values and scales.
pub fn finalize_quant_output(
    original: &[f32],
    dequantized: Vec<f32>,
    scales: Vec<f32>,
    bits: u8,
    group_size: usize,
) -> QuantizedTensorOutput {
    let qmax = qmax_for_bits(bits);
    let qmax_f = qmax as f32;
    let qmin_f = -qmax_f;
    let shifted_codes = original
        .par_iter()
        .enumerate()
        .map(|(i, &val)| {
            let scale = scales[i / group_size];
            let q = (val / scale).round().clamp(qmin_f, qmax_f);
            (q as i32 + qmax) as u8
        })
        .collect();
    let (mse, max_abs_err, sqnr_db) = compute_error_stats(original, &dequantized);
    QuantizedTensorOutput {
        dequantized,
        scales,
        zeros: None,
        shifted_codes,
        mse,
        max_abs_err,
        sqnr_db,
    }
}

/// Pack shifted unsigned codes (`0..(1 << bits)`) LSB-first into bytes.
pub fn pack_codes_lsb(codes: &[u8], bits: u8) -> Vec<u8> {
    let total_bits = codes.len() * usize::from(bits);
    let byte_len = total_bits.div_ceil(8);
    let mut packed = vec![0u8; byte_len];
    let mask = ((1u16 << bits) - 1) as u8;
    let mut bit_pos = 0usize;
    for &code in codes {
        let value = (code & mask) as u16;
        let byte_idx = bit_pos / 8;
        let bit_offset = bit_pos % 8;
        let shifted = value << bit_offset;
        packed[byte_idx] |= (shifted & 0xff) as u8;
        if bit_offset + usize::from(bits) > 8 && byte_idx + 1 < packed.len() {
            packed[byte_idx + 1] |= ((shifted >> 8) & 0xff) as u8;
        }
        bit_pos += usize::from(bits);
    }
    packed
}

/// Unpack LSB-first symmetric groupwise codes and `f16` scales back to `f32`.
pub fn unpack_symmetric_groupwise(
    packed: &[u8],
    scales: &[f16],
    elements: usize,
    bits: u8,
    group_size: usize,
) -> Result<Vec<f32>, QuantizeError> {
    validate_quant_params(bits, group_size)?;
    let qmax = qmax_for_bits(bits);
    let mask = (1u16 << bits) - 1;
    let mut out = Vec::with_capacity(elements);
    let mut bit_pos = 0usize;
    for i in 0..elements {
        let byte_idx = bit_pos / 8;
        let bit_offset = bit_pos % 8;
        let lo = u16::from(*packed.get(byte_idx).unwrap_or(&0));
        let hi = u16::from(*packed.get(byte_idx + 1).unwrap_or(&0));
        let raw = ((lo | (hi << 8)) >> bit_offset) & mask;
        let q = (raw as i32 - qmax) as f32;
        let scale = scales[i / group_size].to_f32();
        out.push(q * scale);
        bit_pos += usize::from(bits);
    }
    Ok(out)
}

/// Unpack LSB-first asymmetric groupwise codes with `f16` scales and `f16` zero offsets,
/// optionally applying the inverse orthonormal Walsh-Hadamard transform per full group.
pub fn unpack_groupwise_asym(
    packed: &[u8],
    scales: &[f16],
    zeros: &[f16],
    elements: usize,
    bits: u8,
    group_size: usize,
    hadamard: bool,
) -> Result<Vec<f32>, QuantizeError> {
    validate_quant_params(bits, group_size)?;
    let mask = (1u16 << bits) - 1;
    let mut out = Vec::with_capacity(elements);
    let mut bit_pos = 0usize;
    for i in 0..elements {
        let byte_idx = bit_pos / 8;
        let bit_offset = bit_pos % 8;
        let lo_b = u16::from(*packed.get(byte_idx).unwrap_or(&0));
        let hi_b = u16::from(*packed.get(byte_idx + 1).unwrap_or(&0));
        let raw = ((lo_b | (hi_b << 8)) >> bit_offset) & mask;
        let g = i / group_size;
        let scale = scales[g].to_f32();
        let lo = zeros[g].to_f32();
        out.push(lo + (raw as f32) * scale);
        bit_pos += usize::from(bits);
    }
    if hadamard && group_size.is_power_of_two() {
        let signs = hadamard_signs(group_size);
        out.par_chunks_mut(group_size).for_each(|chunk| {
            if chunk.len() == group_size {
                fwht_in_place(chunk);
                for (v, &s) in chunk.iter_mut().zip(signs.iter()) {
                    *v *= s;
                }
            }
        });
    }
    Ok(out)
}

fn dtype_bits(dtype: Dtype) -> f64 {
    match dtype {
        Dtype::F64 | Dtype::I64 | Dtype::U64 => 64.0,
        Dtype::F32 | Dtype::I32 | Dtype::U32 => 32.0,
        Dtype::BF16 | Dtype::F16 | Dtype::I16 | Dtype::U16 => 16.0,
        Dtype::I8 | Dtype::U8 | Dtype::F8_E4M3 | Dtype::F8_E5M2 => 8.0,
        Dtype::BOOL => 1.0,
        _ => 16.0,
    }
}

fn should_quantize_tensor(
    name: &str,
    shape: &[usize],
    dtype: Dtype,
    elements: usize,
    cfg: &QuantizeConfig,
) -> bool {
    if !matches!(dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16) {
        return false;
    }
    if shape.len() < 2 || elements < cfg.min_tensor_elements {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    !cfg.keep_patterns
        .iter()
        .any(|pat| !pat.is_empty() && lower.contains(&pat.to_ascii_lowercase()))
}

/// Unpack LSB-first symmetric groupwise codes and `f16` scales back to `f32`,
/// inverting the randomized Walsh-Hadamard transform when `algorithm == QuantAlgorithm::Hadamard`.
pub fn unpack_groupwise_with_algorithm(
    packed: &[u8],
    scales: &[f16],
    elements: usize,
    bits: u8,
    group_size: usize,
    algorithm: QuantAlgorithm,
) -> Result<Vec<f32>, QuantizeError> {
    let mut out = unpack_symmetric_groupwise(packed, scales, elements, bits, group_size)?;
    if algorithm == QuantAlgorithm::Hadamard && group_size.is_power_of_two() {
        let signs = hadamard_signs(group_size);
        out.par_chunks_mut(group_size).for_each(|chunk| {
            if chunk.len() == group_size {
                fwht_in_place(chunk);
                for (v, &s) in chunk.iter_mut().zip(signs.iter()) {
                    *v *= s;
                }
            }
        });
    }
    Ok(out)
}

fn decode_to_f32(dtype: Dtype, raw: &[u8]) -> Vec<f32> {
    match dtype {
        Dtype::F32 => raw
            .par_chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        Dtype::BF16 => raw
            .par_chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        Dtype::F16 => raw
            .par_chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        _ => Vec::new(),
    }
}

fn encode_from_f32(dtype: Dtype, vals: &[f32]) -> Vec<u8> {
    match dtype {
        Dtype::F32 => {
            let mut out = vec![0u8; vals.len() * 4];
            out.par_chunks_exact_mut(4)
                .zip(vals.par_iter())
                .for_each(|(dst, &v)| {
                    dst.copy_from_slice(&v.to_le_bytes());
                });
            out
        }
        Dtype::BF16 => {
            let mut out = vec![0u8; vals.len() * 2];
            out.par_chunks_exact_mut(2)
                .zip(vals.par_iter())
                .for_each(|(dst, &v)| {
                    dst.copy_from_slice(&bf16::from_f32(v).to_le_bytes());
                });
            out
        }
        Dtype::F16 => {
            let mut out = vec![0u8; vals.len() * 2];
            out.par_chunks_exact_mut(2)
                .zip(vals.par_iter())
                .for_each(|(dst, &v)| {
                    dst.copy_from_slice(&f16::from_f32(v).to_le_bytes());
                });
            out
        }
        _ => Vec::new(),
    }
}

fn compute_outlier_stats(values: &[f32]) -> (f64, f64, f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let n = values.len() as f64;
    let (sum, sum_sq, max_abs) = values
        .par_iter()
        .fold(
            || (0.0f64, 0.0f64, 0.0f64),
            |(s, sq, m), &v| {
                let x = f64::from(v);
                (s + x, sq + x * x, m.max(x.abs()))
            },
        )
        .reduce(
            || (0.0f64, 0.0f64, 0.0f64),
            |(s1, sq1, m1), (s2, sq2, m2)| (s1 + s2, sq1 + sq2, m1.max(m2)),
        );
    let mean = sum / n;
    let rms = (sum_sq / n).sqrt();
    let crest_factor = if rms == 0.0 { 0.0 } else { max_abs / rms };

    let (m2_sum, m4_sum) = values
        .par_iter()
        .fold(
            || (0.0f64, 0.0f64),
            |(m2, m4), &v| {
                let d = f64::from(v) - mean;
                let d2 = d * d;
                (m2 + d2, m4 + d2 * d2)
            },
        )
        .reduce(|| (0.0f64, 0.0f64), |(a1, b1), (a2, b2)| (a1 + a2, b1 + b2));
    let var = m2_sum / n;
    let kurtosis = if var == 0.0 {
        0.0
    } else {
        (m4_sum / n) / (var * var) - 3.0
    };
    (rms, max_abs, crest_factor, kurtosis)
}

fn compute_error_stats(original: &[f32], reconstructed: &[f32]) -> (f64, f64, f64) {
    if original.is_empty() {
        return (0.0, 0.0, f64::INFINITY);
    }
    let (sig_energy, noise_energy, max_abs_err) = original
        .par_iter()
        .zip(reconstructed.par_iter())
        .fold(
            || (0.0f64, 0.0f64, 0.0f64),
            |(sig, noise, m), (&x, &y)| {
                let xf = f64::from(x);
                let diff = xf - f64::from(y);
                (sig + xf * xf, noise + diff * diff, m.max(diff.abs()))
            },
        )
        .reduce(
            || (0.0f64, 0.0f64, 0.0f64),
            |(s1, n1, m1), (s2, n2, m2)| (s1 + s2, n1 + n2, m1.max(m2)),
        );
    let mse = noise_energy / (original.len() as f64);
    let sqnr_db = if noise_energy == 0.0 {
        120.0
    } else if sig_energy == 0.0 {
        0.0
    } else {
        10.0 * (sig_energy / noise_energy).log10()
    };
    (mse, max_abs_err, sqnr_db)
}

/// Quantize a model directory using the default parallel CPU (`rayon`) backend.
pub fn quantize_model_dir(
    input_dir: &Path,
    output_dir: &Path,
    cfg: &QuantizeConfig,
) -> Result<QuantizeReport, QuantizeError> {
    quantize_model_dir_with_backend(input_dir, output_dir, cfg, &CpuRayonBackend)
}

/// Quantize every `.safetensors` shard in `input_dir` using any [`QuantBackend`].
///
/// Copies all auxiliary files (config, tokenizer, etc.), emits `quant-report.json`
/// with per-tensor outlier/kurtosis and SQNR profiles, and writes `SHA256SUMS`
/// covering every output file except `SHA256SUMS` itself.
pub fn quantize_model_dir_with_backend(
    input_dir: &Path,
    output_dir: &Path,
    cfg: &QuantizeConfig,
    backend: &dyn QuantBackend,
) -> Result<QuantizeReport, QuantizeError> {
    quantize_model_dir_with_progress(input_dir, output_dir, cfg, backend, |_, _, _| {})
}

/// Same as [`quantize_model_dir_with_backend`] but invokes `on_shard(idx, total, rel_name)`
/// before processing each `.safetensors` shard.
pub fn quantize_model_dir_with_progress(
    input_dir: &Path,
    output_dir: &Path,
    cfg: &QuantizeConfig,
    backend: &dyn QuantBackend,
    on_shard: impl Fn(usize, usize, &str),
) -> Result<QuantizeReport, QuantizeError> {
    validate_quant_params(cfg.bits, cfg.group_size)?;
    if !input_dir.is_dir() {
        return Err(QuantizeError::InputNotFound(input_dir.display().to_string()));
    }
    fs::create_dir_all(output_dir).map_err(|source| QuantizeError::Io {
        path: output_dir.display().to_string(),
        source,
    })?;

    let start = Instant::now();
    let mut safetensors_files = Vec::new();
    let mut other_files = Vec::new();
    collect_files(input_dir, input_dir, &mut safetensors_files, &mut other_files)?;
    if safetensors_files.is_empty() {
        return Err(QuantizeError::NoSafetensorsFiles(
            input_dir.display().to_string(),
        ));
    }
    safetensors_files.sort();
    other_files.sort();

    // Copy non-safetensors files verbatim, preserving directory hierarchy.
    for rel in &other_files {
        let fname = rel.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if fname == "SHA256SUMS" || fname == "quant-report.json" {
            continue;
        }
        let src = input_dir.join(rel);
        let dst = output_dir.join(rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).map_err(|source| QuantizeError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
        fs::copy(&src, &dst).map_err(|source| QuantizeError::Io {
            path: dst.display().to_string(),
            source,
        })?;
    }

    let mut tensor_stats = Vec::new();
    let mut total_params = 0u64;
    let mut quantized_params = 0u64;
    let mut orig_bits_acc = 0.0f64;
    let mut packed_bits_acc = 0.0f64;
    let mut total_sig_energy = 0.0f64;
    let mut total_noise_energy = 0.0f64;
    let mut total_quant_elements = 0usize;
    let mut packed_weight_map: BTreeMap<String, String> = BTreeMap::new();
    let mut packed_total_tensor_bytes = 0u64;

    let total_shards = safetensors_files.len();
    for (shard_idx, rel) in safetensors_files.iter().enumerate() {
        let src = input_dir.join(rel);
        let dst = output_dir.join(rel);
        let shard_rel_slash = rel.to_string_lossy().replace('\\', "/");
        on_shard(shard_idx + 1, total_shards, &shard_rel_slash);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).map_err(|source| QuantizeError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }

        // Scope the input shard bytes so they are freed before serializing the output shard.
        type RawTensorList = Vec<(String, Dtype, Vec<usize>, Vec<u8>)>;
        let (owned_tensors, metadata): (RawTensorList, HashMap<String, String>) = {
            let raw_file = fs::read(&src).map_err(|source| QuantizeError::Io {
                path: src.display().to_string(),
                source,
            })?;
            let (_, raw_meta) =
                SafeTensors::read_metadata(&raw_file).map_err(|err| QuantizeError::Safetensors {
                    path: src.display().to_string(),
                    message: err.to_string(),
                })?;
            let st = SafeTensors::deserialize(&raw_file).map_err(|err| QuantizeError::Safetensors {
                path: src.display().to_string(),
                message: err.to_string(),
            })?;

            let mut metadata: HashMap<String, String> = raw_meta
                .metadata()
                .as_ref()
                .cloned()
                .unwrap_or_default();
            metadata.insert("anvil_quant_backend".to_string(), backend.name().to_string());
            metadata.insert("anvil_quant_bits".to_string(), cfg.bits.to_string());
            metadata.insert(
                "anvil_quant_group_size".to_string(),
                cfg.group_size.to_string(),
            );
            metadata.insert(
                "anvil_quant_format".to_string(),
                cfg.format.as_str().to_string(),
            );
            metadata.insert(
                "anvil_quant_method".to_string(),
                cfg.algorithm.as_str().to_string(),
            );
            if matches!(
                cfg.algorithm,
                QuantAlgorithm::Hadamard | QuantAlgorithm::HadamardAsym
            ) && cfg.group_size.is_power_of_two()
            {
                metadata.insert(
                    "anvil_quant_hadamard_block".to_string(),
                    cfg.group_size.to_string(),
                );
            }

            let mut names = st.names();
            names.sort();

            let mut owned_tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();

            for name in names {
                let view = st.tensor(name).map_err(|err| QuantizeError::Safetensors {
                    path: src.display().to_string(),
                    message: err.to_string(),
                })?;
                let shape = view.shape().to_vec();
                let dtype = view.dtype();
                let elements: usize = shape
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .unwrap_or(0);
                let orig_bpw = dtype_bits(dtype);
                total_params = total_params.saturating_add(elements as u64);
                orig_bits_acc += (elements as f64) * orig_bpw;

                let override_bits = cfg.bit_overrides.get(name).copied();
                let (do_quant, tensor_bits) = match override_bits {
                    Some(b) if b >= 16 => (false, orig_bpw as u8),
                    Some(b) if (2..=8).contains(&b) && matches!(dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16) && shape.len() >= 2 => {
                        (true, b)
                    }
                    _ => (
                        should_quantize_tensor(name, &shape, dtype, elements, cfg),
                        cfg.bits,
                    ),
                };
                if do_quant {
                    let values = decode_to_f32(dtype, view.data());
                    let (rms, max_abs, crest_factor, kurtosis) = compute_outlier_stats(&values);
                    let qout = backend.quantize_groupwise_with_algorithm(
                        &values,
                        tensor_bits,
                        cfg.group_size,
                        cfg.algorithm,
                    )?;

                    // Accumulate global signal/noise energy across quantized tensors.
                    let sig_e: f64 = values
                        .par_iter()
                        .map(|&v| f64::from(v) * f64::from(v))
                        .sum();
                    total_sig_energy += sig_e;
                    total_noise_energy += qout.mse * (elements as f64);
                    total_quant_elements += elements;
                    quantized_params = quantized_params.saturating_add(elements as u64);

                    let extra_meta_bits = if qout.zeros.is_some() { 32.0 } else { 16.0 };
                    let eff_bpw = f64::from(tensor_bits) + extra_meta_bits / (cfg.group_size as f64);
                    packed_bits_acc += (elements as f64) * eff_bpw;

                    match cfg.format {
                        OutputFormat::FakeQuant => {
                            let encoded = encode_from_f32(dtype, &qout.dequantized);
                            owned_tensors.push((name.to_string(), dtype, shape.clone(), encoded));
                        }
                        OutputFormat::Packed => {
                            let packed = pack_codes_lsb(&qout.shifted_codes, tensor_bits);
                            let mut scale_bytes = Vec::with_capacity(qout.scales.len() * 2);
                            for &s in &qout.scales {
                                scale_bytes.extend_from_slice(&f16::from_f32(s).to_le_bytes());
                            }
                            let num_groups = qout.scales.len();
                            metadata.insert(
                                format!("anvil_quant_orig_shape:{name}"),
                                shape
                                    .iter()
                                    .map(usize::to_string)
                                    .collect::<Vec<_>>()
                                    .join(","),
                            );
                            metadata.insert(
                                format!("anvil_quant_orig_dtype:{name}"),
                                format!("{dtype:?}"),
                            );
                            metadata.insert(
                                format!("anvil_quant_bits:{name}"),
                                tensor_bits.to_string(),
                            );
                            owned_tensors.push((
                                format!("{name}.qweight"),
                                Dtype::U8,
                                vec![packed.len()],
                                packed,
                            ));
                            owned_tensors.push((
                                format!("{name}.scales"),
                                Dtype::F16,
                                vec![num_groups],
                                scale_bytes,
                            ));
                            if let Some(ref zeros) = qout.zeros {
                                let mut zero_bytes = Vec::with_capacity(zeros.len() * 2);
                                for &z in zeros {
                                    zero_bytes.extend_from_slice(&f16::from_f32(z).to_le_bytes());
                                }
                                owned_tensors.push((
                                    format!("{name}.zeros"),
                                    Dtype::F16,
                                    vec![num_groups],
                                    zero_bytes,
                                ));
                            }
                        }
                    }

                    tensor_stats.push(TensorQuantStats {
                        name: name.to_string(),
                        shape,
                        dtype: format!("{dtype:?}"),
                        quantized: true,
                        elements,
                        bits: tensor_bits,
                        rms,
                        max_abs,
                        crest_factor,
                        kurtosis,
                        mse: qout.mse,
                        max_abs_err: qout.max_abs_err,
                        sqnr_db: qout.sqnr_db,
                    });
                } else {
                    let (rms, max_abs, crest_factor, kurtosis) =
                        if matches!(dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16) && elements <= 1_000_000 {
                            compute_outlier_stats(&decode_to_f32(dtype, view.data()))
                        } else {
                            (0.0, 0.0, 0.0, 0.0)
                        };
                    packed_bits_acc += (elements as f64) * orig_bpw;
                    owned_tensors.push((
                        name.to_string(),
                        dtype,
                        shape.clone(),
                        view.data().to_vec(),
                    ));
                    tensor_stats.push(TensorQuantStats {
                        name: name.to_string(),
                        shape,
                        dtype: format!("{dtype:?}"),
                        quantized: false,
                        elements,
                        bits: orig_bpw as u8,
                        rms,
                        max_abs,
                        crest_factor,
                        kurtosis,
                        mse: 0.0,
                        max_abs_err: 0.0,
                        sqnr_db: 120.0,
                    });
                }
            }

            (owned_tensors, metadata)
        };

        if cfg.format == OutputFormat::Packed {
            for (t_name, _, _, bytes) in &owned_tensors {
                packed_weight_map.insert(t_name.clone(), shard_rel_slash.clone());
                packed_total_tensor_bytes =
                    packed_total_tensor_bytes.saturating_add(bytes.len() as u64);
            }
        }

        let mut views = Vec::with_capacity(owned_tensors.len());
        for (name, dtype, shape, bytes) in &owned_tensors {
            let tv = TensorView::new(*dtype, shape.clone(), bytes).map_err(|err| {
                QuantizeError::Safetensors {
                    path: dst.display().to_string(),
                    message: format!("tensor '{name}': {err}"),
                }
            })?;
            views.push((name.as_str(), tv));
        }

        let serialized = serialize(views, Some(metadata)).map_err(|err| {
            QuantizeError::Safetensors {
                path: dst.display().to_string(),
                message: err.to_string(),
            }
        })?;
        fs::write(&dst, serialized).map_err(|source| QuantizeError::Io {
            path: dst.display().to_string(),
            source,
        })?;
    }

    // Rewrite multi-shard model.safetensors.index.json for Packed exports so
    // weight_map references the emitted `.qweight` / `.scales` tensor names.
    if cfg.format == OutputFormat::Packed {
        let index_path = output_dir.join("model.safetensors.index.json");
        if index_path.is_file() {
            let raw_idx = fs::read_to_string(&index_path).map_err(|source| QuantizeError::Io {
                path: index_path.display().to_string(),
                source,
            })?;
            let mut idx_val: serde_json::Value = serde_json::from_str(&raw_idx)?;
            if let Some(obj) = idx_val.as_object_mut() {
                let meta = obj
                    .entry("metadata")
                    .or_insert_with(|| serde_json::json!({}));
                if let Some(meta_obj) = meta.as_object_mut() {
                    meta_obj.insert(
                        "total_size".to_string(),
                        serde_json::json!(packed_total_tensor_bytes),
                    );
                }
                let wm: serde_json::Map<String, serde_json::Value> = packed_weight_map
                    .into_iter()
                    .map(|(k, v)| (k, serde_json::Value::String(v)))
                    .collect();
                obj.insert("weight_map".to_string(), serde_json::Value::Object(wm));
            }
            let updated = serde_json::to_string_pretty(&idx_val)?;
            fs::write(&index_path, format!("{updated}\n")).map_err(|source| QuantizeError::Io {
                path: index_path.display().to_string(),
                source,
            })?;
        }
    }

    // Build worst-SQNR and highest-kurtosis diagnostic lists.
    let quantized_stats: Vec<TensorQuantStats> = tensor_stats
        .iter()
        .filter(|t| t.quantized)
        .cloned()
        .collect();

    let distinct_q_bits: HashSet<u8> = quantized_stats.iter().map(|t| t.bits).collect();
    let mixed_precision = distinct_q_bits.len() > 1 || !cfg.bit_overrides.is_empty();

    let mut worst_sqnr_layers = quantized_stats.clone();
    worst_sqnr_layers.sort_by(|a, b| a.sqnr_db.total_cmp(&b.sqnr_db));
    worst_sqnr_layers.truncate(5);

    let mut top_outlier_layers = quantized_stats;
    top_outlier_layers.sort_by(|a, b| b.kurtosis.total_cmp(&a.kurtosis));
    top_outlier_layers.truncate(5);

    let mut seen = HashSet::new();
    let mut recommended_overrides = Vec::new();
    for item in worst_sqnr_layers.iter().chain(top_outlier_layers.iter()) {
        if (item.kurtosis > 10.0 || worst_sqnr_layers.iter().any(|w| w.name == item.name))
            && seen.insert(item.name.clone())
        {
            recommended_overrides.push(item.name.clone());
        }
    }

    let kept_params = total_params.saturating_sub(quantized_params);
    let quantized_ratio = if total_params == 0 {
        0.0
    } else {
        (quantized_params as f64) / (total_params as f64)
    };
    let original_avg_bpw = if total_params == 0 {
        0.0
    } else {
        orig_bits_acc / (total_params as f64)
    };
    let effective_packed_bpw = if total_params == 0 {
        0.0
    } else {
        packed_bits_acc / (total_params as f64)
    };
    let overall_mse = if total_quant_elements == 0 {
        0.0
    } else {
        total_noise_energy / (total_quant_elements as f64)
    };
    let overall_sqnr_db = if total_noise_energy == 0.0 {
        120.0
    } else if total_sig_energy == 0.0 {
        0.0
    } else {
        10.0 * (total_sig_energy / total_noise_energy).log10()
    };

    // Write quant-report.json first so SHA256SUMS covers it too.
    let report_path = output_dir.join("quant-report.json");
    let mut report = QuantizeReport {
        schema: QUANT_REPORT_SCHEMA_V1.to_string(),
        backend: backend.name().to_string(),
        format: cfg.format,
        method: cfg.algorithm,
        bits: cfg.bits,
        mixed_precision,
        group_size: cfg.group_size,
        elapsed_secs: start.elapsed().as_secs_f64(),
        total_params,
        quantized_params,
        kept_params,
        quantized_ratio,
        original_avg_bpw,
        effective_packed_bpw,
        overall_mse,
        overall_sqnr_db,
        worst_sqnr_layers,
        top_outlier_layers,
        recommended_overrides,
        tensors: tensor_stats,
        output_files: 0,
        total_output_bytes: 0,
    };
    let report_json = serde_json::to_string_pretty(&report)?;
    fs::write(&report_path, &report_json).map_err(|source| QuantizeError::Io {
        path: report_path.display().to_string(),
        source,
    })?;

    // Compute SHA256SUMS for every output file (excluding SHA256SUMS itself).
    let (sha_lines, out_count, out_bytes) = build_sha256sums(output_dir)?;
    let sums_path = output_dir.join("SHA256SUMS");
    fs::write(&sums_path, sha_lines).map_err(|source| QuantizeError::Io {
        path: sums_path.display().to_string(),
        source,
    })?;
    report.output_files = out_count;
    report.total_output_bytes = out_bytes;

    Ok(report)
}

fn collect_files(
    root: &Path,
    dir: &Path,
    safetensors_out: &mut Vec<PathBuf>,
    other_out: &mut Vec<PathBuf>,
) -> Result<(), QuantizeError> {
    let entries = fs::read_dir(dir).map_err(|source| QuantizeError::Io {
        path: dir.display().to_string(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| QuantizeError::Io {
            path: dir.display().to_string(),
            source,
        })?;
        let p = entry.path();
        let file_name = entry.file_name();
        if let Some(name) = file_name.to_str()
            && name.starts_with('.')
        {
            continue;
        }
        if p.is_dir() {
            collect_files(root, &p, safetensors_out, other_out)?;
        } else if let Ok(rel) = p.strip_prefix(root) {
            if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                safetensors_out.push(rel.to_path_buf());
            } else {
                other_out.push(rel.to_path_buf());
            }
        }
    }
    Ok(())
}

fn build_sha256sums(output_dir: &Path) -> Result<(String, usize, u64), QuantizeError> {
    let mut st_files = Vec::new();
    let mut other_files = Vec::new();
    collect_files(output_dir, output_dir, &mut st_files, &mut other_files)?;
    let mut all_rels: Vec<PathBuf> = st_files.into_iter().chain(other_files).collect();
    all_rels.sort();

    let mut manifest = String::new();
    let mut count = 0usize;
    let mut total_bytes = 0u64;
    let mut buf = vec![0u8; 1024 * 1024];

    for rel in all_rels {
        let rel_str = rel.to_string_lossy();
        if rel_str == "SHA256SUMS" {
            continue;
        }
        let full = output_dir.join(&rel);
        let mut file = File::open(&full).map_err(|source| QuantizeError::Io {
            path: full.display().to_string(),
            source,
        })?;
        let mut hasher = Sha256::new();
        loop {
            let n = file.read(&mut buf).map_err(|source| QuantizeError::Io {
                path: full.display().to_string(),
                source,
            })?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            total_bytes = total_bytes.saturating_add(n as u64);
        }
        let digest = hex::encode(hasher.finalize());
        manifest.push_str(&format!("{digest}  {rel_str}\n"));
        count += 1;
    }

    Ok((manifest, count, total_bytes))
}

/// Utility helper for converting a tensor metadata map into deterministic sorted JSON if needed.
#[allow(dead_code)]
fn _sorted_map_marker(_: &BTreeMap<String, String>) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::staging::parse_sha256sums;

    fn make_bf16_bytes(vals: &[f32]) -> Vec<u8> {
        encode_from_f32(Dtype::BF16, vals)
    }

    fn build_synthetic_model(dir: &Path) {
        let rows = 32usize;
        let cols = 64usize;
        let n = rows * cols; // 2048 >= min_tensor_elements

        let embed: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.01).sin() * 0.2).collect();
        let norm: Vec<f32> = (0..cols).map(|i| 1.0 + (i as f32) * 0.001).collect();
        let gate_proj: Vec<f32> = (0..n)
            .map(|i| ((i as f32) * 0.037).sin() * 0.35 + ((i as f32) * 0.013).cos() * 0.15)
            .collect();
        let mut down_proj = gate_proj.clone();
        // Inject heavy-tailed outlier spikes into down_proj.
        down_proj[17] = 24.0;
        down_proj[513] = -21.5;

        let embed_b = make_bf16_bytes(&embed);
        let norm_b = make_bf16_bytes(&norm);
        let gate_b = make_bf16_bytes(&gate_proj);
        let down_b = make_bf16_bytes(&down_proj);

        let views = vec![
            (
                "model.embed_tokens.weight",
                TensorView::new(Dtype::BF16, vec![rows, cols], &embed_b).expect("embed"),
            ),
            (
                "model.layers.0.input_layernorm.weight",
                TensorView::new(Dtype::BF16, vec![cols], &norm_b).expect("norm"),
            ),
            (
                "model.layers.0.mlp.gate_proj.weight",
                TensorView::new(Dtype::BF16, vec![rows, cols], &gate_b).expect("gate_proj"),
            ),
            (
                "model.layers.0.mlp.down_proj.weight",
                TensorView::new(Dtype::BF16, vec![rows, cols], &down_b).expect("down_proj"),
            ),
        ];

        let encoded = serialize(views, None).expect("serialize");
        fs::write(dir.join("model.safetensors"), encoded).expect("write shard");
        fs::write(dir.join("config.json"), r#"{"model_type":"llama"}"#).expect("write config");
    }

    #[test]
    fn protects_sensitive_tensors_detects_outliers_and_scales_sqnr_with_bits() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path().join("base");
        fs::create_dir_all(&base).expect("mkdir base");
        build_synthetic_model(&base);

        let mut sqnrs = Vec::new();
        for bits in [2u8, 3, 4] {
            let out = tmp.path().join(format!("q{bits}"));
            let cfg = QuantizeConfig {
                bits,
                group_size: 64,
                format: OutputFormat::FakeQuant,
                ..Default::default()
            };
            let report = quantize_model_dir(&base, &out, &cfg).expect("quantize");
            let by_name: HashMap<&str, &TensorQuantStats> = report
                .tensors
                .iter()
                .map(|t| (t.name.as_str(), t))
                .collect();
            assert!(!by_name["model.embed_tokens.weight"].quantized);
            assert!(!by_name["model.layers.0.input_layernorm.weight"].quantized);
            assert!(by_name["model.layers.0.mlp.gate_proj.weight"].quantized);
            assert!(by_name["model.layers.0.mlp.down_proj.weight"].quantized);
            assert_eq!(
                report.top_outlier_layers[0].name,
                "model.layers.0.mlp.down_proj.weight"
            );
            assert!(report.top_outlier_layers[0].kurtosis > 10.0);
            sqnrs.push(report.overall_sqnr_db);

            // Verify SHA256SUMS entries all match files on disk.
            let sums = fs::read_to_string(out.join("SHA256SUMS")).expect("read SHA256SUMS");
            let entries = parse_sha256sums(&sums).expect("parse SHA256SUMS");
            assert!(entries.len() >= 3);
            for entry in entries {
                let bytes = fs::read(out.join(&entry.rel_path)).expect("read verified file");
                let digest = hex::encode(Sha256::digest(&bytes));
                assert_eq!(digest, entry.digest, "mismatch on {}", entry.rel_path);
            }
        }
        assert!(sqnrs[2] > sqnrs[1], "4-bit SQNR must exceed 3-bit");
        assert!(sqnrs[1] > sqnrs[0], "3-bit SQNR must exceed 2-bit");
    }

    #[test]
    fn packed_mode_shrinks_shard_and_unpacks_accurately() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path().join("base");
        let fq_dir = tmp.path().join("fq4");
        let pk_dir = tmp.path().join("pk4");
        fs::create_dir_all(&base).expect("mkdir base");
        build_synthetic_model(&base);

        let fq_cfg = QuantizeConfig {
            bits: 4,
            group_size: 64,
            format: OutputFormat::FakeQuant,
            ..Default::default()
        };
        let pk_cfg = QuantizeConfig {
            bits: 4,
            group_size: 64,
            format: OutputFormat::Packed,
            ..Default::default()
        };
        quantize_model_dir(&base, &fq_dir, &fq_cfg).expect("fake quant");
        quantize_model_dir(&base, &pk_dir, &pk_cfg).expect("packed quant");

        let fq_size = fs::metadata(fq_dir.join("model.safetensors"))
            .expect("fq size")
            .len();
        let pk_size = fs::metadata(pk_dir.join("model.safetensors"))
            .expect("pk size")
            .len();
        assert!(
            pk_size < fq_size,
            "expected packed shard ({pk_size}) < fake-quant shard ({fq_size})"
        );

        let fq_bytes = fs::read(fq_dir.join("model.safetensors")).expect("read fq");
        let pk_bytes = fs::read(pk_dir.join("model.safetensors")).expect("read pk");
        let fq_st = SafeTensors::deserialize(&fq_bytes).expect("fq st");
        let pk_st = SafeTensors::deserialize(&pk_bytes).expect("pk st");

        let target = "model.layers.0.mlp.gate_proj.weight";
        let fq_vals = decode_to_f32(Dtype::BF16, fq_st.tensor(target).expect("fq gate").data());
        let qweight = pk_st
            .tensor(&format!("{target}.qweight"))
            .expect("qweight")
            .data();
        let scales_raw = pk_st
            .tensor(&format!("{target}.scales"))
            .expect("scales")
            .data();
        let scales: Vec<f16> = scales_raw
            .as_chunks::<2>().0.iter()
            .map(|c| f16::from_le_bytes([c[0], c[1]]))
            .collect();
        let unpacked =
            unpack_symmetric_groupwise(qweight, &scales, fq_vals.len(), 4, 64).expect("unpack");
        for (i, (&u, &f)) in unpacked.iter().zip(fq_vals.iter()).enumerate() {
            assert!(
                (u - f).abs() <= 0.01,
                "packed/fake-quant mismatch at {i}: unpacked={u}, fake_quant={f}"
            );
        }
    }

    #[test]
    fn mixed_precision_bit_overrides_apply_per_tensor() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path().join("base");
        let out = tmp.path().join("mixed");
        fs::create_dir_all(&base).expect("mkdir base");
        build_synthetic_model(&base);

        let mut bit_overrides = BTreeMap::new();
        bit_overrides.insert("model.layers.0.mlp.gate_proj.weight".to_string(), 3);
        bit_overrides.insert("model.layers.0.mlp.down_proj.weight".to_string(), 8);
        let cfg = QuantizeConfig {
            bits: 4,
            group_size: 64,
            format: OutputFormat::FakeQuant,
            bit_overrides,
            ..Default::default()
        };
        let report = quantize_model_dir(&base, &out, &cfg).expect("mixed quant");
        let by_name: HashMap<&str, &TensorQuantStats> = report
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t))
            .collect();
        assert_eq!(by_name["model.layers.0.mlp.gate_proj.weight"].bits, 3);
        assert_eq!(by_name["model.layers.0.mlp.down_proj.weight"].bits, 8);
        assert!(by_name["model.layers.0.mlp.down_proj.weight"].sqnr_db > 30.0);
    }

    #[test]
    fn fwht_and_signs_are_exact_involution() {
        let signs = hadamard_signs(64);
        let original: Vec<f32> = (0..64)
            .map(|i| ((i as f32) * 0.21).sin() * 1.7 + if i == 13 { 15.0 } else { 0.0 })
            .collect();
        let mut buf: Vec<f32> = original
            .iter()
            .zip(signs.iter())
            .map(|(&x, &s)| x * s)
            .collect();
        fwht_in_place(&mut buf);
        fwht_in_place(&mut buf);
        for (i, (&v, (&s, &orig))) in buf.iter().zip(signs.iter().zip(original.iter())).enumerate() {
            let recovered = v * s;
            assert!(
                (recovered - orig).abs() < 1e-5,
                "involution error at {i}: recovered={recovered}, orig={orig}"
            );
        }
    }

    #[test]
    fn hadamard_and_clip_beat_rtn_on_outliers_and_dc_shift() {
        let n = 4096usize;
        let base: Vec<f32> = (0..n)
            .map(|i| ((i as f32) * 0.073).sin() * 0.25 + ((i as f32) * 0.19).cos() * 0.15)
            .collect();
        let mut giant_outliers = base.clone();
        let mut moderate_outliers = base;
        for g in 0..(n / 64) {
            giant_outliers[g * 64 + 7] = 6.5;
            giant_outliers[g * 64 + 39] = -5.8;
            moderate_outliers[g * 64 + 7] = 1.25;
        }
        let backend = CpuRayonBackend;
        for bits in [3u8, 4] {
            let rtn_g = backend
                .quantize_groupwise_with_algorithm(&giant_outliers, bits, 64, QuantAlgorithm::Rtn)
                .expect("rtn giant");
            let clip_g = backend
                .quantize_groupwise_with_algorithm(&giant_outliers, bits, 64, QuantAlgorithm::Clip)
                .expect("clip giant");
            let had_g = backend
                .quantize_groupwise_with_algorithm(
                    &giant_outliers,
                    bits,
                    64,
                    QuantAlgorithm::Hadamard,
                )
                .expect("hadamard giant");
            assert!(
                clip_g.sqnr_db >= rtn_g.sqnr_db - 1e-6,
                "bits={bits}: clip SQNR ({:.2}) must not regress below rtn ({:.2})",
                clip_g.sqnr_db,
                rtn_g.sqnr_db
            );
            assert!(
                had_g.sqnr_db > rtn_g.sqnr_db,
                "bits={bits}: expected hadamard SQNR ({:.2}) > rtn ({:.2}) on giant spikes",
                had_g.sqnr_db,
                rtn_g.sqnr_db
            );

            let rtn_m = backend
                .quantize_groupwise_with_algorithm(
                    &moderate_outliers,
                    bits,
                    64,
                    QuantAlgorithm::Rtn,
                )
                .expect("rtn mod");
            let clip_m = backend
                .quantize_groupwise_with_algorithm(
                    &moderate_outliers,
                    bits,
                    64,
                    QuantAlgorithm::Clip,
                )
                .expect("clip mod");
            assert!(
                clip_m.sqnr_db > rtn_m.sqnr_db,
                "bits={bits}: expected clip SQNR ({:.2}) > rtn ({:.2}) on moderate outliers",
                clip_m.sqnr_db,
                rtn_m.sqnr_db
            );
        }
    }

    #[test]
    fn packed_hadamard_roundtrips_with_fake_quant() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path().join("base");
        let fq_dir = tmp.path().join("fq_had");
        let pk_dir = tmp.path().join("pk_had");
        fs::create_dir_all(&base).expect("mkdir base");
        build_synthetic_model(&base);

        let fq_cfg = QuantizeConfig {
            bits: 4,
            group_size: 64,
            format: OutputFormat::FakeQuant,
            algorithm: QuantAlgorithm::Hadamard,
            ..Default::default()
        };
        let pk_cfg = QuantizeConfig {
            bits: 4,
            group_size: 64,
            format: OutputFormat::Packed,
            algorithm: QuantAlgorithm::Hadamard,
            ..Default::default()
        };
        let fq_rep = quantize_model_dir(&base, &fq_dir, &fq_cfg).expect("fq had");
        let pk_rep = quantize_model_dir(&base, &pk_dir, &pk_cfg).expect("pk had");
        assert_eq!(fq_rep.method, QuantAlgorithm::Hadamard);
        assert_eq!(pk_rep.method, QuantAlgorithm::Hadamard);

        let fq_bytes = fs::read(fq_dir.join("model.safetensors")).expect("read fq");
        let pk_bytes = fs::read(pk_dir.join("model.safetensors")).expect("read pk");
        let fq_st = SafeTensors::deserialize(&fq_bytes).expect("fq st");
        let pk_st = SafeTensors::deserialize(&pk_bytes).expect("pk st");

        let target = "model.layers.0.mlp.down_proj.weight";
        let fq_vals = decode_to_f32(Dtype::BF16, fq_st.tensor(target).expect("fq down").data());
        let qweight = pk_st
            .tensor(&format!("{target}.qweight"))
            .expect("qweight")
            .data();
        let scales_raw = pk_st
            .tensor(&format!("{target}.scales"))
            .expect("scales")
            .data();
        let scales: Vec<f16> = scales_raw
            .as_chunks::<2>().0.iter()
            .map(|c| f16::from_le_bytes([c[0], c[1]]))
            .collect();
        let unpacked = unpack_groupwise_with_algorithm(
            qweight,
            &scales,
            fq_vals.len(),
            4,
            64,
            QuantAlgorithm::Hadamard,
        )
        .expect("unpack hadamard");
        for (i, (&u, &f)) in unpacked.iter().zip(fq_vals.iter()).enumerate() {
            assert!(
                (u - f).abs() <= 0.1,
                "hadamard packed/fake-quant mismatch at {i}: unpacked={u}, fake_quant={f}"
            );
        }
    }

    #[test]
    fn skips_hidden_cache_dir_and_updates_packed_index_json() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path().join("base");
        let out = tmp.path().join("pk_indexed");
        fs::create_dir_all(base.join(".cache")).expect("mkdir .cache");
        fs::write(base.join(".cache/junk.bin"), b"ignored").expect("write junk");
        build_synthetic_model(&base);
        fs::write(
            base.join("model.safetensors.index.json"),
            r#"{"metadata":{"total_size":1},"weight_map":{"model.layers.0.mlp.gate_proj.weight":"model.safetensors"}}"#,
        )
        .expect("write index");

        let cfg = QuantizeConfig {
            bits: 4,
            group_size: 64,
            format: OutputFormat::Packed,
            algorithm: QuantAlgorithm::Hadamard,
            ..Default::default()
        };
        quantize_model_dir(&base, &out, &cfg).expect("quantize");
        assert!(!out.join(".cache").exists());

        let idx_raw = fs::read_to_string(out.join("model.safetensors.index.json"))
            .expect("read updated index");
        let idx: serde_json::Value = serde_json::from_str(&idx_raw).expect("parse index");
        let wm = idx["weight_map"].as_object().expect("weight_map");
        assert!(wm.contains_key("model.layers.0.mlp.gate_proj.weight.qweight"));
        assert!(wm.contains_key("model.layers.0.mlp.gate_proj.weight.scales"));
        assert!(wm.contains_key("model.embed_tokens.weight"));
        assert!(!wm.contains_key("model.layers.0.mlp.gate_proj.weight"));
        assert!(idx["metadata"]["total_size"].as_u64().unwrap_or(0) > 1);
    }

    #[test]
    fn hadamard_asym_beats_symmetric_hadamard_at_2bit_and_3bit() {
        let n = 4096usize;
        // Include a positive DC bias + mild skew so asymmetric `[0, 2^b-1]` range shines.
        let values: Vec<f32> = (0..n)
            .map(|i| 0.35 + ((i as f32) * 0.091).sin() * 0.45 + if i % 64 == 9 { 2.8 } else { 0.0 })
            .collect();
        let backend = CpuRayonBackend;
        for bits in [2u8, 3] {
            let sym = backend
                .quantize_groupwise_with_algorithm(&values, bits, 64, QuantAlgorithm::Hadamard)
                .expect("sym");
            let asym = backend
                .quantize_groupwise_with_algorithm(&values, bits, 64, QuantAlgorithm::HadamardAsym)
                .expect("asym");
            assert!(asym.zeros.is_some());
            assert!(
                asym.sqnr_db > sym.sqnr_db,
                "bits={bits}: expected hadamard_asym ({:.2}) > sym hadamard ({:.2})",
                asym.sqnr_db,
                sym.sqnr_db
            );
        }
    }

    #[test]
    fn packed_hadamard_asym_roundtrips_with_fake_quant() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path().join("base");
        let fq_dir = tmp.path().join("fq_asym");
        let pk_dir = tmp.path().join("pk_asym");
        fs::create_dir_all(&base).expect("mkdir base");
        build_synthetic_model(&base);

        let fq_cfg = QuantizeConfig {
            bits: 3,
            group_size: 64,
            format: OutputFormat::FakeQuant,
            algorithm: QuantAlgorithm::HadamardAsym,
            ..Default::default()
        };
        let pk_cfg = QuantizeConfig {
            bits: 3,
            group_size: 64,
            format: OutputFormat::Packed,
            algorithm: QuantAlgorithm::HadamardAsym,
            ..Default::default()
        };
        quantize_model_dir(&base, &fq_dir, &fq_cfg).expect("fq asym");
        quantize_model_dir(&base, &pk_dir, &pk_cfg).expect("pk asym");

        let fq_bytes = fs::read(fq_dir.join("model.safetensors")).expect("read fq");
        let pk_bytes = fs::read(pk_dir.join("model.safetensors")).expect("read pk");
        let fq_st = SafeTensors::deserialize(&fq_bytes).expect("fq st");
        let pk_st = SafeTensors::deserialize(&pk_bytes).expect("pk st");

        let target = "model.layers.0.mlp.down_proj.weight";
        let fq_vals = decode_to_f32(Dtype::BF16, fq_st.tensor(target).expect("fq").data());
        let qweight = pk_st
            .tensor(&format!("{target}.qweight"))
            .expect("qweight")
            .data();
        let scales: Vec<f16> = pk_st
            .tensor(&format!("{target}.scales"))
            .expect("scales")
            .data()
            .as_chunks::<2>().0.iter()
            .map(|c| f16::from_le_bytes([c[0], c[1]]))
            .collect();
        let zeros: Vec<f16> = pk_st
            .tensor(&format!("{target}.zeros"))
            .expect("zeros")
            .data()
            .as_chunks::<2>().0.iter()
            .map(|c| f16::from_le_bytes([c[0], c[1]]))
            .collect();
        let unpacked = unpack_groupwise_asym(qweight, &scales, &zeros, fq_vals.len(), 3, 64, true)
            .expect("unpack asym");
        for (i, (&u, &f)) in unpacked.iter().zip(fq_vals.iter()).enumerate() {
            assert!(
                (u - f).abs() <= 0.12,
                "asym packed/fake-quant mismatch at {i}: unpacked={u}, fake_quant={f}"
            );
        }
    }
}
