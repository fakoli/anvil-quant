//! Portable `#[cube]` quantization kernels compiled via CubeCL.
//!
//! The same kernel compiles to CPU SIMD under `cubecl-cpu` and to CUDA PTX
//! under `cubecl-cuda`, implementing [`anvil_quant_core::QuantBackend`] so the
//! rest of `anvil-quant` stays completely backend-agnostic.

use cubecl::prelude::*;

use anvil_quant_core::{
    QuantBackend, QuantizeError, QuantizedTensorOutput, compute_group_scales,
    finalize_quant_output, qmax_for_bits, validate_quant_params,
};

#[cfg(feature = "cubecl-cpu")]
use std::time::Instant;

#[cfg(feature = "cubecl-cpu")]
use crate::{CudaLabError, QuantBenchReport, compute_quant_metrics};

/// Symmetric per-group quantize-and-dequantize kernel using precomputed group scales.
#[cube(launch_unchecked)]
pub fn symmetric_qdq_groupwise(
    input: &[f32],
    scales: &[f32],
    output: &mut [f32],
    group_size: usize,
    qmax: f32,
) {
    if ABSOLUTE_POS < input.len() {
        let g = ABSOLUTE_POS / group_size;
        let scale = scales[g];
        let x = input[ABSOLUTE_POS];
        let q = (x / scale).round().clamp(-qmax, qmax);
        output[ABSOLUTE_POS] = q * scale;
    }
}

/// Shared CubeCL execution path targeting any [`cubecl::Device`] (CPU or CUDA).
pub fn run_cubecl_on_device(
    device: cubecl::Device,
    backend_name: &'static str,
    input: &[f32],
    bits: u8,
    group_size: usize,
) -> Result<QuantizedTensorOutput, QuantizeError> {
    validate_quant_params(bits, group_size)?;
    if input.is_empty() {
        return Err(QuantizeError::Backend {
            backend: backend_name.to_string(),
            message: "input slice must not be empty".to_string(),
        });
    }

    let scales = compute_group_scales(input, bits, group_size)?;
    let qmax = qmax_for_bits(bits) as f32;

    let client = device.client();
    let input_handle = client.create_from_slice(f32::as_bytes(input));
    let scales_handle = client.create_from_slice(f32::as_bytes(&scales));
    let output_handle = client.empty(core::mem::size_of_val(input));

    let n = input.len();
    let threads_per_cube = 64u32;
    let num_cubes = (n as u32).div_ceil(threads_per_cube);

    unsafe {
        symmetric_qdq_groupwise::launch_unchecked(
            &client,
            CubeCount::Static(num_cubes, 1, 1),
            CubeDim::new_1d(threads_per_cube),
            BufferArg::from_raw_parts(input_handle, n),
            BufferArg::from_raw_parts(scales_handle, scales.len()),
            BufferArg::from_raw_parts(output_handle.clone(), n),
            group_size,
            qmax,
        );
    }

    let raw = client.read_one_unchecked(output_handle);
    let dequantized = f32::from_bytes(&raw).to_vec();
    Ok(finalize_quant_output(
        input,
        dequantized,
        scales,
        bits,
        group_size,
    ))
}

/// CubeCL CPU [`QuantBackend`] adapter (`--features cubecl-cpu`).
#[cfg(feature = "cubecl-cpu")]
#[derive(Debug, Default, Clone, Copy)]
pub struct CubeClCpuBackend;

#[cfg(feature = "cubecl-cpu")]
impl QuantBackend for CubeClCpuBackend {
    fn name(&self) -> &'static str {
        "cubecl-cpu"
    }

    fn quantize_groupwise(
        &self,
        input: &[f32],
        bits: u8,
        group_size: usize,
    ) -> Result<QuantizedTensorOutput, QuantizeError> {
        run_cubecl_on_device(
            cubecl::Device::Cpu(Default::default()),
            self.name(),
            input,
            bits,
            group_size,
        )
    }
}

/// CubeCL CUDA [`QuantBackend`] adapter (`--features cubecl-cuda`).
#[cfg(feature = "cubecl-cuda")]
#[derive(Debug, Clone, Copy)]
pub struct CubeClCudaBackend {
    pub device_index: usize,
}

#[cfg(feature = "cubecl-cuda")]
impl Default for CubeClCudaBackend {
    fn default() -> Self {
        Self { device_index: 0 }
    }
}

#[cfg(feature = "cubecl-cuda")]
impl QuantBackend for CubeClCudaBackend {
    fn name(&self) -> &'static str {
        "cubecl-cuda"
    }

    fn quantize_groupwise(
        &self,
        input: &[f32],
        bits: u8,
        group_size: usize,
    ) -> Result<QuantizedTensorOutput, QuantizeError> {
        let dev = cubecl::Device::Cuda(cubecl::device::CudaDevice::new(self.device_index));
        run_cubecl_on_device(dev, self.name(), input, bits, group_size)
    }
}

/// Convenience benchmark runner for the CubeCL CPU backend.
#[cfg(feature = "cubecl-cpu")]
pub fn run_cubecl_quant_dequant_cpu(
    input: &[f32],
    bits: u8,
    group_size: usize,
) -> Result<(Vec<f32>, QuantBenchReport), CudaLabError> {
    let start = Instant::now();
    let qout = CubeClCpuBackend
        .quantize_groupwise(input, bits, group_size)
        .map_err(|err| CudaLabError::Kernel(err.to_string()))?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let report = compute_quant_metrics(
        input,
        &qout.dequantized,
        bits,
        group_size,
        elapsed_ms,
        "cubecl-cpu",
    );
    Ok((qout.dequantized, report))
}

#[cfg(all(test, feature = "cubecl-cpu"))]
mod tests {
    use super::*;
    use crate::{quantize_dequantize_blockwise_cpu, synthetic_signal};
    use anvil_quant_core::{
        CpuRayonBackend, OutputFormat, QuantizeConfig, quantize_model_dir_with_backend,
    };
    use safetensors::tensor::{Dtype, TensorView, serialize};
    use std::fs;

    #[test]
    fn cubecl_cpu_matches_golden_reference() {
        let input = synthetic_signal(4096);
        let (expected, _) =
            quantize_dequantize_blockwise_cpu(&input, 4, 64).expect("cpu golden reference");
        let (actual, report) =
            run_cubecl_quant_dequant_cpu(&input, 4, 64).expect("cubecl-cpu execution");
        assert_eq!(actual.len(), expected.len());
        assert_eq!(report.backend, "cubecl-cpu");
        for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= 1e-5,
                "mismatch at index {idx}: cubecl={a}, reference={e}"
            );
        }
    }

    #[test]
    fn cubecl_cpu_backend_matches_rayon_end_to_end() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path().join("base");
        let out_rayon = tmp.path().join("rayon");
        let out_cube = tmp.path().join("cube");
        fs::create_dir_all(&base).expect("mkdir base");

        let data: Vec<f32> = synthetic_signal(2048);
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let views = vec![(
            "model.layers.0.mlp.down_proj.weight",
            TensorView::new(Dtype::F32, vec![32, 64], &bytes).expect("view"),
        )];
        fs::write(
            base.join("model.safetensors"),
            serialize(views, None).expect("serialize"),
        )
        .expect("write shard");

        let cfg = QuantizeConfig {
            bits: 4,
            group_size: 64,
            format: OutputFormat::FakeQuant,
            ..Default::default()
        };
        let r_rayon = quantize_model_dir_with_backend(&base, &out_rayon, &cfg, &CpuRayonBackend)
            .expect("rayon quant");
        let r_cube = quantize_model_dir_with_backend(&base, &out_cube, &cfg, &CubeClCpuBackend)
            .expect("cubecl quant");

        assert_eq!(r_rayon.backend, "cpu-rayon");
        assert_eq!(r_cube.backend, "cubecl-cpu");
        assert!(
            (r_rayon.overall_sqnr_db - r_cube.overall_sqnr_db).abs() <= 1e-4,
            "SQNR mismatch: rayon={} cubecl={}",
            r_rayon.overall_sqnr_db,
            r_cube.overall_sqnr_db
        );
    }
}
