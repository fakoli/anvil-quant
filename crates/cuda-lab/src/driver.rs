//! Dynamic `libcuda.so.1` device discovery via `cudarc` (no host `nvcc` required).
//!
//! Uses context-free CUDA Driver API queries (`cuInit`, `cuDeviceGet*`,
//! `cuDeviceTotalMem_v2`, `cuDeviceGetAttribute`) so probing succeeds with zero
//! VRAM allocation even while inference servers occupy the GPUs.

use cudarc::driver::result;
use cudarc::driver::sys::CUdevice_attribute;

use crate::{CudaLabError, GpuDeviceInfo, classify_compute_capability};

/// Enumerate all CUDA devices visible to the host driver without creating contexts.
pub fn probe_cuda_devices() -> Result<Vec<GpuDeviceInfo>, CudaLabError> {
    result::init().map_err(|err| CudaLabError::Driver(format!("cuInit failed: {err}")))?;
    let count = result::device::get_count()
        .map_err(|err| CudaLabError::Driver(format!("cuDeviceGetCount failed: {err}")))?;
    if count < 0 {
        return Err(CudaLabError::Driver(format!(
            "driver returned negative device count: {count}"
        )));
    }

    let mut devices = Vec::with_capacity(count as usize);
    for ordinal in 0..count {
        let dev = result::device::get(ordinal)
            .map_err(|err| CudaLabError::Driver(format!("cuDeviceGet({ordinal}): {err}")))?;
        let name = result::device::get_name(dev)
            .map_err(|err| CudaLabError::Driver(format!("cuDeviceGetName({ordinal}): {err}")))?;
        // SAFETY: `dev` was returned directly by `result::device::get(ordinal)`.
        let compute_major = unsafe {
            result::device::get_attribute(
                dev,
                CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            )
        }
        .map_err(|err| CudaLabError::Driver(format!("compute_major({ordinal}): {err}")))?;
        let compute_minor = unsafe {
            result::device::get_attribute(
                dev,
                CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            )
        }
        .map_err(|err| CudaLabError::Driver(format!("compute_minor({ordinal}): {err}")))?;
        let total_bytes = unsafe { result::device::total_mem(dev) }
            .map_err(|err| CudaLabError::Driver(format!("cuDeviceTotalMem({ordinal}): {err}")))?;
        let sm_count = unsafe {
            result::device::get_attribute(
                dev,
                CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            )
        }
        .map_err(|err| CudaLabError::Driver(format!("sm_count({ordinal}): {err}")))?;
        let max_shared_mem_per_block_bytes = unsafe {
            result::device::get_attribute(
                dev,
                CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
            )
        }
        .map_err(|err| CudaLabError::Driver(format!("max_shared_mem({ordinal}): {err}")))?;

        devices.push(GpuDeviceInfo {
            index: ordinal as usize,
            name,
            compute_major,
            compute_minor,
            total_vram_mib: (total_bytes as u64) / (1024 * 1024),
            sm_count,
            max_shared_mem_per_block_bytes,
            isa_class: classify_compute_capability(compute_major, compute_minor),
        });
    }

    Ok(devices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probes_live_cuda_devices() {
        let devices = probe_cuda_devices().expect("expected CUDA driver to enumerate devices");
        assert!(!devices.is_empty(), "expected at least one CUDA GPU");
        for dev in &devices {
            assert!(dev.total_vram_mib > 0);
            assert!(dev.sm_count > 0);
            assert!(dev.compute_major >= 7);
        }
    }
}
