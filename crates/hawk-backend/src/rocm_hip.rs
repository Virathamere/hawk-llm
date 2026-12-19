use std::ffi::{c_char, c_int, CStr};

use anyhow::{anyhow, Result};
use libloading::{Library, Symbol};
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

type ProbeFn = unsafe extern "C" fn(*mut c_char, c_int, *mut u64) -> c_int;
type GemmF16Fn = unsafe extern "C" fn(*const u16, *const u16, *mut f32, c_int, c_int, c_int) -> c_int;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RocmDeviceInfo {
    pub device_name: String,
    pub total_vram_bytes: u64,
    pub library_path: String,
    pub supports_rdna3_wmma: bool,
}

/// Optional Windows/Linux ROCm HIP prefill accelerator (`hawk_rocm_gfx1103.dll` / `libhawk_rocm_gfx1103.so`).
/// Dynamically loaded at runtime; seamlessly falls back to Vulkan RDNA 3 if not installed.
pub struct RocmHipBackend {
    lib: Library,
    pub info: RocmDeviceInfo,
}

unsafe impl Send for RocmHipBackend {}
unsafe impl Sync for RocmHipBackend {}

impl RocmHipBackend {
    /// Attempt to load the optional compiled RDNA 3 WMMA HIP shared library.
    pub fn try_init() -> Option<Self> {
        let candidates: &[&str] = if cfg!(target_os = "windows") {
            &["hawk_rocm_gfx1103.dll", "./hawk_rocm_gfx1103.dll"]
        } else {
            &["libhawk_rocm_gfx1103.so", "./libhawk_rocm_gfx1103.so"]
        };

        for path in candidates {
            let Ok(lib) = (unsafe { Library::new(path) }) else {
                continue;
            };

            let probe_result = unsafe {
                let Ok(probe): std::result::Result<Symbol<ProbeFn>, _> =
                    lib.get(b"hawk_hip_probe_gfx1103\0")
                else {
                    continue;
                };
                let mut buf = [0i8; 256];
                let mut vram = 0u64;
                let rc = probe(buf.as_mut_ptr() as *mut c_char, buf.len() as c_int, &mut vram);
                if rc == 0 {
                    let name = CStr::from_ptr(buf.as_ptr() as *const c_char)
                        .to_string_lossy()
                        .into_owned();
                    Some((name, vram))
                } else {
                    None
                }
            };

            if let Some((device_name, total_vram_bytes)) = probe_result {
                let supports_rdna3_wmma =
                    device_name.contains("780M") || device_name.contains("gfx11") || device_name.contains("Radeon");
                let info = RocmDeviceInfo {
                    device_name,
                    total_vram_bytes,
                    library_path: (*path).to_owned(),
                    supports_rdna3_wmma,
                };
                info!(
                    "Optional ROCm/HIP RDNA3 prefill accelerator active: {} ({:.2} GiB VRAM)",
                    info.device_name,
                    info.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                );
                return Some(Self { lib, info });
            }
        }

        warn!("Optional ROCm/HIP prefill DLL (hawk_rocm_gfx1103) not present — using Vulkan/CPU.");
        None
    }

    /// Execute RDNA 3 Wave32 WMMA FP16->FP32 prefill GEMM: C[M, N] = A[M, K] * B[N, K]^T.
    pub fn gemm_f16_prefill(
        &self,
        a_f16: &[u16],
        b_f16: &[u16],
        c_f32: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        debug_assert_eq!(a_f16.len(), m * k);
        debug_assert_eq!(b_f16.len(), n * k);
        debug_assert_eq!(c_f32.len(), m * n);

        unsafe {
            let func: Symbol<GemmF16Fn> = self
                .lib
                .get(b"hawk_hip_gemm_f16_prefill\0")
                .map_err(|e| anyhow!("Missing ROCm symbol hawk_hip_gemm_f16_prefill: {e}"))?;
            let rc = func(
                a_f16.as_ptr(),
                b_f16.as_ptr(),
                c_f32.as_mut_ptr(),
                m as c_int,
                n as c_int,
                k as c_int,
            );
            if rc != 0 {
                return Err(anyhow!("hawk_hip_gemm_f16_prefill failed with code {rc}"));
            }
        }
        Ok(())
    }
}
