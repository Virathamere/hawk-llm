pub mod cpu_avx512;
pub mod hardware;
pub mod rocm_hip;
pub mod uma_planner;
pub mod vulkan_rdna3;

use std::sync::Mutex;

use anyhow::Result;
use hawk_gguf::GgmlType;
use serde::{Deserialize, Serialize};
use tracing::info;

pub use cpu_avx512::CpuAvx512Backend;
pub use hardware::HardwareProfile;
pub use rocm_hip::{RocmDeviceInfo, RocmHipBackend};
pub use uma_planner::{bytes_to_gib, PlacementTier, UmaBudget, UmaPlacementPlan};
pub use vulkan_rdna3::{CompiledShaderBundle, VulkanDeviceInfo, VulkanRdna3Backend};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackendPreference {
    /// Optimal for Ryzen 7 H 255 + Radeon 780M: Vulkan RDNA 3 for VRAM-resident core +
    /// optional ROCm WMMA for prefill + Zen 4 AVX-512 for RAM-resident MoE experts & PLE.
    HybridUma,
    /// Force Vulkan GPU wherever supported, fallback to CPU AVX-512.
    VulkanOnly,
    /// Force pure Zen 4 AVX-512 CPU execution (great for validation and headless servers).
    CpuOnly,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendSummary {
    pub preference: BackendPreference,
    pub cpu_simd: String,
    pub cpu_threads: usize,
    pub vulkan_device: Option<VulkanDeviceInfo>,
    pub rocm_device: Option<RocmDeviceInfo>,
}

/// Unified hybrid compute engine combining:
/// - Zen 4 AVX-512 physical cores (`CpuAvx512Backend`)
/// - Radeon 780M Vulkan RDNA 3 (`VulkanRdna3Backend`)
/// - Optional Windows ROCm/HIP WMMA prefill (`RocmHipBackend`)
pub struct HybridUmaBackend {
    pub preference: BackendPreference,
    pub hardware: HardwareProfile,
    pub cpu: CpuAvx512Backend,
    pub vulkan: Option<Mutex<VulkanRdna3Backend>>,
    pub rocm: Option<RocmHipBackend>,
}

impl HybridUmaBackend {
    pub fn initialize(
        preference: BackendPreference,
        threads_override: Option<usize>,
        enable_rocm_prefill: bool,
    ) -> Result<Self> {
        let hardware = HardwareProfile::detect();
        let cpu = CpuAvx512Backend::new(&hardware, threads_override)?;

        let vulkan = if preference != BackendPreference::CpuOnly {
            VulkanRdna3Backend::try_init()?.map(Mutex::new)
        } else {
            None
        };

        let rocm = if preference == BackendPreference::HybridUma && enable_rocm_prefill {
            RocmHipBackend::try_init()
        } else {
            None
        };

        info!(
            "Hawk-LLM backend ready: mode={:?}, cpu={} ({} threads), vulkan={}, rocm={}",
            preference,
            cpu.simd_name(),
            cpu.num_threads,
            vulkan.is_some(),
            rocm.is_some(),
        );

        Ok(Self {
            preference,
            hardware,
            cpu,
            vulkan,
            rocm,
        })
    }

    pub fn summary(&self) -> BackendSummary {
        let vulkan_device = self
            .vulkan
            .as_ref()
            .and_then(|v| v.lock().ok().map(|guard| guard.info.clone()));
        let rocm_device = self.rocm.as_ref().map(|r| r.info.clone());
        BackendSummary {
            preference: self.preference,
            cpu_simd: self.cpu.simd_name().to_owned(),
            cpu_threads: self.cpu.num_threads,
            vulkan_device,
            rocm_device,
        }
    }

    /// Execute a matrix-vector multiply routed according to its Hawk-UMA `PlacementTier`.
    /// - VRAM tiers (`VramResident` / `VramHotExperts`) dispatch to Vulkan RDNA 3 when active and large enough.
    /// - RAM tiers (`RamCpuAvx512`) execute directly on Zen 4 AVX-512 physical cores (zero bounce!).
    pub fn matvec_tiered(
        &self,
        tier: PlacementTier,
        ggml_type: GgmlType,
        weight_bytes: &[u8],
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        let gpu_eligible = matches!(tier, PlacementTier::VramResident | PlacementTier::VramHotExperts)
            && matches!(ggml_type, GgmlType::F32 | GgmlType::Q8_0 | GgmlType::Q4K)
            && rows >= 256
            && cols >= 256;

        if gpu_eligible {
            if let Some(vk_mutex) = &self.vulkan {
                if let Ok(vk) = vk_mutex.lock() {
                    if vk.matvec_gpu(ggml_type, weight_bytes, rows, cols, x, out).is_ok() {
                        return;
                    }
                }
            }
        }

        self.cpu.matvec(ggml_type, weight_bytes, rows, cols, x, out);
    }

    /// Accumulating matrix-vector multiply used for Top-K MoE expert aggregation.
    pub fn matvec_acc_tiered(
        &self,
        tier: PlacementTier,
        ggml_type: GgmlType,
        weight_bytes: &[u8],
        rows: usize,
        cols: usize,
        x: &[f32],
        scale: f32,
        out: &mut [f32],
    ) {
        if matches!(tier, PlacementTier::VramResident | PlacementTier::VramHotExperts)
            && self.vulkan.is_some()
            && matches!(ggml_type, GgmlType::F32 | GgmlType::Q8_0 | GgmlType::Q4K)
            && rows >= 256
            && cols >= 256
        {
            let mut tmp = vec![0.0f32; rows];
            if let Some(vk_mutex) = &self.vulkan {
                if let Ok(vk) = vk_mutex.lock() {
                    if vk.matvec_gpu(ggml_type, weight_bytes, rows, cols, x, &mut tmp).is_ok() {
                        for i in 0..rows {
                            out[i] += scale * tmp[i];
                        }
                        return;
                    }
                }
            }
        }

        self.cpu
            .matvec_acc(ggml_type, weight_bytes, rows, cols, x, scale, out);
    }

    /// Prefill matrix-matrix multiply `C[M, N] = A[M, K] * W[N, K]^T`.
    /// Uses optional ROCm/HIP RDNA 3 WMMA accelerator when available for large prompts,
    /// otherwise dispatches across Vulkan/AVX-512.
    pub fn gemm_prefill(
        &self,
        tier: PlacementTier,
        ggml_type: GgmlType,
        weight_bytes: &[u8],
        rows: usize,
        cols: usize,
        inputs: &[Vec<f32>],
    ) -> Vec<Vec<f32>> {
        let m = inputs.len();
        if m >= 16 && self.rocm.is_some() && ggml_type == GgmlType::F16 {
            if let Some(rocm) = &self.rocm {
                let mut a_f16 = Vec::with_capacity(m * cols);
                for row in inputs {
                    for &v in row {
                        a_f16.push(half::f16::from_f32(v).to_bits());
                    }
                }
                let b_f16: Vec<u16> = weight_bytes
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                let mut c_f32 = vec![0.0f32; m * rows];
                if rocm.gemm_f16_prefill(&a_f16, &b_f16, &mut c_f32, m, rows, cols).is_ok() {
                    return (0..m)
                        .map(|i| c_f32[i * rows..(i + 1) * rows].to_vec())
                        .collect();
                }
            }
        }

        inputs
            .iter()
            .map(|x| {
                let mut out = vec![0.0f32; rows];
                self.matvec_tiered(tier, ggml_type, weight_bytes, rows, cols, x, &mut out);
                out
            })
            .collect()
    }
}
