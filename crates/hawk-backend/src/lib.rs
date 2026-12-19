pub mod cpu_avx512;
pub mod hardware;
pub mod rocm_hip;
pub mod uma_planner;
pub mod vulkan_rdna3;

use std::sync::Mutex;

use anyhow::Result;
use hawk_gguf::{GgmlType, ShardedGguf};
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

pub use cpu_avx512::CpuAvx512Backend;
pub use hardware::HardwareProfile;
pub use rocm_hip::{RocmDeviceInfo, RocmHipBackend};
pub use uma_planner::{bytes_to_gib, PlacementTier, UmaBudget, UmaPlacementPlan};
pub use vulkan_rdna3::{CompiledShaderBundle, VulkanDeviceInfo, VulkanRdna3Backend};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackendPreference {
    /// Optimal for Ryzen 7 H 255 + Radeon 780M: Vulkan RDNA 3 persistent VRAM for core +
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
    pub vulkan_resident_vram_bytes: u64,
    pub rocm_device: Option<RocmDeviceInfo>,
}

/// Unified hybrid compute engine combining:
/// - Zen 4 AVX-512 physical cores (`CpuAvx512Backend`, 4-way batched GEMM + single-token GEMV)
/// - Radeon 780M Vulkan RDNA 3 (`VulkanRdna3Backend`, persistent VRAM weight cache + 4-token GEMM)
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
            "Hawk-LLM v0.2 backend ready: mode={:?}, cpu={} ({} threads), vulkan={}, rocm={}",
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

    /// Pre-upload all Tier 0 (`VramResident`) and Tier 1 (`VramHotExperts`) tensors ONCE into
    /// persistent Radeon 780M UMA VRAM so decode and prefill incur zero per-token allocation overhead.
    pub fn preupload_vram_tensors(&self, gguf: &ShardedGguf, plan: &UmaPlacementPlan) -> usize {
        let Some(vk_mutex) = &self.vulkan else {
            return 0;
        };
        let Ok(mut vk) = vk_mutex.lock() else {
            return 0;
        };

        let mut uploaded = 0usize;
        for (name, &tier) in &plan.assignments {
            if !matches!(tier, PlacementTier::VramResident | PlacementTier::VramHotExperts) {
                continue;
            }
            let Ok(info) = gguf.tensor_info(name) else {
                continue;
            };
            if !matches!(info.ggml_type, GgmlType::F32 | GgmlType::Q8_0 | GgmlType::Q4K) {
                continue;
            }
            let Ok(bytes) = gguf.tensor_bytes(name) else {
                continue;
            };
            match vk.upload_persistent_tensor(name, bytes) {
                Ok(()) => uploaded += 1,
                Err(e) => {
                    warn!("Stopping VRAM pre-upload after {uploaded} tensors ({name}): {e}");
                    break;
                }
            }
        }
        info!(
            "Pre-uploaded {uploaded} persistent tensors ({:.2} GiB) into Radeon 780M VRAM cache",
            bytes_to_gib(vk.resident_vram_bytes)
        );
        uploaded
    }

    pub fn summary(&self) -> BackendSummary {
        let (vulkan_device, vulkan_resident_vram_bytes) = self
            .vulkan
            .as_ref()
            .and_then(|v| {
                v.lock()
                    .ok()
                    .map(|guard| (Some(guard.info.clone()), guard.resident_vram_bytes))
            })
            .unwrap_or((None, 0));
        let rocm_device = self.rocm.as_ref().map(|r| r.info.clone());
        BackendSummary {
            preference: self.preference,
            cpu_simd: self.cpu.simd_name().to_owned(),
            cpu_threads: self.cpu.num_threads,
            vulkan_device,
            vulkan_resident_vram_bytes,
            rocm_device,
        }
    }

    /// Single-token GEMV routed according to Hawk-UMA `PlacementTier` using persistent Vulkan VRAM cache.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_named(
        &self,
        tensor_name: Option<&str>,
        weight_byte_offset: u64,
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
                if let Ok(mut vk) = vk_mutex.lock() {
                    if vk
                        .matvec_gpu_cached(
                            tensor_name,
                            weight_byte_offset,
                            ggml_type,
                            weight_bytes,
                            rows,
                            cols,
                            x,
                            out,
                        )
                        .is_ok()
                    {
                        return;
                    }
                }
            }
        }

        self.cpu.matvec(ggml_type, weight_bytes, rows, cols, x, out);
    }

    /// Accumulating GEMV used for Top-K MoE expert aggregation.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_acc_named(
        &self,
        tensor_name: Option<&str>,
        weight_byte_offset: u64,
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
                if let Ok(mut vk) = vk_mutex.lock() {
                    if vk
                        .matvec_gpu_cached(
                            tensor_name,
                            weight_byte_offset,
                            ggml_type,
                            weight_bytes,
                            rows,
                            cols,
                            x,
                            &mut tmp,
                        )
                        .is_ok()
                    {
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

    /// Batched multi-token GEMM for prefill & MoE expert bucketing:
    /// `out_flat[m * rows + r] = dot(W[r, ..], x_flat[m * cols .. (m+1) * cols])`.
    /// Dispatch hierarchy:
    /// 1. Optional Windows ROCm/HIP RDNA 3 WMMA (`m >= 16`, F16)
    /// 2. Persistent Vulkan RDNA 3 4-token-tiled GEMM (Tier 0/1, F32/Q8_0/Q4_K)
    /// 3. 4-way register-blocked Zen 4 AVX-512 GEMM (cuts DDR5 weight reads by 4x!)
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_named(
        &self,
        tensor_name: Option<&str>,
        weight_byte_offset: u64,
        tier: PlacementTier,
        ggml_type: GgmlType,
        weight_bytes: &[u8],
        rows: usize,
        cols: usize,
        batch_size: usize,
        x_flat: &[f32],
        out_flat: &mut [f32],
    ) {
        if batch_size <= 1 {
            if batch_size == 1 {
                self.matvec_named(
                    tensor_name,
                    weight_byte_offset,
                    tier,
                    ggml_type,
                    weight_bytes,
                    rows,
                    cols,
                    x_flat,
                    out_flat,
                );
            }
            return;
        }

        // 1. Optional ROCm/HIP RDNA 3 WMMA path for large-batch F16 prefill
        if batch_size >= 16 && self.rocm.is_some() && ggml_type == GgmlType::F16 {
            if let Some(rocm) = &self.rocm {
                let a_f16: Vec<u16> = x_flat
                    .iter()
                    .map(|&v| half::f16::from_f32(v).to_bits())
                    .collect();
                let b_f16: Vec<u16> = weight_bytes
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                if rocm
                    .gemm_f16_prefill(&a_f16, &b_f16, out_flat, batch_size, rows, cols)
                    .is_ok()
                {
                    return;
                }
            }
        }

        // 2. Vulkan RDNA 3 4-token-tiled GEMM with persistent VRAM weight binding
        let gpu_eligible = matches!(tier, PlacementTier::VramResident | PlacementTier::VramHotExperts)
            && matches!(ggml_type, GgmlType::F32 | GgmlType::Q8_0 | GgmlType::Q4K)
            && rows >= 128
            && cols >= 128;

        if gpu_eligible {
            if let Some(vk_mutex) = &self.vulkan {
                if let Ok(mut vk) = vk_mutex.lock() {
                    if vk
                        .gemm_gpu_cached(
                            tensor_name,
                            weight_byte_offset,
                            ggml_type,
                            weight_bytes,
                            rows,
                            cols,
                            batch_size,
                            x_flat,
                            out_flat,
                        )
                        .is_ok()
                    {
                        return;
                    }
                }
            }
        }

        // 3. 4-way register-blocked Zen 4 AVX-512 GEMM
        self.cpu
            .gemm_batch(ggml_type, weight_bytes, rows, cols, batch_size, x_flat, out_flat);
    }
}
