use serde::{Deserialize, Serialize};
use sysinfo::System;

/// Detected host hardware capabilities used by Hawk-LLM to tune thread counts,
/// SIMD dispatch, and Hawk-UMA 64GB/16GB memory placement.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub os: String,
    pub arch: String,
    pub cpu_brand: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub recommended_decode_threads: usize,
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub has_avx512f: bool,
    pub has_avx512_vnni: bool,
    pub has_avx512_bf16: bool,
    pub has_avx2: bool,
    pub has_fma: bool,
    pub has_f16c: bool,
    pub is_amd_ryzen_zen4_class: bool,
}

impl HardwareProfile {
    pub fn detect() -> Self {
        let mut sys = System::new_all();
        sys.refresh_cpu_all();
        sys.refresh_memory();

        let cpu_brand = sys
            .cpus()
            .first()
            .map(|c| c.brand().trim().to_owned())
            .unwrap_or_else(|| "Unknown CPU".to_owned());

        let logical_cores = sys.cpus().len().max(1);
        let physical_cores = sys.physical_core_count().unwrap_or((logical_cores / 2).max(1));

        // On AMD Ryzen 7 H 255 (8c/16t Zen 4), MoE decode is memory-bandwidth-bound.
        // Pinning to physical cores (8) prevents SMT L1/L2 thrashing and maximizes DDR5 throughput.
        let recommended_decode_threads = physical_cores.clamp(1, 16);

        let (has_avx512f, has_avx512_vnni, has_avx512_bf16, has_avx2, has_fma, has_f16c) =
            detect_x86_simd();

        let brand_lower = cpu_brand.to_lowercase();
        let is_amd_ryzen_zen4_class = (brand_lower.contains("ryzen") || brand_lower.contains("amd"))
            && has_avx512f;

        Self {
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            cpu_brand,
            physical_cores,
            logical_cores,
            recommended_decode_threads,
            total_ram_bytes: sys.total_memory(),
            available_ram_bytes: sys.available_memory(),
            has_avx512f,
            has_avx512_vnni,
            has_avx512_bf16,
            has_avx2,
            has_fma,
            has_f16c,
            is_amd_ryzen_zen4_class,
        }
    }

    pub fn simd_tier_name(&self) -> &'static str {
        if self.has_avx512f && self.has_avx512_vnni && self.has_avx512_bf16 {
            "Zen4-AVX512-VNNI-BF16"
        } else if self.has_avx512f && self.has_fma {
            "AVX512F+FMA"
        } else if self.has_avx2 && self.has_fma {
            "AVX2+FMA"
        } else {
            "Portable-Scalar"
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn detect_x86_simd() -> (bool, bool, bool, bool, bool, bool) {
    (
        std::arch::is_x86_feature_detected!("avx512f"),
        std::arch::is_x86_feature_detected!("avx512vnni"),
        std::arch::is_x86_feature_detected!("avx512bf16"),
        std::arch::is_x86_feature_detected!("avx2"),
        std::arch::is_x86_feature_detected!("fma"),
        std::arch::is_x86_feature_detected!("f16c"),
    )
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
fn detect_x86_simd() -> (bool, bool, bool, bool, bool, bool) {
    (false, false, false, false, false, false)
}
