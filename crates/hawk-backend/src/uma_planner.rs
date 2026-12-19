use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use hawk_gguf::{ShardedGguf, TensorInfo};

/// Memory tier for each tensor on an AMD Ryzen 7 H 255 + Radeon 780M APU (64 GiB RAM / 16 GiB VRAM).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlacementTier {
    /// Dedicated 16 GiB VRAM (DEVICE_LOCAL): QSA attention, Gated DeltaNet, Hyper-Connections,
    /// Shared Experts, Router Gates, Norms, Embeddings, LM Head, and KV Cache.
    VramResident,
    /// Dedicated 16 GiB VRAM spillover budget: hottest / earliest MoE routed expert layers.
    VramHotExperts,
    /// System RAM (48 GiB host pool) executed in parallel by Zen 4 AVX-512 physical cores
    /// (or Vulkan zero-copy GTT on UMA without PCIe bounce).
    RamCpuAvx512,
    /// System RAM lazy mmap pages: Qwen4 20.5B Per-Layer N-gram Embedding (PLE / Engram) table.
    /// Strictly kept off-VRAM (0 bytes VRAM) since each token only gathers a handful of hashed rows.
    RamMmapPle,
}

/// Hardware budget configuration for the Hawk-UMA memory planner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UmaBudget {
    /// Dedicated VRAM carved out in BIOS for Radeon 780M (default: 16 GiB).
    pub vram_total_bytes: u64,
    /// Headroom reserved for Windows WDDM compositor, desktop apps, and Vulkan scratch buffers (default: 1.5 GiB).
    pub vram_headroom_bytes: u64,
    /// Total unified system RAM (default: 64 GiB).
    pub system_ram_total_bytes: u64,
    /// Reserved VRAM for KV cache + DeltaNet recurrent states (default: 2.0 GiB -> ~80k ctx @ f16 on Qwen4).
    pub kv_and_state_reserve_bytes: u64,
    /// Whether to allow Vulkan zero-copy GTT mapping for overflow MoE experts.
    pub allow_vulkan_gtt_zerocopy: bool,
}

impl Default for UmaBudget {
    fn default() -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        Self {
            vram_total_bytes: 16 * GIB,
            vram_headroom_bytes: (1536 * 1024 * 1024), // 1.5 GiB Windows WDDM safety margin
            system_ram_total_bytes: 64 * GIB,
            kv_and_state_reserve_bytes: 2 * GIB,
            allow_vulkan_gtt_zerocopy: true,
        }
    }
}

impl UmaBudget {
    pub fn usable_vram_for_weights(&self) -> u64 {
        self.vram_total_bytes
            .saturating_sub(self.vram_headroom_bytes)
            .saturating_sub(self.kv_and_state_reserve_bytes)
    }

    pub fn host_ram_pool(&self) -> u64 {
        self.system_ram_total_bytes.saturating_sub(self.vram_total_bytes)
    }
}

/// Complete placement plan assigning every GGUF tensor to a Hawk-UMA tier.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UmaPlacementPlan {
    pub budget: UmaBudget,
    pub assignments: HashMap<String, PlacementTier>,
    pub vram_core_bytes: u64,
    pub vram_hot_experts_bytes: u64,
    pub ram_experts_bytes: u64,
    pub ram_ple_bytes: u64,
    pub total_model_bytes: u64,
    pub warnings: Vec<String>,
}

impl UmaPlacementPlan {
    /// Build an optimal placement plan for a loaded `ShardedGguf` (especially Qwen4-35B-A3B `qwen4exp`).
    pub fn build(gguf: &ShardedGguf, budget: UmaBudget) -> Self {
        let vram_weight_cap = budget.usable_vram_for_weights();
        let mut assignments = HashMap::with_capacity(gguf.tensor_index.len());
        let mut vram_core_bytes = 0u64;
        let mut vram_hot_experts_bytes = 0u64;
        let mut ram_experts_bytes = 0u64;
        let mut ram_ple_bytes = 0u64;
        let mut warnings = Vec::new();

        // Sort tensors deterministically by name so earlier layers receive priority in VRAM
        let mut tensors: Vec<&TensorInfo> = gguf.tensor_index.values().collect();
        tensors.sort_by(|a, b| a.name.cmp(&b.name));

        let mut routed_moe_tensors: Vec<&TensorInfo> = Vec::new();

        // Pass 1: PLE -> RamMmapPle (always 0 VRAM), Dense Core (Attention + DeltaNet + HC + Shared Experts + Norms) -> VramResident
        for t in &tensors {
            let sz = t.byte_size() as u64;
            if t.is_ple_table() {
                assignments.insert(t.name.clone(), PlacementTier::RamMmapPle);
                ram_ple_bytes += sz;
            } else if t.is_routed_moe_expert() {
                routed_moe_tensors.push(t);
            } else {
                // Attention, DeltaNet, Hyper-Connections, Shared Experts, Router, Embeddings, LM Head
                if vram_core_bytes + sz <= vram_weight_cap {
                    assignments.insert(t.name.clone(), PlacementTier::VramResident);
                    vram_core_bytes += sz;
                } else {
                    // Fallback to RAM if dense core exceeds VRAM budget
                    assignments.insert(t.name.clone(), PlacementTier::RamCpuAvx512);
                    ram_experts_bytes += sz;
                }
            }
        }

        if vram_core_bytes > vram_weight_cap {
            warnings.push(format!(
                "Dense core ({:.2} GiB) exceeded usable VRAM budget ({:.2} GiB); some core tensors spilled to RAM.",
                bytes_to_gib(vram_core_bytes),
                bytes_to_gib(vram_weight_cap)
            ));
        }

        // Pass 2: Fill remaining VRAM with highest-priority routed MoE experts, spill remainder to Zen 4 AVX-512 RAM
        let mut vram_used = vram_core_bytes;
        for t in routed_moe_tensors {
            let sz = t.byte_size() as u64;
            if vram_used + sz <= vram_weight_cap {
                assignments.insert(t.name.clone(), PlacementTier::VramHotExperts);
                vram_used += sz;
                vram_hot_experts_bytes += sz;
            } else {
                assignments.insert(t.name.clone(), PlacementTier::RamCpuAvx512);
                ram_experts_bytes += sz;
            }
        }

        let total_model_bytes =
            vram_core_bytes + vram_hot_experts_bytes + ram_experts_bytes + ram_ple_bytes;
        let host_used = ram_experts_bytes + ram_ple_bytes;
        if host_used > budget.host_ram_pool() {
            warnings.push(format!(
                "Host RAM demand ({:.2} GiB) exceeds free host RAM pool ({:.2} GiB); OS will lazily page mmap PLE blocks from NVMe.",
                bytes_to_gib(host_used),
                bytes_to_gib(budget.host_ram_pool())
            ));
        }

        Self {
            budget,
            assignments,
            vram_core_bytes,
            vram_hot_experts_bytes,
            ram_experts_bytes,
            ram_ple_bytes,
            total_model_bytes,
            warnings,
        }
    }

    pub fn tier_for(&self, tensor_name: &str) -> PlacementTier {
        self.assignments
            .get(tensor_name)
            .copied()
            .unwrap_or(PlacementTier::RamCpuAvx512)
    }

    pub fn total_vram_weights_bytes(&self) -> u64 {
        self.vram_core_bytes + self.vram_hot_experts_bytes
    }

    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        out.push_str("=== Hawk-UMA Memory Placement Plan (Ryzen 7 H 255 + Radeon 780M) ===\n");
        out.push_str(&format!(
            "Hardware Budget   : {:.1} GiB RAM total ({:.1} GiB VRAM dedicated, {:.1} GiB WDDM headroom, {:.1} GiB KV/State)\n",
            bytes_to_gib(self.budget.system_ram_total_bytes),
            bytes_to_gib(self.budget.vram_total_bytes),
            bytes_to_gib(self.budget.vram_headroom_bytes),
            bytes_to_gib(self.budget.kv_and_state_reserve_bytes),
        ));
        out.push_str(&format!(
            "Tier 0 (VRAM Core): {:.2} GiB  (QSA + DeltaNet + Hyper-Conn + Shared Experts + Norms)\n",
            bytes_to_gib(self.vram_core_bytes)
        ));
        out.push_str(&format!(
            "Tier 1 (VRAM MoE) : {:.2} GiB  (Hot Routed MoE Experts on 780M Vulkan)\n",
            bytes_to_gib(self.vram_hot_experts_bytes)
        ));
        out.push_str(&format!(
            "Tier 2 (RAM MoE)  : {:.2} GiB  (Routed MoE Experts on Zen 4 AVX-512 / GTT Zero-Copy)\n",
            bytes_to_gib(self.ram_experts_bytes)
        ));
        out.push_str(&format!(
            "Tier 3 (RAM PLE)  : {:.2} GiB  (Qwen4 Per-Layer N-gram Table via lazy mmap, 0 B VRAM)\n",
            bytes_to_gib(self.ram_ple_bytes)
        ));
        out.push_str(&format!(
            "Total Model Size  : {:.2} GiB  (VRAM weights: {:.2} / {:.2} GiB usable)\n",
            bytes_to_gib(self.total_model_bytes),
            bytes_to_gib(self.total_vram_weights_bytes()),
            bytes_to_gib(self.budget.usable_vram_for_weights()),
        ));
        for w in &self.warnings {
            out.push_str(&format!("[WARN] {w}\n"));
        }
        out
    }
}

pub fn bytes_to_gib(b: u64) -> f64 {
    b as f64 / (1024.0 * 1024.0 * 1024.0)
}
