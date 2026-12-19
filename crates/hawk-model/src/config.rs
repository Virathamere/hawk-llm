use hawk_gguf::ShardedGguf;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelArchitecture {
    /// Qwen4 MoE (`qwen4exp` / `qwen4` / `qwen4_moe`): 3:1 Gated DeltaNet + QSA,
    /// 4-stream Hyper-Connections, Per-Layer N-gram Embeddings (PLE), 256E Top-8 MoE + shared expert.
    Qwen4Exp,
    /// Standard dense or MoE Transformer (Llama / Qwen2 / Qwen3) fallback.
    StandardTransformer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayerKind {
    GatedDeltaNet,
    QwenSparseAttention,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub name: String,
    pub architecture: ModelArchitecture,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub full_attention_interval: usize,
    pub num_hyper_streams: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub expert_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub deltanet_num_heads: usize,
    pub deltanet_head_dim: usize,
    pub deltanet_conv_kernel: usize,
    pub ple_table_rows: usize,
    pub ple_dim: usize,
    pub rope_theta: f32,
    pub native_context_length: usize,
    pub runtime_context_length: usize,
    pub swa_window: Option<usize>,
    pub rms_norm_eps: f32,
    pub rms_norm_weight_offset: f32,
    pub has_mtp_head: bool,
}

impl ModelConfig {
    /// Parse model hyperparameters from GGUF metadata, defaulting cleanly to Qwen4-35B-A3B values
    /// when architecture is `qwen4exp` / `qwen4`.
    pub fn from_gguf(gguf: &ShardedGguf, runtime_ctx_cap: usize, swa_window: Option<usize>) -> Self {
        let is_q4 = gguf.is_qwen4();
        let architecture = if is_q4 {
            ModelArchitecture::Qwen4Exp
        } else {
            ModelArchitecture::StandardTransformer
        };

        let name = gguf
            .get_str("general.name")
            .unwrap_or("Qwen4-35B-A3B")
            .to_owned();

        let hidden_size = gguf.arch_u32("embedding_length").unwrap_or(2048) as usize;
        let num_layers = gguf.arch_u32("block_count").unwrap_or(40) as usize;
        let num_attention_heads = gguf.arch_u32("attention.head_count").unwrap_or(16) as usize;
        let num_kv_heads = gguf
            .arch_u32("attention.head_count_kv")
            .unwrap_or(2) as usize;
        let head_dim = gguf
            .arch_u32("attention.key_length")
            .map(|v| v as usize)
            .unwrap_or_else(|| (hidden_size / num_attention_heads.max(1)).max(1));

        let vocab_size = gguf
            .tensor_info("token_embd.weight")
            .ok()
            .and_then(|t| t.dims.get(1).copied())
            .map(|v| v as usize)
            .or_else(|| gguf.arch_u32("vocab_size").map(|v| v as usize))
            .unwrap_or(151_936);

        let full_attention_interval = if is_q4 {
            gguf.arch_u32("full_attention_interval").unwrap_or(4) as usize
        } else {
            1
        };

        let num_hyper_streams = if is_q4 {
            gguf.arch_u32("hyper_connection_streams")
                .or_else(|| gguf.arch_u32("hc_streams"))
                .unwrap_or(4) as usize
        } else {
            1
        };

        let num_experts = gguf.arch_u32("expert_count").unwrap_or(if is_q4 { 256 } else { 0 }) as usize;
        let num_experts_per_tok = gguf
            .arch_u32("expert_used_count")
            .unwrap_or(if num_experts > 0 { 8 } else { 0 }) as usize;
        let expert_intermediate_size = gguf
            .arch_u32("expert_feed_forward_length")
            .or_else(|| gguf.arch_u32("feed_forward_length"))
            .unwrap_or(512) as usize;
        let shared_expert_intermediate_size = gguf
            .arch_u32("expert_shared_feed_forward_length")
            .map(|v| v as usize)
            .unwrap_or(expert_intermediate_size);

        let deltanet_num_heads = gguf
            .arch_u32("ssm.head_count")
            .or_else(|| gguf.arch_u32("deltanet.head_count"))
            .unwrap_or(num_attention_heads as u32) as usize;
        let deltanet_head_dim = gguf
            .arch_u32("ssm.state_size")
            .or_else(|| gguf.arch_u32("deltanet.head_dim"))
            .map(|v| v as usize)
            .unwrap_or_else(|| (hidden_size / deltanet_num_heads.max(1)).max(1));
        let deltanet_conv_kernel = gguf.arch_u32("ssm.conv_kernel").unwrap_or(4) as usize;

        let (ple_table_rows, ple_dim) = gguf
            .tensor_info("ple.ngram_embd.weight")
            .or_else(|_| gguf.tensor_info("engram.weight"))
            .ok()
            .map(|t| {
                let d0 = t.dims.first().copied().unwrap_or(0) as usize;
                let d1 = t.dims.get(1).copied().unwrap_or(0) as usize;
                (d1, d0)
            })
            .unwrap_or((0, 0));

        let rope_theta = gguf.arch_f32("rope.freq_base").unwrap_or(1_000_000.0);
        let native_context_length = gguf.arch_u32("context_length").unwrap_or(1_048_576) as usize;
        let runtime_context_length = runtime_ctx_cap.min(native_context_length).max(512);
        let rms_norm_eps = gguf.arch_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let rms_norm_weight_offset = gguf.arch_f32("rms_norm_weight_offset").unwrap_or(0.0);
        let has_mtp_head = gguf.has_tensor("mtp.fc.weight") || gguf.has_tensor("mtp.norm.weight");

        Self {
            name,
            architecture,
            vocab_size,
            hidden_size,
            num_layers,
            num_attention_heads,
            num_kv_heads,
            head_dim,
            full_attention_interval,
            num_hyper_streams,
            num_experts,
            num_experts_per_tok,
            expert_intermediate_size,
            shared_expert_intermediate_size,
            deltanet_num_heads,
            deltanet_head_dim,
            deltanet_conv_kernel,
            ple_table_rows,
            ple_dim,
            rope_theta,
            native_context_length,
            runtime_context_length,
            swa_window,
            rms_norm_eps,
            rms_norm_weight_offset,
            has_mtp_head,
        }
    }

    /// Qwen4-35B-A3B layout: 10 × (3 × Gated DeltaNet → 1 × Qwen Sparse Attention).
    pub fn layer_kind(&self, layer_idx: usize) -> LayerKind {
        if self.architecture == ModelArchitecture::Qwen4Exp && self.full_attention_interval > 1 {
            if (layer_idx + 1) % self.full_attention_interval == 0 {
                LayerKind::QwenSparseAttention
            } else {
                LayerKind::GatedDeltaNet
            }
        } else {
            LayerKind::QwenSparseAttention
        }
    }

    pub fn num_qsa_layers(&self) -> usize {
        (0..self.num_layers)
            .filter(|&i| self.layer_kind(i) == LayerKind::QwenSparseAttention)
            .count()
    }

    pub fn num_deltanet_layers(&self) -> usize {
        self.num_layers - self.num_qsa_layers()
    }

    /// Exact FP16 KV-cache byte cost per token across all QSA full-attention layers.
    pub fn kv_bytes_per_token_f16(&self) -> usize {
        // 2 (K + V) * num_qsa_layers * num_kv_heads * head_dim * 2 bytes (FP16)
        2 * self.num_qsa_layers() * self.num_kv_heads * self.head_dim * 2
    }
}
