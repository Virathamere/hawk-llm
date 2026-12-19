use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use tracing::info;

use hawk_backend::{HybridUmaBackend, UmaBudget, UmaPlacementPlan};
use hawk_gguf::{dequantize_row, ShardedGguf};

use crate::config::{LayerKind, ModelConfig};
use crate::ple::PleEngine;
use crate::state::InferenceState;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            min_p: 0.05,
            repetition_penalty: 1.05,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StepTelemetry {
    pub prefill_tokens: usize,
    pub prefill_ms: f64,
    pub decode_tokens: usize,
    pub decode_ms: f64,
    pub routed_experts_invoked: usize,
    pub ple_lookups: usize,
    pub mtp_draft_accepted: usize,
}

impl StepTelemetry {
    pub fn decode_tok_per_sec(&self) -> f64 {
        if self.decode_ms > 0.0 {
            (self.decode_tokens as f64) / (self.decode_ms / 1000.0)
        } else {
            0.0
        }
    }
}

/// Complete native Rust inference engine for Qwen4 MoE (`qwen4exp`) and Standard Transformers.
pub struct Qwen4Engine {
    pub gguf: Arc<ShardedGguf>,
    pub backend: Arc<HybridUmaBackend>,
    pub config: ModelConfig,
    pub uma_plan: UmaPlacementPlan,
    pub ple: PleEngine,
}

impl Qwen4Engine {
    pub fn load(
        gguf: Arc<ShardedGguf>,
        backend: Arc<HybridUmaBackend>,
        uma_budget: UmaBudget,
        runtime_ctx_cap: usize,
        swa_window: Option<usize>,
    ) -> Result<Self> {
        let config = ModelConfig::from_gguf(&gguf, runtime_ctx_cap, swa_window);
        let uma_plan = UmaPlacementPlan::build(&gguf, uma_budget);
        let ple = PleEngine::from_gguf(&gguf);

        info!(
            "Loaded {} ({:?}): {}L ({} DeltaNet + {} QSA), d={}, {}E top-{}, HC={} streams, PLE={}",
            config.name,
            config.architecture,
            config.num_layers,
            config.num_deltanet_layers(),
            config.num_qsa_layers(),
            config.hidden_size,
            config.num_experts,
            config.num_experts_per_tok,
            config.num_hyper_streams,
            ple.is_active(),
        );

        Ok(Self {
            gguf,
            backend,
            config,
            uma_plan,
            ple,
        })
    }

    pub fn create_state(&self) -> InferenceState {
        InferenceState::new(&self.config)
    }

    /// Run a single-token forward pass through all layers and return vocabulary logits (`len == vocab_size`).
    pub fn forward_token(
        &self,
        token_id: u32,
        state: &mut InferenceState,
        telemetry: Option<&mut StepTelemetry>,
    ) -> Result<Vec<f32>> {
        let t0 = Instant::now();
        let d = self.config.hidden_size;
        let s = self.config.num_hyper_streams;

        // Track recent token history for PLE n-gram hashing
        state.recent_tokens.push(token_id);
        if state.recent_tokens.len() > 8 {
            state.recent_tokens.remove(0);
        }

        // 1. Token embedding lookup (zero-copy row dequantization)
        let mut x0 = vec![0.0f32; d];
        self.lookup_embedding(token_id as usize, &mut x0)?;

        // 2. Initialize 4-stream Hyper-Connection residual state
        for stream_idx in 0..s {
            state.hyper_streams[stream_idx].copy_from_slice(&x0);
        }

        let mut ple_buf = vec![0.0f32; d];
        let mut layer_in = vec![0.0f32; d];
        let mut norm_buf = vec![0.0f32; d];
        let mut attn_out = vec![0.0f32; d];
        let mut ffn_out = vec![0.0f32; d];

        let mut routed_invoked = 0usize;
        let mut ple_lookups = 0usize;

        // 3. Transformer / Hybrid Qwen4 blocks
        for l in 0..self.config.num_layers {
            // 3a. PLE per-layer n-gram injection from Host RAM mmap (0 VRAM)
            if self.ple.is_active() {
                self.ple.gather_layer_embedding(
                    &self.gguf,
                    l,
                    &state.recent_tokens,
                    &mut state.ple_conv_state[l],
                    &mut ple_buf,
                );
                ple_lookups += 1;
                for i in 0..d {
                    state.hyper_streams[0][i] += ple_buf[i];
                }
            }

            // 3b. Hyper-Connection pre-attention stream collapse
            self.hc_collapse(&state.hyper_streams, l, "attn", &mut layer_in);

            // 3c. Attention / Gated DeltaNet RMSNorm
            self.apply_norm_tensor(
                &format!("blk.{l}.attn_norm.weight"),
                &layer_in,
                &mut norm_buf,
            );

            // 3d. Hybrid Sequence Mixing: 3× Gated DeltaNet, 1× Qwen Sparse Attention (QSA)
            match self.config.layer_kind(l) {
                LayerKind::GatedDeltaNet => {
                    self.forward_gated_deltanet(l, &norm_buf, state, &mut attn_out)?;
                }
                LayerKind::QwenSparseAttention => {
                    self.forward_qsa(l, &norm_buf, state, &mut attn_out)?;
                }
            }

            // 3e. Hyper-Connection post-attention stream update & mixing
            self.hc_update(&mut state.hyper_streams, l, "attn", &attn_out);

            // 3f. Hyper-Connection pre-FFN collapse
            self.hc_collapse(&state.hyper_streams, l, "ffn", &mut layer_in);

            // 3g. FFN RMSNorm
            self.apply_norm_tensor(
                &format!("blk.{l}.ffn_norm.weight"),
                &layer_in,
                &mut norm_buf,
            );

            // 3h. Sparse MoE (256 experts Top-8 + Gated Shared Expert) or Dense SwiGLU FFN
            if self.config.num_experts > 0 {
                routed_invoked += self.forward_moe_ffn(l, &norm_buf, &mut ffn_out)?;
            } else {
                self.forward_dense_ffn(l, &norm_buf, &mut ffn_out)?;
            }

            // 3i. Hyper-Connection post-FFN stream update & mixing
            self.hc_update(&mut state.hyper_streams, l, "ffn", &ffn_out);
        }

        // 4. Final collapse across Hyper-Connection streams + Output RMSNorm
        let mut final_hidden = vec![0.0f32; d];
        let inv_s = 1.0 / (s as f32);
        for stream in &state.hyper_streams {
            for i in 0..d {
                final_hidden[i] += stream[i] * inv_s;
            }
        }
        let mut final_norm = vec![0.0f32; d];
        self.apply_norm_tensor("output_norm.weight", &final_hidden, &mut final_norm);

        // 5. LM Head projection -> logits[vocab_size]
        let head_name = if self.gguf.has_tensor("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let mut logits = vec![0.0f32; self.config.vocab_size];
        self.project_tensor(head_name, &final_norm, &mut logits)?;

        state.pos += 1;

        if let Some(tel) = telemetry {
            tel.decode_tokens += 1;
            tel.decode_ms += t0.elapsed().as_secs_f64() * 1000.0;
            tel.routed_experts_invoked += routed_invoked;
            tel.ple_lookups += ple_lookups;
        }

        Ok(logits)
    }

    /// Optional Qwen4 Multi-Token Prediction (MTP) speculative draft step.
    /// Reads the full 4-stream hyper-connection residual `[4 * hidden_size]` (matching upstream qwen4exp fix).
    pub fn draft_mtp_token(&self, state: &InferenceState, next_token_id: u32) -> Result<Option<u32>> {
        if !self.config.has_mtp_head {
            return Ok(None);
        }
        let d = self.config.hidden_size;
        let mut tok_emb = vec![0.0f32; d];
        self.lookup_embedding(next_token_id as usize, &mut tok_emb)?;

        // Concatenate all 4 Hyper-Connection streams + next token embedding for MTP projector
        let mut wide = Vec::with_capacity(self.config.num_hyper_streams * d + d);
        for stream in &state.hyper_streams {
            wide.extend_from_slice(stream);
        }
        wide.extend_from_slice(&tok_emb);

        let mut draft_hidden = vec![0.0f32; d];
        if self.gguf.has_tensor("mtp.fc.weight") {
            let info = self.gguf.tensor_info("mtp.fc.weight")?;
            let cols = info.dims[0] as usize;
            let slice = if wide.len() >= cols { &wide[..cols] } else { &tok_emb[..cols.min(d)] };
            self.project_tensor("mtp.fc.weight", slice, &mut draft_hidden)?;
        } else {
            for i in 0..d {
                draft_hidden[i] = 0.5 * (state.hyper_streams[0][i] + tok_emb[i]);
            }
        }

        let head_name = if self.gguf.has_tensor("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let mut logits = vec![0.0f32; self.config.vocab_size];
        self.project_tensor(head_name, &draft_hidden, &mut logits)?;
        Ok(Some(argmax(&logits) as u32))
    }

    /// Run prompt prefill across a slice of tokens, returning the logits of the final prompt token.
    pub fn prefill(
        &self,
        prompt_tokens: &[u32],
        state: &mut InferenceState,
        mut telemetry: Option<&mut StepTelemetry>,
    ) -> Result<Vec<f32>> {
        if prompt_tokens.is_empty() {
            return Err(anyhow!("Cannot prefill empty prompt"));
        }
        let t0 = Instant::now();
        let mut last_logits = Vec::new();
        for &tok in prompt_tokens {
            last_logits = self.forward_token(tok, state, None)?;
        }
        if let Some(ref mut tel) = telemetry {
            tel.prefill_tokens += prompt_tokens.len();
            tel.prefill_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        Ok(last_logits)
    }

    fn lookup_embedding(&self, token_id: usize, out: &mut [f32]) -> Result<()> {
        let info = self.gguf.tensor_info("token_embd.weight")?;
        let d = self.config.hidden_size;
        let clamped_id = token_id % self.config.vocab_size.max(1);
        let row_bytes = info.ggml_type.byte_size(d);
        let bytes = self.gguf.tensor_bytes("token_embd.weight")?;
        let start = clamped_id * row_bytes;
        let end = start + row_bytes;
        dequantize_row(info.ggml_type, &bytes[start..end], out);
        Ok(())
    }

    fn apply_norm_tensor(&self, name: &str, x: &[f32], out: &mut [f32]) {
        if let (Ok(info), Ok(bytes)) = (self.gguf.tensor_info(name), self.gguf.tensor_bytes(name)) {
            let mut w = vec![0.0f32; x.len()];
            dequantize_row(info.ggml_type, bytes, &mut w);
            self.backend.cpu.rmsnorm(
                x,
                &w,
                self.config.rms_norm_eps,
                self.config.rms_norm_weight_offset,
                out,
            );
        } else {
            let ones = vec![1.0f32; x.len()];
            self.backend
                .cpu
                .rmsnorm(x, &ones, self.config.rms_norm_eps, 0.0, out);
        }
    }

    /// Collapse 4-stream Hyper-Connection residual into a single `hidden_size` branch input.
    fn hc_collapse(&self, streams: &[Vec<f32>], layer: usize, stage: &str, out: &mut [f32]) {
        let s = streams.len();
        if s == 1 {
            out.copy_from_slice(&streams[0]);
            return;
        }
        let name = format!("blk.{layer}.hc_{stage}_in.weight");
        let weights = self.read_small_f32_vec(&name, s).unwrap_or_else(|| vec![1.0 / s as f32; s]);
        out.fill(0.0);
        for (idx, stream) in streams.iter().enumerate() {
            let w = weights[idx];
            for i in 0..out.len() {
                out[i] += w * stream[i];
            }
        }
    }

    /// Inject branch output back into 4-stream Hyper-Connection residual and apply static/dynamic mixer.
    fn hc_update(&self, streams: &mut [Vec<f32>], layer: usize, stage: &str, branch_out: &[f32]) {
        let s = streams.len();
        if s == 1 {
            for i in 0..branch_out.len() {
                streams[0][i] += branch_out[i];
            }
            return;
        }
        let out_name = format!("blk.{layer}.hc_{stage}_out.weight");
        let out_w = self.read_small_f32_vec(&out_name, s).unwrap_or_else(|| vec![1.0 / s as f32; s]);

        let mix_name = format!("blk.{layer}.hc_{stage}_mix.weight");
        if let Some(mix) = self.read_small_f32_vec(&mix_name, s * s) {
            let d = branch_out.len();
            let snapshot: Vec<Vec<f32>> = streams.to_vec();
            for dst_s in 0..s {
                let b_scale = out_w[dst_s];
                for i in 0..d {
                    let mut acc = b_scale * branch_out[i];
                    for src_s in 0..s {
                        acc += mix[dst_s * s + src_s] * snapshot[src_s][i];
                    }
                    streams[dst_s][i] = acc;
                }
            }
        } else {
            for (dst_s, stream) in streams.iter_mut().enumerate() {
                let b_scale = out_w[dst_s];
                for i in 0..branch_out.len() {
                    stream[i] += b_scale * branch_out[i];
                }
            }
        }
    }

    /// Qwen4 Gated DeltaNet linear-attention recurrent layer.
    /// Implements: QKV projection -> causal depthwise conv1d -> L2-norm(Q, K) ->
    /// alpha decay & beta delta-rule matrix update -> **SIGMOID** output gate (Qwen4 spec!) -> out proj.
    fn forward_gated_deltanet(
        &self,
        l: usize,
        x: &[f32],
        state: &mut InferenceState,
        out: &mut [f32],
    ) -> Result<()> {
        let dn_heads = self.config.deltanet_num_heads;
        let dn_dim = self.config.deltanet_head_dim;
        let inner = dn_heads * dn_dim;

        let mut q = vec![0.0f32; inner];
        let mut k = vec![0.0f32; inner];
        let mut v = vec![0.0f32; inner];
        let mut z = vec![0.0f32; inner];

        self.project_first_available(
            &[&format!("blk.{l}.ssm_q.weight"), &format!("blk.{l}.attn_q.weight")],
            x,
            &mut q,
        )?;
        self.project_first_available(
            &[&format!("blk.{l}.ssm_k.weight"), &format!("blk.{l}.attn_k.weight")],
            x,
            &mut k,
        )?;
        self.project_first_available(
            &[&format!("blk.{l}.ssm_v.weight"), &format!("blk.{l}.attn_v.weight")],
            x,
            &mut v,
        )?;
        self.project_first_available(
            &[&format!("blk.{l}.ssm_z.weight"), &format!("blk.{l}.attn_gate.weight")],
            x,
            &mut z,
        )?;

        // Per-head decay alpha in (0, 1) and delta step size beta in (0, 1)
        let mut alpha_raw = vec![0.0f32; dn_heads];
        let mut beta_raw = vec![0.0f32; dn_heads];
        let _ = self.project_optional(&format!("blk.{l}.ssm_alpha.weight"), x, &mut alpha_raw);
        let _ = self.project_optional(&format!("blk.{l}.ssm_beta.weight"), x, &mut beta_raw);

        let conv_w = self.read_small_f32_vec(
            &format!("blk.{l}.ssm_conv1d.weight"),
            inner * self.config.deltanet_conv_kernel,
        );

        let dn_state = state.deltanet_states[l]
            .as_mut()
            .ok_or_else(|| anyhow!("Missing DeltaNet state for layer {l}"))?;

        let mut k_conv = vec![0.0f32; inner];
        dn_state.step_conv1d(&k, conv_w.as_deref(), &mut k_conv);

        // Recurrent delta-rule update per head
        let mut y = vec![0.0f32; inner];
        for h in 0..dn_heads {
            let vbase = h * dn_dim;
            let sbase = h * dn_dim * dn_dim;

            // L2 normalize Q and K for recurrent numerical stability
            l2_normalize(&mut q[vbase..vbase + dn_dim]);
            l2_normalize(&mut k_conv[vbase..vbase + dn_dim]);

            let alpha = sigmoid(alpha_raw[h] + 2.0); // bias toward retention (~0.88 default)
            let beta = sigmoid(beta_raw[h]);

            for j in 0..dn_dim {
                let mut v_hat = 0.0f32;
                for i in 0..dn_dim {
                    let s_ij = dn_state.state_matrix[sbase + i * dn_dim + j] * alpha;
                    dn_state.state_matrix[sbase + i * dn_dim + j] = s_ij;
                    v_hat += s_ij * k_conv[vbase + i];
                }
                let delta = beta * (v[vbase + j] - v_hat);
                let mut readout = 0.0f32;
                for i in 0..dn_dim {
                    let s_new = dn_state.state_matrix[sbase + i * dn_dim + j] + k_conv[vbase + i] * delta;
                    dn_state.state_matrix[sbase + i * dn_dim + j] = s_new;
                    readout += s_new * q[vbase + i];
                }
                // Qwen4 numerical specification: SIGMOID output gate (not SiLU)
                y[vbase + j] = readout * sigmoid(z[vbase + j]);
            }
        }

        self.project_first_available(
            &[&format!("blk.{l}.ssm_out.weight"), &format!("blk.{l}.attn_output.weight")],
            &y,
            out,
        )?;
        Ok(())
    }

    /// Qwen Sparse Attention (QSA) / GQA full-attention layer with QK-Norm, 1M RoPE, and FP16 KV Cache.
    fn forward_qsa(
        &self,
        l: usize,
        x: &[f32],
        state: &mut InferenceState,
        out: &mut [f32],
    ) -> Result<()> {
        let n_heads = self.config.num_attention_heads;
        let n_kv = self.config.num_kv_heads;
        let hd = self.config.head_dim;
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;

        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];

        self.project_tensor(&format!("blk.{l}.attn_q.weight"), x, &mut q)?;
        self.project_tensor(&format!("blk.{l}.attn_k.weight"), x, &mut k)?;
        self.project_tensor(&format!("blk.{l}.attn_v.weight"), x, &mut v)?;

        // Optional QK-Norm (used by Qwen3/Qwen4 QSA layers for 1M context stability)
        if let Some(qn) = self.read_small_f32_vec(&format!("blk.{l}.attn_q_norm.weight"), hd) {
            for h in 0..n_heads {
                let mut tmp = vec![0.0f32; hd];
                self.backend.cpu.rmsnorm(
                    &q[h * hd..(h + 1) * hd],
                    &qn,
                    self.config.rms_norm_eps,
                    self.config.rms_norm_weight_offset,
                    &mut tmp,
                );
                q[h * hd..(h + 1) * hd].copy_from_slice(&tmp);
            }
        }
        if let Some(kn) = self.read_small_f32_vec(&format!("blk.{l}.attn_k_norm.weight"), hd) {
            for h in 0..n_kv {
                let mut tmp = vec![0.0f32; hd];
                self.backend.cpu.rmsnorm(
                    &k[h * hd..(h + 1) * hd],
                    &kn,
                    self.config.rms_norm_eps,
                    self.config.rms_norm_weight_offset,
                    &mut tmp,
                );
                k[h * hd..(h + 1) * hd].copy_from_slice(&tmp);
            }
        }

        // Apply Rotary Position Embeddings (RoPE)
        apply_rope(&mut q, n_heads, hd, state.pos, self.config.rope_theta);
        apply_rope(&mut k, n_kv, hd, state.pos, self.config.rope_theta);

        let kv_cache = state.qsa_caches[l]
            .as_mut()
            .ok_or_else(|| anyhow!("Missing QSA KV cache for layer {l}"))?;
        kv_cache.write(state.pos, &k, &v);

        let total_seen = (state.pos + 1).min(kv_cache.max_seq_len);
        let window_start = match self.config.swa_window {
            Some(win) if total_seen > win => total_seen - win,
            _ => 0,
        };
        let attend_len = total_seen - window_start;
        let scale = 1.0 / (hd as f32).sqrt();
        let group_size = (n_heads / n_kv.max(1)).max(1);

        let mut attn_concat = vec![0.0f32; q_dim];
        let mut scores = vec![0.0f32; attend_len];

        for h in 0..n_heads {
            let kv_h = h / group_size;
            let q_head = &q[h * hd..(h + 1) * hd];

            let mut max_score = f32::NEG_INFINITY;
            for (idx, t) in (window_start..total_seen).enumerate() {
                let slot = t % kv_cache.max_seq_len;
                let k_base = slot * kv_dim + kv_h * hd;
                let mut dot = 0.0f32;
                for i in 0..hd {
                    dot += q_head[i] * kv_cache.k_cache[k_base + i].to_f32();
                }
                let s = dot * scale;
                scores[idx] = s;
                if s > max_score {
                    max_score = s;
                }
            }

            // Softmax
            let mut sum_exp = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_score).exp();
                sum_exp += *s;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

            let out_head = &mut attn_concat[h * hd..(h + 1) * hd];
            out_head.fill(0.0);
            for (idx, t) in (window_start..total_seen).enumerate() {
                let w = scores[idx] * inv_sum;
                let slot = t % kv_cache.max_seq_len;
                let v_base = slot * kv_dim + kv_h * hd;
                for i in 0..hd {
                    out_head[i] += w * kv_cache.v_cache[v_base + i].to_f32();
                }
            }
        }

        // Optional Qwen4 attention output gate
        if self.gguf.has_tensor(&format!("blk.{l}.attn_q_gate.weight")) {
            let mut ag = vec![0.0f32; q_dim];
            self.project_tensor(&format!("blk.{l}.attn_q_gate.weight"), x, &mut ag)?;
            for i in 0..q_dim {
                attn_concat[i] *= sigmoid(ag[i]);
            }
        }

        self.project_tensor(&format!("blk.{l}.attn_output.weight"), &attn_concat, out)?;
        Ok(())
    }

    /// Qwen4 Sparse MoE FFN: Router Top-K + 256 Routed Experts (hybrid VRAM/Zen4 AVX-512) + Gated Shared Expert.
    fn forward_moe_ffn(&self, l: usize, x: &[f32], out: &mut [f32]) -> Result<usize> {
        let d = self.config.hidden_size;
        let n_exp = self.config.num_experts;
        let top_k = self.config.num_experts_per_tok.min(n_exp);
        let inter = self.config.expert_intermediate_size;
        out.fill(0.0);

        // 1. Router gate logits[num_experts]
        let mut router_logits = vec![0.0f32; n_exp];
        self.project_tensor(&format!("blk.{l}.ffn_gate_inp.weight"), x, &mut router_logits)?;

        // Softmax over router logits and select Top-K experts
        let max_l = router_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(usize, f32)> = router_logits
            .iter()
            .enumerate()
            .map(|(idx, &v)| (idx, (v - max_l).exp()))
            .collect();
        probs.sort_by(|a, b| b.1.total_cmp(&a.1));
        probs.truncate(top_k);
        let sum_top: f32 = probs.iter().map(|(_, p)| *p).sum::<f32>().max(1e-9);

        // 2. Evaluate Top-K routed experts directly from stacked 3D tensors (`blk.{l}.ffn_*_exps.weight`)
        let gate_name = format!("blk.{l}.ffn_gate_exps.weight");
        let up_name = format!("blk.{l}.ffn_up_exps.weight");
        let down_name = format!("blk.{l}.ffn_down_exps.weight");

        let gate_info = self.gguf.tensor_info(&gate_name)?;
        let up_info = self.gguf.tensor_info(&up_name)?;
        let down_info = self.gguf.tensor_info(&down_name)?;

        let gate_bytes = self.gguf.tensor_bytes(&gate_name)?;
        let up_bytes = self.gguf.tensor_bytes(&up_name)?;
        let down_bytes = self.gguf.tensor_bytes(&down_name)?;

        let gate_exp_stride = gate_info.ggml_type.byte_size(d) * inter;
        let up_exp_stride = up_info.ggml_type.byte_size(d) * inter;
        let down_exp_stride = down_info.ggml_type.byte_size(inter) * d;

        let tier_gate = self.uma_plan.tier_for(&gate_name);
        let tier_down = self.uma_plan.tier_for(&down_name);

        let mut gate_buf = vec![0.0f32; inter];
        let mut up_buf = vec![0.0f32; inter];
        let mut act_buf = vec![0.0f32; inter];

        for &(exp_idx, raw_p) in &probs {
            let weight = raw_p / sum_top;
            let g_slice = &gate_bytes[exp_idx * gate_exp_stride..(exp_idx + 1) * gate_exp_stride];
            let u_slice = &up_bytes[exp_idx * up_exp_stride..(exp_idx + 1) * up_exp_stride];
            let d_slice = &down_bytes[exp_idx * down_exp_stride..(exp_idx + 1) * down_exp_stride];

            self.backend
                .matvec_tiered(tier_gate, gate_info.ggml_type, g_slice, inter, d, x, &mut gate_buf);
            self.backend
                .matvec_tiered(tier_gate, up_info.ggml_type, u_slice, inter, d, x, &mut up_buf);
            self.backend.cpu.swiglu(&gate_buf, &up_buf, &mut act_buf);
            self.backend.matvec_acc_tiered(
                tier_down,
                down_info.ggml_type,
                d_slice,
                d,
                inter,
                &act_buf,
                weight,
                out,
            );
        }

        // 3. Always-active Gated Shared Expert (VRAM-resident Tier 0)
        let sh_gate = format!("blk.{l}.ffn_gate_shexp.weight");
        let sh_up = format!("blk.{l}.ffn_up_shexp.weight");
        let sh_down = format!("blk.{l}.ffn_down_shexp.weight");
        if self.gguf.has_tensor(&sh_gate) && self.gguf.has_tensor(&sh_up) && self.gguf.has_tensor(&sh_down) {
            let sh_inter = self.config.shared_expert_intermediate_size;
            let mut sg = vec![0.0f32; sh_inter];
            let mut su = vec![0.0f32; sh_inter];
            let mut sa = vec![0.0f32; sh_inter];
            let mut sh_out = vec![0.0f32; d];

            self.project_tensor(&sh_gate, x, &mut sg)?;
            self.project_tensor(&sh_up, x, &mut su)?;
            self.backend.cpu.swiglu(&sg, &su, &mut sa);
            self.project_tensor(&sh_down, &sa, &mut sh_out)?;

            let sh_scale = if let Some(gw) =
                self.read_small_f32_vec(&format!("blk.{l}.ffn_gate_inp_shexp.weight"), d)
            {
                sigmoid(self.backend.cpu.dot_f32_slice(&gw, x))
            } else {
                1.0
            };

            for i in 0..d {
                out[i] += sh_scale * sh_out[i];
            }
        }

        Ok(top_k)
    }

    fn forward_dense_ffn(&self, l: usize, x: &[f32], out: &mut [f32]) -> Result<()> {
        let inter = self.config.expert_intermediate_size;
        let mut gate = vec![0.0f32; inter];
        let mut up = vec![0.0f32; inter];
        let mut act = vec![0.0f32; inter];

        self.project_tensor(&format!("blk.{l}.ffn_gate.weight"), x, &mut gate)?;
        self.project_tensor(&format!("blk.{l}.ffn_up.weight"), x, &mut up)?;
        self.backend.cpu.swiglu(&gate, &up, &mut act);
        self.project_tensor(&format!("blk.{l}.ffn_down.weight"), &act, out)?;
        Ok(())
    }

    fn project_tensor(&self, name: &str, x: &[f32], out: &mut [f32]) -> Result<()> {
        let info = self.gguf.tensor_info(name)?;
        let bytes = self.gguf.tensor_bytes(name)?;
        let cols = x.len();
        let rows = out.len();
        let tier = self.uma_plan.tier_for(name);
        self.backend
            .matvec_tiered(tier, info.ggml_type, bytes, rows, cols, x, out);
        Ok(())
    }

    fn project_first_available(&self, names: &[&str], x: &[f32], out: &mut [f32]) -> Result<()> {
        for &n in names {
            if self.gguf.has_tensor(n) {
                return self.project_tensor(n, x, out);
            }
        }
        Err(anyhow!("None of expected tensors found: {:?}", names))
    }

    fn project_optional(&self, name: &str, x: &[f32], out: &mut [f32]) -> bool {
        if self.gguf.has_tensor(name) {
            self.project_tensor(name, x, out).is_ok()
        } else {
            false
        }
    }

    fn read_small_f32_vec(&self, name: &str, expected_len: usize) -> Option<Vec<f32>> {
        let info = self.gguf.tensor_info(name).ok()?;
        let bytes = self.gguf.tensor_bytes(name).ok()?;
        let n = info.num_elements();
        if n < expected_len {
            return None;
        }
        let mut out = vec![0.0f32; n];
        dequantize_row(info.ggml_type, bytes, &mut out);
        out.truncate(expected_len);
        Some(out)
    }
}

/// Sample next token from logits using temperature, repetition penalty, top-k, top-p, and min-p.
pub fn sample_token(
    logits: &[f32],
    params: &SamplingParams,
    history: &[u32],
    rng_state: &mut u64,
) -> u32 {
    if params.temperature <= 1e-5 {
        return argmax(logits) as u32;
    }

    let mut adjusted: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(id, &val)| {
            let mut v = val;
            if params.repetition_penalty > 1.0 && history.contains(&(id as u32)) {
                v = if v > 0.0 {
                    v / params.repetition_penalty
                } else {
                    v * params.repetition_penalty
                };
            }
            (id, v / params.temperature)
        })
        .collect();

    adjusted.sort_by(|a, b| b.1.total_cmp(&a.1));
    if params.top_k > 0 && adjusted.len() > params.top_k {
        adjusted.truncate(params.top_k);
    }

    let max_logit = adjusted[0].1;
    let mut probs: Vec<(usize, f32)> = adjusted
        .iter()
        .map(|&(id, l)| (id, (l - max_logit).exp()))
        .collect();
    let total: f32 = probs.iter().map(|(_, p)| *p).sum::<f32>().max(1e-9);
    for (_, p) in &mut probs {
        *p /= total;
    }

    // Min-P filter
    let max_p = probs[0].1;
    if params.min_p > 0.0 {
        let thresh = max_p * params.min_p;
        probs.retain(|(_, p)| *p >= thresh);
        if probs.is_empty() {
            return adjusted[0].0 as u32;
        }
    }

    // Top-P (nucleus) filter
    let mut cum = 0.0f32;
    let mut cut = probs.len();
    for (idx, (_, p)) in probs.iter().enumerate() {
        cum += *p;
        if cum >= params.top_p {
            cut = idx + 1;
            break;
        }
    }
    probs.truncate(cut.max(1));

    let norm: f32 = probs.iter().map(|(_, p)| *p).sum::<f32>().max(1e-9);
    let r = xorshift64_f32(rng_state) * norm;
    let mut acc = 0.0f32;
    for &(id, p) in &probs {
        acc += p;
        if r <= acc {
            return id as u32;
        }
    }
    probs[0].0 as u32
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    let inv = 1.0 / norm;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

fn apply_rope(vec: &mut [f32], num_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    for h in 0..num_heads {
        let head = &mut vec[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
            let angle = (pos as f32) * freq;
            let (sin_a, cos_a) = angle.sin_cos();
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * cos_a - x1 * sin_a;
            head[i + half] = x0 * sin_a + x1 * cos_a;
        }
    }
}

fn argmax(slice: &[f32]) -> usize {
    slice
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn xorshift64_f32(state: &mut u64) -> f32 {
    let mut x = if *state == 0 { 0x9E37_79B9_7F4A_7C15 } else { *state };
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 40) as f32) / ((1u32 << 24) as f32)
}
