use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use tracing::info;

use hawk_backend::{HybridUmaBackend, UmaBudget, UmaPlacementPlan};
use hawk_gguf::{dequantize_row, ShardedGguf};

use crate::config::{LayerKind, ModelConfig};
use crate::ple::PleEngine;
use crate::state::{InferenceState, KvCacheQuant};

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
    pub prefix_cache_hit_tokens: usize,
    pub decode_tokens: usize,
    pub decode_ms: f64,
    pub routed_experts_invoked: usize,
    pub ple_lookups: usize,
    pub mtp_draft_attempts: usize,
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

    pub fn prefill_tok_per_sec(&self) -> f64 {
        if self.prefill_ms > 0.0 {
            (self.prefill_tokens as f64) / (self.prefill_ms / 1000.0)
        } else {
            0.0
        }
    }
}

/// Complete native Rust v0.2 inference engine for Qwen4 MoE (`qwen4exp`) and Standard Transformers.
/// Features:
/// - Persistent Vulkan RDNA 3 VRAM weight pre-upload on load
/// - Batched GEMM prefill (`ubatch_size`) with MoE Expert Bucketing
/// - Compact Q8_0 or FP16 QSA KV cache + O(1) DeltaNet recurrent states
/// - Lossless 1-draft Multi-Token Prediction (MTP) speculative decoding
pub struct Qwen4Engine {
    pub gguf: Arc<ShardedGguf>,
    pub backend: Arc<HybridUmaBackend>,
    pub config: ModelConfig,
    pub uma_plan: UmaPlacementPlan,
    pub ple: PleEngine,
    pub kv_quant: KvCacheQuant,
    pub ubatch_size: usize,
    pub enable_mtp: bool,
    pub vram_preuploaded_tensors: usize,
}

impl Qwen4Engine {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        gguf: Arc<ShardedGguf>,
        backend: Arc<HybridUmaBackend>,
        uma_budget: UmaBudget,
        runtime_ctx_cap: usize,
        swa_window: Option<usize>,
        kv_quant: KvCacheQuant,
        ubatch_size: usize,
        enable_mtp: bool,
    ) -> Result<Self> {
        let config = ModelConfig::from_gguf(&gguf, runtime_ctx_cap, swa_window);
        let uma_plan = UmaPlacementPlan::build(&gguf, uma_budget);
        let ple = PleEngine::from_gguf(&gguf);
        let vram_preuploaded_tensors = backend.preupload_vram_tensors(&gguf, &uma_plan);

        info!(
            "Loaded {} ({:?}): {}L ({} DeltaNet + {} QSA), d={}, {}E top-{}, HC={} streams, PLE={}, KV={:?}, ubatch={}, MTP={} (VRAM preloaded={})",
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
            kv_quant,
            ubatch_size,
            enable_mtp && config.has_mtp_head,
            vram_preuploaded_tensors,
        );

        let enable_mtp = enable_mtp && config.has_mtp_head;
        Ok(Self {
            gguf,
            backend,
            config,
            uma_plan,
            ple,
            kv_quant,
            ubatch_size: ubatch_size.max(1),
            enable_mtp,
            vram_preuploaded_tensors,
        })
    }

    pub fn create_state(&self) -> InferenceState {
        InferenceState::new(&self.config, self.kv_quant)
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

        state.recent_tokens.push(token_id);
        if state.recent_tokens.len() > 8 {
            state.recent_tokens.remove(0);
        }

        let mut x0 = vec![0.0f32; d];
        self.lookup_embedding(token_id as usize, &mut x0)?;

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

        for l in 0..self.config.num_layers {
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

            self.hc_collapse(&state.hyper_streams, l, "attn", &mut layer_in);
            self.apply_norm_tensor(&format!("blk.{l}.attn_norm.weight"), &layer_in, &mut norm_buf);

            match self.config.layer_kind(l) {
                LayerKind::GatedDeltaNet => {
                    self.forward_gated_deltanet(l, &norm_buf, state, &mut attn_out)?;
                }
                LayerKind::QwenSparseAttention => {
                    self.forward_qsa(l, &norm_buf, state, &mut attn_out)?;
                }
            }

            self.hc_update(&mut state.hyper_streams, l, "attn", &attn_out);
            self.hc_collapse(&state.hyper_streams, l, "ffn", &mut layer_in);
            self.apply_norm_tensor(&format!("blk.{l}.ffn_norm.weight"), &layer_in, &mut norm_buf);

            if self.config.num_experts > 0 {
                routed_invoked += self.forward_moe_ffn(l, &norm_buf, &mut ffn_out)?;
            } else {
                self.forward_dense_ffn(l, &norm_buf, &mut ffn_out)?;
            }

            self.hc_update(&mut state.hyper_streams, l, "ffn", &ffn_out);
        }

        let logits = self.compute_head_logits(&state.hyper_streams)?;
        state.pos += 1;

        if let Some(tel) = telemetry {
            tel.decode_tokens += 1;
            tel.decode_ms += t0.elapsed().as_secs_f64() * 1000.0;
            tel.routed_experts_invoked += routed_invoked;
            tel.ple_lookups += ple_lookups;
        }

        Ok(logits)
    }

    /// True batched forward pass over `M` tokens (`tokens.len() == M`):
    /// - Batches all Q/K/V/Z/out linear projections via `gemm_named` (ROCm WMMA -> Vulkan GEMM -> 4-way AVX-512 GEMM)
    /// - Groups MoE routed experts across all `M` tokens (Expert Bucketing: reads each active expert's weights ONCE!)
    /// - When `return_all_logits == false` (prefill), only runs the LM head on the final token `M-1`!
    /// - When `capture_after_first` is `Some`, saves exact post-token-0 state for lossless MTP rollback.
    pub fn forward_batch(
        &self,
        tokens: &[u32],
        state: &mut InferenceState,
        return_all_logits: bool,
        mut capture_after_first: Option<&mut Option<InferenceState>>,
        telemetry: Option<&mut StepTelemetry>,
    ) -> Result<Vec<Vec<f32>>> {
        let m = tokens.len();
        if m == 0 {
            return Err(anyhow!("Cannot run forward_batch on empty token slice"));
        }
        if m == 1 && capture_after_first.is_none() {
            let logits = self.forward_token(tokens[0], state, telemetry)?;
            return Ok(vec![logits]);
        }

        let d = self.config.hidden_size;
        let s = self.config.num_hyper_streams;
        let start_pos = state.pos;

        // Build per-token recent history snapshots for PLE n-gram hashing
        let mut token_histories: Vec<Vec<u32>> = Vec::with_capacity(m);
        let mut running_hist = state.recent_tokens.clone();
        for &tok in tokens {
            running_hist.push(tok);
            if running_hist.len() > 8 {
                running_hist.remove(0);
            }
            token_histories.push(running_hist.clone());
        }
        let hist_after_first = token_histories[0].clone();
        state.recent_tokens = running_hist;

        // 1. Lookup embeddings for all M tokens and initialize M × S Hyper-Connection streams
        let mut streams: Vec<Vec<Vec<f32>>> = Vec::with_capacity(m);
        let mut emb = vec![0.0f32; d];
        for &tok in tokens {
            self.lookup_embedding(tok as usize, &mut emb)?;
            streams.push((0..s).map(|_| emb.clone()).collect());
        }

        // Optional state snapshot after token 0 (for lossless 2-token MTP rejection rollback)
        let mut snap_state = if capture_after_first.is_some() {
            let mut st = state.clone();
            st.pos = start_pos + 1;
            st.recent_tokens = hist_after_first;
            Some(st)
        } else {
            None
        };

        let mut ple_buf = vec![0.0f32; d];
        let mut layer_in_flat = vec![0.0f32; m * d];
        let mut norm_flat = vec![0.0f32; m * d];
        let mut attn_out_flat = vec![0.0f32; m * d];
        let mut ffn_out_flat = vec![0.0f32; m * d];

        let mut routed_invoked = 0usize;
        let mut ple_lookups = 0usize;

        for l in 0..self.config.num_layers {
            // 2a. PLE per-layer n-gram injection across M tokens (sequential conv state update)
            if self.ple.is_active() {
                for t in 0..m {
                    self.ple.gather_layer_embedding(
                        &self.gguf,
                        l,
                        &token_histories[t],
                        &mut state.ple_conv_state[l],
                        &mut ple_buf,
                    );
                    ple_lookups += 1;
                    for i in 0..d {
                        streams[t][0][i] += ple_buf[i];
                    }
                    if t == 0 {
                        if let Some(ref mut snap) = snap_state {
                            snap.ple_conv_state[l].copy_from_slice(&state.ple_conv_state[l]);
                        }
                    }
                }
            }

            // 2b. Hyper-Connection pre-attention collapse + RMSNorm across M tokens
            for t in 0..m {
                self.hc_collapse(&streams[t], l, "attn", &mut layer_in_flat[t * d..(t + 1) * d]);
                self.apply_norm_tensor(
                    &format!("blk.{l}.attn_norm.weight"),
                    &layer_in_flat[t * d..(t + 1) * d],
                    &mut norm_flat[t * d..(t + 1) * d],
                );
            }

            // 2c. Batched Sequence Mixing (DeltaNet or QSA)
            match self.config.layer_kind(l) {
                LayerKind::GatedDeltaNet => {
                    self.forward_gated_deltanet_batch(
                        l,
                        m,
                        &norm_flat,
                        state,
                        snap_state.as_mut(),
                        &mut attn_out_flat,
                    )?;
                }
                LayerKind::QwenSparseAttention => {
                    self.forward_qsa_batch(
                        l,
                        m,
                        start_pos,
                        &norm_flat,
                        state,
                        snap_state.as_mut(),
                        &mut attn_out_flat,
                    )?;
                }
            }

            // 2d. Hyper-Connection post-attn update + pre-FFN collapse + FFN RMSNorm
            for t in 0..m {
                self.hc_update(&mut streams[t], l, "attn", &attn_out_flat[t * d..(t + 1) * d]);
                self.hc_collapse(&streams[t], l, "ffn", &mut layer_in_flat[t * d..(t + 1) * d]);
                self.apply_norm_tensor(
                    &format!("blk.{l}.ffn_norm.weight"),
                    &layer_in_flat[t * d..(t + 1) * d],
                    &mut norm_flat[t * d..(t + 1) * d],
                );
            }

            // 2e. Batched MoE with Expert Bucketing (or batched dense FFN)
            if self.config.num_experts > 0 {
                routed_invoked += self.forward_moe_ffn_batch(l, m, &norm_flat, &mut ffn_out_flat)?;
            } else {
                self.forward_dense_ffn_batch(l, m, &norm_flat, &mut ffn_out_flat)?;
            }

            // 2f. Hyper-Connection post-FFN update
            for t in 0..m {
                self.hc_update(&mut streams[t], l, "ffn", &ffn_out_flat[t * d..(t + 1) * d]);
            }
        }

        // Persist final Hyper-Connection streams into state (and token-0 streams into snapshot)
        if let Some(ref mut snap) = snap_state {
            snap.hyper_streams = streams[0].clone();
        }
        state.hyper_streams = streams[m - 1].clone();
        state.pos = start_pos + m;

        if let Some(ref mut slot) = capture_after_first {
            **slot = snap_state;
        }

        // 3. LM Head logits (all M tokens for MTP verification, or only last token M-1 for prefill!)
        let logits_out = if return_all_logits {
            let mut all = Vec::with_capacity(m);
            for st in &streams {
                all.push(self.compute_head_logits(st)?);
            }
            all
        } else {
            vec![self.compute_head_logits(&streams[m - 1])?]
        };

        if let Some(tel) = telemetry {
            tel.routed_experts_invoked += routed_invoked;
            tel.ple_lookups += ple_lookups;
        }

        Ok(logits_out)
    }

    /// Chunked batched prompt prefill (`ubatch_size` tokens per GEMM batch) returning final logits.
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
        for chunk in prompt_tokens.chunks(self.ubatch_size) {
            let batch_logits = self.forward_batch(
                chunk,
                state,
                false,
                None,
                telemetry.as_deref_mut(),
            )?;
            last_logits = batch_logits.into_iter().next().unwrap_or_default();
        }
        if let Some(ref mut tel) = telemetry {
            tel.prefill_tokens += prompt_tokens.len();
            tel.prefill_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        Ok(last_logits)
    }

    /// Lossless 1-draft Multi-Token Prediction (MTP) speculative decode step:
    /// - Given `current_logits`, samples `t1`
    /// - Drafts `t2_draft` from Qwen4's 4-stream Hyper-Connection MTP head
    /// - Verifies `[t1, t2_draft]` in ONE batched 2-token pass (`forward_batch`)
    /// - If `t2_draft` is accepted, emits BOTH `[t1, t2_draft]` and returns `logits_after_t2`!
    /// - If rejected, rolls back cleanly to the exact post-`t1` state and returns `logits_after_t1`!
    pub fn decode_step_with_mtp(
        &self,
        current_logits: &[f32],
        state: &mut InferenceState,
        sampling: &SamplingParams,
        history: &[u32],
        rng_state: &mut u64,
        max_emit: usize,
        mut telemetry: Option<&mut StepTelemetry>,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let t0 = Instant::now();
        let t1 = sample_token(current_logits, sampling, history, rng_state);

        if !self.enable_mtp || max_emit < 2 {
            let next_logits = self.forward_token(t1, state, telemetry.as_deref_mut())?;
            return Ok((vec![t1], next_logits));
        }

        let Some(t2_draft) = self.draft_mtp_token(state, t1)? else {
            let next_logits = self.forward_token(t1, state, telemetry.as_deref_mut())?;
            return Ok((vec![t1], next_logits));
        };

        // Run batched 2-token verification [t1, t2_draft] while capturing exact post-t1 state!
        let mut post_t1_state: Option<InferenceState> = None;
        let pair_logits = self.forward_batch(
            &[t1, t2_draft],
            state,
            true,
            Some(&mut post_t1_state),
            telemetry.as_deref_mut(),
        )?;

        let logits_after_t1 = &pair_logits[0];
        let mut hist_with_t1 = history.to_vec();
        hist_with_t1.push(t1);
        let mut verify_rng = *rng_state;
        let t2_target = sample_token(logits_after_t1, sampling, &hist_with_t1, &mut verify_rng);

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some(ref mut tel) = telemetry {
            tel.mtp_draft_attempts += 1;
            tel.decode_ms += elapsed_ms;
        }

        if t2_target == t2_draft {
            // Speculative draft accepted! Keep post-t2 state & emit BOTH tokens in one pass!
            *rng_state = verify_rng;
            if let Some(ref mut tel) = telemetry {
                tel.mtp_draft_accepted += 1;
                tel.decode_tokens += 2;
            }
            Ok((vec![t1, t2_draft], pair_logits.into_iter().nth(1).unwrap()))
        } else {
            // Rejected: restore exact post-t1 state (100% lossless!) and return logits_after_t1
            if let Some(restored) = post_t1_state {
                *state = restored;
            }
            if let Some(ref mut tel) = telemetry {
                tel.decode_tokens += 1;
            }
            Ok((vec![t1], pair_logits.into_iter().next().unwrap()))
        }
    }

    /// Optional Qwen4 Multi-Token Prediction (MTP) speculative draft step.
    /// Reads the full 4-stream hyper-connection residual `[4 * hidden_size]`.
    pub fn draft_mtp_token(&self, state: &InferenceState, next_token_id: u32) -> Result<Option<u32>> {
        if !self.config.has_mtp_head {
            return Ok(None);
        }
        let d = self.config.hidden_size;
        let mut tok_emb = vec![0.0f32; d];
        self.lookup_embedding(next_token_id as usize, &mut tok_emb)?;

        let mut wide = Vec::with_capacity(self.config.num_hyper_streams * d + d);
        for stream in &state.hyper_streams {
            wide.extend_from_slice(stream);
        }
        wide.extend_from_slice(&tok_emb);

        let mut draft_hidden = vec![0.0f32; d];
        if self.gguf.has_tensor("mtp.fc.weight") {
            let info = self.gguf.tensor_info("mtp.fc.weight")?;
            let cols = info.dims[0] as usize;
            let slice = if wide.len() >= cols {
                &wide[..cols]
            } else {
                &tok_emb[..cols.min(d)]
            };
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

    fn compute_head_logits(&self, streams: &[Vec<f32>]) -> Result<Vec<f32>> {
        let d = self.config.hidden_size;
        let inv_s = 1.0 / (streams.len() as f32);
        let mut final_hidden = vec![0.0f32; d];
        for stream in streams {
            for i in 0..d {
                final_hidden[i] += stream[i] * inv_s;
            }
        }
        let mut final_norm = vec![0.0f32; d];
        self.apply_norm_tensor("output_norm.weight", &final_hidden, &mut final_norm);

        let head_name = if self.gguf.has_tensor("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let mut logits = vec![0.0f32; self.config.vocab_size];
        self.project_tensor(head_name, &final_norm, &mut logits)?;
        Ok(logits)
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

    fn hc_collapse(&self, streams: &[Vec<f32>], layer: usize, stage: &str, out: &mut [f32]) {
        let s = streams.len();
        if s == 1 {
            out.copy_from_slice(&streams[0]);
            return;
        }
        let name = format!("blk.{layer}.hc_{stage}_in.weight");
        let weights = self
            .read_small_f32_vec(&name, s)
            .unwrap_or_else(|| vec![1.0 / s as f32; s]);
        out.fill(0.0);
        for (idx, stream) in streams.iter().enumerate() {
            let w = weights[idx];
            for i in 0..out.len() {
                out[i] += w * stream[i];
            }
        }
    }

    fn hc_update(&self, streams: &mut [Vec<f32>], layer: usize, stage: &str, branch_out: &[f32]) {
        let s = streams.len();
        if s == 1 {
            for i in 0..branch_out.len() {
                streams[0][i] += branch_out[i];
            }
            return;
        }
        let out_name = format!("blk.{layer}.hc_{stage}_out.weight");
        let out_w = self
            .read_small_f32_vec(&out_name, s)
            .unwrap_or_else(|| vec![1.0 / s as f32; s]);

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

        let mut y = vec![0.0f32; inner];
        deltanet_step_in_place(
            dn_state,
            dn_heads,
            dn_dim,
            &mut q,
            &k,
            &v,
            &z,
            &alpha_raw,
            &beta_raw,
            conv_w.as_deref(),
            &mut y,
        );

        self.project_first_available(
            &[&format!("blk.{l}.ssm_out.weight"), &format!("blk.{l}.attn_output.weight")],
            &y,
            out,
        )?;
        Ok(())
    }

    fn forward_gated_deltanet_batch(
        &self,
        l: usize,
        m: usize,
        x_flat: &[f32],
        state: &mut InferenceState,
        mut snap_state: Option<&mut InferenceState>,
        out_flat: &mut [f32],
    ) -> Result<()> {
        let d = self.config.hidden_size;
        let dn_heads = self.config.deltanet_num_heads;
        let dn_dim = self.config.deltanet_head_dim;
        let inner = dn_heads * dn_dim;

        // Batched GEMM for all Q/K/V/Z/alpha/beta projections across all M tokens!
        let mut q_flat = vec![0.0f32; m * inner];
        let mut k_flat = vec![0.0f32; m * inner];
        let mut v_flat = vec![0.0f32; m * inner];
        let mut z_flat = vec![0.0f32; m * inner];
        let mut alpha_flat = vec![0.0f32; m * dn_heads];
        let mut beta_flat = vec![0.0f32; m * dn_heads];

        self.project_first_available_batch(
            &[&format!("blk.{l}.ssm_q.weight"), &format!("blk.{l}.attn_q.weight")],
            m,
            d,
            inner,
            x_flat,
            &mut q_flat,
        )?;
        self.project_first_available_batch(
            &[&format!("blk.{l}.ssm_k.weight"), &format!("blk.{l}.attn_k.weight")],
            m,
            d,
            inner,
            x_flat,
            &mut k_flat,
        )?;
        self.project_first_available_batch(
            &[&format!("blk.{l}.ssm_v.weight"), &format!("blk.{l}.attn_v.weight")],
            m,
            d,
            inner,
            x_flat,
            &mut v_flat,
        )?;
        self.project_first_available_batch(
            &[&format!("blk.{l}.ssm_z.weight"), &format!("blk.{l}.attn_gate.weight")],
            m,
            d,
            inner,
            x_flat,
            &mut z_flat,
        )?;
        let _ = self.project_optional_batch(
            &format!("blk.{l}.ssm_alpha.weight"),
            m,
            d,
            dn_heads,
            x_flat,
            &mut alpha_flat,
        );
        let _ = self.project_optional_batch(
            &format!("blk.{l}.ssm_beta.weight"),
            m,
            d,
            dn_heads,
            x_flat,
            &mut beta_flat,
        );

        let conv_w = self.read_small_f32_vec(
            &format!("blk.{l}.ssm_conv1d.weight"),
            inner * self.config.deltanet_conv_kernel,
        );
        let dn_state = state.deltanet_states[l]
            .as_mut()
            .ok_or_else(|| anyhow!("Missing DeltaNet state for layer {l}"))?;

        let mut y_flat = vec![0.0f32; m * inner];
        for t in 0..m {
            deltanet_step_in_place(
                dn_state,
                dn_heads,
                dn_dim,
                &mut q_flat[t * inner..(t + 1) * inner],
                &k_flat[t * inner..(t + 1) * inner],
                &v_flat[t * inner..(t + 1) * inner],
                &z_flat[t * inner..(t + 1) * inner],
                &alpha_flat[t * dn_heads..(t + 1) * dn_heads],
                &beta_flat[t * dn_heads..(t + 1) * dn_heads],
                conv_w.as_deref(),
                &mut y_flat[t * inner..(t + 1) * inner],
            );
            if t == 0 {
                if let Some(ref mut snap) = snap_state {
                    snap.deltanet_states[l] = Some(dn_state.clone());
                }
            }
        }

        // Batched output projection across all M tokens
        self.project_first_available_batch(
            &[&format!("blk.{l}.ssm_out.weight"), &format!("blk.{l}.attn_output.weight")],
            m,
            inner,
            d,
            &y_flat,
            out_flat,
        )?;
        Ok(())
    }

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

        self.apply_qk_norm(l, &mut q, &mut k);
        apply_rope(&mut q, n_heads, hd, state.pos, self.config.rope_theta);
        apply_rope(&mut k, n_kv, hd, state.pos, self.config.rope_theta);

        let kv_cache = state.qsa_caches[l]
            .as_mut()
            .ok_or_else(|| anyhow!("Missing QSA KV cache for layer {l}"))?;
        kv_cache.write(state.pos, &k, &v);

        let mut attn_concat = vec![0.0f32; q_dim];
        self.compute_qsa_attention_for_pos(kv_cache, state.pos, &q, &mut attn_concat);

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

    #[allow(clippy::too_many_arguments)]
    fn forward_qsa_batch(
        &self,
        l: usize,
        m: usize,
        start_pos: usize,
        x_flat: &[f32],
        state: &mut InferenceState,
        mut snap_state: Option<&mut InferenceState>,
        out_flat: &mut [f32],
    ) -> Result<()> {
        let d = self.config.hidden_size;
        let n_heads = self.config.num_attention_heads;
        let n_kv = self.config.num_kv_heads;
        let hd = self.config.head_dim;
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;

        // Batched Q, K, V projections
        let mut q_flat = vec![0.0f32; m * q_dim];
        let mut k_flat = vec![0.0f32; m * kv_dim];
        let mut v_flat = vec![0.0f32; m * kv_dim];

        self.project_tensor_batch(&format!("blk.{l}.attn_q.weight"), m, d, q_dim, x_flat, &mut q_flat)?;
        self.project_tensor_batch(&format!("blk.{l}.attn_k.weight"), m, d, kv_dim, x_flat, &mut k_flat)?;
        self.project_tensor_batch(&format!("blk.{l}.attn_v.weight"), m, d, kv_dim, x_flat, &mut v_flat)?;

        let kv_cache = state.qsa_caches[l]
            .as_mut()
            .ok_or_else(|| anyhow!("Missing QSA KV cache for layer {l}"))?;

        let mut attn_flat = vec![0.0f32; m * q_dim];
        for t in 0..m {
            let pos = start_pos + t;
            let q = &mut q_flat[t * q_dim..(t + 1) * q_dim];
            let k = &mut k_flat[t * kv_dim..(t + 1) * kv_dim];
            let v = &v_flat[t * kv_dim..(t + 1) * kv_dim];

            self.apply_qk_norm(l, q, k);
            apply_rope(q, n_heads, hd, pos, self.config.rope_theta);
            apply_rope(k, n_kv, hd, pos, self.config.rope_theta);
            kv_cache.write(pos, k, v);

            if t == 0 {
                if let Some(ref mut snap) = snap_state {
                    if let Some(ref mut snap_kv) = snap.qsa_caches[l] {
                        snap_kv.write(pos, k, v);
                    }
                }
            }

            self.compute_qsa_attention_for_pos(
                kv_cache,
                pos,
                q,
                &mut attn_flat[t * q_dim..(t + 1) * q_dim],
            );
        }

        if self.gguf.has_tensor(&format!("blk.{l}.attn_q_gate.weight")) {
            let mut ag_flat = vec![0.0f32; m * q_dim];
            self.project_tensor_batch(
                &format!("blk.{l}.attn_q_gate.weight"),
                m,
                d,
                q_dim,
                x_flat,
                &mut ag_flat,
            )?;
            for i in 0..m * q_dim {
                attn_flat[i] *= sigmoid(ag_flat[i]);
            }
        }

        self.project_tensor_batch(
            &format!("blk.{l}.attn_output.weight"),
            m,
            q_dim,
            d,
            &attn_flat,
            out_flat,
        )?;
        Ok(())
    }

    fn apply_qk_norm(&self, l: usize, q: &mut [f32], k: &mut [f32]) {
        let hd = self.config.head_dim;
        if let Some(qn) = self.read_small_f32_vec(&format!("blk.{l}.attn_q_norm.weight"), hd) {
            for h in 0..self.config.num_attention_heads {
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
            for h in 0..self.config.num_kv_heads {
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
    }

    fn compute_qsa_attention_for_pos(
        &self,
        kv_cache: &crate::state::QsaKvCache,
        pos: usize,
        q: &[f32],
        attn_concat: &mut [f32],
    ) {
        let n_heads = self.config.num_attention_heads;
        let n_kv = self.config.num_kv_heads;
        let hd = self.config.head_dim;
        let total_seen = (pos + 1).min(kv_cache.max_seq_len);
        let window_start = match self.config.swa_window {
            Some(win) if total_seen > win => total_seen - win,
            _ => 0,
        };
        let attend_len = total_seen - window_start;
        let scale = 1.0 / (hd as f32).sqrt();
        let group_size = (n_heads / n_kv.max(1)).max(1);
        let mut scores = vec![0.0f32; attend_len];

        for h in 0..n_heads {
            let kv_h = h / group_size;
            let q_head = &q[h * hd..(h + 1) * hd];

            let mut max_score = f32::NEG_INFINITY;
            for (idx, t) in (window_start..total_seen).enumerate() {
                let s = kv_cache.dot_k(t, kv_h, q_head) * scale;
                scores[idx] = s;
                if s > max_score {
                    max_score = s;
                }
            }

            let mut sum_exp = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_score).exp();
                sum_exp += *s;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

            let out_head = &mut attn_concat[h * hd..(h + 1) * hd];
            out_head.fill(0.0);
            for (idx, t) in (window_start..total_seen).enumerate() {
                kv_cache.acc_v(t, kv_h, scores[idx] * inv_sum, out_head);
            }
        }
    }

    fn forward_moe_ffn(&self, l: usize, x: &[f32], out: &mut [f32]) -> Result<usize> {
        let d = self.config.hidden_size;
        let n_exp = self.config.num_experts;
        let top_k = self.config.num_experts_per_tok.min(n_exp);
        let inter = self.config.expert_intermediate_size;
        out.fill(0.0);

        let mut router_logits = vec![0.0f32; n_exp];
        self.project_tensor(&format!("blk.{l}.ffn_gate_inp.weight"), x, &mut router_logits)?;
        let selected = select_top_k_softmax(&router_logits, top_k);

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

        for &(exp_idx, weight) in &selected {
            let g_off = (exp_idx * gate_exp_stride) as u64;
            let u_off = (exp_idx * up_exp_stride) as u64;
            let d_off = (exp_idx * down_exp_stride) as u64;

            let g_slice = &gate_bytes[exp_idx * gate_exp_stride..(exp_idx + 1) * gate_exp_stride];
            let u_slice = &up_bytes[exp_idx * up_exp_stride..(exp_idx + 1) * up_exp_stride];
            let d_slice = &down_bytes[exp_idx * down_exp_stride..(exp_idx + 1) * down_exp_stride];

            self.backend.matvec_named(
                Some(&gate_name),
                g_off,
                tier_gate,
                gate_info.ggml_type,
                g_slice,
                inter,
                d,
                x,
                &mut gate_buf,
            );
            self.backend.matvec_named(
                Some(&up_name),
                u_off,
                tier_gate,
                up_info.ggml_type,
                u_slice,
                inter,
                d,
                x,
                &mut up_buf,
            );
            self.backend.cpu.swiglu(&gate_buf, &up_buf, &mut act_buf);
            self.backend.matvec_acc_named(
                Some(&down_name),
                d_off,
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

        // Always-active Gated Shared Expert (VRAM Tier 0)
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

    /// Batched MoE FFN with Token-to-Expert Bucketing:
    /// Groups all `M` tokens by active expert ID so each expert's weights are loaded ONCE per batch
    /// instead of once per token — huge prefill acceleration on 256-expert Qwen4 MoE!
    fn forward_moe_ffn_batch(
        &self,
        l: usize,
        m: usize,
        x_flat: &[f32],
        out_flat: &mut [f32],
    ) -> Result<usize> {
        let d = self.config.hidden_size;
        let n_exp = self.config.num_experts;
        let top_k = self.config.num_experts_per_tok.min(n_exp);
        let inter = self.config.expert_intermediate_size;
        out_flat.fill(0.0);

        // 1. Batched Router GEMM across all M tokens
        let mut router_flat = vec![0.0f32; m * n_exp];
        self.project_tensor_batch(
            &format!("blk.{l}.ffn_gate_inp.weight"),
            m,
            d,
            n_exp,
            x_flat,
            &mut router_flat,
        )?;

        // 2. Bucket tokens by expert_id
        let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
        for t in 0..m {
            let selected = select_top_k_softmax(&router_flat[t * n_exp..(t + 1) * n_exp], top_k);
            for (exp_idx, weight) in selected {
                buckets[exp_idx].push((t, weight));
            }
        }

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

        let mut total_evals = 0usize;

        // 3. Evaluate each non-empty expert bucket in ONE batched GEMM sweep!
        for (exp_idx, bucket) in buckets.iter().enumerate() {
            let k = bucket.len();
            if k == 0 {
                continue;
            }
            total_evals += k;

            let mut bx = vec![0.0f32; k * d];
            for (bi, &(tok_idx, _)) in bucket.iter().enumerate() {
                bx[bi * d..(bi + 1) * d].copy_from_slice(&x_flat[tok_idx * d..(tok_idx + 1) * d]);
            }

            let mut bg = vec![0.0f32; k * inter];
            let mut bu = vec![0.0f32; k * inter];
            let mut ba = vec![0.0f32; k * inter];
            let mut bd = vec![0.0f32; k * d];

            let g_off = (exp_idx * gate_exp_stride) as u64;
            let u_off = (exp_idx * up_exp_stride) as u64;
            let d_off = (exp_idx * down_exp_stride) as u64;

            let g_slice = &gate_bytes[exp_idx * gate_exp_stride..(exp_idx + 1) * gate_exp_stride];
            let u_slice = &up_bytes[exp_idx * up_exp_stride..(exp_idx + 1) * up_exp_stride];
            let d_slice = &down_bytes[exp_idx * down_exp_stride..(exp_idx + 1) * down_exp_stride];

            self.backend.gemm_named(
                Some(&gate_name),
                g_off,
                tier_gate,
                gate_info.ggml_type,
                g_slice,
                inter,
                d,
                k,
                &bx,
                &mut bg,
            );
            self.backend.gemm_named(
                Some(&up_name),
                u_off,
                tier_gate,
                up_info.ggml_type,
                u_slice,
                inter,
                d,
                k,
                &bx,
                &mut bu,
            );
            self.backend.cpu.swiglu(&bg, &bu, &mut ba);
            self.backend.gemm_named(
                Some(&down_name),
                d_off,
                tier_down,
                down_info.ggml_type,
                d_slice,
                d,
                inter,
                k,
                &ba,
                &mut bd,
            );

            // Scatter weighted expert outputs back to their tokens
            for (bi, &(tok_idx, weight)) in bucket.iter().enumerate() {
                let dst = &mut out_flat[tok_idx * d..(tok_idx + 1) * d];
                let src = &bd[bi * d..(bi + 1) * d];
                for i in 0..d {
                    dst[i] = weight.mul_add(src[i], dst[i]);
                }
            }
        }

        // 4. Batched Gated Shared Expert across all M tokens
        let sh_gate = format!("blk.{l}.ffn_gate_shexp.weight");
        let sh_up = format!("blk.{l}.ffn_up_shexp.weight");
        let sh_down = format!("blk.{l}.ffn_down_shexp.weight");
        if self.gguf.has_tensor(&sh_gate) && self.gguf.has_tensor(&sh_up) && self.gguf.has_tensor(&sh_down) {
            let sh_inter = self.config.shared_expert_intermediate_size;
            let mut sg = vec![0.0f32; m * sh_inter];
            let mut su = vec![0.0f32; m * sh_inter];
            let mut sa = vec![0.0f32; m * sh_inter];
            let mut sh_out = vec![0.0f32; m * d];

            self.project_tensor_batch(&sh_gate, m, d, sh_inter, x_flat, &mut sg)?;
            self.project_tensor_batch(&sh_up, m, d, sh_inter, x_flat, &mut su)?;
            self.backend.cpu.swiglu(&sg, &su, &mut sa);
            self.project_tensor_batch(&sh_down, m, sh_inter, d, &sa, &mut sh_out)?;

            let sh_gw = self.read_small_f32_vec(&format!("blk.{l}.ffn_gate_inp_shexp.weight"), d);
            for t in 0..m {
                let scale = match &sh_gw {
                    Some(gw) => sigmoid(
                        self.backend
                            .cpu
                            .dot_f32_slice(gw, &x_flat[t * d..(t + 1) * d]),
                    ),
                    None => 1.0,
                };
                let dst = &mut out_flat[t * d..(t + 1) * d];
                let src = &sh_out[t * d..(t + 1) * d];
                for i in 0..d {
                    dst[i] = scale.mul_add(src[i], dst[i]);
                }
            }
        }

        Ok(total_evals)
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

    fn forward_dense_ffn_batch(
        &self,
        l: usize,
        m: usize,
        x_flat: &[f32],
        out_flat: &mut [f32],
    ) -> Result<()> {
        let d = self.config.hidden_size;
        let inter = self.config.expert_intermediate_size;
        let mut gate = vec![0.0f32; m * inter];
        let mut up = vec![0.0f32; m * inter];
        let mut act = vec![0.0f32; m * inter];

        self.project_tensor_batch(&format!("blk.{l}.ffn_gate.weight"), m, d, inter, x_flat, &mut gate)?;
        self.project_tensor_batch(&format!("blk.{l}.ffn_up.weight"), m, d, inter, x_flat, &mut up)?;
        self.backend.cpu.swiglu(&gate, &up, &mut act);
        self.project_tensor_batch(&format!("blk.{l}.ffn_down.weight"), m, inter, d, &act, out_flat)?;
        Ok(())
    }

    fn project_tensor(&self, name: &str, x: &[f32], out: &mut [f32]) -> Result<()> {
        let info = self.gguf.tensor_info(name)?;
        let bytes = self.gguf.tensor_bytes(name)?;
        let cols = x.len();
        let rows = out.len();
        let tier = self.uma_plan.tier_for(name);
        self.backend
            .matvec_named(Some(name), 0, tier, info.ggml_type, bytes, rows, cols, x, out);
        Ok(())
    }

    fn project_tensor_batch(
        &self,
        name: &str,
        batch_size: usize,
        cols: usize,
        rows: usize,
        x_flat: &[f32],
        out_flat: &mut [f32],
    ) -> Result<()> {
        let info = self.gguf.tensor_info(name)?;
        let bytes = self.gguf.tensor_bytes(name)?;
        let tier = self.uma_plan.tier_for(name);
        self.backend.gemm_named(
            Some(name),
            0,
            tier,
            info.ggml_type,
            bytes,
            rows,
            cols,
            batch_size,
            x_flat,
            out_flat,
        );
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

    fn project_first_available_batch(
        &self,
        names: &[&str],
        batch_size: usize,
        cols: usize,
        rows: usize,
        x_flat: &[f32],
        out_flat: &mut [f32],
    ) -> Result<()> {
        for &n in names {
            if self.gguf.has_tensor(n) {
                return self.project_tensor_batch(n, batch_size, cols, rows, x_flat, out_flat);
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

    fn project_optional_batch(
        &self,
        name: &str,
        batch_size: usize,
        cols: usize,
        rows: usize,
        x_flat: &[f32],
        out_flat: &mut [f32],
    ) -> bool {
        if self.gguf.has_tensor(name) {
            self.project_tensor_batch(name, batch_size, cols, rows, x_flat, out_flat)
                .is_ok()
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

#[allow(clippy::too_many_arguments)]
fn deltanet_step_in_place(
    dn_state: &mut crate::state::DeltaNetState,
    dn_heads: usize,
    dn_dim: usize,
    q: &mut [f32],
    k: &[f32],
    v: &[f32],
    z: &[f32],
    alpha_raw: &[f32],
    beta_raw: &[f32],
    conv_w: Option<&[f32]>,
    y: &mut [f32],
) {
    let inner = dn_heads * dn_dim;
    let mut k_conv = vec![0.0f32; inner];
    dn_state.step_conv1d(k, conv_w, &mut k_conv);

    for h in 0..dn_heads {
        let vbase = h * dn_dim;
        let sbase = h * dn_dim * dn_dim;

        l2_normalize(&mut q[vbase..vbase + dn_dim]);
        l2_normalize(&mut k_conv[vbase..vbase + dn_dim]);

        let alpha = sigmoid(alpha_raw[h] + 2.0);
        let beta = sigmoid(beta_raw[h]);

        for j in 0..dn_dim {
            let mut v_hat = 0.0f32;
            for i in 0..dn_dim {
                let s_ij = dn_state.state_matrix[sbase + i * dn_dim + j] * alpha;
                dn_state.state_matrix[sbase + i * dn_dim + j] = s_ij;
                v_hat = s_ij.mul_add(k_conv[vbase + i], v_hat);
            }
            let delta = beta * (v[vbase + j] - v_hat);
            let mut readout = 0.0f32;
            for i in 0..dn_dim {
                let s_new = k_conv[vbase + i].mul_add(delta, dn_state.state_matrix[sbase + i * dn_dim + j]);
                dn_state.state_matrix[sbase + i * dn_dim + j] = s_new;
                readout = s_new.mul_add(q[vbase + i], readout);
            }
            // Qwen4 numerical specification: SIGMOID output gate
            y[vbase + j] = readout * sigmoid(z[vbase + j]);
        }
    }
}

fn select_top_k_softmax(router_logits: &[f32], top_k: usize) -> Vec<(usize, f32)> {
    let max_l = router_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = router_logits
        .iter()
        .enumerate()
        .map(|(idx, &v)| (idx, (v - max_l).exp()))
        .collect();
    probs.sort_by(|a, b| b.1.total_cmp(&a.1));
    probs.truncate(top_k);
    let sum_top: f32 = probs.iter().map(|(_, p)| *p).sum::<f32>().max(1e-9);
    for (_, p) in &mut probs {
        *p /= sum_top;
    }
    probs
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

    let max_p = probs[0].1;
    if params.min_p > 0.0 {
        let thresh = max_p * params.min_p;
        probs.retain(|(_, p)| *p >= thresh);
        if probs.is_empty() {
            return adjusted[0].0 as u32;
        }
    }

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
    let mut x = if *state == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        *state
    };
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 40) as f32) / ((1u32 << 24) as f32)
}
