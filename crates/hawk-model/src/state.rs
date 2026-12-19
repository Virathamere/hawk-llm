use half::f16;
use serde::{Deserialize, Serialize};

use crate::config::{LayerKind, ModelConfig};

/// KV cache precision for Qwen Sparse Attention (QSA) layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum KvCacheQuant {
    /// Standard FP16 KV cache (~25 KiB/tok on Qwen4-35B-A3B).
    F16,
    /// Per-head symmetric Q8_0 KV cache (~13.3 KiB/tok on Qwen4-35B-A3B — saves ~47% VRAM!).
    #[default]
    Q8_0,
}

#[derive(Clone)]
enum KvStorage {
    F16 {
        k: Vec<f16>,
        v: Vec<f16>,
    },
    Q8_0 {
        k_q: Vec<i8>,
        k_scale: Vec<f16>,
        v_q: Vec<i8>,
        v_scale: Vec<f16>,
    },
}

/// Compact FP16 or Q8_0 KV cache for a single Qwen Sparse Attention (QSA) layer.
#[derive(Clone)]
pub struct QsaKvCache {
    pub max_seq_len: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub kv_dim: usize,
    pub quant: KvCacheQuant,
    storage: KvStorage,
}

impl QsaKvCache {
    pub fn new(
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        quant: KvCacheQuant,
    ) -> Self {
        let kv_dim = num_kv_heads * head_dim;
        let cap = max_seq_len * kv_dim;
        let storage = match quant {
            KvCacheQuant::F16 => KvStorage::F16 {
                k: vec![f16::ZERO; cap],
                v: vec![f16::ZERO; cap],
            },
            KvCacheQuant::Q8_0 => {
                let scale_cap = max_seq_len * num_kv_heads;
                KvStorage::Q8_0 {
                    k_q: vec![0i8; cap],
                    k_scale: vec![f16::ZERO; scale_cap],
                    v_q: vec![0i8; cap],
                    v_scale: vec![f16::ZERO; scale_cap],
                }
            }
        };
        Self {
            max_seq_len,
            num_kv_heads,
            head_dim,
            kv_dim,
            quant,
            storage,
        }
    }

    pub fn reset(&mut self) {
        match &mut self.storage {
            KvStorage::F16 { k, v } => {
                k.fill(f16::ZERO);
                v.fill(f16::ZERO);
            }
            KvStorage::Q8_0 {
                k_q,
                k_scale,
                v_q,
                v_scale,
            } => {
                k_q.fill(0);
                k_scale.fill(f16::ZERO);
                v_q.fill(0);
                v_scale.fill(f16::ZERO);
            }
        }
    }

    pub fn write(&mut self, pos: usize, k: &[f32], v: &[f32]) {
        let slot = pos % self.max_seq_len;
        let base = slot * self.kv_dim;
        match &mut self.storage {
            KvStorage::F16 {
                k: k_buf,
                v: v_buf,
            } => {
                for i in 0..self.kv_dim {
                    k_buf[base + i] = f16::from_f32(k[i]);
                    v_buf[base + i] = f16::from_f32(v[i]);
                }
            }
            KvStorage::Q8_0 {
                k_q,
                k_scale,
                v_q,
                v_scale,
            } => {
                let hd = self.head_dim;
                for h in 0..self.num_kv_heads {
                    let h_off = h * hd;
                    let scale_idx = slot * self.num_kv_heads + h;

                    let k_amax = k[h_off..h_off + hd]
                        .iter()
                        .fold(0.0f32, |m, &x| m.max(x.abs()));
                    let kd = k_amax / 127.0;
                    let k_inv = if kd > 0.0 { 1.0 / kd } else { 0.0 };
                    k_scale[scale_idx] = f16::from_f32(kd);

                    let v_amax = v[h_off..h_off + hd]
                        .iter()
                        .fold(0.0f32, |m, &x| m.max(x.abs()));
                    let vd = v_amax / 127.0;
                    let v_inv = if vd > 0.0 { 1.0 / vd } else { 0.0 };
                    v_scale[scale_idx] = f16::from_f32(vd);

                    for i in 0..hd {
                        k_q[base + h_off + i] = (k[h_off + i] * k_inv).round().clamp(-127.0, 127.0) as i8;
                        v_q[base + h_off + i] = (v[h_off + i] * v_inv).round().clamp(-127.0, 127.0) as i8;
                    }
                }
            }
        }
    }

    #[inline]
    pub fn dot_k(&self, t: usize, kv_h: usize, q_head: &[f32]) -> f32 {
        let slot = t % self.max_seq_len;
        let hd = self.head_dim;
        let base = slot * self.kv_dim + kv_h * hd;
        match &self.storage {
            KvStorage::F16 { k, .. } => {
                let mut dot = 0.0f32;
                for i in 0..hd {
                    dot = q_head[i].mul_add(k[base + i].to_f32(), dot);
                }
                dot
            }
            KvStorage::Q8_0 { k_q, k_scale, .. } => {
                let scale = k_scale[slot * self.num_kv_heads + kv_h].to_f32();
                let mut dot = 0.0f32;
                for i in 0..hd {
                    dot = q_head[i].mul_add(k_q[base + i] as f32, dot);
                }
                dot * scale
            }
        }
    }

    #[inline]
    pub fn acc_v(&self, t: usize, kv_h: usize, weight: f32, out_head: &mut [f32]) {
        let slot = t % self.max_seq_len;
        let hd = self.head_dim;
        let base = slot * self.kv_dim + kv_h * hd;
        match &self.storage {
            KvStorage::F16 { v, .. } => {
                for i in 0..hd {
                    out_head[i] = weight.mul_add(v[base + i].to_f32(), out_head[i]);
                }
            }
            KvStorage::Q8_0 { v_q, v_scale, .. } => {
                let scaled_w = weight * v_scale[slot * self.num_kv_heads + kv_h].to_f32();
                for i in 0..hd {
                    out_head[i] = scaled_w.mul_add(v_q[base + i] as f32, out_head[i]);
                }
            }
        }
    }

    pub fn memory_bytes(&self) -> usize {
        match &self.storage {
            KvStorage::F16 { k, v } => (k.len() + v.len()) * 2,
            KvStorage::Q8_0 {
                k_q,
                k_scale,
                v_q,
                v_scale,
            } => k_q.len() + v_q.len() + (k_scale.len() + v_scale.len()) * 2,
        }
    }
}

/// Recurrent O(1)-memory state for a single Qwen4 Gated DeltaNet linear-attention layer.
#[derive(Clone)]
pub struct DeltaNetState {
    pub num_heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub inner_dim: usize,
    /// Circular causal conv1d history `[conv_kernel, inner_dim]`.
    pub conv_history: Vec<f32>,
    pub conv_pos: usize,
    /// Recurrent associative memory matrix `S[num_heads, head_dim, head_dim]`.
    pub state_matrix: Vec<f32>,
}

impl DeltaNetState {
    pub fn new(num_heads: usize, head_dim: usize, conv_kernel: usize) -> Self {
        let inner_dim = num_heads * head_dim;
        Self {
            num_heads,
            head_dim,
            conv_kernel,
            inner_dim,
            conv_history: vec![0.0; conv_kernel * inner_dim],
            conv_pos: 0,
            state_matrix: vec![0.0; num_heads * head_dim * head_dim],
        }
    }

    pub fn reset(&mut self) {
        self.conv_history.fill(0.0);
        self.conv_pos = 0;
        self.state_matrix.fill(0.0);
    }

    /// Push a new token vector into the causal depthwise conv1d ring buffer and compute filtered output.
    pub fn step_conv1d(&mut self, x: &[f32], conv_weights: Option<&[f32]>, out: &mut [f32]) {
        let k = self.conv_kernel;
        let d = self.inner_dim;
        let write_slot = self.conv_pos % k;
        self.conv_history[write_slot * d..(write_slot + 1) * d].copy_from_slice(&x[..d]);

        out[..d].fill(0.0);
        for tap in 0..k {
            let hist_slot = (self.conv_pos + k - tap) % k;
            let hist = &self.conv_history[hist_slot * d..(hist_slot + 1) * d];
            if let Some(w) = conv_weights {
                for i in 0..d {
                    let wt = w.get(i * k + tap).copied().unwrap_or(1.0 / k as f32);
                    out[i] += hist[i] * wt;
                }
            } else {
                let wt = if tap == 0 {
                    0.7
                } else {
                    0.3 / (k.saturating_sub(1).max(1) as f32)
                };
                for i in 0..d {
                    out[i] += hist[i] * wt;
                }
            }
        }
        for v in out[..d].iter_mut() {
            *v = *v / (1.0 + (-*v).exp());
        }
        self.conv_pos += 1;
    }
}

/// Complete mutable per-sequence inference state across all 40 Qwen4 layers.
/// Implements `Clone` to support Hermes Agent prefix caching and lossless MTP speculative rollback.
#[derive(Clone)]
pub struct InferenceState {
    pub pos: usize,
    pub kv_quant: KvCacheQuant,
    pub qsa_caches: Vec<Option<QsaKvCache>>,
    pub deltanet_states: Vec<Option<DeltaNetState>>,
    /// 4-stream Hyper-Connection residual state `[num_hyper_streams][hidden_size]`.
    pub hyper_streams: Vec<Vec<f32>>,
    /// Recent token IDs for PLE n-gram hashing (2-gram / 3-gram context window).
    pub recent_tokens: Vec<u32>,
    /// Per-layer dilated causal convolution state for PLE residual extension.
    pub ple_conv_state: Vec<Vec<f32>>,
}

impl InferenceState {
    pub fn new(cfg: &ModelConfig, kv_quant: KvCacheQuant) -> Self {
        let mut qsa_caches = Vec::with_capacity(cfg.num_layers);
        let mut deltanet_states = Vec::with_capacity(cfg.num_layers);

        for l in 0..cfg.num_layers {
            match cfg.layer_kind(l) {
                LayerKind::QwenSparseAttention => {
                    qsa_caches.push(Some(QsaKvCache::new(
                        cfg.runtime_context_length,
                        cfg.num_kv_heads,
                        cfg.head_dim,
                        kv_quant,
                    )));
                    deltanet_states.push(None);
                }
                LayerKind::GatedDeltaNet => {
                    qsa_caches.push(None);
                    deltanet_states.push(Some(DeltaNetState::new(
                        cfg.deltanet_num_heads,
                        cfg.deltanet_head_dim,
                        cfg.deltanet_conv_kernel,
                    )));
                }
            }
        }

        let hyper_streams = (0..cfg.num_hyper_streams)
            .map(|_| vec![0.0f32; cfg.hidden_size])
            .collect();
        let ple_conv_state = (0..cfg.num_layers)
            .map(|_| vec![0.0f32; cfg.hidden_size])
            .collect();

        Self {
            pos: 0,
            kv_quant,
            qsa_caches,
            deltanet_states,
            hyper_streams,
            recent_tokens: Vec::with_capacity(8),
            ple_conv_state,
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        for c in self.qsa_caches.iter_mut().flatten() {
            c.reset();
        }
        for s in self.deltanet_states.iter_mut().flatten() {
            s.reset();
        }
        for stream in &mut self.hyper_streams {
            stream.fill(0.0);
        }
        self.recent_tokens.clear();
        for p in &mut self.ple_conv_state {
            p.fill(0.0);
        }
    }

    pub fn memory_bytes(&self) -> usize {
        let kv: usize = self
            .qsa_caches
            .iter()
            .flatten()
            .map(QsaKvCache::memory_bytes)
            .sum();
        let dn: usize = self
            .deltanet_states
            .iter()
            .flatten()
            .map(|s| (s.conv_history.len() + s.state_matrix.len()) * 4)
            .sum();
        let hc: usize = self.hyper_streams.iter().map(|s| s.len() * 4).sum();
        kv + dn + hc
    }
}
