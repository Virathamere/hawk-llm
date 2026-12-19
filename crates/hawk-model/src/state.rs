use half::f16;

use crate::config::{LayerKind, ModelConfig};

/// Compact FP16 KV cache for a single Qwen Sparse Attention (QSA) layer.
pub struct QsaKvCache {
    pub max_seq_len: usize,
    pub kv_dim: usize,
    pub k_cache: Vec<f16>,
    pub v_cache: Vec<f16>,
}

impl QsaKvCache {
    pub fn new(max_seq_len: usize, num_kv_heads: usize, head_dim: usize) -> Self {
        let kv_dim = num_kv_heads * head_dim;
        let cap = max_seq_len * kv_dim;
        Self {
            max_seq_len,
            kv_dim,
            k_cache: vec![f16::ZERO; cap],
            v_cache: vec![f16::ZERO; cap],
        }
    }

    pub fn reset(&mut self) {
        self.k_cache.fill(f16::ZERO);
        self.v_cache.fill(f16::ZERO);
    }

    pub fn write(&mut self, pos: usize, k: &[f32], v: &[f32]) {
        let slot = pos % self.max_seq_len;
        let base = slot * self.kv_dim;
        for i in 0..self.kv_dim {
            self.k_cache[base + i] = f16::from_f32(k[i]);
            self.v_cache[base + i] = f16::from_f32(v[i]);
        }
    }
}

/// Recurrent O(1)-memory state for a single Qwen4 Gated DeltaNet linear-attention layer.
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
                // Depthwise conv weight layout: [d, k] or [k, d]
                for i in 0..d {
                    let wt = w.get(i * k + tap).copied().unwrap_or(1.0 / k as f32);
                    out[i] += hist[i] * wt;
                }
            } else {
                // Default causal exponentially weighted tap if conv weight tensor is absent
                let wt = if tap == 0 { 0.7 } else { 0.3 / (k.saturating_sub(1).max(1) as f32) };
                for i in 0..d {
                    out[i] += hist[i] * wt;
                }
            }
        }
        // SiLU activation after depthwise causal conv1d
        for v in out[..d].iter_mut() {
            *v = *v / (1.0 + (-*v).exp());
        }
        self.conv_pos += 1;
    }
}

/// Complete mutable per-sequence inference state across all 40 Qwen4 layers.
pub struct InferenceState {
    pub pos: usize,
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
    pub fn new(cfg: &ModelConfig) -> Self {
        let mut qsa_caches = Vec::with_capacity(cfg.num_layers);
        let mut deltanet_states = Vec::with_capacity(cfg.num_layers);

        for l in 0..cfg.num_layers {
            match cfg.layer_kind(l) {
                LayerKind::QwenSparseAttention => {
                    qsa_caches.push(Some(QsaKvCache::new(
                        cfg.runtime_context_length,
                        cfg.num_kv_heads,
                        cfg.head_dim,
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
            .map(|c| (c.k_cache.len() + c.v_cache.len()) * 2)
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
