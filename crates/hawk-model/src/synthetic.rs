use std::path::{Path, PathBuf};

use anyhow::Result;

use hawk_gguf::{quantize_f32_to_q4_k, quantize_f32_to_q8_0, GgmlType, GgufWriter, MetadataValue};

/// Generate a valid, spec-compliant 2-shard synthetic Qwen4 MoE (`qwen4exp`) GGUF checkpoint:
/// - Shard 1 (`<prefix>-00001-of-00002.gguf`): 4 layers (3 × Gated DeltaNet + 1 × QSA),
///   4-stream Hyper-Connections, 8 routed MoE experts (Top-2) quantized in Q4_K + Shared Expert,
///   MTP drafter head, and embedded BPE vocabulary.
/// - Shard 2 (`<prefix>-00002-of-00002.gguf`): Per-Layer N-gram Embedding (PLE / Engram) table in Q8_0.
///
/// Used for end-to-end automated testing, CI verification, and local CPU/Vulkan smoke benchmarking
/// without requiring a 35 GiB model download.
pub fn generate_synthetic_qwen4_gguf(dir: &Path, prefix: &str) -> Result<(PathBuf, PathBuf)> {
    std::fs::create_dir_all(dir)?;
    let shard1_path = dir.join(format!("{prefix}-00001-of-00002.gguf"));
    let shard2_path = dir.join(format!("{prefix}-00002-of-00002.gguf"));

    let hidden = 256usize; // divisible by 256 for Q4_K super-blocks!
    let num_layers = 4usize; // 3 Gated DeltaNet + 1 QSA
    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 64usize;
    let num_experts = 8usize;
    let top_k = 2usize;
    let inter = 256usize;
    let hc_streams = 4usize;
    let ple_rows = 512usize;

    // Build a clean ASCII + Qwen4/Hermes special token vocabulary
    let mut tokens: Vec<String> = vec![
        "<|endoftext|>".into(),
        "<|im_start|>".into(),
        "<|im_end|>".into(),
        "<think>".into(),
        "</think>".into(),
        "<tool_call>".into(),
        "</tool_call>".into(),
        "<tool_response>".into(),
        "</tool_response>".into(),
    ];
    for b in 32u8..127u8 {
        tokens.push((b as char).to_string());
    }
    for word in [
        "system", "user", "assistant", "Hello", "Hawk", "LLM", "Qwen4", "MoE", "Hermes", "Radeon",
        "780M", "Ryzen", "H255", "Vulkan", "AVX512", "name", "arguments", "get_weather", "Paris",
        "ok", " ", "\n",
    ] {
        tokens.push(word.into());
    }
    let vocab_size = tokens.len();

    let mut w1 = GgufWriter::new();
    w1.add_metadata("general.architecture", MetadataValue::String("qwen4exp".into()))
        .add_metadata("general.name", MetadataValue::String("Qwen4-Synthetic-Test-A2E".into()))
        .add_metadata("qwen4exp.embedding_length", MetadataValue::U32(hidden as u32))
        .add_metadata("qwen4exp.block_count", MetadataValue::U32(num_layers as u32))
        .add_metadata("qwen4exp.attention.head_count", MetadataValue::U32(num_heads as u32))
        .add_metadata("qwen4exp.attention.head_count_kv", MetadataValue::U32(num_kv_heads as u32))
        .add_metadata("qwen4exp.attention.key_length", MetadataValue::U32(head_dim as u32))
        .add_metadata("qwen4exp.full_attention_interval", MetadataValue::U32(4))
        .add_metadata("qwen4exp.hyper_connection_streams", MetadataValue::U32(hc_streams as u32))
        .add_metadata("qwen4exp.expert_count", MetadataValue::U32(num_experts as u32))
        .add_metadata("qwen4exp.expert_used_count", MetadataValue::U32(top_k as u32))
        .add_metadata("qwen4exp.expert_feed_forward_length", MetadataValue::U32(inter as u32))
        .add_metadata("qwen4exp.expert_shared_feed_forward_length", MetadataValue::U32(inter as u32))
        .add_metadata("qwen4exp.ssm.head_count", MetadataValue::U32(num_heads as u32))
        .add_metadata("qwen4exp.ssm.state_size", MetadataValue::U32(head_dim as u32))
        .add_metadata("qwen4exp.ssm.conv_kernel", MetadataValue::U32(4))
        .add_metadata("qwen4exp.context_length", MetadataValue::U32(65_536))
        .add_metadata("qwen4exp.rope.freq_base", MetadataValue::F32(1_000_000.0))
        .add_metadata("qwen4exp.attention.layer_norm_rms_epsilon", MetadataValue::F32(1e-6))
        .add_metadata("tokenizer.ggml.model", MetadataValue::String("gpt2".into()))
        .add_metadata("tokenizer.ggml.bos_token_id", MetadataValue::U32(1))
        .add_metadata("tokenizer.ggml.eos_token_id", MetadataValue::U32(2))
        .add_metadata(
            "tokenizer.ggml.tokens",
            MetadataValue::Array(tokens.into_iter().map(MetadataValue::String).collect()),
        );

    let mut seed = 0x1234_5678_9ABC_DEF0u64;

    // Embeddings & LM head (Q8_0)
    let emb_f32 = det_matrix(vocab_size * hidden, 0.08, &mut seed);
    w1.add_tensor(
        "token_embd.weight",
        vec![hidden as u64, vocab_size as u64],
        GgmlType::Q8_0,
        quantize_f32_to_q8_0(&emb_f32),
    );
    let out_f32 = det_matrix(vocab_size * hidden, 0.08, &mut seed);
    w1.add_tensor(
        "output.weight",
        vec![hidden as u64, vocab_size as u64],
        GgmlType::Q8_0,
        quantize_f32_to_q8_0(&out_f32),
    );
    w1.add_tensor(
        "output_norm.weight",
        vec![hidden as u64],
        GgmlType::F32,
        f32_to_bytes(&vec![1.0f32; hidden]),
    );

    for l in 0..num_layers {
        // Norms & Hyper-Connections kept at full F32 precision (critical for Qwen4 stability!)
        w1.add_tensor(
            format!("blk.{l}.attn_norm.weight"),
            vec![hidden as u64],
            GgmlType::F32,
            f32_to_bytes(&vec![1.0f32; hidden]),
        );
        w1.add_tensor(
            format!("blk.{l}.ffn_norm.weight"),
            vec![hidden as u64],
            GgmlType::F32,
            f32_to_bytes(&vec![1.0f32; hidden]),
        );
        for stage in ["attn", "ffn"] {
            w1.add_tensor(
                format!("blk.{l}.hc_{stage}_in.weight"),
                vec![hc_streams as u64],
                GgmlType::F32,
                f32_to_bytes(&vec![1.0 / hc_streams as f32; hc_streams]),
            );
            w1.add_tensor(
                format!("blk.{l}.hc_{stage}_out.weight"),
                vec![hc_streams as u64],
                GgmlType::F32,
                f32_to_bytes(&vec![1.0 / hc_streams as f32; hc_streams]),
            );
            // Identity-biased 4x4 residual mixer
            let mut mix = vec![0.02f32; hc_streams * hc_streams];
            for i in 0..hc_streams {
                mix[i * hc_streams + i] = 0.94;
            }
            w1.add_tensor(
                format!("blk.{l}.hc_{stage}_mix.weight"),
                vec![hc_streams as u64, hc_streams as u64],
                GgmlType::F32,
                f32_to_bytes(&mix),
            );
        }

        if (l + 1) % 4 == 0 {
            // QSA Attention layer (Q8_0)
            let kv_dim = num_kv_heads * head_dim;
            w1.add_tensor(
                format!("blk.{l}.attn_q.weight"),
                vec![hidden as u64, hidden as u64],
                GgmlType::Q8_0,
                quantize_f32_to_q8_0(&det_matrix(hidden * hidden, 0.05, &mut seed)),
            );
            w1.add_tensor(
                format!("blk.{l}.attn_k.weight"),
                vec![hidden as u64, kv_dim as u64],
                GgmlType::Q8_0,
                quantize_f32_to_q8_0(&det_matrix(kv_dim * hidden, 0.05, &mut seed)),
            );
            w1.add_tensor(
                format!("blk.{l}.attn_v.weight"),
                vec![hidden as u64, kv_dim as u64],
                GgmlType::Q8_0,
                quantize_f32_to_q8_0(&det_matrix(kv_dim * hidden, 0.05, &mut seed)),
            );
            w1.add_tensor(
                format!("blk.{l}.attn_output.weight"),
                vec![hidden as u64, hidden as u64],
                GgmlType::Q8_0,
                quantize_f32_to_q8_0(&det_matrix(hidden * hidden, 0.05, &mut seed)),
            );
            w1.add_tensor(
                format!("blk.{l}.attn_q_norm.weight"),
                vec![head_dim as u64],
                GgmlType::F32,
                f32_to_bytes(&vec![1.0f32; head_dim]),
            );
            w1.add_tensor(
                format!("blk.{l}.attn_k_norm.weight"),
                vec![head_dim as u64],
                GgmlType::F32,
                f32_to_bytes(&vec![1.0f32; head_dim]),
            );
        } else {
            // Gated DeltaNet layer (Q8_0 projections + F32 alpha/beta/conv1d)
            for suffix in ["ssm_q", "ssm_k", "ssm_v", "ssm_z", "ssm_out"] {
                w1.add_tensor(
                    format!("blk.{l}.{suffix}.weight"),
                    vec![hidden as u64, hidden as u64],
                    GgmlType::Q8_0,
                    quantize_f32_to_q8_0(&det_matrix(hidden * hidden, 0.05, &mut seed)),
                );
            }
            for suffix in ["ssm_alpha", "ssm_beta"] {
                w1.add_tensor(
                    format!("blk.{l}.{suffix}.weight"),
                    vec![hidden as u64, num_heads as u64],
                    GgmlType::F32,
                    f32_to_bytes(&det_matrix(num_heads * hidden, 0.02, &mut seed)),
                );
            }
            w1.add_tensor(
                format!("blk.{l}.ssm_conv1d.weight"),
                vec![4u64, hidden as u64],
                GgmlType::F32,
                f32_to_bytes(&vec![0.25f32; 4 * hidden]),
            );
        }

        // MoE Router (F32) + 8 Routed Experts (Q4_K!) + Shared Expert (Q8_0)
        w1.add_tensor(
            format!("blk.{l}.ffn_gate_inp.weight"),
            vec![hidden as u64, num_experts as u64],
            GgmlType::F32,
            f32_to_bytes(&det_matrix(num_experts * hidden, 0.05, &mut seed)),
        );
        w1.add_tensor(
            format!("blk.{l}.ffn_gate_exps.weight"),
            vec![hidden as u64, inter as u64, num_experts as u64],
            GgmlType::Q4K,
            quantize_f32_to_q4_k(&det_matrix(num_experts * inter * hidden, 0.05, &mut seed)),
        );
        w1.add_tensor(
            format!("blk.{l}.ffn_up_exps.weight"),
            vec![hidden as u64, inter as u64, num_experts as u64],
            GgmlType::Q4K,
            quantize_f32_to_q4_k(&det_matrix(num_experts * inter * hidden, 0.05, &mut seed)),
        );
        w1.add_tensor(
            format!("blk.{l}.ffn_down_exps.weight"),
            vec![inter as u64, hidden as u64, num_experts as u64],
            GgmlType::Q4K,
            quantize_f32_to_q4_k(&det_matrix(num_experts * hidden * inter, 0.05, &mut seed)),
        );

        // Shared expert
        w1.add_tensor(
            format!("blk.{l}.ffn_gate_shexp.weight"),
            vec![hidden as u64, inter as u64],
            GgmlType::Q8_0,
            quantize_f32_to_q8_0(&det_matrix(inter * hidden, 0.04, &mut seed)),
        );
        w1.add_tensor(
            format!("blk.{l}.ffn_up_shexp.weight"),
            vec![hidden as u64, inter as u64],
            GgmlType::Q8_0,
            quantize_f32_to_q8_0(&det_matrix(inter * hidden, 0.04, &mut seed)),
        );
        w1.add_tensor(
            format!("blk.{l}.ffn_down_shexp.weight"),
            vec![inter as u64, hidden as u64],
            GgmlType::Q8_0,
            quantize_f32_to_q8_0(&det_matrix(hidden * inter, 0.04, &mut seed)),
        );
        w1.add_tensor(
            format!("blk.{l}.ffn_gate_inp_shexp.weight"),
            vec![hidden as u64],
            GgmlType::F32,
            f32_to_bytes(&det_matrix(hidden, 0.03, &mut seed)),
        );
    }

    // MTP Drafter projector (takes 4*hidden + hidden = 5*hidden -> hidden)
    let mtp_in = (hc_streams + 1) * hidden;
    w1.add_tensor(
        "mtp.fc.weight",
        vec![mtp_in as u64, hidden as u64],
        GgmlType::Q8_0,
        quantize_f32_to_q8_0(&det_matrix(hidden * mtp_in, 0.04, &mut seed)),
    );
    w1.write_to_path(&shard1_path)?;

    // Shard 2: Dedicated PLE N-gram Embedding table (RAM mmap only!)
    let mut w2 = GgufWriter::new();
    w2.add_metadata("general.architecture", MetadataValue::String("qwen4exp".into()))
        .add_metadata("split.no", MetadataValue::U32(1))
        .add_metadata("split.count", MetadataValue::U32(2));
    w2.add_tensor(
        "ple.ngram_embd.weight",
        vec![hidden as u64, ple_rows as u64],
        GgmlType::Q8_0,
        quantize_f32_to_q8_0(&det_matrix(ple_rows * hidden, 0.02, &mut seed)),
    );
    w2.write_to_path(&shard2_path)?;

    Ok((shard1_path, shard2_path))
}

fn det_matrix(len: usize, scale: f32, seed: &mut u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let mut x = *seed;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *seed = x;
        let u = ((x >> 40) as f32) / ((1u32 << 24) as f32); // [0, 1)
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn f32_to_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}
