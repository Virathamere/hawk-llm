pub mod config;
pub mod ple;
pub mod qwen4;
pub mod state;
pub mod synthetic;

pub use config::{LayerKind, ModelArchitecture, ModelConfig};
pub use ple::PleEngine;
pub use qwen4::{sample_token, Qwen4Engine, SamplingParams, StepTelemetry};
pub use state::{DeltaNetState, InferenceState, KvCacheQuant, QsaKvCache};
pub use synthetic::generate_synthetic_qwen4_gguf;

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use hawk_backend::{BackendPreference, HybridUmaBackend, PlacementTier, UmaBudget};
    use hawk_gguf::ShardedGguf;

    use super::*;

    #[test]
    fn batched_prefill_matches_token_by_token_and_mtp_is_lossless() {
        let tmp = std::env::temp_dir().join(format!("hawk_qwen4_v2_test_{}", std::process::id()));
        let (shard1, _shard2) =
            generate_synthetic_qwen4_gguf(&tmp, "qwen4-v2").expect("generate synthetic gguf");

        let gguf = Arc::new(ShardedGguf::open(&shard1, None).expect("open 2-shard gguf"));
        assert_eq!(gguf.shards.len(), 2, "Should auto-discover PLE shard 2");

        let backend = Arc::new(
            HybridUmaBackend::initialize(BackendPreference::CpuOnly, Some(2), false)
                .expect("init backend"),
        );

        let engine = Qwen4Engine::load(
            gguf,
            backend,
            UmaBudget::default(),
            2048,
            Some(512),
            KvCacheQuant::Q8_0,
            8,
            true,
        )
        .expect("load qwen4 engine");
        assert!(engine.ple.is_active());
        assert!(engine.enable_mtp);
        assert_eq!(
            engine.uma_plan.tier_for("ple.ngram_embd.weight"),
            PlacementTier::RamMmapPle
        );

        let prompt = [1u32, 10, 11, 12, 13, 14];

        // 1. Token-by-token reference prefill
        let mut st_seq = engine.create_state();
        let mut logits_seq = Vec::new();
        for &tok in &prompt {
            logits_seq = engine.forward_token(tok, &mut st_seq, None).unwrap();
        }

        // 2. Batched prefill with MoE Expert Bucketing + 4-way AVX-512 GEMM
        let mut st_batch = engine.create_state();
        let mut tel = StepTelemetry::default();
        let logits_batch = engine
            .prefill(&prompt, &mut st_batch, Some(&mut tel))
            .expect("batched prefill");
        assert_eq!(tel.prefill_tokens, prompt.len());
        assert_eq!(st_batch.pos, prompt.len());

        // Numerical parity check: batched MoE + DeltaNet + QSA must match token-by-token!
        for (i, (&a, &b)) in logits_seq.iter().zip(logits_batch.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-3,
                "Batched vs sequential logit mismatch at idx {i}: {a} vs {b}"
            );
        }

        // 3. Lossless MTP speculative decoding check (greedy T=0.0 must emit IDENTICAL tokens!)
        let greedy = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };

        // Reference greedy sequence without MTP (4 tokens)
        let mut ref_tokens = Vec::new();
        let mut ref_logits = logits_seq;
        let mut ref_hist = prompt.to_vec();
        let mut ref_rng = 1u64;
        for _ in 0..4 {
            let t = sample_token(&ref_logits, &greedy, &ref_hist, &mut ref_rng);
            ref_tokens.push(t);
            ref_hist.push(t);
            ref_logits = engine.forward_token(t, &mut st_seq, None).unwrap();
        }

        // MTP speculative greedy sequence (4 tokens)
        let mut mtp_tokens = Vec::new();
        let mut mtp_logits = logits_batch;
        let mut mtp_hist = prompt.to_vec();
        let mut mtp_rng = 1u64;
        while mtp_tokens.len() < 4 {
            let remaining = 4 - mtp_tokens.len();
            let (emitted, next_l) = engine
                .decode_step_with_mtp(
                    &mtp_logits,
                    &mut st_batch,
                    &greedy,
                    &mtp_hist,
                    &mut mtp_rng,
                    remaining,
                    Some(&mut tel),
                )
                .unwrap();
            for t in emitted {
                mtp_tokens.push(t);
                mtp_hist.push(t);
            }
            mtp_logits = next_l;
        }

        assert_eq!(
            mtp_tokens, ref_tokens,
            "MTP speculative decoding must be 100% lossless!"
        );
        assert!(tel.mtp_draft_attempts > 0);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
