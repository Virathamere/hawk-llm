pub mod config;
pub mod ple;
pub mod qwen4;
pub mod state;
pub mod synthetic;

pub use config::{LayerKind, ModelArchitecture, ModelConfig};
pub use ple::PleEngine;
pub use qwen4::{sample_token, Qwen4Engine, SamplingParams, StepTelemetry};
pub use state::{DeltaNetState, InferenceState, QsaKvCache};
pub use synthetic::generate_synthetic_qwen4_gguf;

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use hawk_backend::{BackendPreference, HybridUmaBackend, PlacementTier, UmaBudget};
    use hawk_gguf::ShardedGguf;

    use super::*;

    #[test]
    fn end_to_end_synthetic_qwen4_two_shard_inference_and_mtp() {
        let tmp = std::env::temp_dir().join(format!("hawk_qwen4_test_{}", std::process::id()));
        let (shard1, _shard2) =
            generate_synthetic_qwen4_gguf(&tmp, "qwen4-synth").expect("generate synthetic gguf");

        // Open shard 1 -> auto-discovers shard 2 (PLE n-gram table)!
        let gguf = Arc::new(ShardedGguf::open(&shard1, None).expect("open 2-shard gguf"));
        assert_eq!(gguf.shards.len(), 2, "Should auto-discover PLE shard 2");
        assert!(gguf.is_qwen4());

        let backend = Arc::new(
            HybridUmaBackend::initialize(BackendPreference::CpuOnly, Some(2), false)
                .expect("init backend"),
        );

        let engine = Qwen4Engine::load(gguf, backend, UmaBudget::default(), 2048, Some(512))
            .expect("load qwen4 engine");
        assert!(engine.ple.is_active());
        assert_eq!(
            engine.uma_plan.tier_for("ple.ngram_embd.weight"),
            PlacementTier::RamMmapPle
        );

        let mut state = engine.create_state();
        let mut tel = StepTelemetry::default();
        let logits = engine
            .prefill(&[1, 10, 11, 12], &mut state, Some(&mut tel))
            .expect("prefill");
        assert_eq!(logits.len(), engine.config.vocab_size);
        assert!(logits.iter().all(|v| v.is_finite()), "All logits must be finite");
        assert_eq!(tel.prefill_tokens, 4);

        let mut rng = 12345u64;
        let next_tok = sample_token(&logits, &SamplingParams::default(), &[1, 10, 11, 12], &mut rng);
        let logits2 = engine
            .forward_token(next_tok, &mut state, Some(&mut tel))
            .expect("decode step");
        assert!(logits2.iter().all(|v| v.is_finite()));
        assert_eq!(tel.ple_lookups, 4); // 4 layers * 1 token
        assert_eq!(tel.routed_experts_invoked, 8); // 4 layers * top-2

        // Verify MTP speculative draft reads 4-stream hyper-connections cleanly
        let draft = engine
            .draft_mtp_token(&state, next_tok)
            .expect("mtp draft");
        assert!(draft.is_some());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
