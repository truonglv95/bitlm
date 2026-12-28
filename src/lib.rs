//! BitLM v4 — Bitwise Local-learning Language Model (Scaling-Ready Edition).
//!
//! Pure-Rust, zero-dependency CPU-native language model built from first principles:
//! - Multiplication-free 1.58-bit ternary bit-plane algebra (`AND` + `POPCNT` + ARM64 NEON)
//! - O(1) Multi-Head Gated Delta-Rule 2D Matrix State `S_t`
//! - Lock-free 64-bit Frozen LSH + Homeostatic Bias (`< 1%` – `1.6%` active experts)
//! - 4-way set-associative Heavy-Hitter Protected Sparse-to-Logit Readout Bank
//! - Zero-backprop Local Predictive Coding + Zero-RAM On-the-Fly DFA
//! - Single-copy shared-memory multi-core streaming training (0 model clones!)

pub mod bitvec;
pub mod checkpoint;
pub mod dfa;
pub mod model;
pub mod parallel;
pub mod readout;
pub mod rng;
pub mod router;
pub mod sampler;
pub mod scratchpad;
pub mod state;
pub mod stream;

pub use model::{BitLm, BitLmConfig, MemoryReport, StepMetrics, ThreadContext};
pub use parallel::{evaluate_bytes_parallel, train_chunk_shared, train_epoch_parallel};
pub use sampler::{SamplingConfig, generate_bytes};
pub use stream::DiskChunkStreamer;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitvec::{TernaryVec, ternary_dot_scalar, ternary_dot_slices, update_ternary_bit};
    use crate::checkpoint::{load_checkpoint, save_checkpoint};
    use crate::rng::XorShift64;
    use crate::state::{MatrixStateWeights, MatrixThreadState, decay_shift};

    #[test]
    fn test_ternary_dot_matches_explicit_reference_and_neon() {
        let mut rng = XorShift64::new(999);
        for &d_bits in &[64usize, 256, 512, 1024] {
            let a = TernaryVec::random_balanced(d_bits, &mut rng);
            let b = TernaryVec::random_dense(d_bits, &mut rng);

            let mut expected: i32 = 0;
            for i in 0..d_bits {
                let w = i / 64;
                let bit = i % 64;
                let va = if (a.pos_words()[w] >> bit) & 1 != 0 {
                    1
                } else if (a.neg_words()[w] >> bit) & 1 != 0 {
                    -1
                } else {
                    0
                };
                let vb = if (b.pos_words()[w] >> bit) & 1 != 0 {
                    1
                } else if (b.neg_words()[w] >> bit) & 1 != 0 {
                    -1
                } else {
                    0
                };
                expected += va * vb;
            }

            let scalar = ternary_dot_scalar(a.pos_words(), a.neg_words(), b.pos_words(), b.neg_words());
            let dispatched = ternary_dot_slices(a.pos_words(), a.neg_words(), b.pos_words(), b.neg_words());
            assert_eq!(scalar, expected);
            assert_eq!(dispatched, expected);
        }
    }

    #[test]
    fn test_plasticity_hysteresis_transitions() {
        let mut pos = 0u64;
        let mut neg = 0u64;
        let mut acc = 0i8;
        let thr = 16i8;

        for _ in 0..4 {
            update_ternary_bit(&mut pos, &mut neg, 3, &mut acc, 4, thr);
        }
        assert_eq!((pos >> 3) & 1, 1);
        assert_eq!((neg >> 3) & 1, 0);
        assert_eq!(acc, 0);

        for _ in 0..4 {
            update_ternary_bit(&mut pos, &mut neg, 3, &mut acc, -4, thr);
        }
        assert_eq!((pos >> 3) & 1, 0);
        assert_eq!((neg >> 3) & 1, 0);
        assert_eq!(acc, 0);

        for _ in 0..4 {
            update_ternary_bit(&mut pos, &mut neg, 3, &mut acc, -4, thr);
        }
        assert_eq!((pos >> 3) & 1, 0);
        assert_eq!((neg >> 3) & 1, 1);
        assert_eq!(pos & neg, 0);
    }

    #[test]
    fn test_symmetric_decay_shift() {
        assert_eq!(decay_shift(100, 2), 75);
        assert_eq!(decay_shift(-100, 2), -75);
        assert_eq!(decay_shift(-1, 2), -1);
        assert_eq!(decay_shift(0, 3), 0);
        assert_eq!(decay_shift(16, 1), 8);
        assert_eq!(decay_shift(-16, 1), -8);
    }

    #[test]
    fn test_delta_rule_matrix_state() {
        let mut rng = XorShift64::new(77);
        let sw = MatrixStateWeights::new(128, 0, true, &mut rng);
        let mut st = MatrixThreadState::new(128);
        let a1 = TernaryVec::random_dense(128, &mut rng);
        let a2 = TernaryVec::random_dense(128, &mut rng);
        let mut y1 = vec![0i32; 128];
        let mut y2 = vec![0i32; 128];

        st.step_delta(&sw, &a1, &mut y1);
        st.step_delta(&sw, &a2, &mut y2);
        let energy: i64 = y2.iter().map(|&v| v.abs() as i64).sum();
        assert!(energy > 0, "Delta-Rule 2D Matrix State readout must be non-zero");

        st.reset();
        assert!(st.s_mat.iter().all(|&v| v == 0));
    }

    #[test]
    fn test_model_learns_repeating_pattern_and_checkpoint_v4_roundtrip() {
        let cfg = BitLmConfig {
            d_bits: 256,
            num_layers: 2,
            num_experts: 32,
            top_k: 2,
            flip_threshold: 24,
            flip_threshold_max: 48,
            scratchpad_slots: 1024,
            readout_scale_exp: -4,
            ..BitLmConfig::default()
        };
        let model = BitLm::new(cfg);

        let sample = b"The quick brown fox jumps over the lazy dog. ".repeat(40);
        model.set_anneal_horizon((sample.len() * 5) as u64);
        let (init_bpb, init_main_bpb, _) = model.evaluate_bytes(&sample);

        for _ in 0..5 {
            let _ = train_epoch_parallel(&model, &sample, 1);
        }

        let (final_bpb, final_main_bpb, _) = model.evaluate_bytes(&sample);
        assert!(
            final_main_bpb < 0.25 && final_main_bpb < init_main_bpb - 5.0,
            "learned model should master repeating text: init={init_main_bpb:.3}, final={final_main_bpb:.3}"
        );
        assert!(
            final_bpb < 0.25 && final_bpb < init_bpb * 0.5,
            "fused BPB should converge near zero: init={init_bpb:.3}, final={final_bpb:.3}"
        );

        let ent = model.avg_routing_entropy();
        assert!(ent > 0.65, "routing entropy too low: {ent:.3}");

        let tmp = std::env::temp_dir().join("bitlm_v4_unit_test.bitlm");
        save_checkpoint(&model, &tmp, true).expect("save failed");
        let reloaded = load_checkpoint(&tmp, false).expect("load failed");
        let (reloaded_bpb, reloaded_main_bpb, _) = reloaded.evaluate_bytes(&sample);
        let _ = std::fs::remove_file(&tmp);

        assert!((reloaded_bpb - final_bpb).abs() < 1e-6);
        assert!((reloaded_main_bpb - final_main_bpb).abs() < 1e-6);
    }

    #[test]
    fn test_single_copy_shared_memory_parallel_training() {
        let cfg = BitLmConfig {
            d_bits: 128,
            num_layers: 2,
            num_experts: 16,
            top_k: 2,
            flip_threshold: 24,
            flip_threshold_max: 48,
            scratchpad_slots: 512,
            readout_scale_exp: -5,
            ..BitLmConfig::default()
        };
        let model = BitLm::new(cfg);
        let sample = b"Once upon a time, there was a little cat named Mia.\n".repeat(400);
        model.set_anneal_horizon((sample.len() * 2) as u64);

        let (init_bpb, _, _) = evaluate_bytes_parallel(&model, &sample, 4);
        let _ = train_epoch_parallel(&model, &sample, 4);
        let (final_bpb, final_main, acc) = evaluate_bytes_parallel(&model, &sample, 4);

        assert!(
            final_bpb < 0.4 && final_bpb < init_bpb * 0.3,
            "single-copy 4-thread Hogwild training must converge: init={init_bpb:.3}, final={final_bpb:.3}, main={final_main:.3}, acc={acc:.1}%"
        );
    }
}
