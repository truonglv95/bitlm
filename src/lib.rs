//! BitLM — Bitwise Local-learning Language Model.
//!
//! A pure-Rust, zero-dependency CPU-native language model built from first principles:
//! - Multiplication-free 1.58-bit ternary bit-plane algebra (`AND` + `POPCNT`)
//! - O(1) multi-timescale shift-only linear recurrence
//! - Hash-routed extreme sparsity (Frozen LSH + Homeostatic load balancing)
//! - Zero-backprop Local Predictive Plasticity (`i8` accumulators) + Zero-RAM on-the-fly DFA
//! - Surprise-Gated Dual Memory Scratchpad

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

pub use model::{BitLm, BitLmConfig, MemoryReport, StepMetrics};
pub use parallel::{evaluate_bytes_parallel, train_epoch_parallel};
pub use sampler::{SamplingConfig, generate_bytes};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitvec::{TernaryVec, ternary_dot_scalar, ternary_dot_slices, update_ternary_bit};
    use crate::checkpoint::{load_checkpoint, save_checkpoint};
    use crate::rng::XorShift64;
    use crate::state::decay_shift;

    #[test]
    fn test_ternary_dot_matches_explicit_reference_and_neon() {
        let mut rng = XorShift64::new(999);
        for &d_bits in &[64usize, 256, 512, 1024] {
            let a = TernaryVec::random_balanced(d_bits, &mut rng);
            let b = TernaryVec::random_dense(d_bits, &mut rng);

            // Brute-force reference in {-1, 0, +1}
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
            assert_eq!(scalar, expected, "scalar mismatch for d_bits={d_bits}");
            assert_eq!(dispatched, expected, "SIMD/dispatched mismatch for d_bits={d_bits}");
        }
    }

    #[test]
    fn test_plasticity_hysteresis_transitions() {
        let mut pos = 0u64;
        let mut neg = 0u64;
        let mut acc = 0i8;
        let thr = 16i8;

        // 0 -> +1 after reaching +16
        for _ in 0..4 {
            update_ternary_bit(&mut pos, &mut neg, 3, &mut acc, 4, thr);
        }
        assert_eq!((pos >> 3) & 1, 1);
        assert_eq!((neg >> 3) & 1, 0);
        assert_eq!(acc, 0, "accumulator must reset to 0 after flip for hysteresis");

        // +1 -> 0 after reaching -16
        for _ in 0..4 {
            update_ternary_bit(&mut pos, &mut neg, 3, &mut acc, -4, thr);
        }
        assert_eq!((pos >> 3) & 1, 0);
        assert_eq!((neg >> 3) & 1, 0);
        assert_eq!(acc, 0);

        // 0 -> -1 after reaching -16
        for _ in 0..4 {
            update_ternary_bit(&mut pos, &mut neg, 3, &mut acc, -4, thr);
        }
        assert_eq!((pos >> 3) & 1, 0);
        assert_eq!((neg >> 3) & 1, 1);
        assert_eq!(pos & neg, 0, "disjoint invariant must always hold");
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
    fn test_matrix_recurrence_associative_read_write() {
        use crate::state::MatrixRecurrenceState;
        let mut rng = XorShift64::new(77);
        let mut st = MatrixRecurrenceState::new(128, 0, true, &mut rng);
        let a1 = TernaryVec::random_dense(128, &mut rng);
        let a2 = TernaryVec::random_dense(128, &mut rng);
        let mut y1 = vec![0i32; 128];
        let mut y2 = vec![0i32; 128];

        // After stepping with distinct inputs, matrix state S_t should hold non-zero associative readout
        st.step(&a1, &mut y1);
        st.step(&a2, &mut y2);
        let energy: i64 = y2.iter().map(|&v| v.abs() as i64).sum();
        assert!(energy > 0, "2D Matrix State readout must be non-zero");

        st.reset();
        assert!(st.s_mat.iter().all(|&v| v == 0), "reset must zero S_t cleanly");
    }

    #[test]
    fn test_model_learns_repeating_pattern_and_checkpoint_roundtrip() {
        let cfg = BitLmConfig {
            d_bits: 256,
            num_layers: 2,
            num_experts: 32,
            top_k: 2,
            flip_threshold: 24,
            flip_threshold_max: 48,
            scratchpad_slots: 1024,
            readout_size_shift: 4, // compact for fast unit test
            ..BitLmConfig::default()
        };
        let mut model = BitLm::new(cfg);

        let sample = b"The quick brown fox jumps over the lazy dog. ".repeat(40);
        model.set_anneal_horizon((sample.len() * 5) as u64);
        let (init_bpb, init_main_bpb, _) = model.evaluate_bytes(&sample);

        // Train 5 quick passes
        for _ in 0..5 {
            model.reset_state();
            for i in 0..sample.len() - 1 {
                model.train_step(sample[i], sample[i + 1]);
            }
        }

        let (final_bpb, final_main_bpb, _) = model.evaluate_bytes(&sample);
        assert!(
            final_main_bpb < 0.25 && final_main_bpb < init_main_bpb - 5.0,
            "learned model (with Sparse-to-Logit) should master repeating text: init={init_main_bpb:.3}, final={final_main_bpb:.3}"
        );
        assert!(
            final_bpb < 0.25 && final_bpb < init_bpb * 0.5,
            "fused BPB should converge near zero: init={init_bpb:.3}, final={final_bpb:.3}"
        );

        // Verify routing health (no collapse)
        let ent = model.avg_routing_entropy();
        assert!(ent > 0.65, "routing entropy too low (collapse risk): {ent:.3}");

        // Verify bit-exact checkpoint roundtrip
        let tmp = std::env::temp_dir().join("bitlm_unit_test.bitlm");
        save_checkpoint(&model, &tmp, true).expect("save failed");
        let mut reloaded = load_checkpoint(&tmp, false).expect("load failed");
        let (reloaded_bpb, reloaded_main_bpb, _) = reloaded.evaluate_bytes(&sample);
        let _ = std::fs::remove_file(&tmp);

        assert!((reloaded_bpb - final_bpb).abs() < 1e-6);
        assert!((reloaded_main_bpb - final_main_bpb).abs() < 1e-6);
    }

    #[test]
    fn test_parallel_train_and_eval_convergence() {
        let cfg = BitLmConfig {
            d_bits: 128,
            num_layers: 2,
            num_experts: 16,
            top_k: 2,
            flip_threshold: 24,
            flip_threshold_max: 48,
            scratchpad_slots: 512,
            readout_size_shift: 5,
            ..BitLmConfig::default()
        };
        let mut model = BitLm::new(cfg);
        let sample = b"Once upon a time, there was a little cat named Mia.\n".repeat(400);
        model.set_anneal_horizon((sample.len() * 2) as u64);

        let (init_bpb, _, _) = evaluate_bytes_parallel(&model, &sample, 2);
        let _ = train_epoch_parallel(&mut model, &sample, 2, 10_000);
        let (final_bpb, final_main, acc) = evaluate_bytes_parallel(&model, &sample, 2);

        assert!(
            final_bpb < 0.5 && final_bpb < init_bpb * 0.3,
            "parallel training must converge cleanly: init={init_bpb:.3}, final={final_bpb:.3}, main={final_main:.3}, acc={acc:.1}%"
        );
    }
}
