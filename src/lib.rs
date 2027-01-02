//! BitLM v5 — Bitwise Local-learning Language Model (Unified Byte-Level & BPE-4K Edition).

pub mod bitnet;
pub mod bitnet_cuda;
pub mod bitnet_gpu;
pub mod bitvec;
pub mod bpe;
pub mod checkpoint;
pub mod dfa;
pub mod model;
pub mod parallel;
pub mod readout;
pub mod rng;
pub mod router;
pub mod sampler;
pub mod scratchpad;
pub mod serve;
pub mod state;
pub mod stream;
pub mod zero;
pub mod zero_brain;
pub mod zero_causal;
pub mod zero_depth;
pub mod zero_gen;
pub mod zero_step1;
pub mod zero_v2;
pub mod zero_v4;
pub mod zero_wht_bp;
pub mod zero_wht_bp_lm;
pub mod zero_wht_butterfly;
pub mod zero_wht_cuda;
pub mod zero_wht_deltanet;
pub mod zero_wht_gpu;
pub mod zero_wht_l1_attn;
pub mod zero_wht_lm;
pub mod zero_wht_lut;
pub mod zero_wht_reader;
pub mod zero_wht_scale;
pub mod zero_wht_unified;
pub mod zero_wht_v2;
pub mod zero_world;

pub use bitnet::{BitNetConfig, BitNetV7};
pub use bpe::BpeTokenizer;
pub use model::{BitLm, BitLmConfig, MemoryReport, StepMetrics, ThreadContext};
pub use parallel::{evaluate_bytes_parallel, train_chunk_shared, train_epoch_parallel};
pub use sampler::{SamplingConfig, chat_turn_stream, generate_bytes, generate_text};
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
        assert!(energy > 0);
        st.reset();
        assert!(st.s_mat.iter().all(|&v| v == 0));
    }

    #[test]
    fn test_bpe_lossless_roundtrip_english_and_vietnamese() {
        let corpus = "Once upon a time, there was a little girl named Lily. \
                      Việt Nam là một quốc gia tại Đông Nam Á với lịch sử lâu đời. "
            .repeat(80);
        let bpe = BpeTokenizer::train(corpus.as_bytes(), 512);
        assert!(bpe.vocab_size > 256 && bpe.vocab_size <= 512);

        let test_str = "Once upon a time, Lily visited Việt Nam! 2026 <|endoftext|>\n";
        let tokens = bpe.encode(test_str.as_bytes());
        let decoded = bpe.decode(&tokens);
        assert_eq!(decoded, test_str.as_bytes(), "BPE encode/decode must be 100% lossless");

        let in_dist = "Once upon a time, there was a little girl named Lily. Việt Nam là một quốc gia tại Đông Nam Á.";
        let in_toks = bpe.encode(in_dist.as_bytes());
        assert_eq!(bpe.decode(&in_toks), in_dist.as_bytes());
        assert!(
            in_toks.len() * 3 < in_dist.len(),
            "BPE should compress >3x on in-distribution English + Vietnamese: {} bytes -> {} toks",
            in_dist.len(),
            in_toks.len()
        );
    }

    #[test]
    fn test_bpe_model_learns_and_checkpoint_v5_roundtrip() {
        let sample = b"Once upon a time, there was a little girl named Lily. She loved to play!\n"
            .repeat(120);
        let bpe = BpeTokenizer::train(&sample, 384);
        let cfg = BitLmConfig {
            vocab_size: bpe.vocab_size,
            d_bits: 128,
            num_layers: 2,
            num_experts: 16,
            top_k: 2,
            flip_threshold: 24,
            flip_threshold_max: 48,
            scratchpad_slots: 512,
            surprise_threshold_bits: 3.5,
            readout_scale_exp: -5,
            ..BitLmConfig::default()
        };
        let model = BitLm::with_tokenizer(cfg, bpe);
        model.set_anneal_horizon(10_000);

        let (init_bpb, _, _, _) = evaluate_bytes_parallel(&model, &sample, 2);
        for _ in 0..3 {
            let _ = train_epoch_parallel(&model, &sample, 2);
        }
        let (final_bpb, final_main, _) = model.evaluate_bytes(&sample);
        assert!(
            final_bpb < 0.25 && final_bpb < init_bpb * 0.2,
            "BPE BitLM v5 must converge cleanly: init={init_bpb:.3}, final={final_bpb:.3}, main={final_main:.3}"
        );

        let tmp = std::env::temp_dir().join("bitlm_v5_bpe_test.bitlm");
        save_checkpoint(&model, &tmp, true).expect("save v5 failed");
        let reloaded = load_checkpoint(&tmp, false).expect("load v5 failed");
        let (reloaded_bpb, reloaded_main, _) = reloaded.evaluate_bytes(&sample);
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(reloaded.tokenizer.vocab_size, model.tokenizer.vocab_size);
        assert!((reloaded_bpb - final_bpb).abs() < 1e-6);
        assert!((reloaded_main - final_main).abs() < 1e-6);
    }

    #[test]
    fn test_wide_bucket_preserves_rare_continuations() {
        use crate::readout::{ReadoutThreadState, SparseLogitBank};
        let bank = SparseLogitBank::new(-4, 256);
        let mut st = ReadoutThreadState::new();
        let mut logits = vec![0.0f32; 256];
        let mut probs = vec![0.0f32; 256];

        // Teach a rare continuation: 10 -> 42 (repeated 4 times)
        for _ in 0..4 {
            logits.fill(0.0);
            bank.forward_add(&mut st, 10, 0, &mut logits);
            let _ = BitLm::softmax_slice(&logits, &mut probs);
            bank.update_local(&st, &probs, 42);
        }

        // Now bombard the same context `10` with a frequent continuation `10 -> 99` 3,000 times.
        // Without blind `cur_w >> 11` decay, rare token `42` must retain a positive logit weight!
        for _ in 0..3_000 {
            logits.fill(0.0);
            bank.forward_add(&mut st, 10, 0, &mut logits);
            let _ = BitLm::softmax_slice(&logits, &mut probs);
            bank.update_local(&st, &probs, 99);
        }

        logits.fill(0.0);
        bank.forward_add(&mut st, 10, 0, &mut logits);
        assert!(
            logits[42] > 0.05,
            "rare valid continuation should be preserved after frequent visits: logit[42]={:.4}",
            logits[42]
        );
        assert!(logits[99] > logits[42], "frequent token must still outrank rare token");
    }

    #[test]
    fn test_chat_turn_stream_online_learning() {
        let bpe = BpeTokenizer::byte_level();
        let cfg = BitLmConfig {
            vocab_size: 256,
            d_bits: 128,
            num_layers: 2,
            num_experts: 16,
            top_k: 2,
            flip_threshold: 20,
            flip_threshold_max: 40,
            scratchpad_slots: 512,
            readout_scale_exp: -5,
            ..BitLmConfig::default()
        };
        let model = BitLm::with_tokenizer(cfg, bpe);
        let mut ctx = model.new_context();
        let mut hist = Vec::new();
        let mut rng = XorShift64::new(42);
        let scfg = SamplingConfig {
            temperature: 0.5,
            top_k: 16,
            top_p: 0.9,
            rep_penalty: 1.05,
            seed: 42,
        };

        let phrase = b"Hello BitLM, remember my secret code is 7492!\n";
        let mut out = Vec::new();
        let (ntok1, _, bpb1) = chat_turn_stream(
            &model,
            &mut ctx,
            &mut hist,
            phrase,
            16,
            true,
            &scfg,
            &mut rng,
            |b| out.extend_from_slice(b),
        );
        assert_eq!(ntok1, 16);
        assert!(bpb1.is_some());

        // Second pass with online learning on the same phrase should incur much lower surprise BPB
        let (_, _, bpb2) = chat_turn_stream(
            &model,
            &mut ctx,
            &mut hist,
            phrase,
            8,
            true,
            &scfg,
            &mut rng,
            |_| {},
        );
        assert!(
            bpb2.unwrap() < bpb1.unwrap() - 1.0,
            "online learning in chat must drop prompt BPB: turn1={:.3}, turn2={:.3}",
            bpb1.unwrap(),
            bpb2.unwrap()
        );
    }

    #[test]
    fn test_bitnet_v7_learns_qa_and_roundtrips_packed() {
        let qa = "Hỏi: Thủ đô Việt Nam là gì?\nĐáp: Thủ đô Việt Nam là Hà Nội.\n<|endoftext|>\n\
                  Hỏi: 2 cộng 2 bằng mấy?\nĐáp: 2 cộng 2 bằng 4.\n<|endoftext|>\n";
        let bpe = BpeTokenizer::train(qa.as_bytes(), 320);
        let cfg = BitNetConfig {
            vocab_size: bpe.vocab_size,
            d_model: 48,
            n_layers: 2,
            n_heads: 3,
            n_kv_heads: 3,
            ffn_dim: 96,
            num_experts: 1,
            top_k: 1,
            max_seq_len: 64,
            seed: 123,
            ..BitNetConfig::default()
        };
        let mut model = BitNetV7::new(cfg, bpe);
        let samples: Vec<(Vec<u16>, Option<Vec<bool>>)> = qa
            .split("<|endoftext|>")
            .filter(|s| !s.trim().is_empty())
            .map(|s| {
                let full = format!("{}\n<|endoftext|>", s.trim());
                (model.tokenizer.encode(full.as_bytes()), None)
            })
            .collect();

        let (init_loss, _, _) = model.evaluate_sequences(&samples);
        for _ in 0..45 {
            model.train_batch_parallel(&samples, 1.5e-2, 0.01, 1.0);
        }
        let (final_loss, _, acc) = model.evaluate_sequences(&samples);
        assert!(
            final_loss < init_loss * 0.2 && acc > 85.0,
            "BitNet v7 1.58-bit STE must master Q&A purely via neural weights: init={init_loss:.3}, final={final_loss:.3}, acc={acc:.1}%"
        );

        let tmp = std::env::temp_dir().join("bitlm_v7_unit_test.bitnet");
        model.save_packed(&tmp).expect("save v7 failed");
        let reloaded = BitNetV7::load_packed(&tmp).expect("load v7 failed");
        let (rel_loss, _, rel_acc) = reloaded.evaluate_sequences(&samples);
        let _ = std::fs::remove_file(&tmp);

        assert!((rel_loss - final_loss).abs() < 1e-5);
        assert!((rel_acc - acc).abs() < 1e-4);
    }

    #[test]
    fn test_bitnet_v7_neon_packed_i8_matches_scalar_exact() {
        use crate::bitnet::{
            BitLinear, dot_packed_group128_lut_i8, dot_packed_group128_lut_i8_scalar,
            dot_packed_symm2_i8, dot_packed_symm2_i8_scalar, dot_packed_ternary_i8,
            dot_packed_ternary_i8_scalar, f32_to_f16, fwht_block128_inplace,
            quantize_activations_i8,
        };
        let mut rng = XorShift64::new(424242);
        // Verify Block-128 FWHT exact orthogonality (`H(H(x)) == x`)
        let mut v_fwht = vec![0.0f32; 384];
        for v in &mut v_fwht { *v = rng.next_f32() * 2.0 - 1.0; }
        let v_orig = v_fwht.clone();
        fwht_block128_inplace(&mut v_fwht);
        fwht_block128_inplace(&mut v_fwht);
        for (a, b) in v_orig.iter().zip(v_fwht.iter()) {
            assert!((a - b).abs() < 1e-5, "FWHT-128 not involutive: {a} vs {b}");
        }
        for &in_dim in &[17usize, 48, 64, 127, 192, 512, 2048, 4113, 9728] {
            let layer = BitLinear::new_inference_random(16, in_dim, &mut rng);
            let layer2 = BitLinear::new_inference_random_mode(16, in_dim, &mut rng, true);
            let layer2g = BitLinear::new_inference_random_group128(16, in_dim, &mut rng, 9, 30);
            let mut x_f32 = vec![0.0f32; in_dim];
            for v in &mut x_f32 {
                *v = (rng.next_f32() * 2.0 - 1.0) * 3.5;
            }
            let mut x_q = vec![0i8; in_dim.div_ceil(128) * 128];
            let scale = quantize_activations_i8(&x_f32, &mut x_q[..in_dim]);
            assert!(scale > 0.0);

            let n_groups = in_dim.div_ceil(128);
            for o in 0..layer.out_dim {
                let row = &layer.packed[o * layer.row_stride_bytes..(o + 1) * layer.row_stride_bytes];
                let s = dot_packed_ternary_i8_scalar(row, &x_q, in_dim);
                let d = dot_packed_ternary_i8(row, &x_q, in_dim);
                assert_eq!(s, d, "NEON/dispatched packed ternary dot mismatch for in_dim={in_dim}, row={o}");

                let row2 = &layer2.packed[o * layer2.row_stride_bytes..(o + 1) * layer2.row_stride_bytes];
                let s2 = dot_packed_symm2_i8_scalar(row2, &x_q, in_dim);
                let d2 = dot_packed_symm2_i8(row2, &x_q, in_dim);
                assert_eq!(s2, d2, "NEON/dispatched packed ParetoQ 2-bit dot mismatch for in_dim={in_dim}, row={o}");

                let row2g = &layer2g.packed[o * layer2g.row_stride_bytes..(o + 1) * layer2g.row_stride_bytes];
                let gs2g = &layer2g.group_scales_f16[o * n_groups..(o + 1) * n_groups];
                let s2g = dot_packed_group128_lut_i8_scalar(row2g, gs2g, layer2g.lut_i8(), &x_q, in_dim);
                let d2g = dot_packed_group128_lut_i8(row2g, gs2g, layer2g.lut_i8(), &x_q, in_dim);
                assert!((s2g - d2g).abs() < 1e-4, "NEON Group-128 LUT mismatch at in_dim={in_dim}: {s2g} vs {d2g}");
            }
            // Extreme saturation stress test: all weights = +3 / +30 (0xFF), all x_q = +127 (0 int16 overflow!)
            let max_w = vec![0xFFu8; in_dim.div_ceil(4)];
            let max_x = vec![127i8; in_dim.div_ceil(128) * 128];
            let max_gs = vec![f32_to_f16(1.0); n_groups];
            assert_eq!(
                dot_packed_symm2_i8_scalar(&max_w, &max_x, in_dim),
                dot_packed_symm2_i8(&max_w, &max_x, in_dim),
                "NEON 2-bit overflow mismatch at in_dim={in_dim}"
            );
            let sg_sat = dot_packed_group128_lut_i8_scalar(&max_w, &max_gs, [-30, -9, 9, 30], &max_x, in_dim);
            let dg_sat = dot_packed_group128_lut_i8(&max_w, &max_gs, [-30, -9, 9, 30], &max_x, in_dim);
            assert!((sg_sat - dg_sat).abs() < 1e-2, "NEON Group-128 saturation overflow at in_dim={in_dim}: {sg_sat} vs {dg_sat}");

            // Also verify multi-threaded forward_vec_i8 matches 1-thread bit-for-bit
            let big = BitLinear::new_inference_random(512, 576, &mut rng);
            let mut bx = vec![0i8; 576];
            for v in &mut bx {
                *v = ((rng.next_u64() % 255) as i32 - 127) as i8;
            }
            let mut y1 = vec![0.0f32; 512];
            let mut y4 = vec![0.0f32; 512];
            big.forward_vec_i8(&bx, 0.02, &mut y1, 1);
            big.forward_vec_i8(&bx, 0.02, &mut y4, 4);
            assert_eq!(y1, y4, "Multi-threaded forward_vec_i8 must match single-threaded bit-exact");
        }
    }

    #[test]
    fn test_bitnet_v7_gqa_and_sparse_moe_ste_and_v2_roundtrip() {
        let qa = "Hỏi: Mặt trời mọc ở hướng nào?\nĐáp: Mặt trời mọc ở hướng Đông.\n<|endoftext|>\n\
                  Hỏi: Nước sôi ở bao nhiêu độ?\nĐáp: Nước sôi ở 100 độ C.\n<|endoftext|>\n";
        let bpe = BpeTokenizer::train(qa.as_bytes(), 320);
        let cfg = BitNetConfig {
            vocab_size: bpe.vocab_size,
            d_model: 64,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2, // 2x GQA!
            ffn_dim: 64,
            num_experts: 4, // 4-expert Sparse MoE!
            top_k: 2,
            max_seq_len: 64,
            seed: 777,
            ..BitNetConfig::default()
        };
        let mut model = BitNetV7::new(cfg, bpe);
        assert!(model.active_params() < model.total_params());

        let samples: Vec<(Vec<u16>, Option<Vec<bool>>)> = qa
            .split("<|endoftext|>")
            .filter(|s| !s.trim().is_empty())
            .map(|s| {
                let full = format!("{}\n<|endoftext|>", s.trim());
                (model.tokenizer.encode(full.as_bytes()), None)
            })
            .collect();

        let (init_loss, _, _) = model.evaluate_sequences(&samples);
        for _ in 0..45 {
            model.train_batch_parallel(&samples, 1.5e-2, 0.01, 1.0);
        }
        let (final_loss, _, acc) = model.evaluate_sequences(&samples);
        assert!(
            final_loss < init_loss * 0.25 && acc > 80.0,
            "GQA + Sparse MoE BitNetV7 must converge via STE: init={init_loss:.3}, final={final_loss:.3}, acc={acc:.1}%"
        );

        let tmp = std::env::temp_dir().join("bitlm_v7_gqa_moe_test.bitnet");
        model.save_packed(&tmp).expect("save v2 failed");
        let reloaded = BitNetV7::load_packed(&tmp).expect("load v2 failed");
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(reloaded.cfg.n_kv_heads, 2);
        assert_eq!(reloaded.cfg.num_experts, 4);
        assert_eq!(reloaded.cfg.top_k, 2);
        let (rel_loss, _, rel_acc) = reloaded.evaluate_sequences(&samples);
        assert!((rel_loss - final_loss).abs() < 1e-5);
        assert!((rel_acc - acc).abs() < 1e-4);
    }

    #[test]
    fn test_bitlm_zero_gauntlets_1_2_and_3() {
        use crate::zero::{
            SparsePredictiveLm, parse_qa_pairs, run_gauntlet1_associative_recall,
            run_gauntlet2_multihop,
        };

        // Gauntlet 1: One-shot Associative Recall of 64 brand-new random bindings (with noise!)
        let g1 = run_gauntlet1_associative_recall(64, 5, 4, 42);
        assert!(
            g1.accuracy_pct >= 99.0,
            "Gauntlet 1 SDM recall must be ~100% even with 4 corrupted bits: got {:.2}%",
            g1.accuracy_pct
        );

        // Gauntlet 2: 5-hop transitive reasoning amid 20 distractors (0 matrix multiplications!)
        let g2 = run_gauntlet2_multihop(5, 20, 20, 77);
        assert!(
            g2.hop_acc_pct >= 95.0 && g2.transitive_acc_pct >= 95.0 && g2.extremum_acc_pct >= 95.0,
            "Gauntlet 2 5-hop reasoning failed: hop={:.1}%, trans={:.1}%, ext={:.1}%",
            g2.hop_acc_pct,
            g2.transitive_acc_pct,
            g2.extremum_acc_pct
        );

        // Gauntlet 3: Zero-MatMul Predictive Coding Q&A paraphrase test
        let qa = "Hỏi: Thủ đô của Việt Nam là gì?\nĐáp: Thủ đô của Việt Nam là Hà Nội.\n<|endoftext|>\n\
                  Hỏi: Thủ đô của Nhật Bản là gì?\nĐáp: Thủ đô của Nhật Bản là Tokyo.\n<|endoftext|>\n\
                  Hỏi: Công thức hóa học của nước là gì?\nĐáp: Công thức hóa học của nước là H2O.\n<|endoftext|>\n";
        let pairs = parse_qa_pairs(qa);
        let bpe = BpeTokenizer::train(qa.as_bytes(), 320);
        let mut lm = SparsePredictiveLm::new(bpe);
        lm.train_qa_pairs(&pairs, 3);

        let (ans1, _, _) = lm.generate_answer("Đâu là thủ đô của nước Nhật Bản?", 32);
        assert_eq!(ans1, "Thủ đô của Nhật Bản là Tokyo.");
        let (ans2, _, _) = lm.generate_answer("thu do viet nam la gi", 32);
        assert_eq!(ans2, "Thủ đô của Việt Nam là Hà Nội.");

        // Gauntlet 4: Compositional generalization on brand-new unseen entities, chains, and numbers!
        let (kv_ans, _, _) = lm.generate_answer("Mã A là 749, mã B là 203, mã C là 881. Hỏi mã B là gì?", 32);
        assert_eq!(kv_ans, "203");

        let (mh_ans, _, _) = lm.generate_answer("Lan cao hơn Mai. Mai cao hơn Hoa. Hoa cao hơn Trúc. Ai thấp nhất?", 32);
        assert!(mh_ans.contains("Trúc"), "expected Trúc, got: {mh_ans}");

        let (tr_ans, _, _) = lm.generate_answer("An lớn hơn Bình. Bình lớn hơn Cường. An có lớn hơn Cường không?", 32);
        assert!(tr_ans.starts_with("Có"), "expected Có, got: {tr_ans}");

        lm.teach_category_fact("Chó", "Động vật có vú");
        lm.teach_category_fact("Mèo", "Động vật có vú");
        lm.teach_category_fact("Chim Sẻ", "Chim");
        let (grp_ans, _, _) = lm.generate_answer(
            "Nhóm các động vật sau thành hai loại - động vật có vú và chim: Chim Sẻ, Chó, Mèo",
            48,
        );
        assert!(
            grp_ans.contains("Chim Sẻ") && grp_ans.contains("Chó") && grp_ans.contains("Mèo"),
            "compositional grouping failed: {grp_ans}"
        );

        let (math_ans, _, _) = lm.generate_answer("Tính 10% của 180", 32);
        assert_eq!(math_ans, "10% của 180 là 18.");
    }
}
