//! Safe Rust FFI Wrapper for Native NVIDIA CUDA v4 Engine (`cuda/bitlm_unified.cu`, `--features cuda`).
//! Zero external crates! Shares the exact `BufferLayout` & `.unified` (`BLMUNIF1`) binary format
//! with CPU and WebGPU trainers, unlocking Native Multi-GPU Data-Parallel (1..8 GPUs, `BITLM_CUDA_GPUS`),
//! branchless `__half2` SIMD L1 attention (`sm_80+`), L2-resident FP16 weight mirror (`d_weights_f16`),
//! FP16 2D DeltaNet `S/dS`, hot-node + fused-embedding atomic coalescing, Warp-Shuffle FWHT, and 2-token tiled `W_L1` backward!

#[cfg(feature = "cuda")]
pub(crate) mod cuda_impl {
    use crate::zero_wht_gpu::{pack_model_buffers, unpack_to_model, BufferLayout};
    use crate::zero_wht_unified::BitLmUnified;
    use std::ffi::CStr;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CudaParams {
        dim: u32,
        n_layers: u32,
        vocab_size: u32,
        n_heads: u32,
        batch_size: u32,
        seq_len: u32,
        chunk_pos: u32,
        c_len: u32,
        lr: f32,
        wd: f32,
        skip_thr: f32,
        res_scale: f32,
        off_in_emb: u32,
        off_layers_base: u32,
        layer_stride_w: u32,
        off_out_w: u32,
        off_out_b: u32,
        total_weights: u32,
        off_sq_layers_base: u32,
        layer_stride_sq: u32,
        off_sq_out_w: u32,
        off_sq_out_b: u32,
        total_sq: u32,
        grad_scale: f32,
        off_s_m1: u32,
        off_s_m2: u32,
        off_layer_signs_base: u32,
        layer_signs_stride: u32,
        off_path_offsets: u32,
        off_path_lens: u32,
        off_path_entries: u32,
        stream_stride: u32,
        layer_state_stride: u32,
        off_stream_chunk_base: u32,
        reset_state: u32,
        apply_updates: u32,
        l1_window: u32,
        off_layer_win_base: u32,
        off_stream_win_scratch: u32,
        flags: u32,
    }

    #[repr(C)]
    struct CudaTrainerHandle {
        _private: [u8; 0],
    }

    unsafe extern "C" {
        fn bitlm_cuda_print_devices() -> i32;
        fn bitlm_cuda_init(
            base_params: *const CudaParams,
            weights: *const f32,
            sq: *const f32,
            meta: *const u32,
            meta_len: u32,
            requested_batch: u32,
            requested_accum: u32,
            out_batch: *mut u32,
            out_name_buf: *mut u8,
            out_name_cap: u32,
        ) -> *mut CudaTrainerHandle;
        fn bitlm_cuda_train_segment(
            h: *mut CudaTrainerHandle,
            tokens_u16: *const u16,
            n_tokens: u32,
            lr_start: f32,
            lr_end: f32,
            wd: f32,
            skip_thr: f32,
            out_dt_sec: *mut f64,
            out_tps: *mut f64,
        ) -> i32;
        fn bitlm_cuda_sync_to_cpu(
            h: *mut CudaTrainerHandle,
            weights_out: *mut f32,
            sq_out: *mut f32,
        ) -> i32;
        fn bitlm_cuda_free(h: *mut CudaTrainerHandle);
    }

    pub(crate) fn print_cuda_devices() {
        unsafe {
            let _ = bitlm_cuda_print_devices();
        }
    }

    pub(crate) struct CudaUnifiedTrainer {
        handle: *mut CudaTrainerHandle,
        adapter_info: String,
        batch_size: usize,
        total_weights: usize,
        total_sq: usize,
    }

    impl CudaUnifiedTrainer {
        pub(crate) fn try_new(
            model: &BitLmUnified,
            requested_batch: usize,
            requested_accum: usize,
        ) -> Result<Option<Self>, String> {
            let lay = BufferLayout::compute(model);
            let (w_vec, sq_vec, meta_vec) = pack_model_buffers(model, &lay);
            let flags = (if model.use_glu_wht { 1u32 } else { 0u32 })
                | (if model.hybrid_l1 { 2u32 } else { 0u32 });
            let base_p = CudaParams {
                dim: lay.dim as u32,
                n_layers: lay.n_layers as u32,
                vocab_size: lay.vocab_size as u32,
                n_heads: lay.n_heads as u32,
                batch_size: requested_batch as u32,
                seq_len: 0,
                chunk_pos: 0,
                c_len: 0,
                lr: 0.0,
                wd: 0.0,
                skip_thr: 0.75,
                res_scale: ((2 * model.n_layers) as f32).sqrt().recip(),
                off_in_emb: lay.off_in_emb,
                off_layers_base: lay.off_layers_base,
                layer_stride_w: lay.layer_stride_w,
                off_out_w: lay.off_out_w,
                off_out_b: lay.off_out_b,
                total_weights: lay.total_weights,
                off_sq_layers_base: lay.off_sq_layers_base,
                layer_stride_sq: lay.layer_stride_sq,
                off_sq_out_w: lay.off_sq_out_w,
                off_sq_out_b: lay.off_sq_out_b,
                total_sq: lay.total_sq,
                grad_scale: 1.0,
                off_s_m1: lay.off_s_m1,
                off_s_m2: lay.off_s_m2,
                off_layer_signs_base: lay.off_layer_signs_base,
                layer_signs_stride: lay.layer_signs_stride,
                off_path_offsets: lay.off_path_offsets,
                off_path_lens: lay.off_path_lens,
                off_path_entries: lay.off_path_entries,
                stream_stride: lay.stream_stride,
                layer_state_stride: lay.layer_state_stride,
                off_stream_chunk_base: lay.off_stream_chunk_base,
                reset_state: 0,
                apply_updates: 1,
                l1_window: lay.l1_window as u32,
                off_layer_win_base: lay.off_layer_win_base,
                off_stream_win_scratch: lay.off_stream_win_scratch,
                flags,
            };

            let mut out_batch: u32 = 0;
            let mut name_buf = [0u8; 256];
            let handle = unsafe {
                bitlm_cuda_init(
                    &base_p,
                    w_vec.as_ptr(),
                    sq_vec.as_ptr(),
                    meta_vec.as_ptr(),
                    meta_vec.len() as u32,
                    requested_batch as u32,
                    requested_accum as u32,
                    &mut out_batch,
                    name_buf.as_mut_ptr(),
                    name_buf.len() as u32,
                )
            };
            if handle.is_null() {
                return Ok(None);
            }
            let name = unsafe {
                CStr::from_ptr(name_buf.as_ptr() as *const std::os::raw::c_char)
                    .to_string_lossy()
                    .into_owned()
            };
            Ok(Some(Self {
                handle,
                adapter_info: name,
                batch_size: out_batch as usize,
                total_weights: lay.total_weights as usize,
                total_sq: lay.total_sq as usize,
            }))
        }

        pub(crate) fn adapter_summary(&self) -> String {
            self.adapter_info.clone()
        }

        pub(crate) fn batch_size(&self) -> usize {
            self.batch_size
        }

        pub(crate) fn train_segment(
            &mut self,
            tokens: &[u16],
            lr_start: f32,
            lr_end: f32,
            wd: f32,
            skip_thr: f32,
        ) -> (f64, f64, f64) {
            let mut dt = 0.0f64;
            let mut tps = 0.0f64;
            let rc = unsafe {
                bitlm_cuda_train_segment(
                    self.handle,
                    tokens.as_ptr(),
                    tokens.len() as u32,
                    lr_start,
                    lr_end,
                    wd,
                    skip_thr,
                    &mut dt,
                    &mut tps,
                )
            };
            if rc != 0 {
                eprintln!("[FATAL CUDA] bitlm_cuda_train_segment failed (rc={rc})");
                std::process::exit(1);
            }
            (dt, tps, 0.0)
        }

        pub(crate) fn sync_to_cpu(&self, model: &BitLmUnified) {
            let mut w_vec = vec![0.0f32; self.total_weights];
            let mut sq_vec = vec![0.0f32; self.total_sq];
            let rc = unsafe {
                bitlm_cuda_sync_to_cpu(self.handle, w_vec.as_mut_ptr(), sq_vec.as_mut_ptr())
            };
            if rc != 0 {
                eprintln!("[FATAL CUDA] bitlm_cuda_sync_to_cpu failed (rc={rc})");
                std::process::exit(1);
            }
            unpack_to_model(model, &w_vec, &sq_vec);
        }
    }

    impl Drop for CudaUnifiedTrainer {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe {
                    bitlm_cuda_free(self.handle);
                }
                self.handle = std::ptr::null_mut();
            }
        }
    }

    #[cfg(test)]
    mod cuda_tests {
        use super::*;
        use crate::zero_wht_unified::{BinaryOutputTree, UnifiedScratch};

        #[test]
        fn test_cuda_unified_v7_l1w128_glu_learns_and_syncs_to_cpu() {
            let seq: Vec<u16> = (0..16384).map(|i| (i % 6) as u16).collect();
            let counts = vec![100u64; 16];
            let tree = BinaryOutputTree::build_semantic_from_tokens(&seq, &counts);
            let mut lm = BitLmUnified::new_with_l1(64, 4, 128, tree, 2026);
            lm.enable_glu_wht();

            let Some(mut cuda) = CudaUnifiedTrainer::try_new(&lm, 16, 2)
                .expect("CUDA init failed")
            else {
                return;
            };
            let mut sc = UnifiedScratch::new_with_l1(64, 4, 128);
            let mut z = vec![0.0f32; 64];
            let _ = lm.step_forward(0, 5, 4, None, &mut sc, &mut z);
            let p_before = lm.tree_log_prob(&z, 1).exp();

            for _ in 0..5 {
                let _ = cuda.train_segment(&seq, 0.035, 0.012, 1e-5, 0.99);
            }
            cuda.sync_to_cpu(&lm);

            sc.reset_doc();
            for &tok in &[0u16, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0] {
                let _ = lm.step_forward(tok, (tok + 5) % 6, (tok + 4) % 6, None, &mut sc, &mut z);
            }
            let p_after = lm.tree_log_prob(&z, 1).exp();
            assert!(
                p_after > p_before + 0.45,
                "CUDA BitLM-Unified ({}) failed to learn: before={p_before}, after={p_after}",
                cuda.adapter_summary()
            );
        }

        #[test]
        fn test_cuda_unified_v8_d512_hybrid_l1_glu_learns() {
            let seq: Vec<u16> = (0..16384).map(|i| (i % 6) as u16).collect();
            let counts = vec![100u64; 16];
            let tree = BinaryOutputTree::build_semantic_from_tokens(&seq, &counts);
            let mut lm = BitLmUnified::new_with_l1(512, 4, 128, tree, 2027);
            lm.enable_glu_wht();
            lm.enable_hybrid_l1();

            let Some(mut cuda) = CudaUnifiedTrainer::try_new(&lm, 16, 2)
                .expect("CUDA v3 init failed")
            else {
                return;
            };
            let snap = |v: &[crate::zero_wht_unified::AtomicF32]| -> Vec<f32> {
                v.iter().map(|a| a.load()).collect()
            };
            let w_wq_before = snap(&lm.layers[1].w_q);
            let w_ga_before = snap(&lm.layers[1].gate_alpha);
            let w_asc_before = snap(&lm.layers[1].attn_scale);
            let w_out0_before = snap(&lm.out_w[0..512]);

            let mut sc = UnifiedScratch::new_with_l1(512, 4, 128);
            let mut z = vec![0.0f32; 512];
            let _ = lm.step_forward(0, 5, 4, None, &mut sc, &mut z);
            let p_before = lm.tree_log_prob(&z, 1).exp();

            for _ in 0..4 {
                let _ = cuda.train_segment(&seq, 0.025, 0.010, 1e-5, 0.99);
            }
            cuda.sync_to_cpu(&lm);

            // Verify all 4 quarters [0..128, 128..256, 256..384, 384..512] of every coalesced 1D vector updated!
            let check_quarters = |name: &str, before: &[f32], after: &[f32]| {
                for q in 0..4 {
                    let diff: f32 = (q * 128..(q + 1) * 128)
                        .map(|i| (after[i] - before[i]).abs())
                        .sum();
                    assert!(
                        diff > 1e-4,
                        "CUDA-v3 coalescing bug: {name} quarter {q} had zero update (diff={diff})"
                    );
                }
            };
            check_quarters("w_q", &w_wq_before, &snap(&lm.layers[1].w_q));
            check_quarters("gate_alpha", &w_ga_before, &snap(&lm.layers[1].gate_alpha));
            check_quarters("attn_scale", &w_asc_before, &snap(&lm.layers[1].attn_scale));
            check_quarters("out_w[0]", &w_out0_before, &snap(&lm.out_w[0..512]));

            sc.reset_doc();
            for &tok in &[0u16, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0] {
                let _ = lm.step_forward(tok, (tok + 5) % 6, (tok + 4) % 6, None, &mut sc, &mut z);
            }
            let p_after = lm.tree_log_prob(&z, 1).exp();
            assert!(
                p_after > p_before + 0.45,
                "CUDA-v3 D=512 Hybrid-L1+GLU ({}) failed to learn: before={p_before}, after={p_after}",
                cuda.adapter_summary()
            );
        }
    }
}
