//! Native NVIDIA CUDA 2-Bit Packed `BitNetV7` Inference Driver (`--features cuda`, 0 external crates).
//!
//! Calls `cuda/bitnet_v7_cuda.cu` (`__dp4a` + `uint4` LDG.128 + Warp Shuffle + FP16 KV-Cache)
//! directly via zero-overhead `extern "C"` FFI.

#[cfg(feature = "cuda")]
pub mod cuda_v7_impl {
    use std::ffi::c_void;
    use std::ptr;

    use crate::bitnet::{BitLinear, BitNetV7};

    unsafe extern "C" {
        fn bitnet_v7_cuda_create(
            vocab_size: u32,
            d_model: u32,
            n_layers: u32,
            n_heads: u32,
            n_kv_heads: u32,
            head_dim: u32,
            ffn_dim: u32,
            num_experts: u32,
            top_k: u32,
            max_seq_len: u32,
            rms_eps: f32,
            use_swiglu: i32,
            has_qk_norm: i32,
            emb_is_f32: i32,
            untied_head: i32,
            symm_2bit: i32,
            group128_lut: i32,
            hadamard_128: i32,
            emb_q: *const i8,
            emb_scale_or_f32: *const f32,
            head_q_packed: *const i32,
            head_scale: *const f32,
            head_rs_i32: u32,
            final_norm: *const f32,
            rope_cos: *const f32,
            rope_sin: *const f32,
            out_vram_bytes: *mut u64,
        ) -> *mut c_void;

        fn bitnet_v7_cuda_upload_layer(
            handle: *mut c_void,
            l_idx: u32,
            norm1: *const f32,
            norm2: *const f32,
            q_norm: *const f32,
            k_norm: *const f32,
            router_w: *const f32,
            wq_p: *const u32, wq_g: *const f32, wq_b: *const f32, wq_sg: f32, wq_rs: u32,
            wk_p: *const u32, wk_g: *const f32, wk_b: *const f32, wk_sg: f32, wk_rs: u32,
            wv_p: *const u32, wv_g: *const f32, wv_b: *const f32, wv_sg: f32, wv_rs: u32,
            wo_p: *const u32, wo_g: *const f32, wo_sg: f32, wo_rs: u32,
            gate_p: *const u32, gate_g: *const f32, gate_sg: f32, gate_rs: u32, gate_ws: usize, gate_gs: usize,
            up_p: *const u32, up_g: *const f32, up_sg: f32, up_rs: u32, up_ws: usize, up_gs: usize,
            dn_p: *const u32, dn_g: *const f32, dn_sg: f32, dn_rs: u32, dn_ws: usize, dn_gs: usize,
            out_vram_bytes: *mut u64,
        ) -> i32;

        fn bitnet_v7_cuda_upload_layer_group128(
            handle: *mut c_void,
            l_idx: u32,
            wq_gs: *const u16, wq_lut: u32, wq_ng: u32,
            wk_gs: *const u16, wk_lut: u32, wk_ng: u32,
            wv_gs: *const u16, wv_lut: u32, wv_ng: u32,
            wo_gs: *const u16, wo_lut: u32, wo_ng: u32,
            gate_gs: *const u16, gate_luts: *const u32, gate_ng: u32, gate_gs_stride: usize,
            up_gs: *const u16, up_luts: *const u32, up_ng: u32, up_gs_stride: usize,
            dn_gs: *const u16, dn_luts: *const u32, dn_ng: u32, dn_gs_stride: usize,
            out_vram_bytes: *mut u64,
        ) -> i32;

        fn bitnet_v7_cuda_clear_kv(handle: *mut c_void);
        fn bitnet_v7_cuda_prefill_prefix(handle: *mut c_void, tokens: *const u32, n_tokens: u32);
        fn bitnet_v7_cuda_step_greedy(handle: *mut c_void, token_id: u32) -> u32;
        fn bitnet_v7_cuda_step_logits(handle: *mut c_void, token_id: u32, host_logits: *mut f32);
        fn bitnet_v7_cuda_destroy(handle: *mut c_void);
    }

    /// Packs a `BitLinear` into `u32` words aligned to 8 `u32`s (`32 bytes = 128 weights = 2 uint4`)
    /// so CUDA kernels can issue 128-bit `uint4` loads for both 64-weight and Group-128 kernels!
    fn pack_bitlinear_cuda_u32(bl: &BitLinear) -> (Vec<u32>, u32) {
        let row_u32 = bl.in_dim.div_ceil(128) * 8;
        let mut out = vec![0u32; bl.out_dim * row_u32];
        for r in 0..bl.out_dim {
            let src = &bl.packed[r * bl.row_stride_bytes..(r + 1) * bl.row_stride_bytes];
            let dst = &mut out[r * row_u32..(r + 1) * row_u32];
            for wi in 0..row_u32 {
                let b0 = src.get(wi * 4).copied().unwrap_or(0) as u32;
                let b1 = src.get(wi * 4 + 1).copied().unwrap_or(0) as u32;
                let b2 = src.get(wi * 4 + 2).copied().unwrap_or(0) as u32;
                let b3 = src.get(wi * 4 + 3).copied().unwrap_or(0) as u32;
                dst[wi] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
        }
        (out, row_u32 as u32)
    }

    /// Packs an INT8 `[vocab, d]` table into 16-byte aligned `int32_t` words (`4` i32 = 16 i8 = 1 `int4`).
    fn pack_i8_cuda_i32(q: &[i8], rows: usize, cols: usize) -> (Vec<i32>, u32) {
        let row_i32 = cols.div_ceil(16) * 4;
        let mut out = vec![0i32; rows * row_i32];
        for r in 0..rows {
            let src = &q[r * cols..(r + 1) * cols];
            let dst = &mut out[r * row_i32..(r + 1) * row_i32];
            for wi in 0..row_i32 {
                let b0 = src.get(wi * 4).copied().unwrap_or(0) as u8 as u32;
                let b1 = src.get(wi * 4 + 1).copied().unwrap_or(0) as u8 as u32;
                let b2 = src.get(wi * 4 + 2).copied().unwrap_or(0) as u8 as u32;
                let b3 = src.get(wi * 4 + 3).copied().unwrap_or(0) as u8 as u32;
                dst[wi] = (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)) as i32;
            }
        }
        (out, row_i32 as u32)
    }

    pub struct BitNetV7Cuda {
        handle: *mut c_void,
        pub vocab_size: usize,
        pub vram_bytes: u64,
    }

    impl BitNetV7Cuda {
        pub fn new(model: &BitNetV7) -> Result<Self, String> {
            let cfg = &model.cfg;
            let d = cfg.d_model;
            let v_size = cfg.vocab_size;
            let emb_is_f32 = model.emb_q.is_empty();
            let untied_head = !model.lm_head_q.is_empty();

            let (head_q_packed, head_rs_i32, head_scale_ptr): (Vec<i32>, u32, *const f32) = if untied_head {
                let (p, rs) = pack_i8_cuda_i32(&model.lm_head_q, v_size, d);
                (p, rs, model.lm_head_scale.as_ptr())
            } else if !emb_is_f32 {
                let (p, rs) = pack_i8_cuda_i32(&model.emb_q, v_size, d);
                (p, rs, model.emb_scale.as_ptr())
            } else {
                (Vec::new(), 0, ptr::null())
            };

            let mut vram_bytes: u64 = 0;
            let handle = unsafe {
                bitnet_v7_cuda_create(
                    v_size as u32,
                    d as u32,
                    cfg.n_layers as u32,
                    cfg.n_heads as u32,
                    cfg.kv_heads() as u32,
                    cfg.head_dim() as u32,
                    cfg.ffn_dim as u32,
                    cfg.effective_experts() as u32,
                    cfg.effective_top_k() as u32,
                    cfg.max_seq_len as u32,
                    cfg.rms_norm_eps,
                    if cfg.use_swiglu { 1 } else { 0 },
                    if cfg.has_qk_norm { 1 } else { 0 },
                    if emb_is_f32 { 1 } else { 0 },
                    if untied_head { 1 } else { 0 },
                    if cfg.use_symm_2bit { 1 } else { 0 },
                    if cfg.use_group128_lut { 1 } else { 0 },
                    if cfg.use_hadamard_128 { 1 } else { 0 },
                    if emb_is_f32 { ptr::null() } else { model.emb_q.as_ptr() },
                    if emb_is_f32 { model.emb.as_ptr() } else { model.emb_scale.as_ptr() },
                    if head_q_packed.is_empty() { ptr::null() } else { head_q_packed.as_ptr() },
                    head_scale_ptr,
                    head_rs_i32,
                    model.final_norm.scale.as_ptr(),
                    model.rope.cos.as_ptr(),
                    model.rope.sin.as_ptr(),
                    &mut vram_bytes,
                )
            };
            if handle.is_null() {
                return Err("No CUDA GPU available or CUDA allocation failed".to_string());
            }

            let opt_ptr = |v: &[f32]| if v.is_empty() { ptr::null() } else { v.as_ptr() };

            for (l_idx, blk) in model.blocks.iter().enumerate() {
                let (wq_p, wq_rs) = pack_bitlinear_cuda_u32(&blk.w_q);
                let (wk_p, wk_rs) = pack_bitlinear_cuda_u32(&blk.w_k);
                let (wv_p, wv_rs) = pack_bitlinear_cuda_u32(&blk.w_v);
                let (wo_p, wo_rs) = pack_bitlinear_cuda_u32(&blk.w_o);

                let mut gate_p_all: Vec<u32> = Vec::new();
                let mut gate_g_all: Vec<f32> = Vec::new();
                let (mut gate_rs, mut gate_ws, mut gate_gs, mut gate_sg) = (0u32, 0usize, 0usize, 1.0f32);
                if cfg.use_swiglu && !blk.gate_experts.is_empty() {
                    gate_sg = blk.gate_experts[0].gamma;
                    for (ei, ge) in blk.gate_experts.iter().enumerate() {
                        let (p, rs) = pack_bitlinear_cuda_u32(ge);
                        if ei == 0 {
                            gate_rs = rs;
                            gate_ws = p.len();
                            gate_gs = ge.gamma_per_row.len();
                        }
                        gate_p_all.extend_from_slice(&p);
                        gate_g_all.extend_from_slice(&ge.gamma_per_row);
                    }
                }

                let mut up_p_all: Vec<u32> = Vec::new();
                let mut up_g_all: Vec<f32> = Vec::new();
                let (mut up_rs, mut up_ws, mut up_gs) = (0u32, 0usize, 0usize);
                let up_sg = blk.experts[0].0.gamma;

                let mut dn_p_all: Vec<u32> = Vec::new();
                let mut dn_g_all: Vec<f32> = Vec::new();
                let (mut dn_rs, mut dn_ws, mut dn_gs) = (0u32, 0usize, 0usize);
                let dn_sg = blk.experts[0].1.gamma;

                for (ei, (wu, wd)) in blk.experts.iter().enumerate() {
                    let (pu, rsu) = pack_bitlinear_cuda_u32(wu);
                    let (pd, rsd) = pack_bitlinear_cuda_u32(wd);
                    if ei == 0 {
                        up_rs = rsu; up_ws = pu.len(); up_gs = wu.gamma_per_row.len();
                        dn_rs = rsd; dn_ws = pd.len(); dn_gs = wd.gamma_per_row.len();
                    }
                    up_p_all.extend_from_slice(&pu);
                    up_g_all.extend_from_slice(&wu.gamma_per_row);
                    dn_p_all.extend_from_slice(&pd);
                    dn_g_all.extend_from_slice(&wd.gamma_per_row);
                }

                let rc = unsafe {
                    bitnet_v7_cuda_upload_layer(
                        handle,
                        l_idx as u32,
                        blk.norm1.scale.as_ptr(),
                        blk.norm2.scale.as_ptr(),
                        blk.q_norm.as_ref().map_or(ptr::null(), |n| n.scale.as_ptr()),
                        blk.k_norm.as_ref().map_or(ptr::null(), |n| n.scale.as_ptr()),
                        opt_ptr(&blk.router_w),
                        wq_p.as_ptr(), opt_ptr(&blk.w_q.gamma_per_row), opt_ptr(&blk.w_q.bias), blk.w_q.gamma, wq_rs,
                        wk_p.as_ptr(), opt_ptr(&blk.w_k.gamma_per_row), opt_ptr(&blk.w_k.bias), blk.w_k.gamma, wk_rs,
                        wv_p.as_ptr(), opt_ptr(&blk.w_v.gamma_per_row), opt_ptr(&blk.w_v.bias), blk.w_v.gamma, wv_rs,
                        wo_p.as_ptr(), opt_ptr(&blk.w_o.gamma_per_row), blk.w_o.gamma, wo_rs,
                        if gate_p_all.is_empty() { ptr::null() } else { gate_p_all.as_ptr() },
                        opt_ptr(&gate_g_all), gate_sg, gate_rs, gate_ws, gate_gs,
                        up_p_all.as_ptr(), opt_ptr(&up_g_all), up_sg, up_rs, up_ws, up_gs,
                        dn_p_all.as_ptr(), opt_ptr(&dn_g_all), dn_sg, dn_rs, dn_ws, dn_gs,
                        &mut vram_bytes,
                    )
                };
                if rc != 0 {
                    unsafe { bitnet_v7_cuda_destroy(handle); }
                    return Err(format!("CUDA upload failed at layer {l_idx} (rc={rc})"));
                }

                if cfg.use_group128_lut {
                    let pack_lut = |bl: &BitLinear| -> u32 {
                        let l = bl.lut_i8();
                        (l[0] as u8 as u32)
                            | ((l[1] as u8 as u32) << 8)
                            | ((l[2] as u8 as u32) << 16)
                            | ((l[3] as u8 as u32) << 24)
                    };
                    let mut g_gs: Vec<u16> = Vec::new();
                    let mut g_luts: Vec<u32> = Vec::new();
                    let (mut g_ng, mut g_stride) = (0u32, 0usize);
                    if cfg.use_swiglu && !blk.gate_experts.is_empty() {
                        g_ng = blk.gate_experts[0].in_dim.div_ceil(128) as u32;
                        g_stride = blk.gate_experts[0].group_scales_f16.len();
                        for ge in &blk.gate_experts {
                            g_gs.extend_from_slice(&ge.group_scales_f16);
                            g_luts.push(pack_lut(ge));
                        }
                    }
                    let u_ng = blk.experts[0].0.in_dim.div_ceil(128) as u32;
                    let u_stride = blk.experts[0].0.group_scales_f16.len();
                    let d_ng = blk.experts[0].1.in_dim.div_ceil(128) as u32;
                    let d_stride = blk.experts[0].1.group_scales_f16.len();
                    let mut u_gs: Vec<u16> = Vec::new();
                    let mut u_luts: Vec<u32> = Vec::new();
                    let mut d_gs: Vec<u16> = Vec::new();
                    let mut d_luts: Vec<u32> = Vec::new();
                    for (wu, wd) in &blk.experts {
                        u_gs.extend_from_slice(&wu.group_scales_f16);
                        u_luts.push(pack_lut(wu));
                        d_gs.extend_from_slice(&wd.group_scales_f16);
                        d_luts.push(pack_lut(wd));
                    }
                    let rc2 = unsafe {
                        bitnet_v7_cuda_upload_layer_group128(
                            handle,
                            l_idx as u32,
                            blk.w_q.group_scales_f16.as_ptr(), pack_lut(&blk.w_q), blk.w_q.in_dim.div_ceil(128) as u32,
                            blk.w_k.group_scales_f16.as_ptr(), pack_lut(&blk.w_k), blk.w_k.in_dim.div_ceil(128) as u32,
                            blk.w_v.group_scales_f16.as_ptr(), pack_lut(&blk.w_v), blk.w_v.in_dim.div_ceil(128) as u32,
                            blk.w_o.group_scales_f16.as_ptr(), pack_lut(&blk.w_o), blk.w_o.in_dim.div_ceil(128) as u32,
                            if g_gs.is_empty() { ptr::null() } else { g_gs.as_ptr() },
                            if g_luts.is_empty() { ptr::null() } else { g_luts.as_ptr() },
                            g_ng, g_stride,
                            u_gs.as_ptr(), u_luts.as_ptr(), u_ng, u_stride,
                            d_gs.as_ptr(), d_luts.as_ptr(), d_ng, d_stride,
                            &mut vram_bytes,
                        )
                    };
                    if rc2 != 0 {
                        unsafe { bitnet_v7_cuda_destroy(handle); }
                        return Err(format!("CUDA group128 upload failed at layer {l_idx} (rc={rc2})"));
                    }
                }
            }

            Ok(Self {
                handle,
                vocab_size: v_size,
                vram_bytes,
            })
        }

        pub fn clear_kv(&mut self) {
            unsafe { bitnet_v7_cuda_clear_kv(self.handle); }
        }

        pub fn prefill_prefix(&mut self, prompt_tokens: &[u32]) {
            if prompt_tokens.len() <= 1 {
                return;
            }
            let n = (prompt_tokens.len() - 1) as u32;
            unsafe { bitnet_v7_cuda_prefill_prefix(self.handle, prompt_tokens.as_ptr(), n); }
        }

        pub fn step_greedy(&mut self, token_id: u32) -> u32 {
            unsafe { bitnet_v7_cuda_step_greedy(self.handle, token_id) }
        }

        pub fn step_logits(&mut self, token_id: u32, logits_out: &mut [f32]) {
            debug_assert!(logits_out.len() >= self.vocab_size);
            unsafe { bitnet_v7_cuda_step_logits(self.handle, token_id, logits_out.as_mut_ptr()); }
        }
    }

    impl Drop for BitNetV7Cuda {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe { bitnet_v7_cuda_destroy(self.handle); }
                self.handle = ptr::null_mut();
            }
        }
    }
}
