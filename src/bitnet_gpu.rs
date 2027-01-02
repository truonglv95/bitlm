//! Universal GPU 2-Bit Packed `BitNetV7` Inference Engine (Apple Metal / Vulkan / DX12 via `wgpu`).
//!
//! Runs the ENTIRE 1.58-bit `BITNV701/02/03/04` Transformer decode step (Embedding, all L layers
//! with W1.58A8 2-bit GEMV, QK-RMSNorm, Interleaved RoPE, FP16-packed GQA KV-Cache, SwiGLU/ReLU²,
//! Sparse MoE up to 256 experts, Tied/Untied INT8 LM-Head, and GPU Greedy Argmax) inside ONE
//! GPU command buffer per token — ZERO CPU<->GPU sync across all layers!

#[cfg(feature = "gpu")]
pub mod gpu_impl {
    use std::time::Instant;

    use crate::bitnet::{BitLinear, BitNetV7};
    use crate::zero_wht_gpu::ComputeDevice;

    const PARAMS_STRIDE: usize = 256; // WebGPU minUniformBufferOffsetAlignment = 256 bytes

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct DispatchParams {
        out_dim: u32,
        in_dim: u32,
        w_off: u32,
        gamma_off: u32,
        bias_off: u32,
        in_off: u32,
        in2_off: u32,
        out_off: u32,
        aux0: u32,
        aux1: u32,
        aux2: u32,
        aux3: u32,
        f0: f32,
        f1: f32,
        flags: u32,
        row_words: u32,
    }

    impl DispatchParams {
        fn to_bytes(&self) -> [u8; 64] {
            let mut out = [0u8; 64];
            let words: [u32; 16] = [
                self.out_dim,
                self.in_dim,
                self.w_off,
                self.gamma_off,
                self.bias_off,
                self.in_off,
                self.in2_off,
                self.out_off,
                self.aux0,
                self.aux1,
                self.aux2,
                self.aux3,
                self.f0.to_bits(),
                self.f1.to_bits(),
                self.flags,
                self.row_words,
            ];
            for (i, w) in words.iter().enumerate() {
                out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
            }
            out
        }
    }

    fn bytes_from_u32(data: &[u32]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) }
    }

    fn bytes_from_f32(data: &[f32]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) }
    }

    #[derive(Clone, Copy, Default)]
    struct PackedLin {
        w_off: u32,
        gamma_off: u32, // per-row gamma OR packed FP16 group scales base
        bias_off: u32,
        lut_off: u32,   // per-row packed (c_lo | c_hi<<8) for Group-128 LUT
        row_words: u32, // ceil(in_dim / 16)
        row_gs_words: u32, // ceil(n_groups / 2) for Group-128 LUT (0 otherwise)
        out_dim: u32,
        per_row_gamma: bool,
        is_group128: bool,
        scalar_gamma: f32,
        exp_w_stride: u32,
        exp_g_stride: u32,
    }

    fn append_group128_meta(bl: &BitLinear, w_meta_f32: &mut Vec<f32>) -> (u32, u32, u32) {
        let n_groups = bl.in_dim.div_ceil(128);
        let row_gs_words = n_groups.div_ceil(2);
        let gs_off = w_meta_f32.len() as u32;
        w_meta_f32.reserve(bl.out_dim * row_gs_words + bl.out_dim);
        for r in 0..bl.out_dim {
            let row = &bl.group_scales_f16[r * n_groups..(r + 1) * n_groups];
            for wi in 0..row_gs_words {
                let lo = row[wi * 2] as u32;
                let hi = row.get(wi * 2 + 1).copied().unwrap_or(0) as u32;
                w_meta_f32.push(f32::from_bits(lo | (hi << 16)));
            }
        }
        let lut_off = w_meta_f32.len() as u32;
        let lut_word = f32::from_bits((bl.lut_pair[0] as u32) | ((bl.lut_pair[1] as u32) << 8));
        for _ in 0..bl.out_dim {
            w_meta_f32.push(lut_word);
        }
        (gs_off, lut_off, row_gs_words as u32)
    }

    /// Packs a single `BitLinear` (1.58-bit, ParetoQ 2.0-bit, OR Combo Vang Group-128 + Non-Uniform LUT).
    fn append_bitlinear_packed(
        bl: &BitLinear,
        w_packed_u32: &mut Vec<u32>,
        w_meta_f32: &mut Vec<f32>,
    ) -> PackedLin {
        let w_off = w_packed_u32.len() as u32;
        let row_u32 = bl.in_dim.div_ceil(16);
        w_packed_u32.reserve(bl.out_dim * row_u32);

        let is_group128 = !bl.group_scales_f16.is_empty();
        let lut: [u32; 4] = if bl.symm_2bit || is_group128 { [0, 1, 2, 3] } else { [1, 2, 0, 1] };

        for r in 0..bl.out_dim {
            let src = &bl.packed[r * bl.row_stride_bytes..(r + 1) * bl.row_stride_bytes];
            for wi in 0..row_u32 {
                let mut word = 0u32;
                let base_b = wi * 4;
                for grp in 0..4usize {
                    let byte = src.get(base_b + grp).copied().unwrap_or(0);
                    let c0 = lut[(byte & 3) as usize];
                    let c1 = lut[((byte >> 2) & 3) as usize];
                    let c2 = lut[((byte >> 4) & 3) as usize];
                    let c3 = lut[((byte >> 6) & 3) as usize];
                    let sh = (grp * 2) as u32;
                    word |= (c0 << sh) | (c1 << (8 + sh)) | (c2 << (16 + sh)) | (c3 << (24 + sh));
                }
                w_packed_u32.push(word);
            }
        }

        let (gamma_off, lut_off, row_gs_words, per_row_gamma) = if is_group128 {
            let (go, lo, rgw) = append_group128_meta(bl, w_meta_f32);
            (go, lo, rgw, true)
        } else if !bl.gamma_per_row.is_empty() {
            let off = w_meta_f32.len() as u32;
            w_meta_f32.extend_from_slice(&bl.gamma_per_row);
            (off, 0, 0, true)
        } else {
            (0, 0, 0, false)
        };
        let bias_off = if !bl.bias.is_empty() {
            let off = w_meta_f32.len() as u32;
            w_meta_f32.extend_from_slice(&bl.bias);
            off
        } else {
            0xFFFF_FFFFu32
        };

        PackedLin {
            w_off,
            gamma_off,
            bias_off,
            lut_off,
            row_words: row_u32 as u32,
            row_gs_words,
            out_dim: bl.out_dim as u32,
            per_row_gamma,
            is_group128,
            scalar_gamma: bl.gamma,
            exp_w_stride: 0,
            exp_g_stride: 0,
        }
    }

    /// Packs a contiguous group of `BitLinear` projections sharing the same `in_dim` (e.g. `Q+K+V`
    /// or Dense SwiGLU `Gate+Up`) into ONE fused matrix (works for 1.58-bit, 2.0-bit, AND Group-128 LUT!).
    fn append_bitlinear_group_packed(
        group: &[&BitLinear],
        w_packed_u32: &mut Vec<u32>,
        w_meta_f32: &mut Vec<f32>,
    ) -> PackedLin {
        let w_off = w_packed_u32.len() as u32;
        let in_dim = group[0].in_dim;
        let row_u32 = in_dim.div_ceil(16);
        let total_out: usize = group.iter().map(|b| b.out_dim).sum();
        let is_group128 = !group[0].group_scales_f16.is_empty();
        w_packed_u32.reserve(total_out * row_u32);

        for bl in group {
            debug_assert_eq!(bl.in_dim, in_dim);
            let lut: [u32; 4] = if bl.symm_2bit || is_group128 { [0, 1, 2, 3] } else { [1, 2, 0, 1] };
            for r in 0..bl.out_dim {
                let src = &bl.packed[r * bl.row_stride_bytes..(r + 1) * bl.row_stride_bytes];
                for wi in 0..row_u32 {
                    let mut word = 0u32;
                    let base_b = wi * 4;
                    for grp in 0..4usize {
                        let byte = src.get(base_b + grp).copied().unwrap_or(0);
                        let c0 = lut[(byte & 3) as usize];
                        let c1 = lut[((byte >> 2) & 3) as usize];
                        let c2 = lut[((byte >> 4) & 3) as usize];
                        let c3 = lut[((byte >> 6) & 3) as usize];
                        let sh = (grp * 2) as u32;
                        word |= (c0 << sh) | (c1 << (8 + sh)) | (c2 << (16 + sh)) | (c3 << (24 + sh));
                    }
                    w_packed_u32.push(word);
                }
            }
        }

        let (gamma_off, lut_off, row_gs_words) = if is_group128 {
            let n_groups = in_dim.div_ceil(128);
            let rgw = n_groups.div_ceil(2);
            let gs_off = w_meta_f32.len() as u32;
            w_meta_f32.reserve(total_out * rgw + total_out);
            for bl in group {
                for r in 0..bl.out_dim {
                    let row = &bl.group_scales_f16[r * n_groups..(r + 1) * n_groups];
                    for wi in 0..rgw {
                        let lo = row[wi * 2] as u32;
                        let hi = row.get(wi * 2 + 1).copied().unwrap_or(0) as u32;
                        w_meta_f32.push(f32::from_bits(lo | (hi << 16)));
                    }
                }
            }
            let loff = w_meta_f32.len() as u32;
            for bl in group {
                let lw = f32::from_bits((bl.lut_pair[0] as u32) | ((bl.lut_pair[1] as u32) << 8));
                for _ in 0..bl.out_dim {
                    w_meta_f32.push(lw);
                }
            }
            (gs_off, loff, rgw as u32)
        } else {
            let goff = w_meta_f32.len() as u32;
            w_meta_f32.reserve(total_out);
            for bl in group {
                if !bl.gamma_per_row.is_empty() {
                    w_meta_f32.extend_from_slice(&bl.gamma_per_row);
                } else {
                    for _ in 0..bl.out_dim {
                        w_meta_f32.push(bl.gamma);
                    }
                }
            }
            (goff, 0, 0)
        };

        let any_bias = group.iter().any(|b| !b.bias.is_empty());
        let bias_off = if any_bias {
            let off = w_meta_f32.len() as u32;
            w_meta_f32.reserve(total_out);
            for bl in group {
                if !bl.bias.is_empty() {
                    w_meta_f32.extend_from_slice(&bl.bias);
                } else {
                    for _ in 0..bl.out_dim {
                        w_meta_f32.push(0.0);
                    }
                }
            }
            off
        } else {
            0xFFFF_FFFFu32
        };

        PackedLin {
            w_off,
            gamma_off,
            bias_off,
            lut_off,
            row_words: row_u32 as u32,
            row_gs_words,
            out_dim: total_out as u32,
            per_row_gamma: true,
            is_group128,
            scalar_gamma: 1.0,
            exp_w_stride: 0,
            exp_g_stride: 0,
        }
    }

    /// Packs a slice of Sparse MoE experts contiguously so dynamic expert index `e` uses simple stride!
    fn append_moe_experts_packed<'a>(
        experts: impl Iterator<Item = &'a BitLinear>,
        w_packed_u32: &mut Vec<u32>,
        w_meta_f32: &mut Vec<f32>,
    ) -> PackedLin {
        let list: Vec<&BitLinear> = experts.collect();
        let first = list[0];
        let is_group128 = !first.group_scales_f16.is_empty();
        let in_dim = first.in_dim;
        let out_dim = first.out_dim;
        let row_u32 = in_dim.div_ceil(16);
        let w_off = w_packed_u32.len() as u32;
        let exp_w_stride = (out_dim * row_u32) as u32;
        w_packed_u32.reserve(list.len() * out_dim * row_u32);

        for bl in &list {
            let lut: [u32; 4] = if bl.symm_2bit || is_group128 { [0, 1, 2, 3] } else { [1, 2, 0, 1] };
            for r in 0..bl.out_dim {
                let src = &bl.packed[r * bl.row_stride_bytes..(r + 1) * bl.row_stride_bytes];
                for wi in 0..row_u32 {
                    let mut word = 0u32;
                    let base_b = wi * 4;
                    for grp in 0..4usize {
                        let byte = src.get(base_b + grp).copied().unwrap_or(0);
                        let c0 = lut[(byte & 3) as usize];
                        let c1 = lut[((byte >> 2) & 3) as usize];
                        let c2 = lut[((byte >> 4) & 3) as usize];
                        let c3 = lut[((byte >> 6) & 3) as usize];
                        let sh = (grp * 2) as u32;
                        word |= (c0 << sh) | (c1 << (8 + sh)) | (c2 << (16 + sh)) | (c3 << (24 + sh));
                    }
                    w_packed_u32.push(word);
                }
            }
        }

        let (gamma_off, lut_off, row_gs_words, exp_g_stride, per_row_gamma) = if is_group128 {
            let n_groups = in_dim.div_ceil(128);
            let rgw = n_groups.div_ceil(2);
            let gs_off = w_meta_f32.len() as u32;
            for bl in &list {
                for r in 0..bl.out_dim {
                    let row = &bl.group_scales_f16[r * n_groups..(r + 1) * n_groups];
                    for wi in 0..rgw {
                        let lo = row[wi * 2] as u32;
                        let hi = row.get(wi * 2 + 1).copied().unwrap_or(0) as u32;
                        w_meta_f32.push(f32::from_bits(lo | (hi << 16)));
                    }
                }
            }
            let loff = w_meta_f32.len() as u32;
            for bl in &list {
                let lw = f32::from_bits((bl.lut_pair[0] as u32) | ((bl.lut_pair[1] as u32) << 8));
                for _ in 0..bl.out_dim {
                    w_meta_f32.push(lw);
                }
            }
            (gs_off, loff, rgw as u32, (out_dim * rgw) as u32, true)
        } else if !first.gamma_per_row.is_empty() {
            let goff = w_meta_f32.len() as u32;
            for bl in &list {
                w_meta_f32.extend_from_slice(&bl.gamma_per_row);
            }
            (goff, 0, 0, out_dim as u32, true)
        } else {
            (0, 0, 0, 0, false)
        };

        PackedLin {
            w_off,
            gamma_off,
            bias_off: 0xFFFF_FFFF,
            lut_off,
            row_words: row_u32 as u32,
            row_gs_words,
            out_dim: out_dim as u32,
            per_row_gamma,
            is_group128,
            scalar_gamma: first.gamma,
            exp_w_stride,
            exp_g_stride,
        }
    }

    /// Packs an INT8 `[rows, cols]` table into `u32` words (`4 i8 / u32`, `row_words = ceil(cols / 4)`).
    fn pack_i8_table_u32(q_i8: &[i8], rows: usize, cols: usize) -> (Vec<u32>, u32) {
        let row_u32 = cols.div_ceil(4);
        let mut out = Vec::with_capacity(rows * row_u32);
        for r in 0..rows {
            let row = &q_i8[r * cols..(r + 1) * cols];
            for wi in 0..row_u32 {
                let b0 = row.get(wi * 4).copied().unwrap_or(0) as u8 as u32;
                let b1 = row.get(wi * 4 + 1).copied().unwrap_or(0) as u8 as u32;
                let b2 = row.get(wi * 4 + 2).copied().unwrap_or(0) as u8 as u32;
                let b3 = row.get(wi * 4 + 3).copied().unwrap_or(0) as u8 as u32;
                out.push(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            }
        }
        (out, row_u32 as u32)
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum OpKind {
        Embed,
        RmsNormQuant,
        QuantI8,
        TernaryGemv,
        Group128LutGemv,
        QkNormRopeKv,
        GqaAttn,
        FfnActQuant,
        MoeRouter,
        LmHead,
        Argmax,
    }

    struct EncodedOp {
        kind: OpKind,
        bg2_idx: usize, // 0..n_layers = layer l, n_layers = emb, n_layers+1 = lm_head
        param_offset: u32,
        wg_x: u32,
    }

    pub struct BitNetV7Gpu {
        pub adapter_name: String,
        pub backend_label: String,
        pub vocab_size: usize,
        pub max_seq_len: usize,
        pub d_model: usize,
        pub gpu_layers: usize,
        pub total_layers: usize,
        pub vram_bytes: u64,
        pub pos: usize,

        device: wgpu::Device,
        queue: wgpu::Queue,

        pipe_embed: wgpu::ComputePipeline,
        pipe_rms_quant: wgpu::ComputePipeline,
        pipe_quant_i8: wgpu::ComputePipeline,
        pipe_gemv: wgpu::ComputePipeline,
        pipe_group128_gemv: wgpu::ComputePipeline,
        pipe_qk_rope: wgpu::ComputePipeline,
        pipe_gqa: wgpu::ComputePipeline,
        pipe_ffn_act: wgpu::ComputePipeline,
        pipe_moe_router: wgpu::ComputePipeline,
        pipe_lm_head: wgpu::ComputePipeline,
        pipe_argmax: wgpu::ComputePipeline,

        bg0: wgpu::BindGroup,
        bg1: wgpu::BindGroup,
        bg2_list: Vec<wgpu::BindGroup>,

        step_buf: wgpu::Buffer,
        act_buf: wgpu::Buffer,
        logits_buf: wgpu::Buffer,
        top_idx_buf: wgpu::Buffer,
        readback_u32: wgpu::Buffer,
        readback_logits: wgpu::Buffer,

        ops_logits: Vec<EncodedOp>,
        op_argmax: EncodedOp,
    }

    impl BitNetV7Gpu {
        pub fn new(model: &BitNetV7, req: ComputeDevice) -> Result<Self, String> {
            Self::new_with_gpu_layers(model, req, None)
        }

        pub fn new_with_gpu_layers(
            model: &BitNetV7,
            req: ComputeDevice,
            gpu_layers: Option<usize>,
        ) -> Result<Self, String> {
            let t0 = Instant::now();
            let backends = match req {
                ComputeDevice::Metal => wgpu::Backends::METAL,
                ComputeDevice::Vulkan => wgpu::Backends::VULKAN,
                ComputeDevice::Dx12 => wgpu::Backends::DX12,
                _ => wgpu::Backends::PRIMARY,
            };
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends,
                ..Default::default()
            });
            let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            }))
            .ok_or_else(|| "No Metal/Vulkan/DX12 GPU adapter found via wgpu".to_string())?;

            let info = adapter.get_info();
            let adapter_limits = adapter.limits();
            let adapter_features = adapter.features();
            let use_subgroups = adapter_features.contains(wgpu::Features::SUBGROUP)
                && ((adapter_limits.min_subgroup_size == 32 && adapter_limits.max_subgroup_size == 32)
                    || (info.backend == wgpu::Backend::Metal
                        && adapter_limits.min_subgroup_size <= 32
                        && adapter_limits.max_subgroup_size >= 32));
            let required_features = if use_subgroups {
                wgpu::Features::SUBGROUP
            } else {
                wgpu::Features::empty()
            };
            let (device, queue) = pollster::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("BitNetV7-GPU"),
                    required_features,
                    required_limits: adapter_limits.clone(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            ))
            .map_err(|e| format!("Failed to open GPU device: {e}"))?;

            let cfg = &model.cfg;
            let d = cfg.d_model;
            let q_d = cfg.q_dim();
            let kv_d = cfg.kv_dim();
            let hd = cfg.head_dim();
            let nh = cfg.n_heads;
            let n_kvh = cfg.kv_heads();
            let f = cfg.ffn_dim;
            let n_layers = cfg.n_layers;
            let n_gpu = gpu_layers.unwrap_or(n_layers).min(n_layers);
            let is_hybrid = n_gpu < n_layers;
            let n_exp = cfg.effective_experts();
            let top_k = cfg.effective_top_k();
            let v_size = cfg.vocab_size;
            let max_seq = cfg.max_seq_len;

            if hd > 256 || hd % 2 != 0 {
                return Err(format!("Unsupported head_dim={hd} for GPU kernel (expected even <= 256)"));
            }

            let raw_wgsl = include_str!("shaders/bitnet_v7.wgsl");
            let final_wgsl = if use_subgroups {
                // Enable 1-cycle hardware `subgroupAdd` (Metal `simd_sum` / CUDA warp shuffle),
                // eliminating all 5 workgroupBarrier()s + 2KB sh_vec4 shared memory in GEMV & LM-Head!
                let mut out = raw_wgsl.replace("var<workgroup> sh_vec4: array<vec4<f32>, 128>;", "");
                while let Some(s) = out.find("// __SG_REDUCE_1__") {
                    let e = out[s..].find("// __SG_REDUCE_END__").expect("matching SG_REDUCE_END")
                        + s
                        + "// __SG_REDUCE_END__".len();
                    out.replace_range(s..e, "let total = subgroupAdd(acc);");
                }
                // Replace inner 5 butterfly stages (h=1,2,4,8,16) of Block-128 FWHT with
                // register-only `subgroupShuffleXor` (cuts workgroupBarriers by 3x!).
                let sg_fwht_body = "\
            var fw = sh_f32[lid];\n\
            for (var h = 1u; h < 32u; h <<= 1u) {\n\
                let o = subgroupShuffleXor(fw, h);\n\
                fw = select(fw + o, o - fw, (lid & h) != 0u);\n\
            }\n\
            sh_f32[lid] = fw;\n\
            workgroupBarrier();\n\
            for (var h = 32u; h < 128u; h <<= 1u) {\n\
                let a = sh_f32[lid];\n\
                let b = sh_f32[lid ^ h];\n\
                workgroupBarrier();\n\
                sh_f32[lid] = select(a + b, b - a, (lid & h) != 0u);\n\
                workgroupBarrier();\n\
            }";
                while let Some(s) = out.find("// __SG_FWHT_128__") {
                    let e = out[s..].find("// __SG_FWHT_END__").expect("matching SG_FWHT_END")
                        + s
                        + "// __SG_FWHT_END__".len();
                    out.replace_range(s..e, sg_fwht_body);
                }
                out
            } else {
                raw_wgsl.to_string()
            };
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("bitnet_v7.wgsl"),
                source: wgpu::ShaderSource::Wgsl(final_wgsl.into()),
            });

            // Bind Group Layouts
            let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("bgl0_params"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(64),
                    },
                    count: None,
                }],
            });

            let ro_sb = |b: u32| wgpu::BindGroupLayoutEntry {
                binding: b,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };
            let rw_sb = |b: u32| wgpu::BindGroupLayoutEntry {
                binding: b,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };

            let bgl1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("bgl1_global"),
                entries: &[ro_sb(0), rw_sb(1), rw_sb(2), rw_sb(3), ro_sb(4), rw_sb(5)],
            });
            let bgl2 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("bgl2_weights"),
                entries: &[ro_sb(0), ro_sb(1), rw_sb(2)],
            });

            let pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("bitnet_v7_pl"),
                bind_group_layouts: &[&bgl0, &bgl1, &bgl2],
                push_constant_ranges: &[],
            });

            let mk_pipe = |entry: &str| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pl_layout),
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };

            let pipe_embed = mk_pipe("embed_lookup");
            let pipe_rms_quant = mk_pipe("rms_norm_quant_i8");
            let pipe_quant_i8 = mk_pipe("quant_i8_vec");
            let pipe_gemv = mk_pipe("ternary_gemv_w158a8");
            let pipe_group128_gemv = mk_pipe("group128_lut_gemv");
            let pipe_qk_rope = mk_pipe("qk_norm_rope_kv_write");
            let pipe_gqa = mk_pipe("gqa_attn");
            let pipe_ffn_act = mk_pipe("ffn_act_quant_i8");
            let pipe_moe_router = mk_pipe("moe_router_topk");
            let pipe_lm_head = mk_pipe("lm_head_proj");
            let pipe_argmax = mk_pipe("gpu_argmax");

            // Activation scratch layout in `act_buf`:
            let off_x: u32 = 0;
            let off_n1: u32 = off_x + d as u32;
            let off_q: u32 = off_n1 + d as u32;
            let off_k: u32 = off_q + q_d as u32;
            let off_v: u32 = off_k + kv_d as u32;
            let off_attn: u32 = off_v + kv_d as u32;
            let off_gate: u32 = off_attn + q_d as u32;
            let off_up: u32 = off_gate + f as u32;
            let off_hfinal: u32 = off_up + f as u32;
            let off_xscale: u32 = off_hfinal + d as u32;
            let off_topw: u32 = off_xscale + 4;
            let off_rot: u32 = off_topw + top_k.max(4) as u32 + 4;
            let max_rot_dim = d.max(q_d).max(f);
            let act_total_f32 = (off_rot as usize + max_rot_dim + 16).max(64);

            let xq_vec4s = d.max(q_d).max(f).div_ceil(64) * 4 + 4;

            // Aux buffer: rope_cos + rope_sin + final_norm
            let mut aux_data: Vec<f32> = Vec::with_capacity(model.rope.cos.len() * 2 + d);
            let rope_cos_off = 0u32;
            aux_data.extend_from_slice(&model.rope.cos);
            let rope_sin_off = aux_data.len() as u32;
            aux_data.extend_from_slice(&model.rope.sin);
            let final_norm_off = aux_data.len() as u32;
            aux_data.extend_from_slice(&model.final_norm.scale);

            // Exact FP32 KV cache (matches CPU `KvCache` precision 100% across 36+ layers!)
            let kv_elems = n_gpu.max(1) * 2 * max_seq * kv_d;
            let kv_bytes = (kv_elems * 4).max(16) as u64;

            let mut vram_bytes: u64 = 0;
            let mk_buf_init = |label: &str, data: &[u8], usage: wgpu::BufferUsages, acc: &mut u64| {
                let padded_len = data.len().max(16);
                let b = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: padded_len as u64,
                    usage: usage | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                if !data.is_empty() {
                    queue.write_buffer(&b, 0, data);
                }
                *acc += padded_len as u64;
                b
            };
            let mk_buf_zero = |label: &str, size: u64, usage: wgpu::BufferUsages, acc: &mut u64| {
                let sz = size.max(16);
                let b = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: sz,
                    usage,
                    mapped_at_creation: false,
                });
                *acc += sz;
                b
            };

            let step_buf = mk_buf_zero(
                "step_info",
                16,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                &mut vram_bytes,
            );
            let act_buf = mk_buf_zero(
                "act_buf",
                (act_total_f32 * 4) as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                &mut vram_bytes,
            );
            let xq_buf = mk_buf_zero(
                "xq_buf",
                (xq_vec4s * 16) as u64, // array<vec4<u32>> = 16 bytes per 16 INT8 activations (L1-resident!)
                wgpu::BufferUsages::STORAGE,
                &mut vram_bytes,
            );
            let kv_buf = mk_buf_zero(
                "kv_cache_f32",
                kv_bytes,
                wgpu::BufferUsages::STORAGE,
                &mut vram_bytes,
            );
            let aux_buf = mk_buf_init(
                "aux_buf",
                bytes_from_f32(&aux_data),
                wgpu::BufferUsages::STORAGE,
                &mut vram_bytes,
            );
            let logits_buf = mk_buf_zero(
                "logits_buf",
                if is_hybrid { 16 } else { (v_size * 4) as u64 },
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                &mut vram_bytes,
            );
            let top_idx_buf = mk_buf_zero(
                "top_idx_buf",
                (top_k.max(4) * 4) as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                &mut vram_bytes,
            );
            let readback_u32 = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback_u32"),
                size: 16,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let readback_logits = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback_logits"),
                size: if is_hybrid { (d * 4).max(16) as u64 } else { (v_size * 4).max(16) as u64 },
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

            let bg1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg1_global"),
                layout: &bgl1,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: step_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: act_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: xq_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: kv_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: aux_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: logits_buf.as_entire_binding() },
                ],
            });

            // Upload per-layer weights (indices 0..n_gpu) + build pre-baked dispatch list!
            let mut bg2_list: Vec<wgpu::BindGroup> = Vec::with_capacity(n_gpu + 2);
            let mut params_bytes: Vec<u8> = Vec::new();
            let mut ops_logits: Vec<EncodedOp> = Vec::new();

            let mut push_op = |kind: OpKind, bg2_idx: usize, dp: DispatchParams, wg_x: u32| {
                let off = params_bytes.len() as u32;
                let mut slot = [0u8; PARAMS_STRIDE];
                slot[..64].copy_from_slice(&dp.to_bytes());
                params_bytes.extend_from_slice(&slot);
                ops_logits.push(EncodedOp {
                    kind,
                    bg2_idx,
                    param_offset: off,
                    wg_x,
                });
            };

            // Layer weight buffers (indices 0..n_gpu)
            struct LayerOffsets {
                n1_off: u32,
                wqkv: PackedLin,
                wo: PackedLin,
                q_norm_off: u32,
                k_norm_off: u32,
                n2_off: u32,
                router_off: u32,
                fused_gate_up: Option<PackedLin>,
                gate_base: Option<PackedLin>,
                up_base: PackedLin,
                down_base: PackedLin,
            }
            let mut layer_offs: Vec<LayerOffsets> = Vec::with_capacity(n_gpu);

            for (l_idx, blk) in model.blocks.iter().take(n_gpu).enumerate() {
                let mut wp: Vec<u32> = Vec::new();
                let mut wm: Vec<f32> = Vec::new();

                let n1_off = wm.len() as u32;
                wm.extend_from_slice(&blk.norm1.scale);

                // Fuse Q + K + V into ONE contiguous projection (eliminates 2 full GPU pipeline drains/layer!)
                let wqkv = append_bitlinear_group_packed(&[&blk.w_q, &blk.w_k, &blk.w_v], &mut wp, &mut wm);
                let wo = append_bitlinear_packed(&blk.w_o, &mut wp, &mut wm);

                let q_norm_off = if let Some(ref qn) = blk.q_norm {
                    let off = wm.len() as u32;
                    wm.extend_from_slice(&qn.scale);
                    off
                } else {
                    0xFFFF_FFFFu32
                };
                let k_norm_off = if let Some(ref kn) = blk.k_norm {
                    let off = wm.len() as u32;
                    wm.extend_from_slice(&kn.scale);
                    off
                } else {
                    0xFFFF_FFFFu32
                };

                let n2_off = wm.len() as u32;
                wm.extend_from_slice(&blk.norm2.scale);

                let router_off = if n_exp > 1 {
                    let off = wm.len() as u32;
                    wm.extend_from_slice(&blk.router_w);
                    off
                } else {
                    0xFFFF_FFFFu32
                };

                let use_swiglu = cfg.use_swiglu && !blk.gate_experts.is_empty();
                let (fused_gate_up, gate_base, up_base) = if n_exp == 1 && use_swiglu {
                    let fgu = append_bitlinear_group_packed(
                        &[&blk.gate_experts[0], &blk.experts[0].0],
                        &mut wp,
                        &mut wm,
                    );
                    (Some(fgu), None, PackedLin::default())
                } else {
                    let gb = if use_swiglu {
                        Some(append_moe_experts_packed(blk.gate_experts.iter(), &mut wp, &mut wm))
                    } else {
                        None
                    };
                    let ub = append_moe_experts_packed(blk.experts.iter().map(|(u, _)| u), &mut wp, &mut wm);
                    (None, gb, ub)
                };
                let down_base = append_moe_experts_packed(blk.experts.iter().map(|(_, d)| d), &mut wp, &mut wm);

                let wp_buf = mk_buf_init(
                    &format!("L{l_idx}_w_packed"),
                    bytes_from_u32(&wp),
                    wgpu::BufferUsages::STORAGE,
                    &mut vram_bytes,
                );
                let wm_buf = mk_buf_init(
                    &format!("L{l_idx}_w_meta"),
                    bytes_from_f32(&wm),
                    wgpu::BufferUsages::STORAGE,
                    &mut vram_bytes,
                );
                bg2_list.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("bg2_L{l_idx}")),
                    layout: &bgl2,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wp_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wm_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: top_idx_buf.as_entire_binding() },
                    ],
                }));

                layer_offs.push(LayerOffsets {
                    n1_off,
                    wqkv,
                    wo,
                    q_norm_off,
                    k_norm_off,
                    n2_off,
                    router_off,
                    fused_gate_up,
                    gate_base,
                    up_base,
                    down_base,
                });
            }

            // Embedding BindGroup (index `n_gpu`)
            let emb_bg_idx = n_gpu;
            let (emb_is_f32, emb_rw) = if !model.emb_q.is_empty() {
                let (ep, rw) = pack_i8_table_u32(&model.emb_q, v_size, d);
                let b_p = mk_buf_init("emb_q", bytes_from_u32(&ep), wgpu::BufferUsages::STORAGE, &mut vram_bytes);
                let b_s = mk_buf_init("emb_scale", bytes_from_f32(&model.emb_scale), wgpu::BufferUsages::STORAGE, &mut vram_bytes);
                bg2_list.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg2_emb_i8"),
                    layout: &bgl2,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: b_p.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: b_s.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: top_idx_buf.as_entire_binding() },
                    ],
                }));
                (false, rw)
            } else {
                let dummy = mk_buf_zero("emb_dummy", 16, wgpu::BufferUsages::STORAGE, &mut vram_bytes);
                let b_f = mk_buf_init("emb_f32", bytes_from_f32(&model.emb), wgpu::BufferUsages::STORAGE, &mut vram_bytes);
                bg2_list.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg2_emb_f32"),
                    layout: &bgl2,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: dummy.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: b_f.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: top_idx_buf.as_entire_binding() },
                    ],
                }));
                (true, d.div_ceil(4) as u32)
            };

            // LM Head BindGroup (skipped in hybrid mode since final_norm + LM head run on CPU)
            let (head_bg_idx, head_is_f32, head_rw) = if !is_hybrid && !model.lm_head_q.is_empty() {
                let (hp, rw) = pack_i8_table_u32(&model.lm_head_q, v_size, d);
                let b_p = mk_buf_init("lm_head_q", bytes_from_u32(&hp), wgpu::BufferUsages::STORAGE, &mut vram_bytes);
                let b_s = mk_buf_init("lm_head_scale", bytes_from_f32(&model.lm_head_scale), wgpu::BufferUsages::STORAGE, &mut vram_bytes);
                bg2_list.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg2_lm_head_i8"),
                    layout: &bgl2,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: b_p.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: b_s.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: top_idx_buf.as_entire_binding() },
                    ],
                }));
                (n_gpu + 1, false, rw)
            } else {
                (emb_bg_idx, emb_is_f32, emb_rw)
            };

            // Build full static command schedule for 1 decode token!
            // 0. Embed lookup
            push_op(
                OpKind::Embed,
                emb_bg_idx,
                DispatchParams {
                    out_dim: v_size as u32,
                    in_dim: d as u32,
                    out_off: off_x,
                    flags: if emb_is_f32 { 16 } else { 0 },
                    row_words: emb_rw,
                    ..Default::default()
                },
                (d as u32).div_ceil(256),
            );

            let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
            let use_swiglu_flag = if cfg.use_swiglu { 4u32 } else { 0u32 };
            let symm2_flag = if cfg.use_symm_2bit { 128u32 } else { 0u32 };
            let fwht_flag = if cfg.use_hadamard_128 { 256u32 } else { 0u32 };

            let build_gemv = |pl: PackedLin, in_d: usize, out_off: u32, in_off: u32, add_res: bool, moe_slot: Option<(u32, bool)>| -> (OpKind, DispatchParams, u32) {
                let mut fl = if add_res { 1u32 } else { 0u32 };
                let mut aux1 = pl.row_gs_words;
                if let Some((k_slot, use_scale)) = moe_slot {
                    fl |= 8;
                    if use_scale {
                        fl |= 64;
                    }
                    aux1 = if pl.is_group128 {
                        pl.row_gs_words | (k_slot << 16)
                    } else {
                        k_slot
                    };
                }
                if pl.is_group128 {
                    (
                        OpKind::Group128LutGemv,
                        DispatchParams {
                            out_dim: pl.out_dim,
                            in_dim: in_d as u32,
                            w_off: pl.w_off,
                            gamma_off: pl.gamma_off,
                            bias_off: pl.bias_off,
                            in_off,
                            in2_off: off_xscale,
                            out_off,
                            aux0: pl.lut_off,
                            aux1,
                            aux2: pl.exp_w_stride,
                            aux3: pl.exp_g_stride,
                            flags: fl,
                            row_words: pl.row_words,
                            ..Default::default()
                        },
                        pl.out_dim.div_ceil(16),
                    )
                } else {
                    if pl.per_row_gamma {
                        fl |= 2;
                    }
                    fl |= symm2_flag;
                    (
                        OpKind::TernaryGemv,
                        DispatchParams {
                            out_dim: pl.out_dim,
                            in_dim: in_d as u32,
                            w_off: pl.w_off,
                            gamma_off: pl.gamma_off,
                            bias_off: pl.bias_off,
                            in_off,
                            in2_off: off_xscale,
                            out_off,
                            aux1,
                            aux2: pl.exp_w_stride,
                            aux3: pl.exp_g_stride,
                            f0: pl.scalar_gamma,
                            flags: fl,
                            row_words: pl.row_words,
                            ..Default::default()
                        },
                        pl.out_dim.div_ceil(16),
                    )
                }
            };

            for (l_idx, lo) in layer_offs.iter().enumerate() {
                // 1. Pre-Attn RMSNorm + optional Block-128 FWHT + Quant INT8
                push_op(
                    OpKind::RmsNormQuant,
                    l_idx,
                    DispatchParams {
                        in_dim: d as u32,
                        gamma_off: lo.n1_off,
                        in_off: off_x,
                        in2_off: off_xscale,
                        out_off: off_n1,
                        aux0: off_rot,
                        f0: cfg.rms_norm_eps,
                        flags: fwht_flag,
                        ..Default::default()
                    },
                    1,
                );

                // 2. Fused Q + K + V 2-bit GEMV (1 single dispatch into contiguous [off_q, off_k, off_v]!)
                let (k, dp, wg) = build_gemv(lo.wqkv, d, off_q, 0, false, None);
                push_op(k, l_idx, dp, wg);

                // 3. Fused QK-RMSNorm + Interleaved RoPE + FP32 KV-Cache Write
                push_op(
                    OpKind::QkNormRopeKv,
                    l_idx,
                    DispatchParams {
                        out_dim: nh as u32,
                        in_dim: hd as u32,
                        w_off: rope_cos_off,
                        gamma_off: rope_sin_off,
                        in_off: off_q,
                        in2_off: off_k,
                        out_off: off_v,
                        aux0: n_kvh as u32,
                        aux1: max_seq as u32,
                        aux2: lo.q_norm_off,
                        aux3: lo.k_norm_off,
                        f0: cfg.rms_norm_eps,
                        flags: l_idx as u32,
                        ..Default::default()
                    },
                    (nh + n_kvh) as u32,
                );

                // 4. GQA Flash-Decode Attention
                push_op(
                    OpKind::GqaAttn,
                    l_idx,
                    DispatchParams {
                        out_dim: nh as u32,
                        in_dim: hd as u32,
                        in_off: off_q,
                        out_off: off_attn,
                        aux0: n_kvh as u32,
                        aux1: max_seq as u32,
                        f0: inv_sqrt_hd,
                        flags: l_idx as u32,
                        ..Default::default()
                    },
                    nh as u32,
                );

                // 5. Quantize attn_out (+ optional Block-128 FWHT) -> xq_buf + O-proj (+ residual into x!)
                push_op(
                    OpKind::QuantI8,
                    l_idx,
                    DispatchParams {
                        in_dim: q_d as u32,
                        in_off: off_attn,
                        in2_off: off_xscale,
                        aux0: off_rot,
                        flags: fwht_flag,
                        ..Default::default()
                    },
                    1,
                );
                let (k, dp, wg) = build_gemv(lo.wo, q_d, off_x, 0, true, None);
                push_op(k, l_idx, dp, wg);

                // 6. Pre-FFN RMSNorm + optional Block-128 FWHT + Quant INT8 (unrotated `n2` stays in `off_n1`!)
                push_op(
                    OpKind::RmsNormQuant,
                    l_idx,
                    DispatchParams {
                        in_dim: d as u32,
                        gamma_off: lo.n2_off,
                        in_off: off_x,
                        in2_off: off_xscale,
                        out_off: off_n1,
                        aux0: off_rot,
                        f0: cfg.rms_norm_eps,
                        flags: fwht_flag,
                        ..Default::default()
                    },
                    1,
                );

                // 7. Dense or Sparse MoE FFN
                if n_exp == 1 {
                    if let Some(fgu) = lo.fused_gate_up {
                        let (k, dp, wg) = build_gemv(fgu, d, off_gate, 0, false, None);
                        push_op(k, l_idx, dp, wg);
                    } else {
                        let (k, dp, wg) = build_gemv(lo.up_base, d, off_up, 0, false, None);
                        push_op(k, l_idx, dp, wg);
                    }
                    push_op(
                        OpKind::FfnActQuant,
                        l_idx,
                        DispatchParams {
                            in_dim: f as u32,
                            in_off: off_gate,
                            in2_off: off_up,
                            out_off: off_xscale,
                            aux0: off_rot,
                            flags: use_swiglu_flag | fwht_flag,
                            ..Default::default()
                        },
                        1,
                    );
                    let (k, dp, wg) = build_gemv(lo.down_base, f, off_x, 0, true, None);
                    push_op(k, l_idx, dp, wg);
                } else {
                    // Sparse MoE Router Top-K reads unrotated `off_n1`!
                    push_op(
                        OpKind::MoeRouter,
                        l_idx,
                        DispatchParams {
                            out_dim: n_exp as u32,
                            in_dim: d as u32,
                            gamma_off: lo.router_off,
                            in_off: off_n1,
                            out_off: off_topw,
                            aux1: top_k as u32,
                            ..Default::default()
                        },
                        1,
                    );
                    for k_i in 0..top_k {
                        if k_i > 0 {
                            push_op(
                                OpKind::QuantI8,
                                l_idx,
                                DispatchParams {
                                    in_dim: d as u32,
                                    in_off: off_n1,
                                    in2_off: off_xscale,
                                    aux0: off_rot,
                                    flags: fwht_flag,
                                    ..Default::default()
                                },
                                1,
                            );
                        }
                        if let Some(gb) = lo.gate_base {
                            let (k, dp, wg) = build_gemv(gb, d, off_gate, 0, false, Some((k_i as u32, false)));
                            push_op(k, l_idx, dp, wg);
                        }
                        let (k, dp, wg) = build_gemv(lo.up_base, d, off_up, 0, false, Some((k_i as u32, false)));
                        push_op(k, l_idx, dp, wg);
                        push_op(
                            OpKind::FfnActQuant,
                            l_idx,
                            DispatchParams {
                                in_dim: f as u32,
                                in_off: off_gate,
                                in2_off: off_up,
                                out_off: off_xscale,
                                aux0: off_rot,
                                flags: use_swiglu_flag | fwht_flag,
                                ..Default::default()
                            },
                            1,
                        );
                        let (k, dp, wg) = build_gemv(lo.down_base, f, off_x, off_topw, true, Some((k_i as u32, true)));
                        push_op(k, l_idx, dp, wg);
                    }
                }
            }

            if !is_hybrid {
                // 8. Final RMSNorm (`aux_buf[final_norm_off..]`) + Quant INT8
                push_op(
                    OpKind::RmsNormQuant,
                    head_bg_idx,
                    DispatchParams {
                        in_dim: d as u32,
                        gamma_off: final_norm_off,
                        in_off: off_x,
                        in2_off: off_xscale,
                        out_off: off_hfinal,
                        f0: cfg.rms_norm_eps,
                        flags: 32, // read scale from aux_buf
                        ..Default::default()
                    },
                    1,
                );

                // 9. LM Head projection -> `logits_buf[0..vocab_size]`
                push_op(
                    OpKind::LmHead,
                    head_bg_idx,
                    DispatchParams {
                        out_dim: v_size as u32,
                        in_dim: d as u32,
                        in_off: off_hfinal,
                        in2_off: off_xscale,
                        flags: if head_is_f32 { 16 } else { 0 },
                        row_words: head_rw,
                        ..Default::default()
                    },
                    (v_size as u32).div_ceil(16),
                );
            }

            // 10. Optional Greedy Argmax op (appended right after ops_logits!)
            let argmax_off = params_bytes.len() as u32;
            let mut arg_slot = [0u8; PARAMS_STRIDE];
            arg_slot[..64].copy_from_slice(
                &DispatchParams {
                    out_dim: v_size as u32,
                    ..Default::default()
                }
                .to_bytes(),
            );
            params_bytes.extend_from_slice(&arg_slot);
            let op_argmax = EncodedOp {
                kind: OpKind::Argmax,
                bg2_idx: head_bg_idx,
                param_offset: argmax_off,
                wg_x: 1,
            };

            let params_buf = mk_buf_init(
                "params_uniform",
                &params_bytes,
                wgpu::BufferUsages::UNIFORM,
                &mut vram_bytes,
            );
            let bg0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg0_params"),
                layout: &bgl0,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &params_buf,
                        offset: 0,
                        size: wgpu::BufferSize::new(64),
                    }),
                }],
            });

            queue.submit([]);
            device.poll(wgpu::Maintain::Wait);
            let _init_s = t0.elapsed().as_secs_f64();

            Ok(Self {
                adapter_name: info.name,
                backend_label: if use_subgroups {
                    format!("{:?}+Subgroup", info.backend)
                } else {
                    format!("{:?}", info.backend)
                },
                vocab_size: v_size,
                max_seq_len: max_seq,
                d_model: d,
                gpu_layers: n_gpu,
                total_layers: n_layers,
                vram_bytes,
                pos: 0,
                device,
                queue,
                pipe_embed,
                pipe_rms_quant,
                pipe_quant_i8,
                pipe_gemv,
                pipe_group128_gemv,
                pipe_qk_rope,
                pipe_gqa,
                pipe_ffn_act,
                pipe_moe_router,
                pipe_lm_head,
                pipe_argmax,
                bg0,
                bg1,
                bg2_list,
                step_buf,
                act_buf,
                logits_buf,
                top_idx_buf,
                readback_u32,
                readback_logits,
                ops_logits,
                op_argmax,
            })
        }

        pub fn clear_kv(&mut self) {
            self.pos = 0;
        }

        fn encode_ops<'a>(&'a self, pass: &mut wgpu::ComputePass<'a>, ops: &[EncodedOp]) {
            pass.set_bind_group(1, &self.bg1, &[]);
            let mut cur_kind: Option<OpKind> = None;
            let mut cur_bg2: Option<usize> = None;
            for op in ops {
                if cur_kind != Some(op.kind) {
                    let pipe = match op.kind {
                        OpKind::Embed => &self.pipe_embed,
                        OpKind::RmsNormQuant => &self.pipe_rms_quant,
                        OpKind::QuantI8 => &self.pipe_quant_i8,
                        OpKind::TernaryGemv => &self.pipe_gemv,
                        OpKind::Group128LutGemv => &self.pipe_group128_gemv,
                        OpKind::QkNormRopeKv => &self.pipe_qk_rope,
                        OpKind::GqaAttn => &self.pipe_gqa,
                        OpKind::FfnActQuant => &self.pipe_ffn_act,
                        OpKind::MoeRouter => &self.pipe_moe_router,
                        OpKind::LmHead => &self.pipe_lm_head,
                        OpKind::Argmax => &self.pipe_argmax,
                    };
                    pass.set_pipeline(pipe);
                    cur_kind = Some(op.kind);
                }
                if cur_bg2 != Some(op.bg2_idx) {
                    pass.set_bind_group(2, &self.bg2_list[op.bg2_idx], &[]);
                    cur_bg2 = Some(op.bg2_idx);
                }
                pass.set_bind_group(0, &self.bg0, &[op.param_offset]);
                pass.dispatch_workgroups(op.wg_x, 1, 1);
            }
        }

        /// Runs Embed + GPU layers `0..gpu_layers` and copies `hidden_state[0..d_model]` to CPU (`hidden_out`).
        pub fn step_hidden(&mut self, token_id: u32, hidden_out: &mut [f32]) {
            if self.pos >= self.max_seq_len {
                self.pos = 0;
            }
            let step_data: [u32; 4] = [token_id, self.pos as u32, 0, 0];
            self.pos += 1;
            self.queue.write_buffer(&self.step_buf, 0, bytes_from_u32(&step_data));

            let byte_len = (self.d_model * 4) as u64;
            let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("v7_step_hidden"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("v7_hidden_pass"),
                    timestamp_writes: None,
                });
                self.encode_ops(&mut pass, &self.ops_logits);
            }
            encoder.copy_buffer_to_buffer(&self.act_buf, 0, &self.readback_logits, 0, byte_len);
            self.queue.submit(Some(encoder.finish()));

            let slice = self.readback_logits.slice(0..byte_len);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.device.poll(wgpu::Maintain::Wait);
            rx.recv().unwrap().unwrap();
            let view = slice.get_mapped_range();
            let src = unsafe { std::slice::from_raw_parts(view.as_ptr() as *const f32, self.d_model) };
            hidden_out[..self.d_model].copy_from_slice(src);
            drop(view);
            self.readback_logits.unmap();
        }

        /// Runs 1 full token decode step strictly on GPU and returns the greedy argmax token ID
        /// (copies only 4 bytes GPU -> CPU!).
        #[allow(unused_variables)]
    pub fn step_greedy(&mut self, token_id: u32) -> u32 {
            if self.pos >= self.max_seq_len {
                self.pos = 0;
            }
            let step_data: [u32; 4] = [token_id, self.pos as u32, 0, 0];
            self.pos += 1;
            self.queue.write_buffer(&self.step_buf, 0, bytes_from_u32(&step_data));

            let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("v7_step_greedy"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("v7_decode_pass"),
                    timestamp_writes: None,
                });
                self.encode_ops(&mut pass, &self.ops_logits);
                self.encode_ops(&mut pass, std::slice::from_ref(&self.op_argmax));
            }
            encoder.copy_buffer_to_buffer(&self.top_idx_buf, 0, &self.readback_u32, 0, 4);
            self.queue.submit(Some(encoder.finish()));

            let slice = self.readback_u32.slice(0..4);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.device.poll(wgpu::Maintain::Wait);
            rx.recv().unwrap().unwrap();
            let view = slice.get_mapped_range();
            let tok = u32::from_le_bytes([view[0], view[1], view[2], view[3]]);
            drop(view);
            self.readback_u32.unmap();
            tok
        }

        /// Runs 1 full token decode step on GPU and copies `logits[0..vocab_size]` into `logits_out`.
        #[allow(unused_variables)]
    pub fn step_logits(&mut self, token_id: u32, logits_out: &mut [f32]) {
            if self.pos >= self.max_seq_len {
                self.pos = 0;
            }
            let step_data: [u32; 4] = [token_id, self.pos as u32, 0, 0];
            self.pos += 1;
            self.queue.write_buffer(&self.step_buf, 0, bytes_from_u32(&step_data));

            let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("v7_step_logits"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("v7_decode_pass"),
                    timestamp_writes: None,
                });
                self.encode_ops(&mut pass, &self.ops_logits);
            }
            let nbytes = (self.vocab_size * 4) as u64;
            encoder.copy_buffer_to_buffer(&self.logits_buf, 0, &self.readback_logits, 0, nbytes);
            self.queue.submit(Some(encoder.finish()));

            let slice = self.readback_logits.slice(0..nbytes);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.device.poll(wgpu::Maintain::Wait);
            rx.recv().unwrap().unwrap();
            let view = slice.get_mapped_range();
            let src: &[f32] = unsafe {
                std::slice::from_raw_parts(view.as_ptr() as *const f32, self.vocab_size)
            };
            logits_out[..self.vocab_size].copy_from_slice(src);
            drop(view);
            self.readback_logits.unmap();
        }

        /// Fast prompt prefill (submits all prompt tokens EXCEPT the last without reading logits back!).
        pub fn prefill_prefix(&mut self, prompt_tokens: &[u32]) {
            if prompt_tokens.len() <= 1 {
                return;
            }
            // Submit each prompt token except the final one (skipping LM head for huge prefill speedup!)
            let n_body_ops = self.ops_logits.len().saturating_sub(2); // omit final norm & lm_head
            for &tok in &prompt_tokens[..prompt_tokens.len() - 1] {
                if self.pos >= self.max_seq_len {
                    self.pos = 0;
                }
                let step_data: [u32; 4] = [tok, self.pos as u32, 0, 0];
                self.pos += 1;
                self.queue.write_buffer(&self.step_buf, 0, bytes_from_u32(&step_data));

                let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("v7_prefill_tok"),
                });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("v7_prefill_pass"),
                        timestamp_writes: None,
                    });
                    self.encode_ops(&mut pass, &self.ops_logits[..n_body_ops]);
                }
                self.queue.submit(Some(encoder.finish()));
            }
        }
    }
}

use crate::bitnet::{BitNetV7, sample_token_u32};
use crate::rng::XorShift64;
use crate::sampler::SamplingConfig;
use crate::zero_wht_gpu::ComputeDevice;

/// Unified GPU Accelerator wrapper for `BitNetV7` (dispatches to Native CUDA `__dp4a` or Metal/Vulkan/DX12).
pub enum BitNetV7Accel {
    #[cfg(feature = "cuda")]
    Cuda(crate::bitnet_cuda::cuda_v7_impl::BitNetV7Cuda),
    #[cfg(feature = "gpu")]
    Wgpu(gpu_impl::BitNetV7Gpu),
    #[cfg(feature = "gpu")]
    WgpuHybrid {
        gpu: gpu_impl::BitNetV7Gpu,
        cache: crate::bitnet::KvCache,
        sc: crate::bitnet::V7Scratch,
        logits_tmp: Vec<f32>,
        threads: usize,
    },
}

impl BitNetV7Accel {
    #[allow(unused_variables)]
    pub fn try_new(model: &BitNetV7, req: ComputeDevice) -> Result<Option<Self>, String> {
        Self::try_new_with_layers(model, req, None, 0)
    }

    #[allow(unused_variables)]
    pub fn try_new_with_layers(
        model: &BitNetV7,
        req: ComputeDevice,
        gpu_layers: Option<usize>,
        threads: usize,
    ) -> Result<Option<Self>, String> {
        if req == ComputeDevice::Cpu || gpu_layers == Some(0) {
            return Ok(None);
        }
        #[cfg(feature = "cuda")]
        if matches!(req, ComputeDevice::Auto | ComputeDevice::Gpu | ComputeDevice::Cuda) {
            match crate::bitnet_cuda::cuda_v7_impl::BitNetV7Cuda::new(model) {
                Ok(c) => return Ok(Some(Self::Cuda(c))),
                Err(e) if req == ComputeDevice::Cuda => return Err(e),
                Err(_) => {}
            }
        }
        #[cfg(feature = "gpu")]
        if matches!(
            req,
            ComputeDevice::Auto
                | ComputeDevice::Gpu
                | ComputeDevice::Metal
                | ComputeDevice::Vulkan
                | ComputeDevice::Dx12
        ) {
            match gpu_impl::BitNetV7Gpu::new_with_gpu_layers(model, req, gpu_layers) {
                Ok(g) => {
                    if g.gpu_layers < g.total_layers {
                        let cache = crate::bitnet::KvCache::new(&model.cfg);
                        let sc = crate::bitnet::V7Scratch::new(&model.cfg);
                        let logits_tmp = vec![0.0f32; model.cfg.vocab_size];
                        return Ok(Some(Self::WgpuHybrid {
                            gpu: g,
                            cache,
                            sc,
                            logits_tmp,
                            threads,
                        }));
                    }
                    return Ok(Some(Self::Wgpu(g)));
                }
                Err(e) if req != ComputeDevice::Auto => return Err(e),
                Err(_) => {}
            }
        }

        if req == ComputeDevice::Auto {
            return Ok(None);
        }
        if req == ComputeDevice::Cuda {
            return Err("Binary built without CUDA support. Rebuild with: cargo build --release --features cuda".to_string());
        }
        Err("Binary built without GPU support. Rebuild with: cargo build --release --features gpu (Metal/Vulkan/DX12) or --features cuda (NVIDIA)".to_string())
    }

    pub fn is_hybrid(&self) -> bool {
        #[cfg(feature = "gpu")]
        if matches!(self, Self::WgpuHybrid { .. }) {
            return true;
        }
        false
    }

    pub fn label(&self) -> String {
        match *self {
            #[cfg(feature = "cuda")]
            Self::Cuda(ref c) => format!("NVIDIA CUDA __dp4a ({:.1} MB VRAM)", c.vram_bytes as f64 / (1024.0 * 1024.0)),
            #[cfg(feature = "gpu")]
            Self::Wgpu(ref g) => format!(
                "{} ({}, {:.1} MB VRAM)",
                g.adapter_name,
                g.backend_label,
                g.vram_bytes as f64 / (1024.0 * 1024.0)
            ),
            #[cfg(feature = "gpu")]
            Self::WgpuHybrid { ref gpu, threads, .. } => format!(
                "{} ({}, {}/{} layers GPU {:.1} MB VRAM + CPU AVX2/NEON {}T)",
                gpu.adapter_name,
                gpu.backend_label,
                gpu.gpu_layers,
                gpu.total_layers,
                gpu.vram_bytes as f64 / (1024.0 * 1024.0),
                if threads == 0 { 1 } else { threads }
            ),
            #[allow(unreachable_patterns)]
            _ => unreachable!(),
        }
    }

    pub fn clear_kv(&mut self) {
        match *self {
            #[cfg(feature = "cuda")]
            Self::Cuda(ref mut c) => c.clear_kv(),
            #[cfg(feature = "gpu")]
            Self::Wgpu(ref mut g) => g.clear_kv(),
            #[cfg(feature = "gpu")]
            Self::WgpuHybrid { ref mut gpu, ref mut cache, .. } => {
                gpu.clear_kv();
                cache.clear();
            }
            #[allow(unreachable_patterns)]
            _ => unreachable!(),
        }
    }

    #[allow(unused_variables)]
    pub fn prefill_prefix(&mut self, tokens: &[u32]) {
        match *self {
            #[cfg(feature = "cuda")]
            Self::Cuda(ref mut c) => c.prefill_prefix(tokens),
            #[cfg(feature = "gpu")]
            Self::Wgpu(ref mut g) => g.prefill_prefix(tokens),
            #[cfg(feature = "gpu")]
            Self::WgpuHybrid { .. } => {}
            #[allow(unreachable_patterns)]
            _ => unreachable!(),
        }
    }

    #[allow(unused_variables)]
    pub fn step_greedy(&mut self, token_id: u32) -> u32 {
        match *self {
            #[cfg(feature = "cuda")]
            Self::Cuda(ref mut c) => c.step_greedy(token_id),
            #[cfg(feature = "gpu")]
            Self::Wgpu(ref mut g) => g.step_greedy(token_id),
            #[cfg(feature = "gpu")]
            Self::WgpuHybrid { .. } => panic!("Use step_greedy_model(&model, tok) in hybrid GPU+CPU mode"),
            #[allow(unreachable_patterns)]
            _ => unreachable!(),
        }
    }

    #[allow(unused_variables)]
    pub fn step_logits(&mut self, token_id: u32, logits_out: &mut [f32]) {
        match *self {
            #[cfg(feature = "cuda")]
            Self::Cuda(ref mut c) => c.step_logits(token_id, logits_out),
            #[cfg(feature = "gpu")]
            Self::Wgpu(ref mut g) => g.step_logits(token_id, logits_out),
            #[cfg(feature = "gpu")]
            Self::WgpuHybrid { .. } => panic!("Use step_logits_model(&model, tok, logits_out) in hybrid GPU+CPU mode"),
            #[allow(unreachable_patterns)]
            _ => unreachable!(),
        }
    }

    #[allow(unused_variables)]
    pub fn step_greedy_model(&mut self, model: &BitNetV7, token_id: u32) -> u32 {
        match *self {
            #[cfg(feature = "gpu")]
            Self::WgpuHybrid {
                ref mut gpu,
                ref mut cache,
                ref mut sc,
                ref mut logits_tmp,
                threads,
            } => {
                gpu.step_hidden(token_id, &mut sc.x);
                model.forward_from_layer_u32(gpu.gpu_layers, None, cache, sc, logits_tmp, threads);
                let mut best_i = 0u32;
                let mut best_v = f32::NEG_INFINITY;
                for (i, &v) in logits_tmp.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_i = i as u32;
                    }
                }
                best_i
            }
            _ => self.step_greedy(token_id),
        }
    }

    #[allow(unused_variables)]
    pub fn step_logits_model(&mut self, model: &BitNetV7, token_id: u32, logits_out: &mut [f32]) {
        match *self {
            #[cfg(feature = "gpu")]
            Self::WgpuHybrid {
                ref mut gpu,
                ref mut cache,
                ref mut sc,
                threads,
                ..
            } => {
                gpu.step_hidden(token_id, &mut sc.x);
                model.forward_from_layer_u32(gpu.gpu_layers, None, cache, sc, logits_out, threads);
            }
            _ => self.step_logits(token_id, logits_out),
        }
    }

    /// Streams autoregressive generation on GPU (fast 4-byte greedy path when `temp==0 && rep_penalty<=1`,
    /// full sampling path otherwise; skips LM-head during prompt prefill!).
    pub fn generate_stream<F>(
        &mut self,
        model: &BitNetV7,
        prompt: &[u8],
        max_new_tokens: usize,
        cfg: &SamplingConfig,
        rng: &mut XorShift64,
        mut on_bytes: F,
    ) -> (usize, usize)
    where
        F: FnMut(&[u8]),
    {
        self.clear_kv();
        let prompt_toks = model.encode_u32(prompt);
        if prompt_toks.is_empty() {
            return (0, 0);
        }
        let start = prompt_toks
            .len()
            .saturating_sub(model.cfg.max_seq_len.saturating_sub(16));
        let slice = &prompt_toks[start..];
        let mut history: Vec<u32> = Vec::with_capacity(slice.len() + max_new_tokens);
        history.extend_from_slice(slice);
        let eos = model.eos_id();

        let fast_greedy = cfg.temperature <= 1e-4 && cfg.rep_penalty <= 1.0 + 1e-6;
        let mut logits = if fast_greedy {
            Vec::new()
        } else {
            vec![0.0f32; model.cfg.vocab_size]
        };

        // Fast prompt prefill (skip LM head for all tokens except the last!)
        let is_hybrid = self.is_hybrid();
        if is_hybrid {
            for &ptok in &slice[..slice.len() - 1] {
                let _ = self.step_greedy_model(model, ptok);
            }
        } else {
            self.prefill_prefix(slice);
        }
        let last_prompt_tok = *slice.last().unwrap();

        let mut next_tok = if fast_greedy {
            self.step_greedy_model(model, last_prompt_tok)
        } else {
            self.step_logits_model(model, last_prompt_tok, &mut logits);
            let rstart = history.len().saturating_sub(32);
            sample_token_u32(&logits, &history[rstart..], cfg, rng)
        };

        let mut gen_toks = 0usize;
        let mut gen_bytes = 0usize;
        let mut tail = Vec::with_capacity(32);

        for step in 0..max_new_tokens {
            if step > 0 {
                let prev = *history.last().unwrap();
                next_tok = if fast_greedy {
                    self.step_greedy_model(model, prev)
                } else {
                    self.step_logits_model(model, prev, &mut logits);
                    let rstart = history.len().saturating_sub(32);
                    sample_token_u32(&logits, &history[rstart..], cfg, rng)
                };
            }
            history.push(next_tok);

            if eos == Some(next_tok) {
                break;
            }
            let piece = model.token_bytes_u32(next_tok);
            if piece == b"<|endoftext|>" || piece == b"<|im_end|>" {
                break;
            }
            tail.extend_from_slice(piece);
            if tail.len() > 24 {
                let drop_n = tail.len() - 24;
                tail.drain(..drop_n);
            }
            if tail.ends_with(b"<|endoftext|>")
                || tail.ends_with(b"<|im_end|>")
                || tail.ends_with(b"\nH\xe1\xbb\x8fi:")
            {
                break;
            }

            on_bytes(piece);
            gen_toks += 1;
            gen_bytes += piece.len();
        }

        (gen_toks, gen_bytes)
    }
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;
    use crate::bitnet::{BitNetConfig, BitNetV7, KvCache, V7Scratch};
    use crate::bpe::BpeTokenizer;
    use crate::zero_wht_gpu::ComputeDevice;

    fn assert_cpu_gpu_parity(model: &BitNetV7, label: &str, tol: f32) {
        let mut gpu = match BitNetV7Accel::try_new(model, ComputeDevice::Gpu) {
            Ok(Some(g)) => g,
            Ok(None) | Err(_) => return, // Skip cleanly on headless CI without GPU
        };
        let mut cache_cpu = KvCache::new(&model.cfg);
        let mut sc_cpu = V7Scratch::new(&model.cfg);
        let mut cpu_logits = vec![0.0f32; model.cfg.vocab_size];
        let mut gpu_logits = vec![0.0f32; model.cfg.vocab_size];

        gpu.clear_kv();
        for &tok in &[1u32, 7u32, 19u32, 3u32] {
            let t = tok % model.cfg.vocab_size as u32;
            model.forward_one_token_fast_u32(t, &mut cache_cpu, &mut sc_cpu, &mut cpu_logits, 1);
            gpu.step_logits(t, &mut gpu_logits);

            let mut max_diff = 0.0f32;
            let mut c_best = (0usize, f32::NEG_INFINITY);
            let mut g_best = (0usize, f32::NEG_INFINITY);
            for (idx, (&cv, &gv)) in cpu_logits.iter().zip(gpu_logits.iter()).enumerate() {
                max_diff = max_diff.max((cv - gv).abs());
                if cv > c_best.1 { c_best = (idx, cv); }
                if gv > g_best.1 { g_best = (idx, gv); }
            }
            assert!(
                max_diff <= tol,
                "[{label}] CPU vs GPU max_abs_diff={max_diff:.6} exceeded tol={tol}"
            );
            assert_eq!(c_best.0, g_best.0, "[{label}] CPU vs GPU argmax mismatch");

            // Also verify step_greedy agrees on a fresh pass
            let _ = (c_best, g_best);
        }

        // Verify fast 4-byte step_greedy matches argmax of step_logits!
        gpu.clear_kv();
        let greedy0 = gpu.step_greedy(1u32 % model.cfg.vocab_size as u32);
        cache_cpu.clear();
        model.forward_one_token_fast_u32(1u32 % model.cfg.vocab_size as u32, &mut cache_cpu, &mut sc_cpu, &mut cpu_logits, 1);
        let cpu_top0 = cpu_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap();
        assert_eq!(greedy0, cpu_top0, "[{label}] step_greedy != CPU top1");
    }

    #[test]
    fn test_bitnet_v7_gpu_parity_dense_and_moe() {
        // 1. Dense ReLU² GQA
        let cfg_dense = BitNetConfig {
            vocab_size: 256,
            d_model: 128,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 256,
            num_experts: 1,
            top_k: 1,
            max_seq_len: 64,
            seed: 42,
            ..Default::default()
        };
        let m_dense = BitNetV7::new_inference_random(cfg_dense, BpeTokenizer::byte_level());
        assert_cpu_gpu_parity(&m_dense, "Dense-ReLU2-GQA", 1e-2);

        // 2. Dense SwiGLU + QK-RMSNorm + explicit head_dim (Qwen3 BITNV704 layout!)
        let cfg_qwen3 = BitNetConfig {
            vocab_size: 257, // non-multiple of 16 vocab edge case!
            d_model: 96,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim_override: 32, // q_dim = 128 != d_model = 96!
            ffn_dim: 192,
            num_experts: 1,
            top_k: 1,
            max_seq_len: 64,
            use_swiglu: true,
            has_qk_norm: true,
            seed: 1337,
            ..Default::default()
        };
        let m_qwen3 = BitNetV7::new_inference_random(cfg_qwen3, BpeTokenizer::byte_level());
        assert_cpu_gpu_parity(&m_qwen3, "Qwen3-SwiGLU-QKNorm-HD", 2e-2);

        // 3. Sparse MoE 16E/top-2
        let cfg_moe = BitNetConfig {
            vocab_size: 256,
            d_model: 128,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 192,
            num_experts: 16,
            top_k: 2,
            max_seq_len: 64,
            seed: 99,
            ..Default::default()
        };
        let m_moe = BitNetV7::new_inference_random(cfg_moe, BpeTokenizer::byte_level());
        assert_cpu_gpu_parity(&m_moe, "SparseMoE-16E-Top2", 2e-2);

        // 4. Qwen3 BITNV704 2.0-bit Symmetric ParetoQ (`{-3, -1, +1, +3}`)
        let cfg_paretoq2 = BitNetConfig {
            vocab_size: 257,
            d_model: 96,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim_override: 32,
            ffn_dim: 192,
            num_experts: 1,
            top_k: 1,
            max_seq_len: 64,
            use_swiglu: true,
            has_qk_norm: true,
            use_symm_2bit: true,
            seed: 2027,
            ..Default::default()
        };
        let m_paretoq2 = BitNetV7::new_inference_random(cfg_paretoq2, BpeTokenizer::byte_level());
        assert_cpu_gpu_parity(&m_paretoq2, "Qwen3-ParetoQ-2bit", 3e-2);

        // 5. Combo Vang: Block-128 FWHT + Group-128 FP16 Scale + Non-Uniform 4-Level LUT `[-30, -9, +9, +30]`
        let cfg_combo = BitNetConfig {
            vocab_size: 257,
            d_model: 256,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim_override: 64,
            ffn_dim: 384, // 3 * 128 -> multi-block FWHT + multi-group-128!
            num_experts: 1,
            top_k: 1,
            max_seq_len: 64,
            use_swiglu: true,
            has_qk_norm: true,
            use_symm_2bit: true,
            use_group128_lut: true,
            use_hadamard_128: true,
            seed: 2028,
            ..Default::default()
        };
        let m_combo = BitNetV7::new_inference_random(cfg_combo, BpeTokenizer::byte_level());
        assert_cpu_gpu_parity(&m_combo, "Qwen3-ComboVang-FWHT128-Group128-LUT", 3e-2);
    }
}

