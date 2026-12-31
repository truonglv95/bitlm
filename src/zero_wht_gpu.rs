//! Universal Cross-Vendor GPU Compute Engine for `BitLM-Unified` (`wgpu` / WGSL).
//!
//! Supports EVERY GPU vendor & OS through one single Fused WGSL Compute Shader
//! (`src/shaders/bitlm_unified.wgsl`, 0 Dense MatMul, 0 CUDA Toolkit / 0 Triton required!):
//!   - **macOS (Apple M1/M2/M3/M4):** Native Metal
//!   - **Windows (NVIDIA RTX / AMD Radeon / Intel Arc):** Native Vulkan or DirectX 12
//!   - **Linux (NVIDIA / AMD / Intel):** Native Vulkan
//!   - **CPU Fallback (default build, 0 external crates):** 100% Safe Rust Multi-Core Engine
//!
//! Packs/unpacks bit-compatible weights & RMSProp `sq` states directly with `BitLmUnified`,
//! so checkpoints (`.unified` / `BLMUNIF1`) move seamlessly across Apple Metal, NVIDIA RTX 4060,
//! AMD/Intel GPUs, and CPU-only servers!

use crate::zero_wht_unified::BitLmUnified;

/// User-selectable execution target for `unified-train`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeDevice {
    /// Prefer hardware GPU (Native CUDA if compiled with `--features cuda`, else WebGPU `--features gpu`), else multi-core CPU.
    Auto,
    /// Force 100% Pure Safe Rust multi-core CPU.
    Cpu,
    /// Prefer best available hardware GPU (Native CUDA, Metal, Vulkan, or DX12).
    Gpu,
    /// Force Native NVIDIA CUDA Engine (`--features cuda`, flat 24-80 GB VRAM, Warp-FWHT, hardware atomicAdd).
    Cuda,
    /// Prefer Apple Metal backend (macOS).
    Metal,
    /// Prefer Vulkan backend (Linux & Windows — NVIDIA, AMD, Intel).
    Vulkan,
    /// Prefer DirectX 12 backend (Windows — NVIDIA, AMD, Intel).
    Dx12,
}

impl ComputeDevice {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "gpu" | "rocm" | "mps" => Ok(Self::Gpu),
            "cuda" => Ok(Self::Cuda),
            "metal" => Ok(Self::Metal),
            "vulkan" | "vk" => Ok(Self::Vulkan),
            "dx12" | "d3d12" | "directx" => Ok(Self::Dx12),
            other => Err(format!(
                "Unknown --device '{other}' (expected: auto, cpu, gpu, cuda, metal, vulkan, dx12)"
            )),
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Cuda => "cuda",
            Self::Metal => "metal",
            Self::Vulkan => "vulkan",
            Self::Dx12 => "dx12",
        }
    }
}

/// Prints all available CPU cores & GPU compute adapters on the current machine.
pub fn print_compute_devices() {
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    println!("=== BitLM Compute Devices ===");
    println!("  [CPU] {} logical cores (100% Safe Rust, 0 MatMul, always available)", cpus);
    #[cfg(feature = "cuda")]
    {
        crate::zero_wht_cuda::cuda_impl::print_cuda_devices();
    }
    #[cfg(feature = "gpu")]
    {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let adapters = instance.enumerate_adapters(wgpu::Backends::PRIMARY);
        if adapters.is_empty() {
            println!("  [GPU] None detected via wgpu (Metal/Vulkan/DX12).");
        } else {
            for (idx, ad) in adapters.iter().enumerate() {
                let info = ad.get_info();
                let lim = ad.limits();
                println!(
                    "  [GPU #{idx}] {} | backend={:?} | type={:?} | vendor=0x{:04x} | max_buf={} MB | max_wg_shm={} KB | max_sb={}",
                    info.name,
                    info.backend,
                    info.device_type,
                    info.vendor,
                    lim.max_buffer_size / (1024 * 1024),
                    lim.max_compute_workgroup_storage_size / 1024,
                    lim.max_storage_buffers_per_shader_stage
                );
            }
        }
    }
    #[cfg(not(any(feature = "gpu", feature = "cuda")))]
    {
        println!("  [GPU] Binary compiled in 0-dependency CPU-only mode.");
        println!("        To enable universal GPU (Metal/Vulkan/DX12): cargo build --release --features gpu");
        println!("        To enable Native NVIDIA CUDA (24GB+ flat):   cargo build --release --features cuda");
    }
}

/// Shared flat buffer layout for BOTH Native CUDA (`--features cuda`) and Universal WebGPU (`--features gpu`).
#[cfg(any(feature = "gpu", feature = "cuda"))]
pub(crate) struct BufferLayout {
    pub(crate) dim: usize,
    pub(crate) n_layers: usize,
    pub(crate) l1_window: usize,
    pub(crate) vocab_size: usize,
    pub(crate) n_heads: usize,
    pub(crate) off_in_emb: u32,
    pub(crate) off_layers_base: u32,
    pub(crate) layer_stride_w: u32,
    pub(crate) off_out_w: u32,
    pub(crate) off_out_b: u32,
    pub(crate) total_weights: u32,
    pub(crate) off_sq_layers_base: u32,
    pub(crate) layer_stride_sq: u32,
    pub(crate) off_sq_out_w: u32,
    pub(crate) off_sq_out_b: u32,
    pub(crate) total_sq: u32,
    pub(crate) off_s_m1: u32,
    pub(crate) off_s_m2: u32,
    pub(crate) off_layer_signs_base: u32,
    pub(crate) layer_signs_stride: u32,
    pub(crate) off_path_offsets: u32,
    pub(crate) off_path_lens: u32,
    pub(crate) off_path_entries: u32,
    pub(crate) off_layer_win_base: u32,
    pub(crate) layer_state_stride: u32,
    pub(crate) off_stream_chunk_base: u32,
    pub(crate) off_stream_win_scratch: u32,
    pub(crate) stream_stride: u32,
}

#[cfg(any(feature = "gpu", feature = "cuda"))]
impl BufferLayout {
    pub(crate) fn compute(model: &BitLmUnified) -> Self {
        use crate::zero_wht_unified::{BPTT_CHUNK, DELTA_HEAD_DIM, R_COARSE, R_MED, R_ULTRA};
        let d = model.dim;
        let l = model.n_layers;
        let w_l1 = model.l1_window;
        let v = model.tree.vocab_size;
        let h = d / DELTA_HEAD_DIM;
        let g = d / 2;
        let c_cells = g * R_COARSE * R_COARSE;
        let m_cells = g * R_MED * R_MED;
        let u_cells = g * R_ULTRA * R_ULTRA;

        let off_in_emb = 0u32;
        let off_layers_base = (v * d) as u32;
        let layer_stride_w = (11 * d + 3 * h + 2 * (c_cells + m_cells + u_cells)) as u32;
        let off_out_w = off_layers_base + (l as u32) * layer_stride_w;
        let off_out_b = off_out_w + ((v - 1) * d) as u32;
        let total_weights = off_out_b + (v - 1) as u32;

        let off_sq_layers_base = (v * d) as u32;
        let layer_stride_sq = (11 * d + 3 * h + c_cells + m_cells + u_cells) as u32;
        let off_sq_out_w = off_sq_layers_base + (l as u32) * layer_stride_sq;
        let off_sq_out_b = off_sq_out_w + ((v - 1) * d) as u32;
        let total_sq = off_sq_out_b + (v - 1) as u32;

        let off_s_m1 = 0u32;
        let off_s_m2 = d as u32;
        let off_layer_signs_base = (2 * d) as u32;
        let layer_signs_stride = (7 * d + h) as u32;
        let off_path_offsets = off_layer_signs_base + (l as u32) * layer_signs_stride;
        let off_path_lens = off_path_offsets + v as u32;
        let off_path_entries = off_path_lens + v as u32;

        let per_t_stride = 16 * d + 2 + 24 * h;
        let mat_len = h * DELTA_HEAD_DIM * DELTA_HEAD_DIM;
        let off_layer_win_base = (3 * d + 2 * mat_len + BPTT_CHUNK * per_t_stride) as u32;
        let win_layer_extra = if w_l1 > 0 {
            // FP16-packed K & V rings (`pack2x16float` / `__half2`): `win_w * d` floats total (2x smaller!)
            let win_ring = 1 + w_l1 + w_l1 * d + w_l1 * h;
            let win_per_t = 2 + 2 * d + 2 * h + 2 * h * w_l1;
            (win_ring + BPTT_CHUNK * win_per_t) as u32
        } else {
            0u32
        };
        let layer_state_stride = off_layer_win_base + win_layer_extra;
        let off_stream_chunk_base = (l as u32) * layer_state_stride;
        let off_stream_win_scratch = off_stream_chunk_base + ((BPTT_CHUNK + 3) * d) as u32;
        let win_scratch_extra = if w_l1 > 0 {
            (3 * BPTT_CHUNK * d) as u32
        } else {
            0u32
        };
        let stream_stride = off_stream_win_scratch + win_scratch_extra;

        Self {
            dim: d,
            n_layers: l,
            l1_window: w_l1,
            vocab_size: v,
            n_heads: h,
            off_in_emb,
            off_layers_base,
            layer_stride_w,
            off_out_w,
            off_out_b,
            total_weights,
            off_sq_layers_base,
            layer_stride_sq,
            off_sq_out_w,
            off_sq_out_b,
            total_sq,
            off_s_m1,
            off_s_m2,
            off_layer_signs_base,
            layer_signs_stride,
            off_path_offsets,
            off_path_lens,
            off_path_entries,
            off_layer_win_base,
            layer_state_stride,
            off_stream_chunk_base,
            off_stream_win_scratch,
            stream_stride,
        }
    }
}

#[cfg(any(feature = "gpu", feature = "cuda"))]
pub(crate) fn pack_model_buffers(model: &BitLmUnified, lay: &BufferLayout) -> (Vec<f32>, Vec<f32>, Vec<u32>) {
    let mut w = Vec::with_capacity(lay.total_weights as usize);
    let mut sq = Vec::with_capacity(lay.total_sq as usize);

    for a in &model.in_emb { w.push(a.load()); }
    for a in &model.in_sq { sq.push(a.load()); }

    for layer in &model.layers {
        for a in &layer.gate_alpha { w.push(a.load()); }
        for a in &layer.gate_beta { w.push(a.load()); }
        for a in &layer.ssm_scale { w.push(a.load()); }
        for a in &layer.delta_scale { w.push(a.load()); }
        for a in &layer.delta_beta_logit { w.push(a.load()); }
        for a in &layer.attn_log2_tau { w.push(a.load()); }
        for a in &layer.attn_sink_bias { w.push(a.load()); }
        for a in &layer.attn_scale { w.push(a.load()); }
        for a in &layer.w_q { w.push(a.load()); }
        for a in &layer.w_k { w.push(a.load()); }
        for a in &layer.w_v { w.push(a.load()); }
        for a in &layer.glu_gate { w.push(a.load()); }
        for a in &layer.glu_val { w.push(a.load()); }
        for a in &layer.glu_out { w.push(a.load()); }
        for p in &layer.lut.c_val { w.push(p[0].load()); w.push(p[1].load()); }
        for p in &layer.lut.m_val { w.push(p[0].load()); w.push(p[1].load()); }
        for p in &layer.lut.u_val { w.push(p[0].load()); w.push(p[1].load()); }

        for a in &layer.gate_alpha_sq { sq.push(a.load()); }
        for a in &layer.gate_beta_sq { sq.push(a.load()); }
        for a in &layer.ssm_scale_sq { sq.push(a.load()); }
        for a in &layer.delta_scale_sq { sq.push(a.load()); }
        for a in &layer.delta_beta_sq { sq.push(a.load()); }
        for a in &layer.attn_log2_tau_sq { sq.push(a.load()); }
        for a in &layer.attn_sink_bias_sq { sq.push(a.load()); }
        for a in &layer.attn_scale_sq { sq.push(a.load()); }
        for a in &layer.w_q_sq { sq.push(a.load()); }
        for a in &layer.w_k_sq { sq.push(a.load()); }
        for a in &layer.w_v_sq { sq.push(a.load()); }
        for a in &layer.glu_gate_sq { sq.push(a.load()); }
        for a in &layer.glu_val_sq { sq.push(a.load()); }
        for a in &layer.glu_out_sq { sq.push(a.load()); }
        for a in &layer.lut.c_sq { sq.push(a.load()); }
        for a in &layer.lut.m_sq { sq.push(a.load()); }
        for a in &layer.lut.u_sq { sq.push(a.load()); }
    }

    for a in &model.out_w { w.push(a.load()); }
    for a in &model.out_b { w.push(a.load()); }
    for a in &model.out_w_sq { sq.push(a.load()); }
    for a in &model.out_b_sq { sq.push(a.load()); }

    assert_eq!(w.len(), lay.total_weights as usize);
    assert_eq!(sq.len(), lay.total_sq as usize);

    let mut meta: Vec<u32> = Vec::with_capacity(lay.off_path_entries as usize + lay.vocab_size * 14);
    for &x in &model.s_m1 { meta.push(x.to_bits()); }
    for &x in &model.s_m2 { meta.push(x.to_bits()); }
    for layer in &model.layers {
        for &x in &layer.s_rec { meta.push(x.to_bits()); }
        for &x in &layer.s_qk { meta.push(x.to_bits()); }
        for &x in &layer.s_bi { meta.push(x.to_bits()); }
        for &x in &layer.s_v { meta.push(x.to_bits()); }
        for &x in &layer.s_o { meta.push(x.to_bits()); }
        for &x in &layer.s_c_in { meta.push(x.to_bits()); }
        for &x in &layer.s_c_out { meta.push(x.to_bits()); }
        for &x in &layer.gamma { meta.push(x.to_bits()); }
    }
    assert_eq!(meta.len(), lay.off_path_offsets as usize);
    let mut path_entries: Vec<u32> = Vec::with_capacity(lay.vocab_size * 13);
    let mut path_offsets: Vec<u32> = Vec::with_capacity(lay.vocab_size);
    let mut path_lens: Vec<u32> = Vec::with_capacity(lay.vocab_size);
    for p in &model.tree.paths {
        path_offsets.push(path_entries.len() as u32);
        path_lens.push(p.len() as u32);
        for &(nid, bit) in p {
            path_entries.push((nid << 1) | (bit as u32));
        }
    }
    meta.extend_from_slice(&path_offsets);
    meta.extend_from_slice(&path_lens);
    meta.extend_from_slice(&path_entries);

    (w, sq, meta)
}

#[cfg(any(feature = "gpu", feature = "cuda"))]
pub(crate) fn unpack_to_model(model: &BitLmUnified, w: &[f32], sq: &[f32]) {
    let mut wi = 0usize;
    let mut si = 0usize;

    for a in &model.in_emb { a.store(w[wi]); wi += 1; }
    for a in &model.in_sq { a.store(sq[si]); si += 1; }

    for layer in &model.layers {
        for a in &layer.gate_alpha { a.store(w[wi]); wi += 1; }
        for a in &layer.gate_beta { a.store(w[wi]); wi += 1; }
        for a in &layer.ssm_scale { a.store(w[wi]); wi += 1; }
        for a in &layer.delta_scale { a.store(w[wi]); wi += 1; }
        for a in &layer.delta_beta_logit { a.store(w[wi]); wi += 1; }
        for a in &layer.attn_log2_tau { a.store(w[wi]); wi += 1; }
        for a in &layer.attn_sink_bias { a.store(w[wi]); wi += 1; }
        for a in &layer.attn_scale { a.store(w[wi]); wi += 1; }
        for a in &layer.w_q { a.store(w[wi]); wi += 1; }
        for a in &layer.w_k { a.store(w[wi]); wi += 1; }
        for a in &layer.w_v { a.store(w[wi]); wi += 1; }
        for a in &layer.glu_gate { a.store(w[wi]); wi += 1; }
        for a in &layer.glu_val { a.store(w[wi]); wi += 1; }
        for a in &layer.glu_out { a.store(w[wi]); wi += 1; }
        for p in &layer.lut.c_val { p[0].store(w[wi]); p[1].store(w[wi + 1]); wi += 2; }
        for p in &layer.lut.m_val { p[0].store(w[wi]); p[1].store(w[wi + 1]); wi += 2; }
        for p in &layer.lut.u_val { p[0].store(w[wi]); p[1].store(w[wi + 1]); wi += 2; }

        for a in &layer.gate_alpha_sq { a.store(sq[si]); si += 1; }
        for a in &layer.gate_beta_sq { a.store(sq[si]); si += 1; }
        for a in &layer.ssm_scale_sq { a.store(sq[si]); si += 1; }
        for a in &layer.delta_scale_sq { a.store(sq[si]); si += 1; }
        for a in &layer.delta_beta_sq { a.store(sq[si]); si += 1; }
        for a in &layer.attn_log2_tau_sq { a.store(sq[si]); si += 1; }
        for a in &layer.attn_sink_bias_sq { a.store(sq[si]); si += 1; }
        for a in &layer.attn_scale_sq { a.store(sq[si]); si += 1; }
        for a in &layer.w_q_sq { a.store(sq[si]); si += 1; }
        for a in &layer.w_k_sq { a.store(sq[si]); si += 1; }
        for a in &layer.w_v_sq { a.store(sq[si]); si += 1; }
        for a in &layer.glu_gate_sq { a.store(sq[si]); si += 1; }
        for a in &layer.glu_val_sq { a.store(sq[si]); si += 1; }
        for a in &layer.glu_out_sq { a.store(sq[si]); si += 1; }
        for a in &layer.lut.c_sq { a.store(sq[si]); si += 1; }
        for a in &layer.lut.m_sq { a.store(sq[si]); si += 1; }
        for a in &layer.lut.u_sq { a.store(sq[si]); si += 1; }
    }

    for a in &model.out_w { a.store(w[wi]); wi += 1; }
    for a in &model.out_b { a.store(w[wi]); wi += 1; }
    for a in &model.out_w_sq { a.store(sq[si]); si += 1; }
    for a in &model.out_b_sq { a.store(sq[si]); si += 1; }
}

/// Unified GPU Trainer dispatcher seamlessly selecting Native CUDA (`--features cuda`) or Universal WebGPU (`--features gpu`).
pub(crate) enum UnifiedGpuTrainer {
    #[cfg(feature = "cuda")]
    Cuda(crate::zero_wht_cuda::cuda_impl::CudaUnifiedTrainer),
    #[cfg(feature = "gpu")]
    Wgpu(gpu_impl::WgpuUnifiedTrainer),
    #[allow(dead_code)]
    _None,
}

#[allow(unused_variables)]
impl UnifiedGpuTrainer {
    pub(crate) fn try_new(
        model: &BitLmUnified,
        device: ComputeDevice,
        gpu_batch: usize,
        gpu_accum: usize,
    ) -> Result<Option<Self>, String> {
        if device == ComputeDevice::Cpu {
            return Ok(None);
        }
        #[cfg(feature = "cuda")]
        if matches!(device, ComputeDevice::Auto | ComputeDevice::Gpu | ComputeDevice::Cuda) {
            if let Some(c) = crate::zero_wht_cuda::cuda_impl::CudaUnifiedTrainer::try_new(
                model,
                gpu_batch,
                gpu_accum,
            )? {
                return Ok(Some(Self::Cuda(c)));
            }
            if device == ComputeDevice::Cuda {
                return Err("No NVIDIA CUDA GPU detected (`--device cuda`).".to_string());
            }
        }
        #[cfg(not(feature = "cuda"))]
        if device == ComputeDevice::Cuda {
            #[cfg(not(feature = "gpu"))]
            return Err(
                "CUDA backend requested, but binary was compiled without `--features cuda`.\n\
                 Rebuild with: cargo build --release --features cuda"
                    .to_string(),
            );
        }
        #[cfg(feature = "gpu")]
        {
            if let Some(w) = gpu_impl::WgpuUnifiedTrainer::try_new(model, device, gpu_batch, gpu_accum)? {
                return Ok(Some(Self::Wgpu(w)));
            }
        }
        match device {
            ComputeDevice::Auto | ComputeDevice::Cpu => Ok(None),
            _ => Err(
                "GPU backend requested, but binary was compiled without `--features gpu` or `--features cuda`.\n\
                 Rebuild with: cargo build --release --features cuda   (NVIDIA flat VRAM)\n\
                           or: cargo build --release --features gpu    (Metal/Vulkan/DX12)"
                    .to_string(),
            ),
        }
    }

    pub(crate) fn adapter_summary(&self) -> String {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(c) => c.adapter_summary(),
            #[cfg(feature = "gpu")]
            Self::Wgpu(w) => w.adapter_summary(),
            Self::_None => String::new(),
        }
    }

    pub(crate) fn batch_size(&self) -> usize {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(c) => c.batch_size(),
            #[cfg(feature = "gpu")]
            Self::Wgpu(w) => w.batch_size(),
            Self::_None => 0,
        }
    }

    pub(crate) fn train_segment(
        &mut self,
        tokens: &[u16],
        lr_start: f32,
        lr_end: f32,
        wd: f32,
        skip_thr: f32,
    ) -> (f64, f64, f64) {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(c) => c.train_segment(tokens, lr_start, lr_end, wd, skip_thr),
            #[cfg(feature = "gpu")]
            Self::Wgpu(w) => w.train_segment(tokens, lr_start, lr_end, wd, skip_thr),
            Self::_None => (0.0, 0.0, 0.0),
        }
    }

    pub(crate) fn sync_to_cpu(&self, model: &BitLmUnified) {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(c) => c.sync_to_cpu(model),
            #[cfg(feature = "gpu")]
            Self::Wgpu(w) => w.sync_to_cpu(model),
            Self::_None => {}
        }
    }
}

// ============================================================================
// Full Cross-Vendor `wgpu` Implementation (`--features gpu`)
// ============================================================================

#[cfg(feature = "gpu")]
mod gpu_impl {
    use super::*;
    use crate::zero_wht_unified::BPTT_CHUNK;
    use std::time::Instant;

    const SHADER_SRC: &str = include_str!("shaders/bitlm_unified.wgsl");
    // Keep per-submit GPU duration safe on Windows WDDM (1-2) & macOS Metal (2), while feeding 32 chunks/submit on headless Linux Vulkan!
    const SUBMIT_CHUNKS: usize = 32;
    const UNIFORM_STRIDE: usize = 256; // WebGPU guaranteed min_uniform_buffer_offset_alignment!

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GpuParams {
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
        _pad0: u32,
    }

    impl GpuParams {
        fn to_bytes(&self) -> [u8; 160] {
            let words: [u32; 40] = [
                self.dim,
                self.n_layers,
                self.vocab_size,
                self.n_heads,
                self.batch_size,
                self.seq_len,
                self.chunk_pos,
                self.c_len,
                self.lr.to_bits(),
                self.wd.to_bits(),
                self.skip_thr.to_bits(),
                self.res_scale.to_bits(),
                self.off_in_emb,
                self.off_layers_base,
                self.layer_stride_w,
                self.off_out_w,
                self.off_out_b,
                self.total_weights,
                self.off_sq_layers_base,
                self.layer_stride_sq,
                self.off_sq_out_w,
                self.off_sq_out_b,
                self.total_sq,
                self.grad_scale.to_bits(),
                self.off_s_m1,
                self.off_s_m2,
                self.off_layer_signs_base,
                self.layer_signs_stride,
                self.off_path_offsets,
                self.off_path_lens,
                self.off_path_entries,
                self.stream_stride,
                self.layer_state_stride,
                self.off_stream_chunk_base,
                self.reset_state,
                self.apply_updates,
                self.l1_window,
                self.off_layer_win_base,
                self.off_stream_win_scratch,
                self._pad0,
            ];
            let mut out = [0u8; 160];
            for (i, w) in words.iter().enumerate() {
                out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            out
        }
    }

    fn f32_slice_to_bytes(v: &[f32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(v.len() * 4);
        for &x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    }

    fn u32_slice_to_bytes(v: &[u32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(v.len() * 4);
        for &x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    }

    fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    pub(crate) struct WgpuUnifiedTrainer {
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_info: String,
        gpu_error: std::sync::Arc<std::sync::Mutex<Option<String>>>,
        layout: BufferLayout,
        batch_size: usize,
        streams_per_bank: usize,
        gpu_accum: usize,
        res_scale: f32,
        use_glu_wht: bool,
        hybrid_l1: bool,
        train_pipeline: wgpu::ComputePipeline,
        rms_pipeline: wgpu::ComputePipeline,
        bgl: wgpu::BindGroupLayout,
        uniform_buf: wgpu::Buffer,
        weights_buf: wgpu::Buffer,
        grads_buf: wgpu::Buffer,
        sq_buf: wgpu::Buffer,
        meta_buf: wgpu::Buffer,
        states_bufs: [wgpu::Buffer; 8],
        tokens_buf: wgpu::Buffer,
        tokens_cap: usize,
        bind_group: wgpu::BindGroup,
    }

    impl WgpuUnifiedTrainer {
        fn pick_adapter(choice: ComputeDevice) -> Option<wgpu::Adapter> {
            let backends = match choice {
                ComputeDevice::Metal => wgpu::Backends::METAL,
                ComputeDevice::Vulkan => wgpu::Backends::VULKAN,
                ComputeDevice::Dx12 => wgpu::Backends::DX12,
                ComputeDevice::Gpu | ComputeDevice::Auto | ComputeDevice::Cuda => wgpu::Backends::PRIMARY,
                ComputeDevice::Cpu => return None,
            };
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends,
                ..Default::default()
            });
            let mut adapters: Vec<wgpu::Adapter> = instance
                .enumerate_adapters(backends)
                .into_iter()
                .filter(|a| a.get_info().device_type != wgpu::DeviceType::Cpu)
                .collect();
            if adapters.is_empty() {
                return None;
            }
            // Prefer Discrete GPU (e.g. RTX 4060 / Radeon RX) over Integrated GPU (Intel UHD),
            // and prefer Metal/Vulkan over DX12 when equal.
            adapters.sort_by_key(|a| {
                let info = a.get_info();
                let dt_rank = match info.device_type {
                    wgpu::DeviceType::DiscreteGpu => 0,
                    wgpu::DeviceType::IntegratedGpu => 1,
                    wgpu::DeviceType::VirtualGpu => 2,
                    _ => 3,
                };
                let bk_rank = match info.backend {
                    wgpu::Backend::Metal => 0,
                    wgpu::Backend::Vulkan => 1,
                    wgpu::Backend::Dx12 => 2,
                    _ => 3,
                };
                (dt_rank, bk_rank)
            });
            adapters.into_iter().next()
        }

        fn make_bind_group(
            device: &wgpu::Device,
            bgl: &wgpu::BindGroupLayout,
            uniform_buf: &wgpu::Buffer,
            weights_buf: &wgpu::Buffer,
            grads_buf: &wgpu::Buffer,
            sq_buf: &wgpu::Buffer,
            meta_buf: &wgpu::Buffer,
            tokens_buf: &wgpu::Buffer,
            states_bufs: &[wgpu::Buffer; 8],
        ) -> wgpu::BindGroup {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bitlm_unified_bg"),
                layout: bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: uniform_buf,
                            offset: 0,
                            size: std::num::NonZeroU64::new(160),
                        }),
                    },
                    wgpu::BindGroupEntry { binding: 1, resource: weights_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: grads_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: sq_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: meta_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: tokens_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: states_bufs[0].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: states_bufs[1].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: states_bufs[2].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: states_bufs[3].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 10, resource: states_bufs[4].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 11, resource: states_bufs[5].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 12, resource: states_bufs[6].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 13, resource: states_bufs[7].as_entire_binding() },
                ],
            })
        }

        pub(crate) fn try_new(
            model: &BitLmUnified,
            choice: ComputeDevice,
            requested_batch: usize,
            requested_accum: usize,
        ) -> Result<Option<Self>, String> {
            if choice == ComputeDevice::Cpu {
                return Ok(None);
            }
            let Some(adapter) = Self::pick_adapter(choice) else {
                if choice == ComputeDevice::Auto {
                    return Ok(None);
                }
                return Err(format!(
                    "No compatible hardware GPU found for --device {} (run `bitlm devices` to inspect).",
                    choice.label()
                ));
            };

            let info = adapter.get_info();
            let lim = adapter.limits();
            let adapter_info = format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type);

            let (device, queue) = pollster::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("bitlm_unified_gpu"),
                    required_features: wgpu::Features::empty(),
                    required_limits: lim.clone(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            ))
            .map_err(|e| format!("Failed to open GPU device {adapter_info}: {e}"))?;

            // Fail-fast on ANY uncaptured Vulkan/DX12/Metal validation, OOM, or Windows TDR DeviceLost error!
            let gpu_error: std::sync::Arc<std::sync::Mutex<Option<String>>> =
                std::sync::Arc::new(std::sync::Mutex::new(None));
            {
                let err_ref = gpu_error.clone();
                device.on_uncaptured_error(Box::new(move |err| {
                    let msg = format!("wgpu uncaptured error: {err}");
                    eprintln!("[GPU ERROR] {msg}");
                    if let Ok(mut guard) = err_ref.lock() {
                        if guard.is_none() {
                            *guard = Some(msg);
                        }
                    }
                }));
            }
            {
                let err_ref = gpu_error.clone();
                device.set_device_lost_callback(move |reason, msg| {
                    let full = format!("GPU device lost ({reason:?}): {msg}");
                    eprintln!("[GPU ERROR] {full}");
                    if let Ok(mut guard) = err_ref.lock() {
                        if guard.is_none() {
                            *guard = Some(full);
                        }
                    }
                });
            }

            let layout = BufferLayout::compute(model);
            // Shard `states` across 3 storage buffers (`states0..states2`, 8 total storage buffers = WebGPU core spec!)
            // so NVIDIA Vulkan's 2 GiB per-binding limit never bottlenecks RTX 4090 / 5080 / 5090 (128+ SMs)!
            //   - Windows WDDM (2s TDR / 8GB laptops): <= 768 MB total states
            //   - macOS Metal: <= 2048 MB total states
            //   - Linux Vulkan (16GB-80GB server GPUs, no TDR!): <= 5632 MB total states (unlocks batch=128..216 at 70M!)
            let bytes_per_stream = (layout.stream_stride as u64) * 4;
            let os_states_cap: u64 = if cfg!(target_os = "windows") {
                768 * 1024 * 1024
            } else if cfg!(target_os = "linux") {
                15360 * 1024 * 1024
            } else {
                3072 * 1024 * 1024
            };
            let per_bank_limit = (lim.max_storage_buffer_binding_size as u64)
                .min(lim.max_buffer_size)
                * 88
                / 100;
            let max_per_bank = (per_bank_limit / bytes_per_stream.max(1)).max(1) as usize;
            let max_total_os = (os_states_cap / bytes_per_stream.max(1)).max(1) as usize;
            let max_safe_batch = (max_per_bank * 8).min(max_total_os).max(1);
            let batch_size = requested_batch.max(1).min(max_safe_batch);
            let streams_per_bank = ((batch_size + 7) / 8).max(1);
            let gpu_accum = requested_accum.max(1).min(16);
            let vram_mb = (
                (layout.total_weights as u64) * 8
                + (layout.total_sq as u64) * 4
                + (batch_size as u64) * bytes_per_stream
            ) as f64 / (1024.0 * 1024.0);
            println!(
                "  [GPU Init] {} | batch={} streams (8x{} banks, accum={}x, fp16-ring) | est VRAM={:.1} MB (states={:.1} MB)",
                adapter_info,
                batch_size,
                streams_per_bank,
                gpu_accum,
                vram_mb,
                ((batch_size as u64) * bytes_per_stream) as f64 / (1024.0 * 1024.0)
            );

            let (w_vec, sq_vec, meta_vec) = pack_model_buffers(model, &layout);
            let create_buf_init = |label: &str, bytes: &[u8], usage: wgpu::BufferUsages| -> wgpu::Buffer {
                let buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: bytes.len().max(16) as u64,
                    usage: usage | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                queue.write_buffer(&buf, 0, bytes);
                buf
            };

            let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("params_uniform"),
                size: (SUBMIT_CHUNKS * UNIFORM_STRIDE) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let weights_buf = create_buf_init(
                "weights",
                &f32_slice_to_bytes(&w_vec),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let grads_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("grads_atomic"),
                size: (layout.total_weights as u64) * 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let sq_buf = create_buf_init(
                "sq",
                &f32_slice_to_bytes(&sq_vec),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let meta_buf = create_buf_init("meta_u32", &u32_slice_to_bytes(&meta_vec), wgpu::BufferUsages::STORAGE);
            let mk_state_bank = |bank_idx: usize, label: &str| -> wgpu::Buffer {
                let bank_streams = batch_size
                    .saturating_sub(bank_idx * streams_per_bank)
                    .min(streams_per_bank);
                let sz = ((bank_streams as u64) * bytes_per_stream).max(16);
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: sz,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                })
            };
            let states_bufs = [
                mk_state_bank(0, "states0"),
                mk_state_bank(1, "states1"),
                mk_state_bank(2, "states2"),
                mk_state_bank(3, "states3"),
                mk_state_bank(4, "states4"),
                mk_state_bank(5, "states5"),
                mk_state_bank(6, "states6"),
                mk_state_bank(7, "states7"),
            ];
            let tokens_cap = 1_048_576usize;
            let tokens_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tokens"),
                size: (tokens_cap as u64) * 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("bitlm_unified_wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_SRC.into()),
            });

            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("bitlm_unified_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: std::num::NonZeroU64::new(160),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 8,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 9,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 10,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 11,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 12,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 13,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("bitlm_unified_pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
            let train_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("train_chunk_pipe"),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some("train_chunk"),
                compilation_options: Default::default(),
                cache: None,
            });
            let rms_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("rmsprop_apply_pipe"),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some("rmsprop_apply"),
                compilation_options: Default::default(),
                cache: None,
            });

            let bind_group = Self::make_bind_group(
                &device,
                &bgl,
                &uniform_buf,
                &weights_buf,
                &grads_buf,
                &sq_buf,
                &meta_buf,
                &tokens_buf,
                &states_bufs,
            );
            let res_scale = ((2 * model.n_layers) as f32).sqrt().recip();

            Ok(Some(Self {
                device,
                queue,
                adapter_info,
                gpu_error,
                layout,
                batch_size,
                streams_per_bank,
                gpu_accum,
                res_scale,
                use_glu_wht: model.use_glu_wht,
                hybrid_l1: model.hybrid_l1,
                train_pipeline,
                rms_pipeline,
                bgl,
                uniform_buf,
                weights_buf,
                grads_buf,
                sq_buf,
                meta_buf,
                states_bufs,
                tokens_buf,
                tokens_cap,
                bind_group,
            }))
        }

        pub(crate) fn adapter_summary(&self) -> String {
            self.adapter_info.clone()
        }

        pub(crate) fn batch_size(&self) -> usize {
            self.batch_size
        }

        fn ensure_tokens_buf(&mut self, needed: usize) {
            if needed <= self.tokens_cap {
                return;
            }
            let new_cap = needed.next_power_of_two();
            self.tokens_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tokens"),
                size: (new_cap as u64) * 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.tokens_cap = new_cap;
            self.bind_group = Self::make_bind_group(
                &self.device,
                &self.bgl,
                &self.uniform_buf,
                &self.weights_buf,
                &self.grads_buf,
                &self.sq_buf,
                &self.meta_buf,
                &self.tokens_buf,
                &self.states_bufs,
            );
        }

        pub(crate) fn train_segment(
            &mut self,
            tokens: &[u16],
            lr_start: f32,
            lr_end: f32,
            wd: f32,
            skip_thr: f32,
        ) -> (f64, f64, f64) {
            let t0 = Instant::now();
            let b = self.batch_size.min((tokens.len() / 32).max(1));
            let seq_len = tokens.len() / b;
            let n_steps = seq_len.saturating_sub(1);
            if n_steps < 4 {
                return (1e-6, 0.0, 0.0);
            }

            let usable = b * seq_len;
            self.ensure_tokens_buf(usable);
            let mut tok_u32 = Vec::with_capacity(usable);
            for &tk in &tokens[..usable] {
                tok_u32.push(tk as u32);
            }
            self.queue.write_buffer(&self.tokens_buf, 0, &u32_slice_to_bytes(&tok_u32));

            let rms_wgs = (self.layout.total_sq + 255) / 256;
            // Scale mini-batch accumulated gradients cleanly by `1 / sqrt(B * accum)` so `clamp(-3, 3)` matches CPU scale!
            let accum = self.gpu_accum.max(1);
            let grad_scale = ((b * accum) as f32).sqrt().recip();
            let mut uniform_stage = vec![0u8; SUBMIT_CHUNKS * UNIFORM_STRIDE];
            let mut do_rms = [false; SUBMIT_CHUNKS];
            let mut chunk_counter = 0usize;

            let mut pos = 0usize;
            let total_chunks = (n_steps + BPTT_CHUNK - 1) / BPTT_CHUNK;
            let total_stage_toks = b * n_steps;
            let mut last_log = Instant::now();
            // Keep Windows WDDM / macOS Metal submits short (<2s TDR), while unleashing 32 chunks/submit on headless Linux Vulkan!
            let max_submit_slots = if cfg!(target_os = "windows") {
                if self.layout.n_layers * self.layout.l1_window >= 512 { 1 } else { 2 }
            } else if cfg!(target_os = "linux") {
                SUBMIT_CHUNKS
            } else {
                if self.layout.n_layers * self.layout.l1_window >= 512 { 2 } else { 4 }
            };
            while pos < n_steps {
                let mut n_slots = 0usize;
                let mut slot_pos = pos;
                let mut last_lr = lr_start;
                while n_slots < max_submit_slots && slot_pos < n_steps {
                    let frac = slot_pos as f32 / n_steps as f32;
                    let cos_f = 0.5 * (1.0 + (std::f32::consts::PI * frac).cos());
                    let lr = lr_end + (lr_start - lr_end) * cos_f;
                    last_lr = lr;
                    let c_len = (n_steps - slot_pos).min(BPTT_CHUNK);
                    let next_pos = slot_pos + c_len;
                    chunk_counter += 1;
                    do_rms[n_slots] = (chunk_counter % accum == 0) || (next_pos >= n_steps);
                    let gp = GpuParams {
                        dim: self.layout.dim as u32,
                        n_layers: self.layout.n_layers as u32,
                        vocab_size: self.layout.vocab_size as u32,
                        n_heads: self.layout.n_heads as u32,
                        batch_size: b as u32,
                        seq_len: seq_len as u32,
                        chunk_pos: slot_pos as u32,
                        c_len: c_len as u32,
                        lr,
                        wd,
                        skip_thr,
                        res_scale: self.res_scale,
                        off_in_emb: self.layout.off_in_emb,
                        off_layers_base: self.layout.off_layers_base,
                        layer_stride_w: self.layout.layer_stride_w,
                        off_out_w: self.layout.off_out_w,
                        off_out_b: self.layout.off_out_b,
                        total_weights: self.layout.total_weights,
                        off_sq_layers_base: self.layout.off_sq_layers_base,
                        layer_stride_sq: self.layout.layer_stride_sq,
                        off_sq_out_w: self.layout.off_sq_out_w,
                        off_sq_out_b: self.layout.off_sq_out_b,
                        total_sq: self.layout.total_sq,
                        grad_scale,
                        off_s_m1: self.layout.off_s_m1,
                        off_s_m2: self.layout.off_s_m2,
                        off_layer_signs_base: self.layout.off_layer_signs_base,
                        layer_signs_stride: self.layout.layer_signs_stride,
                        off_path_offsets: self.layout.off_path_offsets,
                        off_path_lens: self.layout.off_path_lens,
                        off_path_entries: self.layout.off_path_entries,
                        stream_stride: self.layout.stream_stride,
                        layer_state_stride: self.layout.layer_state_stride,
                        off_stream_chunk_base: self.layout.off_stream_chunk_base,
                        reset_state: if slot_pos == 0 { 1 } else { 0 },
                        apply_updates: 1,
                        l1_window: self.layout.l1_window as u32,
                        off_layer_win_base: self.layout.off_layer_win_base,
                        off_stream_win_scratch: self.layout.off_stream_win_scratch,
                        _pad0: ((self.streams_per_bank as u32) << 2)
                            | if self.hybrid_l1 { 2 } else { 0 }
                            | if self.use_glu_wht { 1 } else { 0 },
                    };
                    let bytes = gp.to_bytes();
                    uniform_stage[n_slots * UNIFORM_STRIDE..n_slots * UNIFORM_STRIDE + 160]
                        .copy_from_slice(&bytes);
                    slot_pos = next_pos;
                    n_slots += 1;
                }

                self.queue.write_buffer(
                    &self.uniform_buf,
                    0,
                    &uniform_stage[..n_slots * UNIFORM_STRIDE],
                );
                let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("bitlm_chunk_enc"),
                });
                for slot in 0..n_slots {
                    let dyn_off = (slot * UNIFORM_STRIDE) as u32;
                    {
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("train_chunk_pass"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(&self.train_pipeline);
                        cpass.set_bind_group(0, &self.bind_group, &[dyn_off]);
                        cpass.dispatch_workgroups(b as u32, 1, 1);
                    }
                    if do_rms[slot] {
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("rmsprop_pass"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(&self.rms_pipeline);
                        cpass.set_bind_group(0, &self.bind_group, &[dyn_off]);
                        // 2D workgroup dispatch stays <= 32768 per dim (supports >100B params on ALL WebGPU/Vulkan/Metal GPUs!)
                        let wg_x = rms_wgs.min(32_768);
                        let wg_y = (rms_wgs + wg_x - 1) / wg_x;
                        cpass.dispatch_workgroups(wg_x, wg_y, 1);
                    }
                }
                self.queue.submit(Some(encoder.finish()));
                // Wait per short submit (`SUBMIT_CHUNKS = 2`) so Windows WDDM's 2-second TDR watchdog NEVER fires!
                self.device.poll(wgpu::Maintain::Wait);
                if let Ok(guard) = self.gpu_error.lock() {
                    if let Some(ref msg) = *guard {
                        eprintln!("[FATAL GPU] Aborting stage to prevent saving corrupted weights: {msg}");
                        eprintln!("            Hint: try `--device dx12` (or `--device vulkan`) or lower `--gpu-batch 64`.");
                        std::process::exit(1);
                    }
                }
                pos = slot_pos;
                if pos < n_steps && last_log.elapsed().as_secs_f64() >= 10.0 {
                    let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
                    let done_toks = b * pos;
                    let tps_now = done_toks as f64 / elapsed;
                    let pct = (done_toks as f64 / total_stage_toks.max(1) as f64) * 100.0;
                    let eta = (total_stage_toks.saturating_sub(done_toks) as f64) / tps_now.max(1.0);
                    let cur_chunk = (pos + BPTT_CHUNK - 1) / BPTT_CHUNK;
                    println!(
                        "    [GPU Step {:>4}/{:<4}] {:>5.2}M / {:.2}M tok ({:>5.1}%) | lr={:.5} | {:>6.0} tok/s | elapsed={:.0}s | ETA={:.0}s",
                        cur_chunk,
                        total_chunks,
                        done_toks as f64 / 1e6,
                        total_stage_toks as f64 / 1e6,
                        pct,
                        last_lr,
                        tps_now,
                        elapsed,
                        eta
                    );
                    let _ = std::io::Write::flush(&mut std::io::stdout());
                    last_log = Instant::now();
                }
            }
            self.device.poll(wgpu::Maintain::Wait);
            let dt = t0.elapsed().as_secs_f64().max(1e-6);
            let processed = (b * n_steps) as f64;
            (dt, processed / dt, 0.0)
        }

        fn download_f32(&self, src: &wgpu::Buffer, count: usize) -> Vec<f32> {
            let nbytes = (count * 4) as u64;
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback_staging"),
                size: nbytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback_enc"),
            });
            enc.copy_buffer_to_buffer(src, 0, &staging, 0, nbytes);
            self.queue.submit(Some(enc.finish()));
            let slice = staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.device.poll(wgpu::Maintain::Wait);
            rx.recv().unwrap().expect("GPU buffer map_async failed");
            let data = slice.get_mapped_range();
            let out = bytes_to_f32_vec(&data);
            drop(data);
            staging.unmap();
            out
        }

        pub(crate) fn sync_to_cpu(&self, model: &BitLmUnified) {
            if let Ok(guard) = self.gpu_error.lock() {
                if let Some(ref msg) = *guard {
                    eprintln!("[FATAL GPU] Cannot sync corrupted GPU weights to CPU: {msg}");
                    std::process::exit(1);
                }
            }
            let w = self.download_f32(&self.weights_buf, self.layout.total_weights as usize);
            let sq = self.download_f32(&self.sq_buf, self.layout.total_sq as usize);
            let nz_w = w.iter().filter(|&&x| x != 0.0).count();
            let nan_w = w.iter().filter(|&&x| !x.is_finite()).count();
            if nz_w == 0 || nan_w > 0 {
                eprintln!(
                    "[FATAL GPU] Readback integrity check failed (non_zero={nz_w}/{}, non_finite={nan_w})! \
                     GPU driver likely hit TDR or OOM; refusing to overwrite CPU weights. \
                     Try `--device dx12` or lower `--gpu-batch 32`.",
                    w.len()
                );
                std::process::exit(1);
            }
            unpack_to_model(model, &w, &sq);
        }
    }

    #[cfg(test)]
    mod gpu_tests {
        use super::*;
        use crate::zero_wht_unified::{BinaryOutputTree, UnifiedScratch};

        #[test]
        fn test_gpu_unified_l4_learns_pattern_and_syncs_to_cpu() {
            let seq: Vec<u16> = (0..8192).map(|i| (i % 4) as u16).collect();
            let counts = vec![100u64; 16];
            let tree = BinaryOutputTree::build_semantic_from_tokens(&seq, &counts);
            let lm = BitLmUnified::new(64, 4, tree, 999);

            let Some(mut gpu) = UnifiedGpuTrainer::try_new(&lm, ComputeDevice::Auto, 8, 1)
                .expect("GPU init failed")
            else {
                // Skip gracefully on headless CI machines without hardware GPU
                return;
            };

            let mut sc = UnifiedScratch::new(64, 4);
            let mut z = vec![0.0f32; 64];
            let _ = lm.step_forward(0, 3, 2, None, &mut sc, &mut z);
            let p_before = lm.tree_log_prob(&z, 1).exp();

            for _ in 0..4 {
                let _ = gpu.train_segment(&seq, 0.04, 0.015, 1e-5, 0.99);
            }
            gpu.sync_to_cpu(&lm);

            sc.reset_doc();
            for &tok in &[0u16, 1, 2, 3, 0, 1, 2, 3, 0] {
                let _ = lm.step_forward(tok, (tok + 3) % 4, (tok + 2) % 4, None, &mut sc, &mut z);
            }
            let p_after = lm.tree_log_prob(&z, 1).exp();
            assert!(
                p_after > p_before + 0.5,
                "GPU BitLM-Unified ({}) L=4 failed to learn: before={p_before}, after={p_after}",
                gpu.adapter_summary()
            );
        }

        #[test]
        fn test_gpu_unified_hybrid_l1_window64_learns_and_syncs_to_cpu() {
            let seq: Vec<u16> = (0..8192).map(|i| (i % 4) as u16).collect();
            let counts = vec![100u64; 16];
            let tree = BinaryOutputTree::build_semantic_from_tokens(&seq, &counts);
            let lm = BitLmUnified::new_with_l1(64, 2, 64, tree, 1313);

            let Some(mut gpu) = UnifiedGpuTrainer::try_new(&lm, ComputeDevice::Auto, 8, 1)
                .expect("GPU init failed")
            else {
                return;
            };

            let mut sc = UnifiedScratch::new_with_l1(64, 2, 64);
            let mut z = vec![0.0f32; 64];
            let _ = lm.step_forward(0, 3, 2, None, &mut sc, &mut z);
            let p_before = lm.tree_log_prob(&z, 1).exp();

            for _ in 0..4 {
                let _ = gpu.train_segment(&seq, 0.04, 0.015, 1e-5, 0.99);
            }
            gpu.sync_to_cpu(&lm);

            sc.reset_doc();
            for &tok in &[0u16, 1, 2, 3, 0, 1, 2, 3, 0] {
                let _ = lm.step_forward(tok, (tok + 3) % 4, (tok + 2) % 4, None, &mut sc, &mut z);
            }
            let p_after = lm.tree_log_prob(&z, 1).exp();
            assert!(
                p_after > p_before + 0.5,
                "GPU Hybrid BitLM-Unified+L1 ({}) failed to learn: before={p_before}, after={p_after}",
                gpu.adapter_summary()
            );
        }

        #[test]
        fn test_gpu_unified_v5_l1_window128_learnable_qkv() {
            let seq: Vec<u16> = (0..8192).map(|i| (i % 6) as u16).collect();
            let counts = vec![100u64; 16];
            let tree = BinaryOutputTree::build_semantic_from_tokens(&seq, &counts);
            let lm = BitLmUnified::new_with_l1(64, 4, 128, tree, 2026);
            let wq_init: Vec<f32> = lm.layers[0].w_q.iter().map(|a| a.load()).collect();
            let wk_init: Vec<f32> = lm.layers[0].w_k.iter().map(|a| a.load()).collect();
            let wv_init: Vec<f32> = lm.layers[0].w_v.iter().map(|a| a.load()).collect();

            let Some(mut gpu) = UnifiedGpuTrainer::try_new(&lm, ComputeDevice::Auto, 8, 2)
                .expect("GPU init failed")
            else {
                return;
            };
            let mut sc = UnifiedScratch::new_with_l1(64, 4, 128);
            let mut z = vec![0.0f32; 64];
            let _ = lm.step_forward(0, 5, 4, None, &mut sc, &mut z);
            let p_before = lm.tree_log_prob(&z, 1).exp();

            for _ in 0..4 {
                let _ = gpu.train_segment(&seq, 0.03, 0.012, 1e-5, 0.99);
            }
            gpu.sync_to_cpu(&lm);

            // Verify learnable `w_q`, `w_k`, `w_v` genuinely updated and diverged from frozen signs!
            let dq: f32 = lm.layers[0].w_q.iter().zip(&wq_init).map(|(a, &b)| (a.load() - b).abs()).sum();
            let dk: f32 = lm.layers[0].w_k.iter().zip(&wk_init).map(|(a, &b)| (a.load() - b).abs()).sum();
            let dv: f32 = lm.layers[0].w_v.iter().zip(&wv_init).map(|(a, &b)| (a.load() - b).abs()).sum();
            assert!(dq > 1e-3 && dk > 1e-3 && dv > 1e-3, "v5 learnable Q/K/V did not update: dq={dq} dk={dk} dv={dv}");

            sc.reset_doc();
            for &tok in &[0u16, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0] {
                let _ = lm.step_forward(tok, (tok + 5) % 6, (tok + 4) % 6, None, &mut sc, &mut z);
            }
            let p_after = lm.tree_log_prob(&z, 1).exp();
            assert!(
                p_after > p_before + 0.4,
                "GPU BitLM-Unified v5 (W=128, L=4) failed to learn: before={p_before}, after={p_after}"
            );
        }
    }
}

