//! BitLM v7 — Pure Neural 1.58-bit BitNet b1.58 Engine (W1.58A8 SIMD + Multi-Thread + GQA + Sparse MoE).
//!
//! Zero external dependencies, zero n-gram shortcuts, zero Scratchpad — 100% pure neural!
//!
//! Architecture & Inference Engine (v2 / `BITNV702`, backward-compatible with `BITNV701`):
//! - Every linear projection (`W_q, W_k, W_v, W_o`, and Dense or Sparse MoE `W_up, W_down`)
//!   uses exact **BitNet b1.58** absmean ternary quantization:
//!     `gamma = mean(|W|)`, `W_q = RoundClip(W / (gamma + eps), -1, +1) in {-1, 0, +1}`
//! - Runtime inference stores weights strictly **2-bit packed** (`4 weights/byte`, 2 bits/param in RAM!)
//!   and uses **W1.58A8** (per-token INT8 absmax activation quantization × 2-bit packed ternary weights)
//!   with an **ARM64 NEON 64-weight/iter SIMD kernel** (`vld4q_s8` + `vqtbl1q_s8` + `vmlal_s8`) and
//!   multi-threaded output-row parallelism via `std::thread::scope`.
//! - Supports **Grouped-Query Attention (GQA)** (`n_kv_heads` dividing `n_heads`) to cut KV cache RAM
//!   by `4×–8×`, and **1.58-bit Sparse MoE FFN** (`num_experts`, `top_k`) for 35B-A3B-style scaling.
//! - Uses precomputed `RoPE` tables, zero-allocation `V7Scratch` inference buffers, `RMSNorm`,
//!   `ReLU²` FFN, and tied token embeddings / LM head.

use std::cell::UnsafeCell;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::bpe::{BpeTokenizer, U32BpeTokenizer, V7Tokenizer};
use crate::rng::XorShift64;
use crate::sampler::{SamplingConfig, sample_token};

const MAGIC_V7_1: &[u8; 8] = b"BITNV701";
const VERSION_V7_1: u32 = 1;
const MAGIC_V7_2: &[u8; 8] = b"BITNV702";
const VERSION_V7_2: u32 = 2;
const MAGIC_V7_3: &[u8; 8] = b"BITNV703";
const VERSION_V7_3: u32 = 3;
const MAGIC_V7_4: &[u8; 8] = b"BITNV704";
const VERSION_V7_4: u32 = 4;

const FLAG_SWIGLU: u32 = 1 << 0;
const FLAG_QKV_BIAS: u32 = 1 << 1;
const FLAG_PER_ROW_GAMMA: u32 = 1 << 2;
const FLAG_I8_EMB: u32 = 1 << 3;
const FLAG_QK_NORM: u32 = 1 << 4;
const FLAG_UNTIED_HEAD: u32 = 1 << 5;
/// When set, 2-bit packed weights use symmetric 4-level ParetoQ encoding (`00=-3, 01=-1, 10=+1, 11=+3`)
/// instead of 1.58-bit ternary (`00=0, 01=+1, 10=-1`). Exact same 2-bit RAM/VRAM & throughput!
pub const FLAG_SYMM_2BIT: u32 = 1 << 6;
/// Combo Vang: Group-128 FP16 scales + per-matrix symmetric non-uniform 4-level `i8` LUT `[-c_hi, -c_lo, +c_lo, +c_hi]`.
pub const FLAG_GROUP128_LUT: u32 = 1 << 7;
/// Combo Vang: Block-128 normalized Fast Walsh-Hadamard Transform (`H_128 / sqrt(128)`) on input activations
/// right before INT8 quantization of every `BitLinear` projection (eliminates weight & activation outliers!).
pub const FLAG_HADAMARD_128: u32 = 1 << 8;

/// Minimum matrix elements (`out_dim * in_dim`) before dispatching across persistent worker threads.
const PARALLEL_MATVEC_THRESHOLD: usize = 65_536;

#[derive(Clone, Copy)]
enum JobKind {
    TernaryI8 {
        packed_ptr: *const u8,
        x_q_ptr: *const i8,
        y_ptr: *mut f32,
        out_dim: usize,
        in_dim: usize,
        row_stride_bytes: usize,
        x_scale: f32,
        scalar_gamma: f32,
        gamma_row_ptr: *const f32,
        bias_ptr: *const f32,
        symm_2bit: bool,
    },
    Group128LutI8 {
        packed_ptr: *const u8,
        g_scales_f16_ptr: *const u16,
        x_q_ptr: *const i8,
        y_ptr: *mut f32,
        out_dim: usize,
        in_dim: usize,
        row_stride_bytes: usize,
        n_groups: usize,
        x_scale: f32,
        lut_i8: [i8; 4],
        bias_ptr: *const f32,
    },
    LmHeadF32 {
        emb_ptr: *const f32,
        h_ptr: *const f32,
        logits_ptr: *mut f32,
        vocab_size: usize,
        d_model: usize,
    },
    LmHeadI8 {
        emb_q_ptr: *const i8,
        emb_scale_ptr: *const f32,
        h_q_ptr: *const i8,
        h_scale: f32,
        logits_ptr: *mut f32,
        vocab_size: usize,
        d_model: usize,
    },
}

unsafe impl Send for JobKind {}
unsafe impl Sync for JobKind {}

struct PoolShared {
    n_threads: usize,
    epoch: AtomicUsize,
    done: AtomicUsize,
    shutdown: AtomicBool,
    job: UnsafeCell<Option<JobKind>>,
    wake_mu: Mutex<usize>,
    wake_cv: Condvar,
}

unsafe impl Sync for PoolShared {}

/// Zero-dependency persistent low-latency thread pool for W1.58A8 matvec & LM-head dispatch.
/// Workers spin briefly (~2-5 us) between back-to-back layer matmuls for sub-microsecond barrier
/// latency, then sleep on a `Condvar` so idle chat consumes 0% CPU.
pub struct MatvecPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

impl MatvecPool {
    pub fn new(n_threads: usize) -> Self {
        let n_threads = n_threads.max(1);
        let shared = Arc::new(PoolShared {
            n_threads,
            epoch: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            job: UnsafeCell::new(None),
            wake_mu: Mutex::new(0),
            wake_cv: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(n_threads.saturating_sub(1));
        for tid in 1..n_threads {
            let st = Arc::clone(&shared);
            workers.push(thread::spawn(move || {
                let mut seen_epoch = 0usize;
                loop {
                    // Brief hot spin for back-to-back matmuls inside one token
                    let mut cur = st.epoch.load(Ordering::Acquire);
                    if cur == seen_epoch {
                        for _ in 0..4000 {
                            std::hint::spin_loop();
                            cur = st.epoch.load(Ordering::Acquire);
                            if cur != seen_epoch {
                                break;
                            }
                        }
                    }
                    if cur == seen_epoch {
                        let mut guard = st.wake_mu.lock().unwrap();
                        while *guard == seen_epoch && !st.shutdown.load(Ordering::Acquire) {
                            guard = st.wake_cv.wait(guard).unwrap();
                        }
                        cur = st.epoch.load(Ordering::Acquire);
                    }
                    if st.shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    if cur != seen_epoch {
                        seen_epoch = cur;
                        // Safety: main thread wrote `job` before Release-storing `epoch`
                        // and will not overwrite it until all workers increment `done`.
                        if let Some(job) = unsafe { *st.job.get() } {
                            Self::exec_slice(job, tid, st.n_threads);
                        }
                        st.done.fetch_add(1, Ordering::Release);
                    }
                }
            }));
        }

        Self { shared, workers }
    }

    #[inline]
    pub fn n_threads(&self) -> usize {
        self.shared.n_threads
    }

    #[inline]
    fn exec_slice(job: JobKind, tid: usize, n_threads: usize) {
        match job {
            JobKind::TernaryI8 {
                packed_ptr,
                x_q_ptr,
                y_ptr,
                out_dim,
                in_dim,
                row_stride_bytes,
                x_scale,
                scalar_gamma,
                gamma_row_ptr,
                bias_ptr,
                symm_2bit,
            } => {
                let start = (tid * out_dim) / n_threads;
                let end = ((tid + 1) * out_dim) / n_threads;
                if start >= end {
                    return;
                }
                unsafe {
                    let x_q = std::slice::from_raw_parts(x_q_ptr, in_dim);
                    let y = std::slice::from_raw_parts_mut(y_ptr.add(start), end - start);
                    let has_row_g = !gamma_row_ptr.is_null();
                    let has_bias = !bias_ptr.is_null();
                    let combined_scalar = scalar_gamma * x_scale;
                    for (local_o, out_val) in y.iter_mut().enumerate() {
                        let o = start + local_o;
                        let p_row = std::slice::from_raw_parts(
                            packed_ptr.add(o * row_stride_bytes),
                            row_stride_bytes,
                        );
                        let acc = if symm_2bit {
                            dot_packed_symm2_i8(p_row, x_q, in_dim)
                        } else {
                            dot_packed_ternary_i8(p_row, x_q, in_dim)
                        };
                        let scale = if has_row_g {
                            *gamma_row_ptr.add(o) * x_scale
                        } else {
                            combined_scalar
                        };
                        let mut v = (acc as f32) * scale;
                        if has_bias {
                            v += *bias_ptr.add(o);
                        }
                        *out_val = v;
                    }
                }
            }
            JobKind::Group128LutI8 {
                packed_ptr,
                g_scales_f16_ptr,
                x_q_ptr,
                y_ptr,
                out_dim,
                in_dim,
                row_stride_bytes,
                n_groups,
                x_scale,
                lut_i8,
                bias_ptr,
            } => {
                let start = (tid * out_dim) / n_threads;
                let end = ((tid + 1) * out_dim) / n_threads;
                if start >= end {
                    return;
                }
                unsafe {
                    let x_q = std::slice::from_raw_parts(x_q_ptr, in_dim);
                    let y = std::slice::from_raw_parts_mut(y_ptr.add(start), end - start);
                    let has_bias = !bias_ptr.is_null();
                    for (local_o, out_val) in y.iter_mut().enumerate() {
                        let o = start + local_o;
                        let p_row = std::slice::from_raw_parts(
                            packed_ptr.add(o * row_stride_bytes),
                            row_stride_bytes,
                        );
                        let gs_row = std::slice::from_raw_parts(
                            g_scales_f16_ptr.add(o * n_groups),
                            n_groups,
                        );
                        let mut v = dot_packed_group128_lut_i8(p_row, gs_row, lut_i8, x_q, in_dim) * x_scale;
                        if has_bias {
                            v += *bias_ptr.add(o);
                        }
                        *out_val = v;
                    }
                }
            }
            JobKind::LmHeadF32 {
                emb_ptr,
                h_ptr,
                logits_ptr,
                vocab_size,
                d_model,
            } => {
                let start = (tid * vocab_size) / n_threads;
                let end = ((tid + 1) * vocab_size) / n_threads;
                if start >= end {
                    return;
                }
                unsafe {
                    let h = std::slice::from_raw_parts(h_ptr, d_model);
                    let logits = std::slice::from_raw_parts_mut(logits_ptr.add(start), end - start);
                    for (local_c, out_l) in logits.iter_mut().enumerate() {
                        let c = start + local_c;
                        let row = std::slice::from_raw_parts(emb_ptr.add(c * d_model), d_model);
                        *out_l = dot_f32(row, h);
                    }
                }
            }
            JobKind::LmHeadI8 {
                emb_q_ptr,
                emb_scale_ptr,
                h_q_ptr,
                h_scale,
                logits_ptr,
                vocab_size,
                d_model,
            } => {
                let start = (tid * vocab_size) / n_threads;
                let end = ((tid + 1) * vocab_size) / n_threads;
                if start >= end {
                    return;
                }
                unsafe {
                    let h_q = std::slice::from_raw_parts(h_q_ptr, d_model);
                    let logits = std::slice::from_raw_parts_mut(logits_ptr.add(start), end - start);
                    for (local_c, out_l) in logits.iter_mut().enumerate() {
                        let c = start + local_c;
                        let row = std::slice::from_raw_parts(emb_q_ptr.add(c * d_model), d_model);
                        let acc = dot_i8_i8(row, h_q);
                        *out_l = (acc as f32) * (*emb_scale_ptr.add(c) * h_scale);
                    }
                }
            }
        }
    }

    #[inline]
    fn run_job(&self, job: JobKind) {
        let n = self.shared.n_threads;
        if n <= 1 {
            Self::exec_slice(job, 0, 1);
            return;
        }
        let workers_expected = n - 1;
        self.shared.done.store(0, Ordering::Relaxed);
        // Safety: no worker is currently reading `job` because previous epoch completed.
        unsafe {
            *self.shared.job.get() = Some(job);
        }
        let next_epoch = self.shared.epoch.load(Ordering::Relaxed) + 1;
        self.shared.epoch.store(next_epoch, Ordering::Release);

        // Wake any sleeping workers (only acquires lock briefly if they went to sleep)
        if let Ok(mut guard) = self.shared.wake_mu.try_lock() {
            *guard = next_epoch;
            self.shared.wake_cv.notify_all();
        } else {
            let mut guard = self.shared.wake_mu.lock().unwrap();
            *guard = next_epoch;
            self.shared.wake_cv.notify_all();
        }

        // Main thread executes chunk 0
        Self::exec_slice(job, 0, n);

        // Spin-wait until all worker threads finish this matvec
        while self.shared.done.load(Ordering::Acquire) < workers_expected {
            std::hint::spin_loop();
        }
    }
}

impl Drop for MatvecPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let mut guard = self.shared.wake_mu.lock().unwrap();
            *guard = usize::MAX;
            self.shared.epoch.store(usize::MAX, Ordering::Release);
            self.shared.wake_cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

#[derive(Clone, Debug)]
pub struct BitNetConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    /// Number of KV heads for Grouped-Query Attention (GQA). Must divide `n_heads`.
    pub n_kv_heads: usize,
    pub ffn_dim: usize,
    /// Number of FFN experts per layer (`1` = dense FFN, `> 1` = Sparse MoE FFN).
    pub num_experts: usize,
    /// Number of active experts routed per token (`1..=num_experts`).
    pub top_k: usize,
    pub max_seq_len: usize,
    pub seed: u64,
    /// RMSNorm epsilon (`1e-5` default, `1e-6` for Qwen2.5).
    pub rms_norm_eps: f32,
    /// RoPE base frequency (`10_000.0` default, `1_000_000.0` for Qwen2.5).
    pub rope_theta: f32,
    /// When `true`, FFN uses SwiGLU `w_down(silu(w_gate(x)) * w_up(x))` instead of `ReLU²`.
    pub use_swiglu: bool,
    /// When `true`, `w_q`, `w_k`, `w_v` carry `f32` biases (Qwen2 architecture).
    pub has_qkv_bias: bool,
    /// Optional explicit per-head dimension (`0` = `d_model / n_heads`).
    /// Needed for Qwen3-4B (`d=2560, H=32, head_dim=128 -> q_dim=4096`) and Qwen3-30B-A3B.
    pub head_dim_override: usize,
    /// When `true`, per-head `RMSNorm` (`q_norm`, `k_norm`) is applied before RoPE (Qwen3).
    pub has_qk_norm: bool,
    /// When `true`, `lm_head` is stored separately from `embed_tokens` (Qwen2.5-7B, Qwen3-8B/30B).
    pub has_untied_head: bool,
    /// When `true`, 2-bit weights use symmetric 4-level ParetoQ encoding (`{-3, -1, +1, +3}`).
    pub use_symm_2bit: bool,
    /// Combo Vang: Group-128 FP16 scales + per-matrix symmetric non-uniform 4-level LUT `[-c_hi, -c_lo, +c_lo, +c_hi]`.
    pub use_group128_lut: bool,
    /// Combo Vang: Block-128 normalized FWHT (`H_128 / sqrt(128)`) on activations before every `BitLinear`.
    pub use_hadamard_128: bool,
}

impl Default for BitNetConfig {
    fn default() -> Self {
        Self {
            vocab_size: 2048,
            d_model: 192,
            n_layers: 4,
            n_heads: 6,
            n_kv_heads: 6,
            ffn_dim: 512,
            num_experts: 1,
            top_k: 1,
            max_seq_len: 128,
            seed: 42,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            use_swiglu: false,
            has_qkv_bias: false,
            head_dim_override: 0,
            has_qk_norm: false,
            has_untied_head: false,
            use_symm_2bit: false,
            use_group128_lut: false,
            use_hadamard_128: false,
        }
    }
}

impl BitNetConfig {
    #[inline]
    pub fn head_dim(&self) -> usize {
        if self.head_dim_override > 0 {
            return self.head_dim_override;
        }
        assert!(self.n_heads > 0 && self.d_model % self.n_heads == 0);
        self.d_model / self.n_heads
    }

    #[inline]
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim()
    }

    #[inline]
    pub fn kv_heads(&self) -> usize {
        let kvh = if self.n_kv_heads == 0 {
            self.n_heads
        } else {
            self.n_kv_heads
        };
        assert!(kvh > 0 && self.n_heads % kvh == 0, "n_heads must be divisible by n_kv_heads");
        kvh
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.kv_heads() * self.head_dim()
    }

    #[inline]
    pub fn kv_group_size(&self) -> usize {
        self.n_heads / self.kv_heads()
    }

    #[inline]
    pub fn effective_experts(&self) -> usize {
        self.num_experts.max(1)
    }

    #[inline]
    pub fn effective_top_k(&self) -> usize {
        self.top_k.clamp(1, self.effective_experts())
    }
}

/// Quantizes `x: &[f32]` into symmetric INT8 `[-127, 127]` via per-token absmax scaling.
/// Returns `scale = max(|x|) / 127.0` so `x[i] ≈ x_q[i] * scale`.
#[inline]
pub fn quantize_activations_i8(x: &[f32], out_q: &mut [i8]) -> f32 {
    debug_assert!(out_q.len() >= x.len());
    let mut max_abs = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs < 1e-12 {
        out_q[..x.len()].fill(0);
        return 0.0;
    }
    let scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    for i in 0..x.len() {
        let q = (x[i] * inv_scale).round().clamp(-127.0, 127.0) as i8;
        out_q[i] = q;
    }
    scale
}

/// Bit-exact scalar reference dot product between a 2-bit packed ternary row
/// (`00=0, 01=+1, 10=-1`, 4 weights/byte) and an INT8 activation slice `x_q`.
#[inline]
pub fn dot_packed_ternary_i8_scalar(packed_row: &[u8], x_q: &[i8], in_dim: usize) -> i32 {
    let mut sum = 0i32;
    let full_bytes = in_dim / 4;
    for b in 0..full_bytes {
        let byte = packed_row[b];
        let base = b * 4;
        let c0 = byte & 0b11;
        let c1 = (byte >> 2) & 0b11;
        let c2 = (byte >> 4) & 0b11;
        let c3 = (byte >> 6) & 0b11;
        if c0 == 1 {
            sum += x_q[base] as i32;
        } else if c0 == 2 {
            sum -= x_q[base] as i32;
        }
        if c1 == 1 {
            sum += x_q[base + 1] as i32;
        } else if c1 == 2 {
            sum -= x_q[base + 1] as i32;
        }
        if c2 == 1 {
            sum += x_q[base + 2] as i32;
        } else if c2 == 2 {
            sum -= x_q[base + 2] as i32;
        }
        if c3 == 1 {
            sum += x_q[base + 3] as i32;
        } else if c3 == 2 {
            sum -= x_q[base + 3] as i32;
        }
    }
    let tail_start = full_bytes * 4;
    if tail_start < in_dim {
        let byte = packed_row[full_bytes];
        for k in 0..(in_dim - tail_start) {
            let c = (byte >> (k * 2)) & 0b11;
            if c == 1 {
                sum += x_q[tail_start + k] as i32;
            } else if c == 2 {
                sum -= x_q[tail_start + k] as i32;
            }
        }
    }
    sum
}

/// ARM64 NEON SIMD 2-bit packed ternary × INT8 dot product:
/// Processes **64 ternary weights (16 bytes) per iteration** using `vld1q_u8` + `vld4q_s8`
/// + `vqtbl1q_s8` (4-entry LUT decoding 2-bit codes -> `{-1, 0, +1}`) + `vmlal_s8` / `vmlal_high_s8`.
/// Zero branches, 2 bits/weight RAM bandwidth, bit-exact with `dot_packed_ternary_i8_scalar`!
#[cfg(target_arch = "aarch64")]
#[inline]
pub fn dot_packed_ternary_i8_neon(packed_row: &[u8], x_q: &[i8], in_dim: usize) -> i32 {
    use std::arch::aarch64::*;

    let chunks64 = in_dim / 64;
    let mut sum = 0i32;

    if chunks64 > 0 {
        unsafe {
            let lut_arr: [i8; 16] = [0, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            let lut = vld1q_s8(lut_arr.as_ptr());
            let mask3 = vdupq_n_u8(0b11);
            let mut acc32 = vdupq_n_s32(0);
            let mut acc16_lo = vdupq_n_s16(0);
            let mut acc16_hi = vdupq_n_s16(0);

            let w_ptr = packed_row.as_ptr();
            let x_ptr = x_q.as_ptr();

            for c in 0..chunks64 {
                let raw = vld1q_u8(w_ptr.add(c * 16));
                let xv = vld4q_s8(x_ptr.add(c * 64));

                let c0 = vandq_u8(raw, mask3);
                let c1 = vandq_u8(vshrq_n_u8::<2>(raw), mask3);
                let c2 = vandq_u8(vshrq_n_u8::<4>(raw), mask3);
                let c3 = vshrq_n_u8::<6>(raw);

                let w0 = vqtbl1q_s8(lut, c0);
                let w1 = vqtbl1q_s8(lut, c1);
                let w2 = vqtbl1q_s8(lut, c2);
                let w3 = vqtbl1q_s8(lut, c3);

                acc16_lo = vmlal_s8(acc16_lo, vget_low_s8(w0), vget_low_s8(xv.0));
                acc16_hi = vmlal_high_s8(acc16_hi, w0, xv.0);

                acc16_lo = vmlal_s8(acc16_lo, vget_low_s8(w1), vget_low_s8(xv.1));
                acc16_hi = vmlal_high_s8(acc16_hi, w1, xv.1);

                acc16_lo = vmlal_s8(acc16_lo, vget_low_s8(w2), vget_low_s8(xv.2));
                acc16_hi = vmlal_high_s8(acc16_hi, w2, xv.2);

                acc16_lo = vmlal_s8(acc16_lo, vget_low_s8(w3), vget_low_s8(xv.3));
                acc16_hi = vmlal_high_s8(acc16_hi, w3, xv.3);

                // Flush int16 accumulators into int32 every 32 chunks (max |acc16| <= 32*4*127 = 16256 < 32767)
                if (c & 31) == 31 {
                    acc32 = vpadalq_s16(acc32, acc16_lo);
                    acc32 = vpadalq_s16(acc32, acc16_hi);
                    acc16_lo = vdupq_n_s16(0);
                    acc16_hi = vdupq_n_s16(0);
                }
            }

            acc32 = vpadalq_s16(acc32, acc16_lo);
            acc32 = vpadalq_s16(acc32, acc16_hi);
            sum = vaddvq_s32(acc32);
        }
    }

    let done = chunks64 * 64;
    if done < in_dim {
        sum += dot_packed_ternary_i8_scalar(&packed_row[done / 4..], &x_q[done..], in_dim - done);
    }
    sum
}

/// x86_64 AVX2 SIMD 2-bit packed ternary × INT8 dot product:
/// Processes **32 ternary weights (8 bytes) per iteration** using `vpmovzxbd` + bit-unpack
/// + `vpshufb` LUT (`{-1, 0, +1}`) + `vpsignb` + `vpmaddubsw` + `vpmaddwd`.
/// Zero branches, bit-exact with `dot_packed_ternary_i8_scalar`!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_packed_ternary_i8_avx2(packed_row: &[u8], x_q: &[i8], in_dim: usize) -> i32 {
    use std::arch::x86_64::*;

    let chunks32 = in_dim / 32;
    let mut sum = 0i32;

    if chunks32 > 0 {
        let lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            0, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ));
        let mask_03 = _mm256_set1_epi32(0x0000_0003);
        let mask_0c = _mm256_set1_epi32(0x0000_000C);
        let mask_30 = _mm256_set1_epi32(0x0000_0030);
        let mask_c0 = _mm256_set1_epi32(0x0000_00C0);
        let ones_u8 = _mm256_set1_epi8(1);
        let ones_16 = _mm256_set1_epi16(1);
        let mut acc32 = _mm256_setzero_si256();

        let w_ptr = packed_row.as_ptr();
        let x_ptr = x_q.as_ptr();

        for c in 0..chunks32 {
            let raw8 = unsafe { _mm_loadl_epi64(w_ptr.add(c * 8) as *const __m128i) };
            let v = _mm256_cvtepu8_epi32(raw8);
            let c0 = _mm256_and_si256(v, mask_03);
            let c1 = _mm256_slli_epi32(_mm256_and_si256(v, mask_0c), 6);
            let c2 = _mm256_slli_epi32(_mm256_and_si256(v, mask_30), 12);
            let c3 = _mm256_slli_epi32(_mm256_and_si256(v, mask_c0), 18);
            let codes = _mm256_or_si256(_mm256_or_si256(c0, c1), _mm256_or_si256(c2, c3));

            let w = _mm256_shuffle_epi8(lut, codes);
            let xv = unsafe { _mm256_loadu_si256(x_ptr.add(c * 32) as *const __m256i) };
            let signed_x = _mm256_sign_epi8(xv, w);
            let pair16 = _mm256_maddubs_epi16(ones_u8, signed_x);
            let prod32 = _mm256_madd_epi16(pair16, ones_16);
            acc32 = _mm256_add_epi32(acc32, prod32);
        }

        let hi128 = _mm256_extracti128_si256::<1>(acc32);
        let lo128 = _mm256_castsi256_si128(acc32);
        let s128 = _mm_add_epi32(lo128, hi128);
        let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
        let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
        sum = _mm_cvtsi128_si32(s32);
    }

    let done = chunks32 * 32;
    if done < in_dim {
        sum += dot_packed_ternary_i8_scalar(&packed_row[done / 4..], &x_q[done..], in_dim - done);
    }
    sum
}

/// Dispatched 2-bit packed ternary × INT8 dot product (NEON on aarch64, AVX2 on x86_64, scalar fallback elsewhere).
#[inline]
pub fn dot_packed_ternary_i8(packed_row: &[u8], x_q: &[i8], in_dim: usize) -> i32 {
    #[cfg(target_arch = "aarch64")]
    {
        dot_packed_ternary_i8_neon(packed_row, x_q, in_dim)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { dot_packed_ternary_i8_avx2(packed_row, x_q, in_dim) };
        }
        dot_packed_ternary_i8_scalar(packed_row, x_q, in_dim)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_packed_ternary_i8_scalar(packed_row, x_q, in_dim)
    }
}

/// Bit-exact scalar reference dot product for **2.0-bit symmetric 4-level ParetoQ** weights
/// (`00=-3, 01=-1, 10=+1, 11=+3`, i.e. `w = 2 * code - 3`) × INT8 activation `x_q`.
/// Still 0 floating-point MatMuls: `±3 * x = ±((x << 1) + x)`!
#[inline]
pub fn dot_packed_symm2_i8_scalar(packed_row: &[u8], x_q: &[i8], in_dim: usize) -> i32 {
    const LUT: [i32; 4] = [-3, -1, 1, 3];
    let mut sum = 0i32;
    let full_bytes = in_dim / 4;
    for b in 0..full_bytes {
        let byte = packed_row[b];
        let base = b * 4;
        sum += LUT[(byte & 0b11) as usize] * (x_q[base] as i32);
        sum += LUT[((byte >> 2) & 0b11) as usize] * (x_q[base + 1] as i32);
        sum += LUT[((byte >> 4) & 0b11) as usize] * (x_q[base + 2] as i32);
        sum += LUT[((byte >> 6) & 0b11) as usize] * (x_q[base + 3] as i32);
    }
    let tail_start = full_bytes * 4;
    if tail_start < in_dim {
        let byte = packed_row[full_bytes];
        for k in 0..(in_dim - tail_start) {
            let c = ((byte >> (k * 2)) & 0b11) as usize;
            sum += LUT[c] * (x_q[tail_start + k] as i32);
        }
    }
    sum
}

/// ARM64 NEON SIMD 2.0-bit symmetric 4-level ParetoQ (`{-3, -1, +1, +3}`) × INT8 dot product:
/// Processes **64 weights (16 bytes) per iteration** using `vqtbl1q_s8` LUT `[-3, -1, +1, +3]`
/// + `vmlal_s8`. Exact same speed & 2 bits/weight RAM as 1.58-bit; flushes `acc16 -> acc32` every
/// 16 chunks (`16 * 4 * 3 * 127 = 24,384 < 32,767`, zero `i16` overflow!).
#[cfg(target_arch = "aarch64")]
#[inline]
pub fn dot_packed_symm2_i8_neon(packed_row: &[u8], x_q: &[i8], in_dim: usize) -> i32 {
    use std::arch::aarch64::*;

    let chunks64 = in_dim / 64;
    let mut sum = 0i32;

    if chunks64 > 0 {
        unsafe {
            let lut_arr: [i8; 16] = [-3, -1, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            let lut = vld1q_s8(lut_arr.as_ptr());
            let mask3 = vdupq_n_u8(0b11);
            let mut acc32 = vdupq_n_s32(0);
            let mut acc16_lo = vdupq_n_s16(0);
            let mut acc16_hi = vdupq_n_s16(0);

            let w_ptr = packed_row.as_ptr();
            let x_ptr = x_q.as_ptr();

            for c in 0..chunks64 {
                let raw = vld1q_u8(w_ptr.add(c * 16));
                let xv = vld4q_s8(x_ptr.add(c * 64));

                let c0 = vandq_u8(raw, mask3);
                let c1 = vandq_u8(vshrq_n_u8::<2>(raw), mask3);
                let c2 = vandq_u8(vshrq_n_u8::<4>(raw), mask3);
                let c3 = vshrq_n_u8::<6>(raw);

                let w0 = vqtbl1q_s8(lut, c0);
                let w1 = vqtbl1q_s8(lut, c1);
                let w2 = vqtbl1q_s8(lut, c2);
                let w3 = vqtbl1q_s8(lut, c3);

                acc16_lo = vmlal_s8(acc16_lo, vget_low_s8(w0), vget_low_s8(xv.0));
                acc16_hi = vmlal_high_s8(acc16_hi, w0, xv.0);

                acc16_lo = vmlal_s8(acc16_lo, vget_low_s8(w1), vget_low_s8(xv.1));
                acc16_hi = vmlal_high_s8(acc16_hi, w1, xv.1);

                acc16_lo = vmlal_s8(acc16_lo, vget_low_s8(w2), vget_low_s8(xv.2));
                acc16_hi = vmlal_high_s8(acc16_hi, w2, xv.2);

                acc16_lo = vmlal_s8(acc16_lo, vget_low_s8(w3), vget_low_s8(xv.3));
                acc16_hi = vmlal_high_s8(acc16_hi, w3, xv.3);

                // Flush int16 accumulators into int32 every 16 chunks (max |acc16| <= 16*4*3*127 = 24384 < 32767)
                if (c & 15) == 15 {
                    acc32 = vpadalq_s16(acc32, acc16_lo);
                    acc32 = vpadalq_s16(acc32, acc16_hi);
                    acc16_lo = vdupq_n_s16(0);
                    acc16_hi = vdupq_n_s16(0);
                }
            }

            acc32 = vpadalq_s16(acc32, acc16_lo);
            acc32 = vpadalq_s16(acc32, acc16_hi);
            sum = vaddvq_s32(acc32);
        }
    }

    let done = chunks64 * 64;
    if done < in_dim {
        sum += dot_packed_symm2_i8_scalar(&packed_row[done / 4..], &x_q[done..], in_dim - done);
    }
    sum
}

/// x86_64 AVX2 SIMD 2.0-bit symmetric 4-level ParetoQ (`{-3, -1, +1, +3}`) × INT8 dot product:
/// Processes **32 weights (8 bytes) per iteration** using `vpshufb` LUT + `vpabsb` + `vpsignb`
/// + `vpmaddubsw` + `vpmaddwd`. Zero `i16` overflow, bit-exact with scalar!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_packed_symm2_i8_avx2(packed_row: &[u8], x_q: &[i8], in_dim: usize) -> i32 {
    use std::arch::x86_64::*;

    let chunks32 = in_dim / 32;
    let mut sum = 0i32;

    if chunks32 > 0 {
        let lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            -3, -1, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ));
        let mask_03 = _mm256_set1_epi32(0x0000_0003);
        let mask_0c = _mm256_set1_epi32(0x0000_000C);
        let mask_30 = _mm256_set1_epi32(0x0000_0030);
        let mask_c0 = _mm256_set1_epi32(0x0000_00C0);
        let ones_16 = _mm256_set1_epi16(1);
        let mut acc32 = _mm256_setzero_si256();

        let w_ptr = packed_row.as_ptr();
        let x_ptr = x_q.as_ptr();

        for c in 0..chunks32 {
            let raw8 = unsafe { _mm_loadl_epi64(w_ptr.add(c * 8) as *const __m128i) };
            let v = _mm256_cvtepu8_epi32(raw8);
            let c0 = _mm256_and_si256(v, mask_03);
            let c1 = _mm256_slli_epi32(_mm256_and_si256(v, mask_0c), 6);
            let c2 = _mm256_slli_epi32(_mm256_and_si256(v, mask_30), 12);
            let c3 = _mm256_slli_epi32(_mm256_and_si256(v, mask_c0), 18);
            let codes = _mm256_or_si256(_mm256_or_si256(c0, c1), _mm256_or_si256(c2, c3));

            let w = _mm256_shuffle_epi8(lut, codes);
            let xv = unsafe { _mm256_loadu_si256(x_ptr.add(c * 32) as *const __m256i) };
            let abs_w = _mm256_abs_epi8(w);
            let signed_x = _mm256_sign_epi8(xv, w);
            let pair16 = _mm256_maddubs_epi16(abs_w, signed_x);
            let prod32 = _mm256_madd_epi16(pair16, ones_16);
            acc32 = _mm256_add_epi32(acc32, prod32);
        }

        let hi128 = _mm256_extracti128_si256::<1>(acc32);
        let lo128 = _mm256_castsi256_si128(acc32);
        let s128 = _mm_add_epi32(lo128, hi128);
        let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
        let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
        sum = _mm_cvtsi128_si32(s32);
    }

    let done = chunks32 * 32;
    if done < in_dim {
        sum += dot_packed_symm2_i8_scalar(&packed_row[done / 4..], &x_q[done..], in_dim - done);
    }
    sum
}

/// Dispatched 2.0-bit symmetric ParetoQ × INT8 dot product (NEON on aarch64, AVX2 on x86_64, scalar fallback elsewhere).
#[inline]
pub fn dot_packed_symm2_i8(packed_row: &[u8], x_q: &[i8], in_dim: usize) -> i32 {
    #[cfg(target_arch = "aarch64")]
    {
        dot_packed_symm2_i8_neon(packed_row, x_q, in_dim)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { dot_packed_symm2_i8_avx2(packed_row, x_q, in_dim) };
        }
        dot_packed_symm2_i8_scalar(packed_row, x_q, in_dim)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_packed_symm2_i8_scalar(packed_row, x_q, in_dim)
    }
}

/// Exact zero-dependency IEEE-754 binary16 (`u16`) -> `f32` decoder.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits as u32) >> 10) & 0x1F;
    let mant = (bits as u32) & 0x03FF;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16 -> normalized f32
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    } else if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

/// Zero-dependency IEEE-754 `f32` -> binary16 (`u16`) encoder (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - e);
        return sign | ((m + 1) >> 1) as u16;
    }
    let round = (mant + 0x0000_0FFF + ((mant >> 13) & 1)) >> 13;
    if round >= 0x0400 {
        sign | (((e + 1) as u16) << 10)
    } else {
        sign | ((e as u16) << 10) | (round as u16)
    }
}

/// Exact normalized Block-128 Fast Walsh-Hadamard Transform (`H_128 / sqrt(128)`):
/// Orthogonal (`H^T H = I`), 0 multiplications in the butterfly, flattens activation outliers
/// before INT8 `A8` quantization (QuIP# / QuaRot incoherence!). Trailing elements `< 128` unchanged.
#[inline]
pub fn fwht_block128_inplace(x: &mut [f32]) {
    const INV_SQRT_128: f32 = 0.08838834764831845; // 1.0 / sqrt(128.0)
    let full_blocks = x.len() / 128;
    for b in 0..full_blocks {
        let blk = &mut x[b * 128..(b + 1) * 128];
        let mut h = 1usize;
        while h < 128 {
            let step = h << 1;
            let mut i = 0usize;
            while i < 128 {
                for j in i..(i + h) {
                    let u = blk[j];
                    let v = blk[j + h];
                    blk[j] = u + v;
                    blk[j + h] = u - v;
                }
                i += step;
            }
            h = step;
        }
        for v in blk.iter_mut() {
            *v *= INV_SQRT_128;
        }
    }
}

/// Bit-exact scalar reference dot product for **Combo Vang Group-128 + Non-Uniform 4-Level LUT**
/// (`lut_i8 = [-c_hi, -c_lo, +c_lo, +c_hi]`, `|lut| <= 31`, FP16 scale per 128 weights).
#[inline]
pub fn dot_packed_group128_lut_i8_scalar(
    packed_row: &[u8],
    group_scales_f16: &[u16],
    lut_i8: [i8; 4],
    x_q: &[i8],
    in_dim: usize,
) -> f32 {
    let lut = [lut_i8[0] as i32, lut_i8[1] as i32, lut_i8[2] as i32, lut_i8[3] as i32];
    let n_groups = in_dim.div_ceil(128);
    let mut total = 0.0f32;
    for g in 0..n_groups {
        let g_start = g * 128;
        let g_end = (g_start + 128).min(in_dim);
        let g_len = g_end - g_start;
        let byte_start = g_start / 4;
        let full_bytes = g_len / 4;
        let mut g_sum = 0i32;
        for b in 0..full_bytes {
            let byte = packed_row[byte_start + b];
            let base = g_start + b * 4;
            g_sum += lut[(byte & 3) as usize] * (x_q[base] as i32);
            g_sum += lut[((byte >> 2) & 3) as usize] * (x_q[base + 1] as i32);
            g_sum += lut[((byte >> 4) & 3) as usize] * (x_q[base + 2] as i32);
            g_sum += lut[((byte >> 6) & 3) as usize] * (x_q[base + 3] as i32);
        }
        let tail_start = full_bytes * 4;
        if tail_start < g_len {
            let byte = packed_row[byte_start + full_bytes];
            for k in 0..(g_len - tail_start) {
                let c = ((byte >> (k * 2)) & 3) as usize;
                g_sum += lut[c] * (x_q[g_start + tail_start + k] as i32);
            }
        }
        total += (g_sum as f32) * f16_to_f32(group_scales_f16[g]);
    }
    total
}

/// ARM64 NEON SIMD **Group-128 + Non-Uniform 4-Level LUT** (`|lut_i8| <= 31`) × INT8 dot product:
/// Each 128-weight group = 2 × 64-weight NEON chunks (`vqtbl1q_s8(lut)` + `vmlal_s8`).
/// Max `|acc16|` per group = `8 * 31 * 127 = 31,496 < 32,767` -> ZERO `i16` overflow, ZERO extra flushes!
#[cfg(target_arch = "aarch64")]
#[inline]
pub fn dot_packed_group128_lut_i8_neon(
    packed_row: &[u8],
    group_scales_f16: &[u16],
    lut_i8: [i8; 4],
    x_q: &[i8],
    in_dim: usize,
) -> f32 {
    use std::arch::aarch64::*;

    let full_groups = in_dim / 128;
    let mut total = 0.0f32;

    if full_groups > 0 {
        unsafe {
            let lut_arr: [i8; 16] = [
                lut_i8[0], lut_i8[1], lut_i8[2], lut_i8[3],
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ];
            let lut = vld1q_s8(lut_arr.as_ptr());
            let mask3 = vdupq_n_u8(0b11);
            let w_ptr = packed_row.as_ptr();
            let x_ptr = x_q.as_ptr();

            for g in 0..full_groups {
                let mut acc16_lo = vdupq_n_s16(0);
                let mut acc16_hi = vdupq_n_s16(0);

                // Two 64-weight chunks = 128 weights = 1 complete Group-128!
                for sub in 0..2usize {
                    let c = g * 2 + sub;
                    let raw = vld1q_u8(w_ptr.add(c * 16));
                    let xv = vld4q_s8(x_ptr.add(c * 64));

                    let w0 = vqtbl1q_s8(lut, vandq_u8(raw, mask3));
                    let w1 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<2>(raw), mask3));
                    let w2 = vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8::<4>(raw), mask3));
                    let w3 = vqtbl1q_s8(lut, vshrq_n_u8::<6>(raw));

                    acc16_lo = vmlal_s8(acc16_lo, vget_low_s8(w0), vget_low_s8(xv.0));
                    acc16_hi = vmlal_high_s8(acc16_hi, w0, xv.0);
                    acc16_lo = vmlal_s8(acc16_lo, vget_low_s8(w1), vget_low_s8(xv.1));
                    acc16_hi = vmlal_high_s8(acc16_hi, w1, xv.1);
                    acc16_lo = vmlal_s8(acc16_lo, vget_low_s8(w2), vget_low_s8(xv.2));
                    acc16_hi = vmlal_high_s8(acc16_hi, w2, xv.2);
                    acc16_lo = vmlal_s8(acc16_lo, vget_low_s8(w3), vget_low_s8(xv.3));
                    acc16_hi = vmlal_high_s8(acc16_hi, w3, xv.3);
                }

                let acc32 = vpadalq_s16(vpaddlq_s16(acc16_lo), acc16_hi);
                let g_sum = vaddvq_s32(acc32);
                total += (g_sum as f32) * f16_to_f32(group_scales_f16[g]);
            }
        }
    }

    let done = full_groups * 128;
    if done < in_dim {
        total += dot_packed_group128_lut_i8_scalar(
            &packed_row[done / 4..],
            &group_scales_f16[full_groups..],
            lut_i8,
            &x_q[done..],
            in_dim - done,
        );
    }
    total
}

/// x86_64 AVX2 SIMD **Group-128 + Non-Uniform 4-Level LUT** (`|lut_i8| <= 31`) × INT8 dot product:
/// Each 128-weight group = 4 × 32-weight AVX2 chunks (`vpshufb` + `vpabsb` + `vpsignb` + `vpmaddubsw` + `vpmaddwd`).
/// Zero `i16` overflow, bit-exact with scalar!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_packed_group128_lut_i8_avx2(
    packed_row: &[u8],
    group_scales_f16: &[u16],
    lut_i8: [i8; 4],
    x_q: &[i8],
    in_dim: usize,
) -> f32 {
    use std::arch::x86_64::*;

    let full_groups = in_dim / 128;
    let mut total = 0.0f32;

    if full_groups > 0 {
        let lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            lut_i8[0], lut_i8[1], lut_i8[2], lut_i8[3],
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ));
        let mask_03 = _mm256_set1_epi32(0x0000_0003);
        let mask_0c = _mm256_set1_epi32(0x0000_000C);
        let mask_30 = _mm256_set1_epi32(0x0000_0030);
        let mask_c0 = _mm256_set1_epi32(0x0000_00C0);
        let ones_16 = _mm256_set1_epi16(1);

        let w_ptr = packed_row.as_ptr();
        let x_ptr = x_q.as_ptr();

        for g in 0..full_groups {
            let mut acc32 = _mm256_setzero_si256();
            for sub in 0..4usize {
                let c = g * 4 + sub;
                let raw8 = unsafe { _mm_loadl_epi64(w_ptr.add(c * 8) as *const __m128i) };
                let v = _mm256_cvtepu8_epi32(raw8);
                let c0 = _mm256_and_si256(v, mask_03);
                let c1 = _mm256_slli_epi32(_mm256_and_si256(v, mask_0c), 6);
                let c2 = _mm256_slli_epi32(_mm256_and_si256(v, mask_30), 12);
                let c3 = _mm256_slli_epi32(_mm256_and_si256(v, mask_c0), 18);
                let codes = _mm256_or_si256(_mm256_or_si256(c0, c1), _mm256_or_si256(c2, c3));

                let w = _mm256_shuffle_epi8(lut, codes);
                let xv = unsafe { _mm256_loadu_si256(x_ptr.add(c * 32) as *const __m256i) };
                let abs_w = _mm256_abs_epi8(w);
                let signed_x = _mm256_sign_epi8(xv, w);
                let pair16 = _mm256_maddubs_epi16(abs_w, signed_x);
                let prod32 = _mm256_madd_epi16(pair16, ones_16);
                acc32 = _mm256_add_epi32(acc32, prod32);
            }

            let hi128 = _mm256_extracti128_si256::<1>(acc32);
            let lo128 = _mm256_castsi256_si128(acc32);
            let s128 = _mm_add_epi32(lo128, hi128);
            let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
            let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
            let g_sum = _mm_cvtsi128_si32(s32);
            total += (g_sum as f32) * f16_to_f32(group_scales_f16[g]);
        }
    }

    let done = full_groups * 128;
    if done < in_dim {
        total += dot_packed_group128_lut_i8_scalar(
            &packed_row[done / 4..],
            &group_scales_f16[full_groups..],
            lut_i8,
            &x_q[done..],
            in_dim - done,
        );
    }
    total
}

/// Dispatched Group-128 Non-Uniform 4-Level LUT × INT8 dot product (NEON on aarch64, AVX2 on x86_64, scalar fallback elsewhere).
#[inline]
pub fn dot_packed_group128_lut_i8(
    packed_row: &[u8],
    group_scales_f16: &[u16],
    lut_i8: [i8; 4],
    x_q: &[i8],
    in_dim: usize,
) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        dot_packed_group128_lut_i8_neon(packed_row, group_scales_f16, lut_i8, x_q, in_dim)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe {
                dot_packed_group128_lut_i8_avx2(packed_row, group_scales_f16, lut_i8, x_q, in_dim)
            };
        }
        dot_packed_group128_lut_i8_scalar(packed_row, group_scales_f16, lut_i8, x_q, in_dim)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_packed_group128_lut_i8_scalar(packed_row, group_scales_f16, lut_i8, x_q, in_dim)
    }
}

/// Exact overflow-free INT8 × INT8 dot product (ARM64 NEON `vmull_s8` + `vpadalq_s16` on aarch64).
/// Powers 4x faster & 4x smaller INT8 Tied LM Head for 152K-vocab models like Qwen2.5!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;

    let n = a.len();
    let chunks16 = n / 16;
    let mut sum = 0i32;
    if chunks16 > 0 {
        let mut acc32 = _mm256_setzero_si256();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        for c in 0..chunks16 {
            let off = c * 16;
            let va16 = _mm256_cvtepi8_epi16(unsafe { _mm_loadu_si128(ap.add(off) as *const __m128i) });
            let vb16 = _mm256_cvtepi8_epi16(unsafe { _mm_loadu_si128(bp.add(off) as *const __m128i) });
            let prod32 = _mm256_madd_epi16(va16, vb16);
            acc32 = _mm256_add_epi32(acc32, prod32);
        }
        let hi128 = _mm256_extracti128_si256::<1>(acc32);
        let lo128 = _mm256_castsi256_si128(acc32);
        let s128 = _mm_add_epi32(lo128, hi128);
        let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
        let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
        sum = _mm_cvtsi128_si32(s32);
    }
    let mut idx = chunks16 * 16;
    while idx < n {
        sum += (a[idx] as i32) * (b[idx] as i32);
        idx += 1;
    }
    sum
}

#[inline]
pub fn dot_i8_i8(a: &[i8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let n = a.len();
        let chunks16 = n / 16;
        let mut sum = 0i32;
        if chunks16 > 0 {
            unsafe {
                let mut acc32 = vdupq_n_s32(0);
                let ap = a.as_ptr();
                let bp = b.as_ptr();
                for c in 0..chunks16 {
                    let off = c * 16;
                    let va = vld1q_s8(ap.add(off));
                    let vb = vld1q_s8(bp.add(off));
                    let p_lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
                    let p_hi = vmull_high_s8(va, vb);
                    acc32 = vpadalq_s16(acc32, p_lo);
                    acc32 = vpadalq_s16(acc32, p_hi);
                }
                sum = vaddvq_s32(acc32);
            }
        }
        let mut idx = chunks16 * 16;
        while idx < n {
            sum += (a[idx] as i32) * (b[idx] as i32);
            idx += 1;
        }
        sum
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { dot_i8_i8_avx2(a, b) };
        }
        let mut sum = 0i32;
        for i in 0..a.len() {
            sum += (a[i] as i32) * (b[i] as i32);
        }
        sum
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let mut sum = 0i32;
        for i in 0..a.len() {
            sum += (a[i] as i32) * (b[i] as i32);
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let n = a.len();
    let chunks32 = n / 32;
    let mut sum = 0.0f32;
    if chunks32 > 0 {
        let mut v0 = _mm256_setzero_ps();
        let mut v1 = _mm256_setzero_ps();
        let mut v2 = _mm256_setzero_ps();
        let mut v3 = _mm256_setzero_ps();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        for c in 0..chunks32 {
            let off = c * 32;
            v0 = _mm256_fmadd_ps(
                unsafe { _mm256_loadu_ps(ap.add(off)) },
                unsafe { _mm256_loadu_ps(bp.add(off)) },
                v0,
            );
            v1 = _mm256_fmadd_ps(
                unsafe { _mm256_loadu_ps(ap.add(off + 8)) },
                unsafe { _mm256_loadu_ps(bp.add(off + 8)) },
                v1,
            );
            v2 = _mm256_fmadd_ps(
                unsafe { _mm256_loadu_ps(ap.add(off + 16)) },
                unsafe { _mm256_loadu_ps(bp.add(off + 16)) },
                v2,
            );
            v3 = _mm256_fmadd_ps(
                unsafe { _mm256_loadu_ps(ap.add(off + 24)) },
                unsafe { _mm256_loadu_ps(bp.add(off + 24)) },
                v3,
            );
        }
        let s01 = _mm256_add_ps(v0, v1);
        let s23 = _mm256_add_ps(v2, v3);
        let s = _mm256_add_ps(s01, s23);
        let hi = _mm256_extractf128_ps::<1>(s);
        let lo = _mm256_castps256_ps128(s);
        let r4 = _mm_add_ps(lo, hi);
        let r2 = _mm_add_ps(r4, _mm_movehl_ps(r4, r4));
        let r1 = _mm_add_ss(r2, _mm_shuffle_ps::<1>(r2, r2));
        sum = _mm_cvtss_f32(r1);
    }
    let mut idx = chunks32 * 32;
    while idx < n {
        sum += a[idx] * b[idx];
        idx += 1;
    }
    sum
}

/// Fast f32 dot product (4x-unrolled NEON FMA on aarch64, AVX2+FMA on x86_64, clean scalar fallback elsewhere).
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let n = a.len();
        let chunks16 = n / 16;
        let mut sum = 0.0f32;
        if chunks16 > 0 {
            unsafe {
                let mut v0 = vdupq_n_f32(0.0);
                let mut v1 = vdupq_n_f32(0.0);
                let mut v2 = vdupq_n_f32(0.0);
                let mut v3 = vdupq_n_f32(0.0);
                let ap = a.as_ptr();
                let bp = b.as_ptr();
                for c in 0..chunks16 {
                    let off = c * 16;
                    v0 = vfmaq_f32(v0, vld1q_f32(ap.add(off)), vld1q_f32(bp.add(off)));
                    v1 = vfmaq_f32(v1, vld1q_f32(ap.add(off + 4)), vld1q_f32(bp.add(off + 4)));
                    v2 = vfmaq_f32(v2, vld1q_f32(ap.add(off + 8)), vld1q_f32(bp.add(off + 8)));
                    v3 = vfmaq_f32(v3, vld1q_f32(ap.add(off + 12)), vld1q_f32(bp.add(off + 12)));
                }
                let s01 = vaddq_f32(v0, v1);
                let s23 = vaddq_f32(v2, v3);
                sum = vaddvq_f32(vaddq_f32(s01, s23));
            }
        }
        let mut idx = chunks16 * 16;
        while idx < n {
            sum += a[idx] * b[idx];
            idx += 1;
        }
        sum
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_avx2_fma(a, b) };
        }
        let mut sum = 0.0f32;
        for i in 0..a.len() {
            sum += a[i] * b[i];
        }
        sum
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let mut sum = 0.0f32;
        for i in 0..a.len() {
            sum += a[i] * b[i];
        }
        sum
    }
}

/// A 1.58-bit ternary linear layer (`out_dim x in_dim`, no bias).
///
/// - **Inference-only mode (`load_packed` / `new_inference_random`):**
///   `w`, `m`, `v`, and `q` are ALL empty (`0 bytes`)! Only `packed: Vec<u8>` (strictly 2 bits/weight,
///   row-aligned to `row_stride_bytes = in_dim.div_ceil(4)`) + `gamma: f32` live in RAM.
/// - **Training mode (`new`):**
///   Maintains master `f32` latent weights `w` + AdamW moments `m, v`, unpacked `q: Vec<i8>` for fast
///   STE backward, and synchronized 2-bit `packed: Vec<u8>` for fast W1.58A8 inference.
#[derive(Clone, Debug)]
pub struct BitLinear {
    pub out_dim: usize,
    pub in_dim: usize,
    pub row_stride_bytes: usize,
    /// Master latent weights (empty in inference-only mode).
    pub w: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    /// Unpacked `{-1, 0, +1}` copy used during training STE backward (empty in inference-only mode).
    pub q: Vec<i8>,
    /// True 2-bit packed ternary weights (`out_dim * row_stride_bytes`, 4 weights/byte).
    /// Code: `00=0, 01=+1, 10=-1`.
    pub packed: Vec<u8>,
    /// Absmean scale factor `gamma = mean(|W|)` (used when `gamma_per_row` is empty).
    pub gamma: f32,
    /// Optional per-row absmean scale factors (`out_dim` floats for `BITNV703` HF QAT models).
    pub gamma_per_row: Vec<f32>,
    /// Optional output bias (`out_dim` floats, e.g. Qwen2 `q_proj`/`k_proj`/`v_proj`).
    pub bias: Vec<f32>,
    /// When `true`, `packed` uses symmetric 4-level ParetoQ 2-bit encoding (`00=-3, 01=-1, 10=+1, 11=+3`).
    pub symm_2bit: bool,
    /// Combo Vang: `[c_lo, c_hi]` defining symmetric 4-level `i8` LUT `[-c_hi, -c_lo, +c_lo, +c_hi]` (`|c| <= 31`).
    pub lut_pair: [u8; 2],
    /// Combo Vang: FP16 (`u16`) group scales `[out_dim * ceil(in_dim / 128)]` (empty when not Group-128).
    pub group_scales_f16: Vec<u16>,
}

impl BitLinear {
    pub fn new(out_dim: usize, in_dim: usize, rng: &mut XorShift64) -> Self {
        let n = out_dim * in_dim;
        let row_stride_bytes = in_dim.div_ceil(4);
        let limit = (3.0f32 / in_dim as f32).sqrt();
        let mut w = Vec::with_capacity(n);
        for _ in 0..n {
            let r = rng.next_f32() * 2.0 - 1.0;
            w.push(r * limit);
        }
        let mut layer = Self {
            out_dim,
            in_dim,
            row_stride_bytes,
            w,
            m: vec![0.0; n],
            v: vec![0.0; n],
            q: vec![0i8; n],
            packed: vec![0u8; out_dim * row_stride_bytes],
            gamma: 1.0,
            gamma_per_row: Vec::new(),
            bias: Vec::new(),
            symm_2bit: false,
            lut_pair: [0, 0],
            group_scales_f16: Vec::new(),
        };
        layer.quantize();
        layer
    }

    /// Allocates an inference-only 2-bit packed `BitLinear` with random ternary weights (`0` bytes for f32 `w/m/v/q`).
    /// Used by `bitlm v7-bench` to benchmark 100M–1B+ 1.58-bit models directly in ~2 bits/param RAM!
    pub fn new_inference_random(out_dim: usize, in_dim: usize, rng: &mut XorShift64) -> Self {
        Self::new_inference_random_mode(out_dim, in_dim, rng, false)
    }

    pub fn new_inference_random_mode(
        out_dim: usize,
        in_dim: usize,
        rng: &mut XorShift64,
        symm_2bit: bool,
    ) -> Self {
        let row_stride_bytes = in_dim.div_ceil(4);
        let mut packed = vec![0u8; out_dim * row_stride_bytes];
        for o in 0..out_dim {
            let row = &mut packed[o * row_stride_bytes..(o + 1) * row_stride_bytes];
            let full_bytes = in_dim / 4;
            for b in 0..full_bytes {
                let r = rng.next_u64();
                if symm_2bit {
                    row[b] = (r & 0xFF) as u8;
                } else {
                    let c0 = ((r & 3) as u8) % 3;
                    let c1 = (((r >> 2) & 3) as u8) % 3;
                    let c2 = (((r >> 4) & 3) as u8) % 3;
                    let c3 = (((r >> 6) & 3) as u8) % 3;
                    row[b] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
                }
            }
            let tail = in_dim - full_bytes * 4;
            if tail > 0 {
                let r = rng.next_u64();
                let mut byte = 0u8;
                for k in 0..tail {
                    let raw = ((r >> (k * 2)) & 3) as u8;
                    let c = if symm_2bit { raw } else { raw % 3 };
                    byte |= c << (k * 2);
                }
                row[full_bytes] = byte;
            }
        }
        Self {
            out_dim,
            in_dim,
            row_stride_bytes,
            w: Vec::new(),
            m: Vec::new(),
            v: Vec::new(),
            q: Vec::new(),
            packed,
            gamma: if symm_2bit {
                (0.5f32 / in_dim as f32).sqrt()
            } else {
                (1.0f32 / in_dim as f32).sqrt()
            },
            gamma_per_row: Vec::new(),
            bias: Vec::new(),
            symm_2bit,
            lut_pair: [0, 0],
            group_scales_f16: Vec::new(),
        }
    }

    pub fn new_inference_random_group128(
        out_dim: usize,
        in_dim: usize,
        rng: &mut XorShift64,
        c_lo: u8,
        c_hi: u8,
    ) -> Self {
        let mut bl = Self::new_inference_random_mode(out_dim, in_dim, rng, true);
        let n_groups = in_dim.div_ceil(128);
        let base_s = (0.04f32 / (in_dim as f32).sqrt()) / (c_hi as f32 / 3.0);
        let mut gs = Vec::with_capacity(out_dim * n_groups);
        for _ in 0..(out_dim * n_groups) {
            let jitter = 0.7 + 0.6 * rng.next_f32();
            gs.push(f32_to_f16(base_s * jitter));
        }
        bl.lut_pair = [c_lo, c_hi];
        bl.group_scales_f16 = gs;
        bl
    }

    #[inline]
    pub fn lut_i8(&self) -> [i8; 4] {
        let lo = self.lut_pair[0] as i8;
        let hi = self.lut_pair[1] as i8;
        [-hi, -lo, lo, hi]
    }

    /// Rebuilds the 2-bit packed row-aligned buffer from `self.q`.
    #[inline]
    pub fn sync_packed_from_q(&mut self) {
        let rs = self.row_stride_bytes;
        self.packed.resize(self.out_dim * rs, 0);
        self.packed.fill(0);
        for o in 0..self.out_dim {
            let q_row = &self.q[o * self.in_dim..(o + 1) * self.in_dim];
            let p_row = &mut self.packed[o * rs..(o + 1) * rs];
            for (i, &qv) in q_row.iter().enumerate() {
                let code: u8 = if qv > 0 { 1 } else if qv < 0 { 2 } else { 0 };
                p_row[i >> 2] |= code << ((i & 3) * 2);
            }
        }
    }

    /// Exact BitNet b1.58 absmean ternary quantization: `W_q = RoundClip(W / (gamma + eps), -1, 1)`.
    pub fn quantize(&mut self) {
        if self.w.is_empty() {
            return;
        }
        let mut abs_sum = 0.0f64;
        for &val in &self.w {
            abs_sum += val.abs() as f64;
        }
        let gamma = ((abs_sum / self.w.len() as f64) as f32).max(1e-5);
        self.gamma = gamma;
        let inv = 1.0 / gamma;

        for (qi, &wi) in self.q.iter_mut().zip(self.w.iter()) {
            let scaled = wi * inv;
            *qi = if scaled >= 0.5 {
                1
            } else if scaled <= -0.5 {
                -1
            } else {
                0
            };
        }
        self.sync_packed_from_q();
    }

    /// Ultra-fast W1.58A8 inference matvec: `y[o] = (gamma[o] * x_scale) * dot(packed[o], x_q) + bias[o]`.
    /// Uses ARM64 NEON 64-weight/iter kernel + persistent `MatvecPool` when provided.
    #[inline]
    pub fn forward_vec_i8_pool(
        &self,
        x_q: &[i8],
        x_scale: f32,
        y: &mut [f32],
        pool: Option<&MatvecPool>,
    ) {
        debug_assert!(x_q.len() >= self.in_dim);
        debug_assert_eq!(y.len(), self.out_dim);
        let has_bias = !self.bias.is_empty();
        if x_scale == 0.0 {
            if has_bias {
                y.copy_from_slice(&self.bias);
            } else {
                y.fill(0.0);
            }
            return;
        }

        let in_d = self.in_dim;
        let rs = self.row_stride_bytes;
        let work = self.out_dim * in_d;

        // Combo Vang fast path: Group-128 FP16 scales + Non-Uniform 4-Level LUT
        if !self.group_scales_f16.is_empty() {
            let n_groups = in_d.div_ceil(128);
            let lut = self.lut_i8();
            if let Some(p) = pool {
                if p.n_threads() > 1 && work >= PARALLEL_MATVEC_THRESHOLD {
                    p.run_job(JobKind::Group128LutI8 {
                        packed_ptr: self.packed.as_ptr(),
                        g_scales_f16_ptr: self.group_scales_f16.as_ptr(),
                        x_q_ptr: x_q.as_ptr(),
                        y_ptr: y.as_mut_ptr(),
                        out_dim: self.out_dim,
                        in_dim: in_d,
                        row_stride_bytes: rs,
                        n_groups,
                        x_scale,
                        lut_i8: lut,
                        bias_ptr: if has_bias { self.bias.as_ptr() } else { std::ptr::null() },
                    });
                    return;
                }
            }
            for o in 0..self.out_dim {
                let p_row = &self.packed[o * rs..(o + 1) * rs];
                let gs_row = &self.group_scales_f16[o * n_groups..(o + 1) * n_groups];
                let mut v = dot_packed_group128_lut_i8(p_row, gs_row, lut, x_q, in_d) * x_scale;
                if has_bias {
                    v += self.bias[o];
                }
                y[o] = v;
            }
            return;
        }

        let has_row_g = !self.gamma_per_row.is_empty();

        if let Some(p) = pool {
            if p.n_threads() > 1 && work >= PARALLEL_MATVEC_THRESHOLD {
                p.run_job(JobKind::TernaryI8 {
                    packed_ptr: self.packed.as_ptr(),
                    x_q_ptr: x_q.as_ptr(),
                    y_ptr: y.as_mut_ptr(),
                    out_dim: self.out_dim,
                    in_dim: in_d,
                    row_stride_bytes: rs,
                    x_scale,
                    scalar_gamma: self.gamma,
                    gamma_row_ptr: if has_row_g {
                        self.gamma_per_row.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    bias_ptr: if has_bias {
                        self.bias.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    symm_2bit: self.symm_2bit,
                });
                return;
            }
        }

        let packed = &self.packed;
        let combined_scalar = self.gamma * x_scale;
        for o in 0..self.out_dim {
            let p_row = &packed[o * rs..(o + 1) * rs];
            let acc = if self.symm_2bit {
                dot_packed_symm2_i8(p_row, x_q, in_d)
            } else {
                dot_packed_ternary_i8(p_row, x_q, in_d)
            };
            let scale = if has_row_g {
                self.gamma_per_row[o] * x_scale
            } else {
                combined_scalar
            };
            let mut v = (acc as f32) * scale;
            if has_bias {
                v += self.bias[o];
            }
            y[o] = v;
        }
    }

    /// Convenience W1.58A8 matvec (uses `std::thread::scope` fallback if no persistent pool is passed).
    #[inline]
    pub fn forward_vec_i8(&self, x_q: &[i8], x_scale: f32, y: &mut [f32], threads: usize) {
        if threads <= 1 || self.out_dim * self.in_dim < PARALLEL_MATVEC_THRESHOLD * 4 {
            self.forward_vec_i8_pool(x_q, x_scale, y, None);
            return;
        }
        let combined_scale = self.gamma * x_scale;
        if combined_scale == 0.0 {
            y.fill(0.0);
            return;
        }
        let in_d = self.in_dim;
        let rs = self.row_stride_bytes;
        let packed = &self.packed;
        let use_threads = threads.min(self.out_dim);
        let chunk_rows = self.out_dim.div_ceil(use_threads);
        thread::scope(|s| {
            for (t_idx, y_chunk) in y.chunks_mut(chunk_rows).enumerate() {
                let row_start = t_idx * chunk_rows;
                s.spawn(move || {
                    for (local_o, out_val) in y_chunk.iter_mut().enumerate() {
                        let o = row_start + local_o;
                        let p_row = &packed[o * rs..(o + 1) * rs];
                        let acc = dot_packed_ternary_i8(p_row, x_q, in_d);
                        *out_val = (acc as f32) * combined_scale;
                    }
                });
            }
        });
    }

    /// Exact f32-activation ternary matvec used during training forward pass.
    #[inline]
    pub fn forward_vec(&self, x: &[f32], y: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(y.len(), self.out_dim);
        let gamma = self.gamma;
        let in_d = self.in_dim;

        if !self.q.is_empty() {
            for o in 0..self.out_dim {
                let row = &self.q[o * in_d..(o + 1) * in_d];
                let mut sum = 0.0f32;
                for i in 0..in_d {
                    let qv = row[i];
                    if qv > 0 {
                        sum += x[i];
                    } else if qv < 0 {
                        sum -= x[i];
                    }
                }
                y[o] = sum * gamma;
            }
        } else {
            let mut x_q = vec![0i8; in_d];
            let x_scale = quantize_activations_i8(x, &mut x_q);
            self.forward_vec_i8(&x_q, x_scale, y, 1);
        }
    }

    /// Forward over a sequence `X: [T x in_dim]` -> `Y: [T x out_dim]`.
    #[inline]
    pub fn forward_seq(&self, x: &[f32], t_len: usize, y: &mut [f32]) {
        let in_d = self.in_dim;
        let out_d = self.out_dim;
        for t in 0..t_len {
            self.forward_vec(&x[t * in_d..(t + 1) * in_d], &mut y[t * out_d..(t + 1) * out_d]);
        }
    }

    /// Exact STE backward for ONE token vector `x[in_dim]`, `dy[out_dim]`, scaled by `weight`.
    #[inline]
    pub fn backward_vec_weighted(
        &self,
        x: &[f32],
        dy: &[f32],
        weight: f32,
        dx: &mut [f32],
        dw: &mut [f32],
    ) {
        let in_d = self.in_dim;
        let out_d = self.out_dim;
        let gamma = self.gamma;

        for o in 0..out_d {
            let g = dy[o] * weight;
            if g == 0.0 {
                continue;
            }
            let g_scaled = g * gamma;
            let q_row = &self.q[o * in_d..(o + 1) * in_d];
            let dw_row = &mut dw[o * in_d..(o + 1) * in_d];

            for i in 0..in_d {
                let qv = q_row[i];
                if qv > 0 {
                    dx[i] += g_scaled;
                } else if qv < 0 {
                    dx[i] -= g_scaled;
                }
                dw_row[i] += g * x[i];
            }
        }
    }

    /// Exact STE backward over a sequence.
    #[inline]
    pub fn backward_seq(
        &self,
        x: &[f32],
        dy: &[f32],
        t_len: usize,
        dx: &mut [f32],
        dw: &mut [f32],
    ) {
        let in_d = self.in_dim;
        let out_d = self.out_dim;
        for t in 0..t_len {
            self.backward_vec_weighted(
                &x[t * in_d..(t + 1) * in_d],
                &dy[t * out_d..(t + 1) * out_d],
                1.0,
                &mut dx[t * in_d..(t + 1) * in_d],
                dw,
            );
        }
    }

    /// AdamW step on master latent weights, followed by immediate 1.58-bit re-quantization!
    pub fn adamw_step(&mut self, grad: &[f32], lr: f32, wd: f32, step: u32) {
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - b1.powi(step as i32);
        let bc2 = 1.0 - b2.powi(step as i32);
        let lr_t = lr * (bc2.sqrt() / bc1);

        for i in 0..self.w.len() {
            let g = grad[i];
            let mi = b1 * self.m[i] + (1.0 - b1) * g;
            let vi = b2 * self.v[i] + (1.0 - b2) * g * g;
            self.m[i] = mi;
            self.v[i] = vi;
            let w_decayed = self.w[i] * (1.0 - lr * wd);
            self.w[i] = w_decayed - lr_t * mi / (vi.sqrt() + eps);
        }
        self.quantize();
    }

    pub fn param_count(&self) -> usize {
        self.out_dim * self.in_dim
    }

    /// True packed 2-bit inference footprint in RAM (2 bits/weight + scale(s) + optional bias).
    pub fn packed_inference_bytes(&self) -> usize {
        self.packed.len()
            + if !self.group_scales_f16.is_empty() {
                4 + self.group_scales_f16.len() * 2
            } else if self.gamma_per_row.is_empty() {
                4
            } else {
                self.gamma_per_row.len() * 4
            }
            + self.bias.len() * 4
    }

    /// Writes `[gamma: f32 LE]` followed by tightly 2-bit packed flattened weights (`(out*in).div_ceil(4)` bytes).
    /// Byte-for-byte compatible with both `BITNV701`, `BITNV702`, and `scripts/train_v7_gpu.py`.
    pub fn write_packed<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(&self.gamma.to_le_bytes())?;
        if self.in_dim % 4 == 0 {
            // Row-aligned buffer is already identical to tightly flattened packing!
            w.write_all(&self.packed)
        } else {
            let n = self.out_dim * self.in_dim;
            let mut flat = vec![0u8; n.div_ceil(4)];
            let rs = self.row_stride_bytes;
            let mut idx = 0usize;
            for o in 0..self.out_dim {
                let p_row = &self.packed[o * rs..(o + 1) * rs];
                for i in 0..self.in_dim {
                    let code = (p_row[i >> 2] >> ((i & 3) * 2)) & 0b11;
                    flat[idx >> 2] |= code << ((idx & 3) * 2);
                    idx += 1;
                }
            }
            w.write_all(&flat)
        }
    }

    /// Reads tightly packed 2-bit weights (`BITNV701`/`BITNV702` scalar gamma).
    pub fn read_packed<R: Read>(r: &mut R, out_dim: usize, in_dim: usize) -> io::Result<Self> {
        Self::read_packed_ex(r, out_dim, in_dim, false, false, false, false)
    }

    /// Reads tightly packed 2-bit weights with optional per-row `gamma`, optional `f32` bias,
    /// optional symmetric 4-level ParetoQ 2-bit mode, and optional Combo Vang Group-128 FP16 + Non-Uniform LUT.
    pub fn read_packed_ex<R: Read>(
        r: &mut R,
        out_dim: usize,
        in_dim: usize,
        per_row_gamma: bool,
        has_bias: bool,
        symm_2bit: bool,
        group128_lut: bool,
    ) -> io::Result<Self> {
        let (gamma, gamma_per_row, lut_pair, group_scales_f16) = if group128_lut {
            let mut hdr = [0u8; 4];
            r.read_exact(&mut hdr)?;
            let lut_pair = [hdr[0], hdr[1]];
            let n_groups = in_dim.div_ceil(128);
            let total_gs = out_dim * n_groups;
            let mut raw = vec![0u8; total_gs * 2];
            r.read_exact(&mut raw)?;
            let mut gs = vec![0u16; total_gs];
            for i in 0..total_gs {
                gs[i] = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
            }
            (1.0f32, Vec::new(), lut_pair, gs)
        } else if per_row_gamma {
            let mut raw = vec![0u8; out_dim * 4];
            r.read_exact(&mut raw)?;
            let mut gv = vec![0.0f32; out_dim];
            for i in 0..out_dim {
                gv[i] = f32::from_le_bytes([
                    raw[i * 4],
                    raw[i * 4 + 1],
                    raw[i * 4 + 2],
                    raw[i * 4 + 3],
                ]);
            }
            (1.0f32, gv, [0, 0], Vec::new())
        } else {
            let mut f_buf = [0u8; 4];
            r.read_exact(&mut f_buf)?;
            (f32::from_le_bytes(f_buf), Vec::new(), [0, 0], Vec::new())
        };

        let n = out_dim * in_dim;
        let row_stride_bytes = in_dim.div_ceil(4);

        let packed = if in_dim % 4 == 0 {
            let mut buf = vec![0u8; out_dim * row_stride_bytes];
            r.read_exact(&mut buf)?;
            buf
        } else {
            let mut flat = vec![0u8; n.div_ceil(4)];
            r.read_exact(&mut flat)?;
            let mut row_packed = vec![0u8; out_dim * row_stride_bytes];
            let mut idx = 0usize;
            for o in 0..out_dim {
                let p_row = &mut row_packed[o * row_stride_bytes..(o + 1) * row_stride_bytes];
                for i in 0..in_dim {
                    let code = (flat[idx >> 2] >> ((idx & 3) * 2)) & 0b11;
                    p_row[i >> 2] |= code << ((i & 3) * 2);
                    idx += 1;
                }
            }
            row_packed
        };

        let bias = if has_bias {
            let mut raw = vec![0u8; out_dim * 4];
            r.read_exact(&mut raw)?;
            let mut bv = vec![0.0f32; out_dim];
            for i in 0..out_dim {
                bv[i] = f32::from_le_bytes([
                    raw[i * 4],
                    raw[i * 4 + 1],
                    raw[i * 4 + 2],
                    raw[i * 4 + 3],
                ]);
            }
            bv
        } else {
            Vec::new()
        };

        Ok(Self {
            out_dim,
            in_dim,
            row_stride_bytes,
            w: Vec::new(),
            m: Vec::new(),
            v: Vec::new(),
            q: Vec::new(),
            packed,
            gamma,
            gamma_per_row,
            bias,
            symm_2bit: symm_2bit || group128_lut,
            lut_pair,
            group_scales_f16,
        })
    }
}

#[derive(Clone, Debug)]
pub struct RmsNorm {
    pub dim: usize,
    pub eps: f32,
    pub scale: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

impl RmsNorm {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            eps: 1e-5,
            scale: vec![1.0; dim],
            m: vec![0.0; dim],
            v: vec![0.0; dim],
        }
    }

    pub fn new_inference(dim: usize) -> Self {
        Self {
            dim,
            eps: 1e-5,
            scale: vec![1.0; dim],
            m: Vec::new(),
            v: Vec::new(),
        }
    }

    #[inline]
    pub fn forward_vec(&self, x: &[f32], y: &mut [f32]) -> f32 {
        let ss = dot_f32(x, x);
        let inv_rms = 1.0 / (ss / self.dim as f32 + self.eps).sqrt();
        for i in 0..self.dim {
            y[i] = x[i] * inv_rms * self.scale[i];
        }
        inv_rms
    }

    #[inline]
    pub fn forward_inplace(&self, x: &mut [f32]) {
        let ss = dot_f32(x, x);
        let inv_rms = 1.0 / (ss / self.dim as f32 + self.eps).sqrt();
        for i in 0..self.dim {
            x[i] = x[i] * inv_rms * self.scale[i];
        }
    }

    #[inline]
    pub fn forward_seq(&self, x: &[f32], t_len: usize, y: &mut [f32], inv_rms_out: &mut [f32]) {
        let d = self.dim;
        for t in 0..t_len {
            inv_rms_out[t] = self.forward_vec(&x[t * d..(t + 1) * d], &mut y[t * d..(t + 1) * d]);
        }
    }

    #[inline]
    pub fn backward_seq(
        &self,
        x: &[f32],
        inv_rms: &[f32],
        dy: &[f32],
        t_len: usize,
        dx: &mut [f32],
        dscale: &mut [f32],
    ) {
        let d = self.dim;
        let inv_d = 1.0 / d as f32;
        for t in 0..t_len {
            let xt = &x[t * d..(t + 1) * d];
            let dyt = &dy[t * d..(t + 1) * d];
            let dxt = &mut dx[t * d..(t + 1) * d];
            let ir = inv_rms[t];

            let mut dot = 0.0f32;
            for i in 0..d {
                let x_norm = xt[i] * ir;
                dscale[i] += dyt[i] * x_norm;
                dot += dyt[i] * self.scale[i] * x_norm;
            }
            let coeff = dot * inv_d * ir;
            for i in 0..d {
                let x_norm = xt[i] * ir;
                dxt[i] += dyt[i] * self.scale[i] * ir - x_norm * coeff;
            }
        }
    }

    pub fn adamw_step(&mut self, grad: &[f32], lr: f32, step: u32) {
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - b1.powi(step as i32);
        let bc2 = 1.0 - b2.powi(step as i32);
        let lr_t = lr * (bc2.sqrt() / bc1);
        for i in 0..self.dim {
            let g = grad[i];
            let mi = b1 * self.m[i] + (1.0 - b1) * g;
            let vi = b2 * self.v[i] + (1.0 - b2) * g * g;
            self.m[i] = mi;
            self.v[i] = vi;
            self.scale[i] -= lr_t * mi / (vi.sqrt() + eps);
        }
    }
}

/// Precomputed RoPE cosine & sine lookup tables `[max_seq_len * (head_dim / 2)]`.
/// Eliminates all runtime `powf`, `cos`, and `sin` calls!
#[derive(Clone, Debug)]
pub struct RopeTable {
    pub half_dim: usize,
    pub max_seq_len: usize,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

impl RopeTable {
    pub fn new(head_dim: usize, max_seq_len: usize) -> Self {
        Self::new_with_theta(head_dim, max_seq_len, 10_000.0)
    }

    pub fn new_with_theta(head_dim: usize, max_seq_len: usize, theta: f32) -> Self {
        let half = head_dim / 2;
        let mut inv_freq = Vec::with_capacity(half);
        for i in 0..half {
            inv_freq.push((theta as f64).powf(-((2 * i) as f64) / head_dim as f64) as f32);
        }
        let mut cos = vec![0.0f32; max_seq_len * half];
        let mut sin = vec![0.0f32; max_seq_len * half];
        for pos in 0..max_seq_len {
            let base = pos * half;
            for i in 0..half {
                let angle = (pos as f32) * inv_freq[i];
                cos[base + i] = angle.cos();
                sin[base + i] = angle.sin();
            }
        }
        Self {
            half_dim: half,
            max_seq_len,
            cos,
            sin,
        }
    }

    #[inline]
    pub fn apply(&self, vec: &mut [f32], pos: usize, n_heads: usize, head_dim: usize, inverse: bool) {
        let half = self.half_dim;
        let cos_row = &self.cos[pos * half..(pos + 1) * half];
        let sin_row = &self.sin[pos * half..(pos + 1) * half];
        let sign = if inverse { -1.0f32 } else { 1.0f32 };
        for h in 0..n_heads {
            let base = h * head_dim;
            for i in 0..half {
                let c = cos_row[i];
                let s = sin_row[i] * sign;
                let x0 = vec[base + 2 * i];
                let x1 = vec[base + 2 * i + 1];
                vec[base + 2 * i] = x0 * c - x1 * s;
                vec[base + 2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
}

/// Top-K softmax selection for Sparse MoE routing.
/// Returns `top_k` `(expert_idx, normalized_gate_weight)` pairs sorted by descending logit.
#[inline]
fn select_top_k_experts(logits: &[f32], top_k: usize, out: &mut Vec<(usize, f32)>) {
    out.clear();
    let n = logits.len();
    let k = top_k.min(n);

    // Pick top-k indices without full sort (supports up to 256 experts, e.g. Qwen3-30B-A3B 128E)
    let mut picked = [false; 256];
    assert!(n <= 256, "Up to 256 experts supported per layer (got {n})");
    let mut max_l = f32::NEG_INFINITY;
    for _ in 0..k {
        let mut best_e = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for e in 0..n {
            if !picked[e] && logits[e] > best_v {
                best_v = logits[e];
                best_e = e;
            }
        }
        picked[best_e] = true;
        if best_v > max_l {
            max_l = best_v;
        }
        out.push((best_e, best_v));
    }

    let mut sum_e = 0.0f32;
    for &mut (_, ref mut v) in out.iter_mut() {
        *v = (*v - max_l).exp();
        sum_e += *v;
    }
    let inv_e = 1.0 / sum_e.max(1e-30);
    for &mut (_, ref mut v) in out.iter_mut() {
        *v *= inv_e;
    }
}

#[derive(Clone, Debug)]
pub struct BitNetBlock {
    pub norm1: RmsNorm,
    pub w_q: BitLinear,
    pub w_k: BitLinear,
    pub w_v: BitLinear,
    pub w_o: BitLinear,
    /// Optional per-head Q/K RMSNorm applied before RoPE (Qwen3 architecture).
    pub q_norm: Option<RmsNorm>,
    pub k_norm: Option<RmsNorm>,
    pub norm2: RmsNorm,
    /// Optional MoE router (`num_experts * d_model`); empty when `num_experts == 1`.
    pub router_w: Vec<f32>,
    pub router_m: Vec<f32>,
    pub router_v: Vec<f32>,
    /// One `(w_up, w_down)` pair per expert (`len() == num_experts`).
    pub experts: Vec<(BitLinear, BitLinear)>,
    /// Optional SwiGLU `w_gate` per expert (empty when `use_swiglu == false`, `len() == num_experts` when `true`).
    pub gate_experts: Vec<BitLinear>,
}

impl BitNetBlock {
    pub fn new(cfg: &BitNetConfig, rng: &mut XorShift64) -> Self {
        let d = cfg.d_model;
        let q_d = cfg.q_dim();
        let kv_d = cfg.kv_dim();
        let hd = cfg.head_dim();
        let f = cfg.ffn_dim;
        let n_exp = cfg.effective_experts();

        let (router_w, router_m, router_v) = if n_exp > 1 {
            let rn = n_exp * d;
            let limit = (1.0f32 / d as f32).sqrt();
            let mut rw = Vec::with_capacity(rn);
            for _ in 0..rn {
                rw.push((rng.next_f32() * 2.0 - 1.0) * limit);
            }
            (rw, vec![0.0; rn], vec![0.0; rn])
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        let mut experts = Vec::with_capacity(n_exp);
        let mut gate_experts = Vec::new();
        for _ in 0..n_exp {
            experts.push((BitLinear::new(f, d, rng), BitLinear::new(d, f, rng)));
            if cfg.use_swiglu {
                gate_experts.push(BitLinear::new(f, d, rng));
            }
        }

        let (q_norm, k_norm) = if cfg.has_qk_norm {
            let mut qn = RmsNorm::new(hd);
            let mut kn = RmsNorm::new(hd);
            qn.eps = cfg.rms_norm_eps;
            kn.eps = cfg.rms_norm_eps;
            (Some(qn), Some(kn))
        } else {
            (None, None)
        };

        Self {
            norm1: RmsNorm::new(d),
            w_q: BitLinear::new(q_d, d, rng),
            w_k: BitLinear::new(kv_d, d, rng),
            w_v: BitLinear::new(kv_d, d, rng),
            w_o: BitLinear::new(d, q_d, rng),
            q_norm,
            k_norm,
            norm2: RmsNorm::new(d),
            router_w,
            router_m,
            router_v,
            experts,
            gate_experts,
        }
    }

    pub fn new_inference_random(cfg: &BitNetConfig, rng: &mut XorShift64) -> Self {
        let d = cfg.d_model;
        let q_d = cfg.q_dim();
        let kv_d = cfg.kv_dim();
        let hd = cfg.head_dim();
        let f = cfg.ffn_dim;
        let n_exp = cfg.effective_experts();

        let router_w = if n_exp > 1 {
            let rn = n_exp * d;
            let limit = (1.0f32 / d as f32).sqrt();
            let mut rw = Vec::with_capacity(rn);
            for _ in 0..rn {
                rw.push((rng.next_f32() * 2.0 - 1.0) * limit);
            }
            rw
        } else {
            Vec::new()
        };

        let symm2 = cfg.use_symm_2bit;
        let grp128 = cfg.use_group128_lut;
        let mk_lin = |o: usize, i: usize, r: &mut XorShift64| {
            if grp128 {
                BitLinear::new_inference_random_group128(o, i, r, 9, 30)
            } else {
                BitLinear::new_inference_random_mode(o, i, r, symm2)
            }
        };
        let mut experts = Vec::with_capacity(n_exp);
        let mut gate_experts = Vec::new();
        for _ in 0..n_exp {
            experts.push((mk_lin(f, d, rng), mk_lin(d, f, rng)));
            if cfg.use_swiglu {
                gate_experts.push(mk_lin(f, d, rng));
            }
        }

        let (q_norm, k_norm) = if cfg.has_qk_norm {
            let mut qn = RmsNorm::new_inference(hd);
            let mut kn = RmsNorm::new_inference(hd);
            qn.eps = cfg.rms_norm_eps;
            kn.eps = cfg.rms_norm_eps;
            (Some(qn), Some(kn))
        } else {
            (None, None)
        };

        Self {
            norm1: RmsNorm::new_inference(d),
            w_q: mk_lin(q_d, d, rng),
            w_k: mk_lin(kv_d, d, rng),
            w_v: mk_lin(kv_d, d, rng),
            w_o: mk_lin(d, q_d, rng),
            q_norm,
            k_norm,
            norm2: RmsNorm::new_inference(d),
            router_w,
            router_m: Vec::new(),
            router_v: Vec::new(),
            experts,
            gate_experts,
        }
    }

    pub fn param_count(&self) -> usize {
        let exp_p: usize = self
            .experts
            .iter()
            .map(|(u, d)| u.param_count() + d.param_count())
            .sum();
        let gate_p: usize = self.gate_experts.iter().map(|g| g.param_count()).sum();
        let qk_p = self.q_norm.as_ref().map_or(0, |n| n.dim) + self.k_norm.as_ref().map_or(0, |n| n.dim);
        self.w_q.param_count()
            + self.w_k.param_count()
            + self.w_v.param_count()
            + self.w_o.param_count()
            + exp_p
            + gate_p
            + self.router_w.len()
            + self.norm1.dim
            + self.norm2.dim
            + qk_p
    }

    pub fn active_param_count(&self, top_k: usize) -> usize {
        let k = top_k.clamp(1, self.experts.len());
        let exp_p = if let Some((u, d)) = self.experts.first() {
            let gp = self.gate_experts.first().map_or(0, |g| g.param_count());
            k * (u.param_count() + d.param_count() + gp)
        } else {
            0
        };
        let qk_p = self.q_norm.as_ref().map_or(0, |n| n.dim) + self.k_norm.as_ref().map_or(0, |n| n.dim);
        self.w_q.param_count()
            + self.w_k.param_count()
            + self.w_v.param_count()
            + self.w_o.param_count()
            + exp_p
            + self.router_w.len()
            + self.norm1.dim
            + self.norm2.dim
            + qk_p
    }

    pub fn ternary_param_count(&self) -> usize {
        let exp_p: usize = self
            .experts
            .iter()
            .map(|(u, d)| u.param_count() + d.param_count())
            .sum();
        let gate_p: usize = self.gate_experts.iter().map(|g| g.param_count()).sum();
        self.w_q.param_count()
            + self.w_k.param_count()
            + self.w_v.param_count()
            + self.w_o.param_count()
            + exp_p
            + gate_p
    }

    pub fn packed_inference_bytes(&self) -> usize {
        let exp_b: usize = self
            .experts
            .iter()
            .map(|(u, d)| u.packed_inference_bytes() + d.packed_inference_bytes())
            .sum();
        let gate_b: usize = self
            .gate_experts
            .iter()
            .map(|g| g.packed_inference_bytes())
            .sum();
        let qk_b = (self.q_norm.as_ref().map_or(0, |n| n.dim) + self.k_norm.as_ref().map_or(0, |n| n.dim)) * 4;
        self.w_q.packed_inference_bytes()
            + self.w_k.packed_inference_bytes()
            + self.w_v.packed_inference_bytes()
            + self.w_o.packed_inference_bytes()
            + exp_b
            + gate_b
            + self.router_w.len() * 4
            + (self.norm1.dim + self.norm2.dim) * 4
            + qk_b
    }
}

/// Gradients for one `BitNetBlock` (used for 8-core synchronous data-parallel accumulation).
#[derive(Clone)]
struct BlockGrads {
    d_norm1: Vec<f32>,
    dw_q: Vec<f32>,
    dw_k: Vec<f32>,
    dw_v: Vec<f32>,
    dw_o: Vec<f32>,
    d_norm2: Vec<f32>,
    d_router_w: Vec<f32>,
    dw_experts: Vec<(Vec<f32>, Vec<f32>)>,
}

impl BlockGrads {
    fn zeros(cfg: &BitNetConfig) -> Self {
        let d = cfg.d_model;
        let kv_d = cfg.kv_dim();
        let f = cfg.ffn_dim;
        let n_exp = cfg.effective_experts();
        Self {
            d_norm1: vec![0.0; d],
            dw_q: vec![0.0; d * d],
            dw_k: vec![0.0; kv_d * d],
            dw_v: vec![0.0; kv_d * d],
            dw_o: vec![0.0; d * d],
            d_norm2: vec![0.0; d],
            d_router_w: if n_exp > 1 { vec![0.0; n_exp * d] } else { Vec::new() },
            dw_experts: (0..n_exp).map(|_| (vec![0.0; f * d], vec![0.0; d * f])).collect(),
        }
    }

    fn add_assign(&mut self, other: &Self) {
        add_slice(&mut self.d_norm1, &other.d_norm1);
        add_slice(&mut self.dw_q, &other.dw_q);
        add_slice(&mut self.dw_k, &other.dw_k);
        add_slice(&mut self.dw_v, &other.dw_v);
        add_slice(&mut self.dw_o, &other.dw_o);
        add_slice(&mut self.d_norm2, &other.d_norm2);
        add_slice(&mut self.d_router_w, &other.d_router_w);
        for ((au, ad), (bu, bd)) in self.dw_experts.iter_mut().zip(other.dw_experts.iter()) {
            add_slice(au, bu);
            add_slice(ad, bd);
        }
    }
}

#[derive(Clone)]
struct ModelGrads {
    d_emb: Vec<f32>,
    blocks: Vec<BlockGrads>,
    d_final_norm: Vec<f32>,
}

impl ModelGrads {
    fn zeros(cfg: &BitNetConfig) -> Self {
        Self {
            d_emb: vec![0.0; cfg.vocab_size * cfg.d_model],
            blocks: (0..cfg.n_layers).map(|_| BlockGrads::zeros(cfg)).collect(),
            d_final_norm: vec![0.0; cfg.d_model],
        }
    }

    fn add_assign(&mut self, other: &Self) {
        add_slice(&mut self.d_emb, &other.d_emb);
        for (a, b) in self.blocks.iter_mut().zip(other.blocks.iter()) {
            a.add_assign(b);
        }
        add_slice(&mut self.d_final_norm, &other.d_final_norm);
    }

    fn scale(&mut self, s: f32) {
        scale_slice(&mut self.d_emb, s);
        for b in &mut self.blocks {
            scale_slice(&mut b.d_norm1, s);
            scale_slice(&mut b.dw_q, s);
            scale_slice(&mut b.dw_k, s);
            scale_slice(&mut b.dw_v, s);
            scale_slice(&mut b.dw_o, s);
            scale_slice(&mut b.d_norm2, s);
            scale_slice(&mut b.d_router_w, s);
            for (u, d) in &mut b.dw_experts {
                scale_slice(u, s);
                scale_slice(d, s);
            }
        }
        scale_slice(&mut self.d_final_norm, s);
    }

    fn global_norm(&self) -> f32 {
        let mut ss = sum_sq(&self.d_emb) + sum_sq(&self.d_final_norm);
        for b in &self.blocks {
            ss += sum_sq(&b.d_norm1)
                + sum_sq(&b.dw_q)
                + sum_sq(&b.dw_k)
                + sum_sq(&b.dw_v)
                + sum_sq(&b.dw_o)
                + sum_sq(&b.d_norm2)
                + sum_sq(&b.d_router_w);
            for (u, d) in &b.dw_experts {
                ss += sum_sq(u) + sum_sq(d);
            }
        }
        ss.sqrt()
    }
}

#[inline]
fn add_slice(dst: &mut [f32], src: &[f32]) {
    for (a, &b) in dst.iter_mut().zip(src.iter()) {
        *a += b;
    }
}

#[inline]
fn scale_slice(dst: &mut [f32], s: f32) {
    for a in dst.iter_mut() {
        *a *= s;
    }
}

#[inline]
fn sum_sq(s: &[f32]) -> f32 {
    dot_f32(s, s)
}

/// Complete Pure Neural 1.58-bit BitLM v7 Model (GQA + Sparse MoE + SwiGLU + W1.58A8 SIMD).
#[derive(Clone, Debug)]
pub struct BitNetV7 {
    pub cfg: BitNetConfig,
    pub tokenizer: BpeTokenizer,
    /// Optional universal `u32` BPE tokenizer (`BLMBPE02`, e.g. Qwen2.5 `151,936` vocab).
    pub u32_tokenizer: Option<U32BpeTokenizer>,
    /// Tied token embedding & output LM head (`vocab_size x d_model`, f32; empty if `emb_q` is used).
    pub emb: Vec<f32>,
    /// Optional per-row INT8 tied embedding (`4×` smaller & faster LM head for 152K-vocab models!).
    pub emb_q: Vec<i8>,
    pub emb_scale: Vec<f32>,
    /// Optional separate per-row INT8 `lm_head` when `has_untied_head == true` (Qwen2.5-7B, Qwen3-8B/30B).
    pub lm_head_q: Vec<i8>,
    pub lm_head_scale: Vec<f32>,
    pub emb_m: Vec<f32>,
    pub emb_v: Vec<f32>,
    pub blocks: Vec<BitNetBlock>,
    pub final_norm: RmsNorm,
    pub rope: RopeTable,
    pub opt_step: u32,
}

/// Per-layer GQA KV cache (`[n_layers][max_seq_len * kv_dim]`).
/// With `n_kv_heads = n_heads / 4`, cuts KV cache memory by `4×`!
pub struct KvCache {
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub kv_dim: usize,
    pub len: usize,
}

impl KvCache {
    pub fn new(cfg: &BitNetConfig) -> Self {
        let kv_dim = cfg.kv_dim();
        let cap = cfg.max_seq_len * kv_dim;
        Self {
            k: vec![vec![0.0; cap]; cfg.n_layers],
            v: vec![vec![0.0; cap]; cfg.n_layers],
            kv_dim,
            len: 0,
        }
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }
}

/// Reusable zero-allocation scratchpad + persistent thread pool for fast token-by-token inference.
pub struct V7Scratch {
    pub x: Vec<f32>,
    pub n1: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub o_proj: Vec<f32>,
    pub n2: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub ffn_out: Vec<f32>,
    pub expert_out: Vec<f32>,
    pub h_final: Vec<f32>,
    pub scores: Vec<f32>,
    pub x_q: Vec<i8>,
    pub router_logits: Vec<f32>,
    pub top_experts: Vec<(usize, f32)>,
    pub pool: Option<MatvecPool>,
}

impl V7Scratch {
    pub fn new(cfg: &BitNetConfig) -> Self {
        Self::with_threads(cfg, 1)
    }

    pub fn with_threads(cfg: &BitNetConfig, threads: usize) -> Self {
        let d = cfg.d_model;
        let q_d = cfg.q_dim();
        let kv_d = cfg.kv_dim();
        let f = cfg.ffn_dim;
        let q_len = d.max(q_d).max(f).div_ceil(64) * 64;
        Self {
            x: vec![0.0; d],
            n1: vec![0.0; d],
            q: vec![0.0; q_d],
            k: vec![0.0; kv_d],
            v: vec![0.0; kv_d],
            attn_out: vec![0.0; q_d],
            o_proj: vec![0.0; d],
            n2: vec![0.0; d],
            gate: if cfg.use_swiglu { vec![0.0; f] } else { Vec::new() },
            up: vec![0.0; f],
            ffn_out: vec![0.0; d],
            expert_out: vec![0.0; d],
            h_final: vec![0.0; d],
            scores: vec![0.0; cfg.max_seq_len],
            x_q: vec![0i8; q_len],
            router_logits: vec![0.0; cfg.effective_experts()],
            top_experts: Vec::with_capacity(cfg.effective_top_k()),
            pool: if threads > 1 {
                Some(MatvecPool::new(threads))
            } else {
                None
            },
        }
    }

    pub fn set_threads(&mut self, threads: usize) {
        let cur = self.pool.as_ref().map_or(1, |p| p.n_threads());
        if cur != threads.max(1) {
            self.pool = if threads > 1 {
                Some(MatvecPool::new(threads))
            } else {
                None
            };
        }
    }
}

impl BitNetV7 {
    pub fn new(mut cfg: BitNetConfig, tokenizer: BpeTokenizer) -> Self {
        cfg.vocab_size = tokenizer.vocab_size;
        cfg.n_kv_heads = cfg.kv_heads();
        cfg.num_experts = cfg.effective_experts();
        cfg.top_k = cfg.effective_top_k();
        let hd = cfg.head_dim();
        let mut rng = XorShift64::new(cfg.seed);

        let emb_n = cfg.vocab_size * cfg.d_model;
        let mut emb = Vec::with_capacity(emb_n);
        for _ in 0..emb_n {
            emb.push((rng.next_f32() * 2.0 - 1.0) * 0.04);
        }

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            blocks.push(BitNetBlock::new(&cfg, &mut rng));
        }

        Self {
            final_norm: RmsNorm::new(cfg.d_model),
            rope: RopeTable::new_with_theta(hd, cfg.max_seq_len, cfg.rope_theta),
            cfg,
            tokenizer,
            u32_tokenizer: None,
            emb,
            emb_q: Vec::new(),
            emb_scale: Vec::new(),
            lm_head_q: Vec::new(),
            lm_head_scale: Vec::new(),
            emb_m: vec![0.0; emb_n],
            emb_v: vec![0.0; emb_n],
            blocks,
            opt_step: 0,
        }
    }

    /// Creates an inference-only 2-bit packed `BitNetV7` model directly in ~2 bits/param RAM
    /// (zero training buffers). Ideal for benchmarking 100M–1B+ 1.58-bit GQA+MoE models on CPU.
    pub fn new_inference_random(mut cfg: BitNetConfig, tokenizer: BpeTokenizer) -> Self {
        cfg.vocab_size = cfg.vocab_size.max(tokenizer.vocab_size);
        cfg.n_kv_heads = cfg.kv_heads();
        cfg.num_experts = cfg.effective_experts();
        cfg.top_k = cfg.effective_top_k();
        let hd = cfg.head_dim();
        let mut rng = XorShift64::new(cfg.seed);

        let emb_n = cfg.vocab_size * cfg.d_model;
        let mut emb = Vec::with_capacity(emb_n);
        for _ in 0..emb_n {
            emb.push((rng.next_f32() * 2.0 - 1.0) * 0.04);
        }

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            blocks.push(BitNetBlock::new_inference_random(&cfg, &mut rng));
        }

        Self {
            final_norm: RmsNorm::new_inference(cfg.d_model),
            rope: RopeTable::new_with_theta(hd, cfg.max_seq_len, cfg.rope_theta),
            cfg,
            tokenizer,
            u32_tokenizer: None,
            emb,
            emb_q: Vec::new(),
            emb_scale: Vec::new(),
            lm_head_q: Vec::new(),
            lm_head_scale: Vec::new(),
            emb_m: Vec::new(),
            emb_v: Vec::new(),
            blocks,
            opt_step: 0,
        }
    }

    pub fn emb_param_count(&self) -> usize {
        self.cfg.vocab_size * self.cfg.d_model
    }

    pub fn total_params(&self) -> usize {
        let head_p = if !self.lm_head_q.is_empty() { self.emb_param_count() } else { 0 };
        self.emb_param_count()
            + head_p
            + self.final_norm.dim
            + self.blocks.iter().map(|b| b.param_count()).sum::<usize>()
    }

    pub fn active_params(&self) -> usize {
        let k = self.cfg.effective_top_k();
        let head_p = if !self.lm_head_q.is_empty() { self.emb_param_count() } else { 0 };
        self.emb_param_count()
            + head_p
            + self.final_norm.dim
            + self
                .blocks
                .iter()
                .map(|b| b.active_param_count(k))
                .sum::<usize>()
    }

    pub fn ternary_params(&self) -> usize {
        self.blocks.iter().map(|b| b.ternary_param_count()).sum()
    }

    pub fn packed_inference_bytes(&self) -> usize {
        let block_b: usize = self.blocks.iter().map(|b| b.packed_inference_bytes()).sum();
        let emb_b = if !self.emb_q.is_empty() {
            self.emb_q.len() + self.emb_scale.len() * 4
        } else {
            self.emb.len() * 4
        };
        let head_b = if !self.lm_head_q.is_empty() {
            self.lm_head_q.len() + self.lm_head_scale.len() * 4
        } else {
            0
        };
        block_b + emb_b + head_b + self.final_norm.dim * 4
    }

    pub fn encode_u32(&self, text: &[u8]) -> Vec<u32> {
        if let Some(ref ut) = self.u32_tokenizer {
            ut.encode(text)
        } else {
            self.tokenizer.encode(text).into_iter().map(|x| x as u32).collect()
        }
    }

    #[inline]
    pub fn token_bytes_u32(&self, id: u32) -> &[u8] {
        if let Some(ref ut) = self.u32_tokenizer {
            ut.token_bytes(id)
        } else {
            self.tokenizer.token_bytes(id as u16)
        }
    }

    #[inline]
    pub fn eos_id(&self) -> Option<u32> {
        self.u32_tokenizer.as_ref().map(|t| t.eos_id)
    }

    /// Forward + Exact STE Backward on ONE sequence `tokens[0..=t_len]`, accumulating gradients into `grads`.
    /// Supports both GQA (`n_kv_heads`) and Sparse MoE (`num_experts > 1`, `top_k`).
    fn forward_backward_seq(
        &self,
        tokens: &[u16],
        grads: &mut ModelGrads,
        loss_mask: Option<&[bool]>,
    ) -> (f64, usize, usize) {
        let t_len = tokens.len() - 1;
        let d = self.cfg.d_model;
        let f = self.cfg.ffn_dim;
        let nh = self.cfg.n_heads;
        let n_kvh = self.cfg.kv_heads();
        let kv_d = self.cfg.kv_dim();
        let kv_group = self.cfg.kv_group_size();
        let hd = self.cfg.head_dim();
        let n_exp = self.cfg.effective_experts();
        let top_k = self.cfg.effective_top_k();
        let v_size = self.cfg.vocab_size;
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();

        // 1. Token embeddings -> x0 [T x d]
        let mut x = vec![0.0f32; t_len * d];
        for t in 0..t_len {
            let tid = tokens[t] as usize;
            x[t * d..(t + 1) * d].copy_from_slice(&self.emb[tid * d..(tid + 1) * d]);
        }

        // Saved activations per token for MoE (or dense when n_exp == 1)
        struct TokenExpertAct {
            expert_idx: usize,
            gate_w: f32,
            up_pre: Vec<f32>,
            up_act: Vec<f32>,
            out: Vec<f32>,
        }

        struct LayerAct {
            x_in: Vec<f32>,
            inv_rms1: Vec<f32>,
            n1: Vec<f32>,
            q: Vec<f32>,
            k: Vec<f32>,
            v: Vec<f32>,
            probs: Vec<f32>,
            attn_out: Vec<f32>,
            x_mid: Vec<f32>,
            inv_rms2: Vec<f32>,
            n2: Vec<f32>,
            // Dense path buffers (used when n_exp == 1)
            up_pre: Vec<f32>,
            up_act: Vec<f32>,
            // MoE path buffers (used when n_exp > 1): [t_len][top_k]
            moe_acts: Vec<Vec<TokenExpertAct>>,
        }

        let mut acts = Vec::with_capacity(self.cfg.n_layers);

        // 2. Forward through all 1.58-bit BitNet blocks
        for blk in &self.blocks {
            let x_in = x.clone();
            let mut n1 = vec![0.0f32; t_len * d];
            let mut inv_rms1 = vec![0.0f32; t_len];
            blk.norm1.forward_seq(&x_in, t_len, &mut n1, &mut inv_rms1);

            let mut q = vec![0.0f32; t_len * d];
            let mut k = vec![0.0f32; t_len * kv_d];
            let mut v = vec![0.0f32; t_len * kv_d];
            blk.w_q.forward_seq(&n1, t_len, &mut q);
            blk.w_k.forward_seq(&n1, t_len, &mut k);
            blk.w_v.forward_seq(&n1, t_len, &mut v);

            for t in 0..t_len {
                self.rope.apply(&mut q[t * d..(t + 1) * d], t, nh, hd, false);
                self.rope.apply(&mut k[t * kv_d..(t + 1) * kv_d], t, n_kvh, hd, false);
            }

            // Grouped-Query Causal Self-Attention (GQA)
            let mut probs = vec![0.0f32; nh * t_len * t_len];
            let mut attn_out = vec![0.0f32; t_len * d];

            for h in 0..nh {
                let h_off = h * hd;
                let kvh = h / kv_group;
                let kv_off = kvh * hd;
                for t in 0..t_len {
                    let q_vec = &q[t * d + h_off..t * d + h_off + hd];
                    let p_row = &mut probs[(h * t_len + t) * t_len..(h * t_len + t) * t_len + t + 1];

                    let mut max_s = f32::NEG_INFINITY;
                    for s in 0..=t {
                        let k_vec = &k[s * kv_d + kv_off..s * kv_d + kv_off + hd];
                        let sc = dot_f32(q_vec, k_vec) * inv_sqrt_hd;
                        p_row[s] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }

                    let mut sum_e = 0.0f32;
                    for s in 0..=t {
                        let e = (p_row[s] - max_s).exp();
                        p_row[s] = e;
                        sum_e += e;
                    }
                    let inv_e = 1.0 / sum_e.max(1e-30);
                    for s in 0..=t {
                        p_row[s] *= inv_e;
                    }

                    let out_vec = &mut attn_out[t * d + h_off..t * d + h_off + hd];
                    for s in 0..=t {
                        let ps = p_row[s];
                        let v_vec = &v[s * kv_d + kv_off..s * kv_d + kv_off + hd];
                        for j in 0..hd {
                            out_vec[j] += ps * v_vec[j];
                        }
                    }
                }
            }

            let mut o_proj = vec![0.0f32; t_len * d];
            blk.w_o.forward_seq(&attn_out, t_len, &mut o_proj);

            let mut x_mid = vec![0.0f32; t_len * d];
            for i in 0..t_len * d {
                x_mid[i] = x_in[i] + o_proj[i];
            }

            let mut n2 = vec![0.0f32; t_len * d];
            let mut inv_rms2 = vec![0.0f32; t_len];
            blk.norm2.forward_seq(&x_mid, t_len, &mut n2, &mut inv_rms2);

            let mut up_pre = Vec::new();
            let mut up_act = Vec::new();
            let mut moe_acts = Vec::new();

            if n_exp == 1 {
                up_pre = vec![0.0f32; t_len * f];
                blk.experts[0].0.forward_seq(&n2, t_len, &mut up_pre);

                up_act = vec![0.0f32; t_len * f];
                for i in 0..t_len * f {
                    let r = up_pre[i].max(0.0);
                    up_act[i] = r * r;
                }

                let mut ffn_out = vec![0.0f32; t_len * d];
                blk.experts[0].1.forward_seq(&up_act, t_len, &mut ffn_out);
                for i in 0..t_len * d {
                    x[i] = x_mid[i] + ffn_out[i];
                }
            } else {
                moe_acts = Vec::with_capacity(t_len);
                let mut r_logits = vec![0.0f32; n_exp];
                let mut top_buf = Vec::with_capacity(top_k);
                for t in 0..t_len {
                    let n2t = &n2[t * d..(t + 1) * d];
                    for e in 0..n_exp {
                        r_logits[e] = dot_f32(&blk.router_w[e * d..(e + 1) * d], n2t);
                    }
                    select_top_k_experts(&r_logits, top_k, &mut top_buf);

                    let xt = &mut x[t * d..(t + 1) * d];
                    xt.copy_from_slice(&x_mid[t * d..(t + 1) * d]);

                    let mut tok_acts = Vec::with_capacity(top_buf.len());
                    for &(e_idx, gw) in &top_buf {
                        let mut u_pre = vec![0.0f32; f];
                        blk.experts[e_idx].0.forward_vec(n2t, &mut u_pre);
                        let mut u_act = vec![0.0f32; f];
                        for i in 0..f {
                            let r = u_pre[i].max(0.0);
                            u_act[i] = r * r;
                        }
                        let mut e_out = vec![0.0f32; d];
                        blk.experts[e_idx].1.forward_vec(&u_act, &mut e_out);
                        for i in 0..d {
                            xt[i] += gw * e_out[i];
                        }
                        tok_acts.push(TokenExpertAct {
                            expert_idx: e_idx,
                            gate_w: gw,
                            up_pre: u_pre,
                            up_act: u_act,
                            out: e_out,
                        });
                    }
                    moe_acts.push(tok_acts);
                }
            }

            acts.push(LayerAct {
                x_in,
                inv_rms1,
                n1,
                q,
                k,
                v,
                probs,
                attn_out,
                x_mid,
                inv_rms2,
                n2,
                up_pre,
                up_act,
                moe_acts,
            });
        }

        // 3. Final RMSNorm + Tied LM Head + Cross-Entropy Loss
        let mut h_final = vec![0.0f32; t_len * d];
        let mut inv_rms_f = vec![0.0f32; t_len];
        self.final_norm.forward_seq(&x, t_len, &mut h_final, &mut inv_rms_f);

        let mut dh_final = vec![0.0f32; t_len * d];
        let mut logits = vec![0.0f32; v_size];
        let mut total_loss = 0.0f64;
        let mut active_count = 0usize;
        let mut correct = 0usize;

        for t in 0..t_len {
            let active = loss_mask.map_or(true, |m| m[t]);
            if !active {
                continue;
            }
            active_count += 1;
            let ht = &h_final[t * d..(t + 1) * d];
            let target = tokens[t + 1] as usize;

            let mut max_l = f32::NEG_INFINITY;
            let mut argmax = 0usize;
            for c in 0..v_size {
                let erow = &self.emb[c * d..(c + 1) * d];
                let dot = dot_f32(erow, ht);
                logits[c] = dot;
                if dot > max_l {
                    max_l = dot;
                    argmax = c;
                }
            }
            if argmax == target {
                correct += 1;
            }

            let mut sum_e = 0.0f32;
            for l in &mut logits {
                *l = (*l - max_l).exp();
                sum_e += *l;
            }
            let inv_e = 1.0 / sum_e.max(1e-30);
            let p_target = (logits[target] * inv_e).max(1e-12);
            total_loss += -(p_target.ln()) as f64;

            let dht = &mut dh_final[t * d..(t + 1) * d];
            for c in 0..v_size {
                let mut g = logits[c] * inv_e;
                if c == target {
                    g -= 1.0;
                }
                if g.abs() < 1e-6 {
                    continue;
                }
                let erow = &self.emb[c * d..(c + 1) * d];
                let d_erow = &mut grads.d_emb[c * d..(c + 1) * d];
                for j in 0..d {
                    dht[j] += g * erow[j];
                    d_erow[j] += g * ht[j];
                }
            }
        }

        if active_count == 0 {
            return (0.0, 0, 0);
        }

        // 4. Backward through final RMSNorm
        let mut dx = vec![0.0f32; t_len * d];
        self.final_norm
            .backward_seq(&x, &inv_rms_f, &dh_final, t_len, &mut dx, &mut grads.d_final_norm);

        // 5. Exact STE Backward through all 1.58-bit blocks
        for l in (0..self.cfg.n_layers).rev() {
            let blk = &self.blocks[l];
            let act = &acts[l];
            let bg = &mut grads.blocks[l];

            let mut dn2 = vec![0.0f32; t_len * d];

            if n_exp == 1 {
                let mut dup_act = vec![0.0f32; t_len * f];
                blk.experts[0].1.backward_seq(
                    &act.up_act,
                    &dx,
                    t_len,
                    &mut dup_act,
                    &mut bg.dw_experts[0].1,
                );

                let mut dup_pre = vec![0.0f32; t_len * f];
                for i in 0..t_len * f {
                    if act.up_pre[i] > 0.0 {
                        dup_pre[i] = dup_act[i] * (2.0 * act.up_pre[i]);
                    }
                }

                blk.experts[0].0.backward_seq(
                    &act.n2,
                    &dup_pre,
                    t_len,
                    &mut dn2,
                    &mut bg.dw_experts[0].0,
                );
            } else {
                let mut dup_act = vec![0.0f32; f];
                let mut dup_pre = vec![0.0f32; f];
                for t in 0..t_len {
                    let dxt = &dx[t * d..(t + 1) * d];
                    let n2t = &act.n2[t * d..(t + 1) * d];
                    let dn2t = &mut dn2[t * d..(t + 1) * d];
                    let tok_acts = &act.moe_acts[t];

                    // Router softmax backward over active top_k experts
                    let mut d_gw = Vec::with_capacity(tok_acts.len());
                    let mut sum_g_dg = 0.0f32;
                    for ea in tok_acts {
                        let g = dot_f32(dxt, &ea.out);
                        d_gw.push(g);
                        sum_g_dg += ea.gate_w * g;
                    }
                    for (idx, ea) in tok_acts.iter().enumerate() {
                        let d_logit = ea.gate_w * (d_gw[idx] - sum_g_dg);
                        let e_idx = ea.expert_idx;
                        let r_row = &blk.router_w[e_idx * d..(e_idx + 1) * d];
                        let dr_row = &mut bg.d_router_w[e_idx * d..(e_idx + 1) * d];
                        for j in 0..d {
                            dr_row[j] += d_logit * n2t[j];
                            dn2t[j] += d_logit * r_row[j];
                        }

                        // Active expert STE backward
                        dup_act.fill(0.0);
                        blk.experts[e_idx].1.backward_vec_weighted(
                            &ea.up_act,
                            dxt,
                            ea.gate_w,
                            &mut dup_act,
                            &mut bg.dw_experts[e_idx].1,
                        );
                        for i in 0..f {
                            dup_pre[i] = if ea.up_pre[i] > 0.0 {
                                dup_act[i] * (2.0 * ea.up_pre[i])
                            } else {
                                0.0
                            };
                        }
                        blk.experts[e_idx].0.backward_vec_weighted(
                            n2t,
                            &dup_pre,
                            1.0,
                            dn2t,
                            &mut bg.dw_experts[e_idx].0,
                        );
                    }
                }
            }

            let mut dx_mid = dx;
            blk.norm2
                .backward_seq(&act.x_mid, &act.inv_rms2, &dn2, t_len, &mut dx_mid, &mut bg.d_norm2);

            let mut d_attn = vec![0.0f32; t_len * d];
            blk.w_o
                .backward_seq(&act.attn_out, &dx_mid, t_len, &mut d_attn, &mut bg.dw_o);

            // GQA Causal Self-Attention backward
            let mut dq = vec![0.0f32; t_len * d];
            let mut dk = vec![0.0f32; t_len * kv_d];
            let mut dv = vec![0.0f32; t_len * kv_d];

            for h in 0..nh {
                let h_off = h * hd;
                let kvh = h / kv_group;
                let kv_off = kvh * hd;
                for t in 0..t_len {
                    let da_t = &d_attn[t * d + h_off..t * d + h_off + hd];
                    let p_row = &act.probs[(h * t_len + t) * t_len..(h * t_len + t) * t_len + t + 1];

                    let mut dp = vec![0.0f32; t + 1];
                    let mut sum_p_dp = 0.0f32;
                    for s in 0..=t {
                        let ps = p_row[s];
                        let v_s = &act.v[s * kv_d + kv_off..s * kv_d + kv_off + hd];
                        let dv_s = &mut dv[s * kv_d + kv_off..s * kv_d + kv_off + hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += da_t[j] * v_s[j];
                            dv_s[j] += ps * da_t[j];
                        }
                        dp[s] = dot;
                        sum_p_dp += ps * dot;
                    }

                    let q_t = &act.q[t * d + h_off..t * d + h_off + hd];
                    let dq_t = &mut dq[t * d + h_off..t * d + h_off + hd];
                    for s in 0..=t {
                        let ds = p_row[s] * (dp[s] - sum_p_dp) * inv_sqrt_hd;
                        let k_s = &act.k[s * kv_d + kv_off..s * kv_d + kv_off + hd];
                        let dk_s = &mut dk[s * kv_d + kv_off..s * kv_d + kv_off + hd];
                        for j in 0..hd {
                            dq_t[j] += ds * k_s[j];
                            dk_s[j] += ds * q_t[j];
                        }
                    }
                }
            }

            for t in 0..t_len {
                self.rope.apply(&mut dq[t * d..(t + 1) * d], t, nh, hd, true);
                self.rope.apply(&mut dk[t * kv_d..(t + 1) * kv_d], t, n_kvh, hd, true);
            }

            let mut dn1 = vec![0.0f32; t_len * d];
            blk.w_q
                .backward_seq(&act.n1, &dq, t_len, &mut dn1, &mut bg.dw_q);
            blk.w_k
                .backward_seq(&act.n1, &dk, t_len, &mut dn1, &mut bg.dw_k);
            blk.w_v
                .backward_seq(&act.n1, &dv, t_len, &mut dn1, &mut bg.dw_v);

            let mut dx_in = dx_mid;
            blk.norm1
                .backward_seq(&act.x_in, &act.inv_rms1, &dn1, t_len, &mut dx_in, &mut bg.d_norm1);
            dx = dx_in;
        }

        // 6. Scatter input embedding gradients
        for t in 0..t_len {
            let tid = tokens[t] as usize;
            let d_erow = &mut grads.d_emb[tid * d..(tid + 1) * d];
            let dxt = &dx[t * d..(t + 1) * d];
            for j in 0..d {
                d_erow[j] += dxt[j];
            }
        }

        (total_loss, active_count, correct)
    }

    /// Runs ONE synchronous multi-core data-parallel STE training step over a batch.
    pub fn train_batch_parallel(
        &mut self,
        batch: &[(Vec<u16>, Option<Vec<bool>>)],
        lr: f32,
        weight_decay: f32,
        grad_clip: f32,
    ) -> (f64, f64, usize) {
        if batch.is_empty() {
            return (0.0, 0.0, 0);
        }

        let results: Vec<(ModelGrads, f64, usize, usize)> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(batch.len());
            for (toks, mask) in batch {
                let model_ref: &BitNetV7 = self;
                handles.push(s.spawn(move || {
                    let mut g = ModelGrads::zeros(&model_ref.cfg);
                    let (loss, cnt, corr) =
                        model_ref.forward_backward_seq(toks, &mut g, mask.as_deref());
                    (g, loss, cnt, corr)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut total_grads = ModelGrads::zeros(&self.cfg);
        let mut total_loss = 0.0f64;
        let mut total_cnt = 0usize;
        let mut total_corr = 0usize;
        for (g, l, c, ok) in results {
            total_grads.add_assign(&g);
            total_loss += l;
            total_cnt += c;
            total_corr += ok;
        }

        if total_cnt == 0 {
            return (0.0, 0.0, 0);
        }

        total_grads.scale(1.0 / total_cnt as f32);

        let gnorm = total_grads.global_norm();
        if gnorm > grad_clip && gnorm.is_finite() {
            total_grads.scale(grad_clip / gnorm);
        }

        self.opt_step += 1;
        let step = self.opt_step;

        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - b1.powi(step as i32);
        let bc2 = 1.0 - b2.powi(step as i32);
        let lr_t = lr * (bc2.sqrt() / bc1);

        for i in 0..self.emb.len() {
            let g = total_grads.d_emb[i];
            let mi = b1 * self.emb_m[i] + (1.0 - b1) * g;
            let vi = b2 * self.emb_v[i] + (1.0 - b2) * g * g;
            self.emb_m[i] = mi;
            self.emb_v[i] = vi;
            self.emb[i] = self.emb[i] * (1.0 - lr * weight_decay) - lr_t * mi / (vi.sqrt() + eps);
        }

        for (blk, bg) in self.blocks.iter_mut().zip(total_grads.blocks.iter()) {
            blk.norm1.adamw_step(&bg.d_norm1, lr, step);
            blk.w_q.adamw_step(&bg.dw_q, lr, weight_decay, step);
            blk.w_k.adamw_step(&bg.dw_k, lr, weight_decay, step);
            blk.w_v.adamw_step(&bg.dw_v, lr, weight_decay, step);
            blk.w_o.adamw_step(&bg.dw_o, lr, weight_decay, step);
            blk.norm2.adamw_step(&bg.d_norm2, lr, step);
            if !blk.router_w.is_empty() {
                for i in 0..blk.router_w.len() {
                    let g = bg.d_router_w[i];
                    let mi = b1 * blk.router_m[i] + (1.0 - b1) * g;
                    let vi = b2 * blk.router_v[i] + (1.0 - b2) * g * g;
                    blk.router_m[i] = mi;
                    blk.router_v[i] = vi;
                    blk.router_w[i] =
                        blk.router_w[i] * (1.0 - lr * weight_decay) - lr_t * mi / (vi.sqrt() + eps);
                }
            }
            for ((u, d), (gu, gd)) in blk.experts.iter_mut().zip(bg.dw_experts.iter()) {
                u.adamw_step(gu, lr, weight_decay, step);
                d.adamw_step(gd, lr, weight_decay, step);
            }
        }
        self.final_norm.adamw_step(&total_grads.d_final_norm, lr, step);

        (
            total_loss / total_cnt as f64,
            100.0 * total_corr as f64 / total_cnt as f64,
            total_cnt,
        )
    }

    /// Ultra-fast zero-allocation W1.58A8 single-token inference step (supports `u32` vocab, SwiGLU,
    /// QKV bias, per-row gamma, GQA, Sparse MoE, and INT8 Tied LM Head on ARM64 NEON + `MatvecPool`).
    pub fn forward_one_token_fast_u32(
        &self,
        token_id: u32,
        cache: &mut KvCache,
        sc: &mut V7Scratch,
        logits_out: &mut [f32],
        threads: usize,
    ) {
        self.forward_from_layer_u32(0, Some(token_id), cache, sc, logits_out, threads);
    }

    /// Runs transformer layers `start_layer..n_layers` + final RMSNorm + LM head on CPU.
    /// When `start_layer == 0`, embeds `token_id` into `sc.x`; when `start_layer > 0` (Hybrid GPU+CPU),
    /// `sc.x[0..d_model]` must already contain the hidden state produced by layers `0..start_layer` on GPU.
    pub fn forward_from_layer_u32(
        &self,
        start_layer: usize,
        token_id: Option<u32>,
        cache: &mut KvCache,
        sc: &mut V7Scratch,
        logits_out: &mut [f32],
        threads: usize,
    ) {
        let d = self.cfg.d_model;
        let q_d = self.cfg.q_dim();
        let kv_d = self.cfg.kv_dim();
        let nh = self.cfg.n_heads;
        let n_kvh = self.cfg.kv_heads();
        let kv_group = self.cfg.kv_group_size();
        let hd = self.cfg.head_dim();
        let n_exp = self.cfg.effective_experts();
        let top_k = self.cfg.effective_top_k();
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();

        sc.set_threads(threads);
        let pool = sc.pool.as_ref();

        if cache.len >= self.cfg.max_seq_len {
            cache.clear();
        }
        let pos = cache.len;
        cache.len += 1;

        if start_layer == 0 {
            let tid = (token_id.unwrap_or(0) as usize).min(self.cfg.vocab_size - 1);
            if !self.emb_q.is_empty() {
                let s = self.emb_scale[tid];
                let qrow = &self.emb_q[tid * d..(tid + 1) * d];
                for j in 0..d {
                    sc.x[j] = (qrow[j] as f32) * s;
                }
            } else {
                sc.x.copy_from_slice(&self.emb[tid * d..(tid + 1) * d]);
            }
        }

        let use_hadamard = self.cfg.use_hadamard_128;

        for l in start_layer..self.blocks.len() {
            let blk = &self.blocks[l];
            // 1. Pre-Attention RMSNorm + optional Block-128 FWHT + Q/K/V projections (quantize `n1` ONCE!)
            blk.norm1.forward_vec(&sc.x, &mut sc.n1);
            if use_hadamard {
                fwht_block128_inplace(&mut sc.n1);
            }
            let n1_scale = quantize_activations_i8(&sc.n1, &mut sc.x_q[..d]);

            blk.w_q.forward_vec_i8_pool(&sc.x_q[..d], n1_scale, &mut sc.q, pool);
            blk.w_k.forward_vec_i8_pool(&sc.x_q[..d], n1_scale, &mut sc.k, pool);
            blk.w_v.forward_vec_i8_pool(&sc.x_q[..d], n1_scale, &mut sc.v, pool);

            // 1b. Optional per-head QK-RMSNorm before RoPE (Qwen3 architecture)
            if let Some(ref qn) = blk.q_norm {
                for h in 0..nh {
                    qn.forward_inplace(&mut sc.q[h * hd..(h + 1) * hd]);
                }
            }
            if let Some(ref kn) = blk.k_norm {
                for h in 0..n_kvh {
                    kn.forward_inplace(&mut sc.k[h * hd..(h + 1) * hd]);
                }
            }

            // 2. Table-driven RoPE (zero powf/cos/sin!)
            self.rope.apply(&mut sc.q, pos, nh, hd, false);
            self.rope.apply(&mut sc.k, pos, n_kvh, hd, false);

            cache.k[l][pos * kv_d..(pos + 1) * kv_d].copy_from_slice(&sc.k);
            cache.v[l][pos * kv_d..(pos + 1) * kv_d].copy_from_slice(&sc.v);

            // 3. Grouped-Query Attention (GQA)
            sc.attn_out.fill(0.0);
            let scores = &mut sc.scores[..=pos];
            for h in 0..nh {
                let h_off = h * hd;
                let kvh = h / kv_group;
                let kv_off = kvh * hd;
                let q_h = &sc.q[h_off..h_off + hd];

                let mut max_s = f32::NEG_INFINITY;
                for s in 0..=pos {
                    let k_h = &cache.k[l][s * kv_d + kv_off..s * kv_d + kv_off + hd];
                    let sc_val = dot_f32(q_h, k_h) * inv_sqrt_hd;
                    scores[s] = sc_val;
                    if sc_val > max_s {
                        max_s = sc_val;
                    }
                }
                let mut sum_e = 0.0f32;
                for s in 0..=pos {
                    let e = (scores[s] - max_s).exp();
                    scores[s] = e;
                    sum_e += e;
                }
                let inv_e = 1.0 / sum_e.max(1e-30);
                let out_h = &mut sc.attn_out[h_off..h_off + hd];
                for s in 0..=pos {
                    let p = scores[s] * inv_e;
                    let v_h = &cache.v[l][s * kv_d + kv_off..s * kv_d + kv_off + hd];
                    for j in 0..hd {
                        out_h[j] += p * v_h[j];
                    }
                }
            }

            // 4. Attention Output Projection (+ optional Block-128 FWHT) + Residual
            if use_hadamard {
                fwht_block128_inplace(&mut sc.attn_out);
            }
            let attn_scale = quantize_activations_i8(&sc.attn_out, &mut sc.x_q[..q_d]);
            blk.w_o
                .forward_vec_i8_pool(&sc.x_q[..q_d], attn_scale, &mut sc.o_proj, pool);
            for i in 0..d {
                sc.x[i] += sc.o_proj[i];
            }

            // 5. Pre-FFN RMSNorm + Dense or Sparse MoE 2-bit FFN (ReLU² or SwiGLU)
            blk.norm2.forward_vec(&sc.x, &mut sc.n2);
            let use_swiglu = self.cfg.use_swiglu && !blk.gate_experts.is_empty();

            if n_exp == 1 {
                if use_hadamard {
                    fwht_block128_inplace(&mut sc.n2);
                }
                let n2_scale = quantize_activations_i8(&sc.n2, &mut sc.x_q[..d]);
                let (ref w_up, ref w_down) = blk.experts[0];
                w_up.forward_vec_i8_pool(&sc.x_q[..d], n2_scale, &mut sc.up, pool);
                if use_swiglu {
                    blk.gate_experts[0].forward_vec_i8_pool(&sc.x_q[..d], n2_scale, &mut sc.gate, pool);
                    for i in 0..sc.up.len() {
                        let g = sc.gate[i];
                        let silu = g / (1.0 + (-g).exp());
                        sc.up[i] *= silu;
                    }
                } else {
                    for u in &mut sc.up {
                        let r = u.max(0.0);
                        *u = r * r;
                    }
                }
                if use_hadamard {
                    fwht_block128_inplace(&mut sc.up);
                }
                let up_scale = quantize_activations_i8(&sc.up, &mut sc.x_q[..sc.up.len()]);
                w_down.forward_vec_i8_pool(
                    &sc.x_q[..sc.up.len()],
                    up_scale,
                    &mut sc.ffn_out,
                    pool,
                );
                for i in 0..d {
                    sc.x[i] += sc.ffn_out[i];
                }
            } else {
                // Router uses unrotated `n2`; then rotate `n2` ONCE for active experts!
                for e in 0..n_exp {
                    sc.router_logits[e] = dot_f32(&blk.router_w[e * d..(e + 1) * d], &sc.n2);
                }
                select_top_k_experts(&sc.router_logits, top_k, &mut sc.top_experts);
                if use_hadamard {
                    fwht_block128_inplace(&mut sc.n2);
                }
                let n2_scale = quantize_activations_i8(&sc.n2, &mut sc.x_q[..d]);

                sc.ffn_out.fill(0.0);
                for k_i in 0..sc.top_experts.len() {
                    let (e_idx, gw) = sc.top_experts[k_i];
                    if k_i > 0 {
                        let _ = quantize_activations_i8(&sc.n2, &mut sc.x_q[..d]);
                    }
                    let (ref w_up, ref w_down) = blk.experts[e_idx];
                    w_up.forward_vec_i8_pool(&sc.x_q[..d], n2_scale, &mut sc.up, pool);
                    if use_swiglu {
                        blk.gate_experts[e_idx].forward_vec_i8_pool(
                            &sc.x_q[..d],
                            n2_scale,
                            &mut sc.gate,
                            pool,
                        );
                        for i in 0..sc.up.len() {
                            let g = sc.gate[i];
                            let silu = g / (1.0 + (-g).exp());
                            sc.up[i] *= silu;
                        }
                    } else {
                        for u in &mut sc.up {
                            let r = u.max(0.0);
                            *u = r * r;
                        }
                    }
                    if use_hadamard {
                        fwht_block128_inplace(&mut sc.up);
                    }
                    let up_scale = quantize_activations_i8(&sc.up, &mut sc.x_q[..sc.up.len()]);
                    w_down.forward_vec_i8_pool(
                        &sc.x_q[..sc.up.len()],
                        up_scale,
                        &mut sc.expert_out,
                        pool,
                    );
                    for i in 0..d {
                        sc.ffn_out[i] += gw * sc.expert_out[i];
                    }
                }
                for i in 0..d {
                    sc.x[i] += sc.ffn_out[i];
                }
            }
        }

        // 6. Final RMSNorm + NEON (and persistent-pool parallel) Tied or Untied LM Head (INT8 or F32)
        self.final_norm.forward_vec(&sc.x, &mut sc.h_final);
        let v_size = self.cfg.vocab_size;
        let (head_q, head_scale): (&[i8], &[f32]) = if !self.lm_head_q.is_empty() {
            (&self.lm_head_q, &self.lm_head_scale)
        } else {
            (&self.emb_q, &self.emb_scale)
        };
        if !head_q.is_empty() {
            let h_scale = quantize_activations_i8(&sc.h_final, &mut sc.x_q[..d]);
            if let Some(p) = pool {
                if p.n_threads() > 1 && v_size * d >= PARALLEL_MATVEC_THRESHOLD {
                    p.run_job(JobKind::LmHeadI8 {
                        emb_q_ptr: head_q.as_ptr(),
                        emb_scale_ptr: head_scale.as_ptr(),
                        h_q_ptr: sc.x_q.as_ptr(),
                        h_scale,
                        logits_ptr: logits_out.as_mut_ptr(),
                        vocab_size: v_size,
                        d_model: d,
                    });
                    return;
                }
            }
            let h_q = &sc.x_q[..d];
            for c in 0..v_size {
                let acc = dot_i8_i8(&head_q[c * d..(c + 1) * d], h_q);
                logits_out[c] = (acc as f32) * (head_scale[c] * h_scale);
            }
            return;
        }

        if let Some(p) = pool {
            if p.n_threads() > 1 && v_size * d >= PARALLEL_MATVEC_THRESHOLD {
                p.run_job(JobKind::LmHeadF32 {
                    emb_ptr: self.emb.as_ptr(),
                    h_ptr: sc.h_final.as_ptr(),
                    logits_ptr: logits_out.as_mut_ptr(),
                    vocab_size: v_size,
                    d_model: d,
                });
                return;
            }
        }
        let h_final = &sc.h_final;
        let emb = &self.emb;
        for c in 0..v_size {
            logits_out[c] = dot_f32(&emb[c * d..(c + 1) * d], h_final);
        }
    }

    /// Fast single-token inference step (`u16` compatibility wrapper).
    #[inline]
    pub fn forward_one_token_fast(
        &self,
        token_id: u16,
        cache: &mut KvCache,
        sc: &mut V7Scratch,
        logits_out: &mut [f32],
        threads: usize,
    ) {
        self.forward_one_token_fast_u32(token_id as u32, cache, sc, logits_out, threads);
    }

    /// Convenience single-token inference wrapper.
    pub fn forward_one_token(&self, token_id: u16, cache: &mut KvCache, logits_out: &mut [f32]) {
        let mut sc = V7Scratch::new(&self.cfg);
        self.forward_one_token_fast(token_id, cache, &mut sc, logits_out, 1);
    }

    /// Evaluates average cross-entropy loss (nats), BPB, and top-1 accuracy on validation sequences.
    pub fn evaluate_sequences(&self, seqs: &[(Vec<u16>, Option<Vec<bool>>)]) -> (f64, f64, f64) {
        let mut total_nats = 0.0f64;
        let mut total_toks = 0usize;
        let mut total_bytes = 0usize;
        let mut correct = 0usize;
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        let mut sc = V7Scratch::new(&self.cfg);
        let mut cache = KvCache::new(&self.cfg);

        for (toks, mask) in seqs {
            if toks.len() < 2 {
                continue;
            }
            cache.clear();
            let t_len = (toks.len() - 1).min(self.cfg.max_seq_len - 1);
            for t in 0..t_len {
                self.forward_one_token_fast(toks[t], &mut cache, &mut sc, &mut logits, 1);
                let active = mask.as_ref().map_or(true, |m| m[t]);
                if !active {
                    continue;
                }
                let target = toks[t + 1] as usize;
                let mut max_l = f32::NEG_INFINITY;
                let mut argmax = 0usize;
                for (c, &l) in logits.iter().enumerate() {
                    if l > max_l {
                        max_l = l;
                        argmax = c;
                    }
                }
                let mut sum_e = 0.0f32;
                for &l in &logits {
                    sum_e += (l - max_l).exp();
                }
                let log_p = (logits[target] - max_l) - sum_e.ln();
                total_nats += (-log_p) as f64;
                total_toks += 1;
                total_bytes += self.tokenizer.token_bytes(toks[t + 1]).len().max(1);
                if argmax == target {
                    correct += 1;
                }
            }
        }

        if total_toks == 0 {
            return (10.0, 8.0, 0.0);
        }
        let avg_nats = total_nats / total_toks as f64;
        let bpb = (total_nats / std::f64::consts::LN_2) / total_bytes.max(1) as f64;
        let acc = 100.0 * correct as f64 / total_toks as f64;
        (avg_nats, bpb, acc)
    }

    /// Streams autoregressive generation from `prompt` (supports both `u16` and `u32` vocabularies,
    /// including Qwen2.5 `151,936` vocab & `<|im_end|>` EOS!).
    pub fn generate_stream<F>(
        &self,
        prompt: &[u8],
        max_new_tokens: usize,
        cfg: &SamplingConfig,
        rng: &mut XorShift64,
        threads: usize,
        mut on_bytes: F,
    ) -> (usize, usize)
    where
        F: FnMut(&[u8]),
    {
        let mut cache = KvCache::new(&self.cfg);
        let mut sc = V7Scratch::with_threads(&self.cfg, threads);
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        let prompt_toks = self.encode_u32(prompt);
        let mut history: Vec<u32> = Vec::with_capacity(prompt_toks.len() + max_new_tokens);
        let eos = self.eos_id();

        let start = prompt_toks
            .len()
            .saturating_sub(self.cfg.max_seq_len.saturating_sub(16));
        for &tok in &prompt_toks[start..] {
            history.push(tok);
            self.forward_one_token_fast_u32(tok, &mut cache, &mut sc, &mut logits, threads);
        }

        let mut gen_toks = 0usize;
        let mut gen_bytes = 0usize;
        let mut tail = Vec::with_capacity(32);

        for _ in 0..max_new_tokens {
            if cache.len >= self.cfg.max_seq_len {
                break;
            }
            let rstart = history.len().saturating_sub(32);
            let next_tok = if self.cfg.vocab_size <= u16::MAX as usize {
                let h16: Vec<u16> = history[rstart..].iter().map(|&x| x as u16).collect();
                sample_token(&logits, &h16, cfg, rng) as u32
            } else {
                sample_token_u32(&logits, &history[rstart..], cfg, rng)
            };
            history.push(next_tok);

            if eos == Some(next_tok) {
                break;
            }
            let piece = self.token_bytes_u32(next_tok);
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
            self.forward_one_token_fast_u32(next_tok, &mut cache, &mut sc, &mut logits, threads);
        }

        (gen_toks, gen_bytes)
    }

    /// Saves compact 1.58-bit packed inference checkpoint (`BITNV702`, supports GQA + Sparse MoE).
    pub fn save_packed<P: AsRef<Path>>(&self, path: P) -> io::Result<u64> {
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);
        w.write_all(MAGIC_V7_2)?;
        w.write_all(&VERSION_V7_2.to_le_bytes())?;
        w.write_all(&(self.cfg.vocab_size as u32).to_le_bytes())?;
        w.write_all(&(self.cfg.d_model as u32).to_le_bytes())?;
        w.write_all(&(self.cfg.n_layers as u32).to_le_bytes())?;
        w.write_all(&(self.cfg.n_heads as u32).to_le_bytes())?;
        w.write_all(&(self.cfg.kv_heads() as u32).to_le_bytes())?;
        w.write_all(&(self.cfg.ffn_dim as u32).to_le_bytes())?;
        w.write_all(&(self.cfg.effective_experts() as u32).to_le_bytes())?;
        w.write_all(&(self.cfg.effective_top_k() as u32).to_le_bytes())?;
        w.write_all(&(self.cfg.max_seq_len as u32).to_le_bytes())?;
        w.write_all(&self.opt_step.to_le_bytes())?;

        self.tokenizer.write_to(&mut w)?;

        for &e in &self.emb {
            w.write_all(&e.to_le_bytes())?;
        }
        for &s in &self.final_norm.scale {
            w.write_all(&s.to_le_bytes())?;
        }
        for blk in &self.blocks {
            for &s in &blk.norm1.scale {
                w.write_all(&s.to_le_bytes())?;
            }
            blk.w_q.write_packed(&mut w)?;
            blk.w_k.write_packed(&mut w)?;
            blk.w_v.write_packed(&mut w)?;
            blk.w_o.write_packed(&mut w)?;
            for &s in &blk.norm2.scale {
                w.write_all(&s.to_le_bytes())?;
            }
            if blk.experts.len() > 1 {
                for &rv in &blk.router_w {
                    w.write_all(&rv.to_le_bytes())?;
                }
            }
            for (w_up, w_down) in &blk.experts {
                w_up.write_packed(&mut w)?;
                w_down.write_packed(&mut w)?;
            }
        }

        w.flush()?;
        Ok(w.into_inner()?.metadata()?.len())
    }

    /// Loads `BITNV701` (v1 dense), `BITNV702` (v2 GQA + Sparse MoE), and `BITNV703`
    /// (v3 Qwen2.5/Llama SwiGLU + QKV bias + per-row gamma + INT8 tied emb + `BLMBPE02` u32 vocab)
    /// directly into compact 2-bit packed inference RAM.
    pub fn load_packed<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        let mut r = BufReader::new(file);

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        let fmt_ver: u32 = if &magic == MAGIC_V7_4 {
            4
        } else if &magic == MAGIC_V7_3 {
            3
        } else if &magic == MAGIC_V7_2 {
            2
        } else if &magic == MAGIC_V7_1 {
            1
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid BitLM v7 checkpoint header (expected BITNV701, BITNV702, BITNV703, or BITNV704)",
            ));
        };

        let read_u32 = |r: &mut BufReader<File>| -> io::Result<u32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        };
        let read_f32 = |r: &mut BufReader<File>| -> io::Result<f32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(f32::from_le_bytes(b))
        };
        let read_f32_vec = |r: &mut BufReader<File>, n: usize| -> io::Result<Vec<f32>> {
            let mut out = vec![0.0f32; n];
            let mut raw = vec![0u8; n * 4];
            r.read_exact(&mut raw)?;
            for i in 0..n {
                out[i] = f32::from_le_bytes([
                    raw[i * 4],
                    raw[i * 4 + 1],
                    raw[i * 4 + 2],
                    raw[i * 4 + 3],
                ]);
            }
            Ok(out)
        };

        let ver = read_u32(&mut r)?;
        if (fmt_ver == 1 && ver != VERSION_V7_1)
            || (fmt_ver == 2 && ver != VERSION_V7_2)
            || (fmt_ver == 3 && ver != VERSION_V7_3)
            || (fmt_ver == 4 && ver != VERSION_V7_4)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported v7 version {ver}"),
            ));
        }

        let vocab_size = read_u32(&mut r)? as usize;
        let d_model = read_u32(&mut r)? as usize;
        let n_layers = read_u32(&mut r)? as usize;
        let n_heads = read_u32(&mut r)? as usize;
        let n_kv_heads = if fmt_ver >= 2 { read_u32(&mut r)? as usize } else { n_heads };
        let ffn_dim = read_u32(&mut r)? as usize;
        let num_experts = if fmt_ver >= 2 { (read_u32(&mut r)? as usize).max(1) } else { 1 };
        let top_k = if fmt_ver >= 2 {
            (read_u32(&mut r)? as usize).clamp(1, num_experts)
        } else {
            1
        };
        let max_seq_len = read_u32(&mut r)? as usize;
        let opt_step = read_u32(&mut r)?;
        let flags = if fmt_ver >= 3 { read_u32(&mut r)? } else { 0 };
        let rms_norm_eps = if fmt_ver >= 3 { read_f32(&mut r)? } else { 1e-5 };
        let rope_theta = if fmt_ver >= 3 { read_f32(&mut r)? } else { 10_000.0 };
        let head_dim_override = if fmt_ver >= 4 { read_u32(&mut r)? as usize } else { 0 };

        let use_swiglu = (flags & FLAG_SWIGLU) != 0;
        let has_qkv_bias = (flags & FLAG_QKV_BIAS) != 0;
        let per_row_gamma = (flags & FLAG_PER_ROW_GAMMA) != 0;
        let i8_emb = (flags & FLAG_I8_EMB) != 0;
        let has_qk_norm = (flags & FLAG_QK_NORM) != 0;
        let has_untied_head = (flags & FLAG_UNTIED_HEAD) != 0;
        let use_symm_2bit = (flags & FLAG_SYMM_2BIT) != 0;
        let use_group128_lut = (flags & FLAG_GROUP128_LUT) != 0;
        let use_hadamard_128 = (flags & FLAG_HADAMARD_128) != 0;

        let cfg = BitNetConfig {
            vocab_size,
            d_model,
            n_layers,
            n_heads,
            n_kv_heads,
            ffn_dim,
            num_experts,
            top_k,
            max_seq_len,
            seed: 42,
            rms_norm_eps,
            rope_theta,
            use_swiglu,
            has_qkv_bias,
            head_dim_override,
            has_qk_norm,
            has_untied_head,
            use_symm_2bit,
            use_group128_lut,
            use_hadamard_128,
        };
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let head_dim = cfg.head_dim();

        let (tokenizer, u32_tokenizer) = match V7Tokenizer::read_auto(&mut r)? {
            V7Tokenizer::Legacy(t) => (t, None),
            V7Tokenizer::Universal(ut) => (BpeTokenizer::byte_level(), Some(ut)),
        };

        let (emb, emb_q, emb_scale) = if i8_emb {
            let scales = read_f32_vec(&mut r, vocab_size)?;
            let mut raw_u8 = vec![0u8; vocab_size * d_model];
            r.read_exact(&mut raw_u8)?;
            let q_i8: Vec<i8> = raw_u8.into_iter().map(|b| b as i8).collect();
            (Vec::new(), q_i8, scales)
        } else {
            (read_f32_vec(&mut r, vocab_size * d_model)?, Vec::new(), Vec::new())
        };
        let (lm_head_q, lm_head_scale) = if has_untied_head {
            let scales = read_f32_vec(&mut r, vocab_size)?;
            let mut raw_u8 = vec![0u8; vocab_size * d_model];
            r.read_exact(&mut raw_u8)?;
            let q_i8: Vec<i8> = raw_u8.into_iter().map(|b| b as i8).collect();
            (q_i8, scales)
        } else {
            (Vec::new(), Vec::new())
        };
        let final_scale = read_f32_vec(&mut r, d_model)?;

        let mut blocks = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let n1_scale = read_f32_vec(&mut r, d_model)?;
            let w_q = BitLinear::read_packed_ex(&mut r, q_dim, d_model, per_row_gamma, has_qkv_bias, use_symm_2bit, use_group128_lut)?;
            let w_k = BitLinear::read_packed_ex(&mut r, kv_dim, d_model, per_row_gamma, has_qkv_bias, use_symm_2bit, use_group128_lut)?;
            let w_v = BitLinear::read_packed_ex(&mut r, kv_dim, d_model, per_row_gamma, has_qkv_bias, use_symm_2bit, use_group128_lut)?;
            let w_o = BitLinear::read_packed_ex(&mut r, d_model, q_dim, per_row_gamma, false, use_symm_2bit, use_group128_lut)?;
            let (q_norm, k_norm) = if has_qk_norm {
                let qs = read_f32_vec(&mut r, head_dim)?;
                let ks = read_f32_vec(&mut r, head_dim)?;
                (
                    Some(RmsNorm { dim: head_dim, eps: rms_norm_eps, scale: qs, m: Vec::new(), v: Vec::new() }),
                    Some(RmsNorm { dim: head_dim, eps: rms_norm_eps, scale: ks, m: Vec::new(), v: Vec::new() }),
                )
            } else {
                (None, None)
            };
            let n2_scale = read_f32_vec(&mut r, d_model)?;
            let router_w = if num_experts > 1 {
                read_f32_vec(&mut r, num_experts * d_model)?
            } else {
                Vec::new()
            };
            let mut gate_experts = Vec::new();
            let mut experts = Vec::with_capacity(num_experts);
            for _ in 0..num_experts {
                if use_swiglu {
                    gate_experts.push(BitLinear::read_packed_ex(
                        &mut r,
                        ffn_dim,
                        d_model,
                        per_row_gamma,
                        false,
                        use_symm_2bit,
                        use_group128_lut,
                    )?);
                }
                let w_up = BitLinear::read_packed_ex(&mut r, ffn_dim, d_model, per_row_gamma, false, use_symm_2bit, use_group128_lut)?;
                let w_down = BitLinear::read_packed_ex(&mut r, d_model, ffn_dim, per_row_gamma, false, use_symm_2bit, use_group128_lut)?;
                experts.push((w_up, w_down));
            }
            blocks.push(BitNetBlock {
                norm1: RmsNorm {
                    dim: d_model,
                    eps: rms_norm_eps,
                    scale: n1_scale,
                    m: Vec::new(),
                    v: Vec::new(),
                },
                w_q,
                w_k,
                w_v,
                w_o,
                q_norm,
                k_norm,
                norm2: RmsNorm {
                    dim: d_model,
                    eps: rms_norm_eps,
                    scale: n2_scale,
                    m: Vec::new(),
                    v: Vec::new(),
                },
                router_w,
                router_m: Vec::new(),
                router_v: Vec::new(),
                experts,
                gate_experts,
            });
        }

        Ok(Self {
            rope: RopeTable::new_with_theta(head_dim, max_seq_len, rope_theta),
            cfg,
            tokenizer,
            u32_tokenizer,
            emb,
            emb_q,
            emb_scale,
            lm_head_q,
            lm_head_scale,
            emb_m: Vec::new(),
            emb_v: Vec::new(),
            blocks,
            final_norm: RmsNorm {
                dim: d_model,
                eps: rms_norm_eps,
                scale: final_scale,
                m: Vec::new(),
                v: Vec::new(),
            },
            opt_step,
        })
    }
}

/// Top-K / Top-P / Greedy sampler for `u32` vocabularies (up to 152K+ tokens).
pub fn sample_token_u32(logits: &[f32], history: &[u32], cfg: &SamplingConfig, rng: &mut XorShift64) -> u32 {
    if cfg.temperature <= 1e-4 || cfg.top_k == 1 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &raw) in logits.iter().enumerate() {
            let mut v = raw;
            if cfg.rep_penalty > 1.0 && history.contains(&(i as u32)) {
                v = if v > 0.0 { v / cfg.rep_penalty } else { v * cfg.rep_penalty };
            }
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u32;
    }

    let inv_t = 1.0 / cfg.temperature;
    let k = cfg.top_k.clamp(1, 128).min(logits.len());
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    let mut min_in_top = f32::NEG_INFINITY;

    for (i, &raw) in logits.iter().enumerate() {
        let mut v = raw;
        if cfg.rep_penalty > 1.0 && history.contains(&(i as u32)) {
            v = if v > 0.0 { v / cfg.rep_penalty } else { v * cfg.rep_penalty };
        }
        v *= inv_t;
        if top.len() < k || v > min_in_top {
            top.push((v, i as u32));
            if top.len() > k {
                top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                top.truncate(k);
                min_in_top = top.last().unwrap().0;
            }
        }
    }
    top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    let max_v = top[0].0;
    let mut probs: Vec<(f32, u32)> = Vec::with_capacity(top.len());
    let mut sum_p = 0.0f32;
    for &(v, id) in &top {
        let p = (v - max_v).exp();
        probs.push((p, id));
        sum_p += p;
    }
    let inv_sum = 1.0 / sum_p.max(1e-30);
    let mut cum = 0.0f32;
    let mut cut = probs.len();
    for (idx, (p, _)) in probs.iter_mut().enumerate() {
        *p *= inv_sum;
        cum += *p;
        if cum >= cfg.top_p {
            cut = idx + 1;
            break;
        }
    }
    probs.truncate(cut.max(1));
    let renorm: f32 = probs.iter().map(|(p, _)| *p).sum();
    let r = rng.next_f32() * renorm;
    let mut acc = 0.0f32;
    for &(p, id) in &probs {
        acc += p;
        if r <= acc {
            return id;
        }
    }
    probs[0].1
}
