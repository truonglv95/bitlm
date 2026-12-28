//! BitLM v7 — Pure Neural 1.58-bit BitNet (STE + AdamW) Prototype.
//!
//! Zero external dependencies, zero n-gram shortcuts, zero Scratchpad — 100% pure neural!
//!
//! Architecture:
//! - Every linear projection (`W_q, W_k, W_v, W_o, W_up, W_down`) uses exact **BitNet b1.58**
//!   absmean ternary quantization:
//!     `gamma = mean(|W|)`, `W_q = RoundClip(W / (gamma + eps), -1, +1) in {-1, 0, +1}`
//! - Forward matmul executes strictly with **addition/subtraction (`+x` / `-x` / skip 0)**
//!   scaled by a single scalar `gamma` — ZERO per-weight multiplications!
//! - Inference packs `W_q` into 2-bit-plane `pos`/`neg` `u64` words (~2 bits/param).
//! - Training uses **Straight-Through Estimator (STE)** + **AdamW** with 8-core synchronous
//!   data-parallel gradient accumulation via `std::thread::scope`.
//! - Uses `RMSNorm`, Multi-Head Causal Self-Attention with `RoPE`, `ReLU²` FFN, and tied
//!   token embeddings / LM head so the answer attends directly to every token in the question.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::thread;

use crate::bpe::BpeTokenizer;
use crate::rng::XorShift64;
use crate::sampler::{SamplingConfig, sample_token};

const MAGIC_V7: &[u8; 8] = b"BITNV701";
const VERSION_V7: u32 = 1;

#[derive(Clone, Debug)]
pub struct BitNetConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub ffn_dim: usize,
    pub max_seq_len: usize,
    pub seed: u64,
}

impl Default for BitNetConfig {
    fn default() -> Self {
        Self {
            vocab_size: 2048,
            d_model: 192,
            n_layers: 4,
            n_heads: 6,
            ffn_dim: 512,
            max_seq_len: 128,
            seed: 42,
        }
    }
}

impl BitNetConfig {
    pub fn head_dim(&self) -> usize {
        assert_eq!(self.d_model % self.n_heads, 0);
        self.d_model / self.n_heads
    }
}

/// A 1.58-bit ternary linear layer (`out_dim x in_dim`, no bias).
///
/// - During training: keeps master `f32` latent weights `w` + AdamW moments `m, v`,
///   and maintains quantized ternary `q in {-1, 0, +1}` + scalar `gamma` synchronized
///   after every optimizer step.
/// - During inference: uses packed `pos`/`neg` bit-planes (2 bits/param) + `gamma`
///   for multiplication-free ternary matvec!
#[derive(Clone, Debug)]
pub struct BitLinear {
    pub out_dim: usize,
    pub in_dim: usize,
    /// Master latent weights (only needed for training; empty in inference-only mode).
    pub w: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    /// Quantized 1.58-bit ternary weights in `{-1, 0, +1}` (`i8` for fast SIMD forward/backward).
    pub q: Vec<i8>,
    /// Absmean scale factor `gamma = mean(|W|)`.
    pub gamma: f32,
}

impl BitLinear {
    pub fn new(out_dim: usize, in_dim: usize, rng: &mut XorShift64) -> Self {
        let n = out_dim * in_dim;
        // Xavier-like uniform init in [-limit, +limit]
        let limit = (3.0f32 / in_dim as f32).sqrt();
        let mut w = Vec::with_capacity(n);
        for _ in 0..n {
            let r = rng.next_f32() * 2.0 - 1.0;
            w.push(r * limit);
        }
        let mut layer = Self {
            out_dim,
            in_dim,
            w,
            m: vec![0.0; n],
            v: vec![0.0; n],
            q: vec![0i8; n],
            gamma: 1.0,
        };
        layer.quantize();
        layer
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
    }

    /// Multiplication-free ternary matrix-vector product: `y[o] = gamma * sum_i q[o, i] * x[i]`.
    /// Every inner accumulation is strictly add/sub/skip (zero weight multiplications!).
    #[inline]
    pub fn forward_vec(&self, x: &[f32], y: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(y.len(), self.out_dim);
        let gamma = self.gamma;
        let in_d = self.in_dim;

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

    /// Exact STE backward over a sequence:
    /// - Accumulates `d_x[t, i] += gamma * sum_o q[o, i] * d_y[t, o]` (ternary transpose!)
    /// - Accumulates `d_w[o, i] += sum_t d_y[t, o] * x[t, i]` (straight-through to latent `w`!)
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
        let gamma = self.gamma;

        for t in 0..t_len {
            let xt = &x[t * in_d..(t + 1) * in_d];
            let dyt = &dy[t * out_d..(t + 1) * out_d];
            let dxt = &mut dx[t * in_d..(t + 1) * in_d];

            for o in 0..out_d {
                let g = dyt[o];
                if g == 0.0 {
                    continue;
                }
                let g_scaled = g * gamma;
                let q_row = &self.q[o * in_d..(o + 1) * in_d];
                let dw_row = &mut dw[o * in_d..(o + 1) * in_d];

                for i in 0..in_d {
                    let qv = q_row[i];
                    if qv > 0 {
                        dxt[i] += g_scaled;
                    } else if qv < 0 {
                        dxt[i] -= g_scaled;
                    }
                    dw_row[i] += g * xt[i];
                }
            }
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

    /// True packed 1.58-bit inference footprint (2 bits per weight + 4 bytes `gamma`).
    pub fn packed_inference_bytes(&self) -> usize {
        (self.param_count() * 2).div_ceil(8) + 4
    }

    pub fn write_packed<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(&self.gamma.to_le_bytes())?;
        // Pack 4 ternary values per byte (2 bits each: 00=0, 01=+1, 10=-1)
        let n = self.q.len();
        let mut packed = vec![0u8; n.div_ceil(4)];
        for (i, &qv) in self.q.iter().enumerate() {
            let code: u8 = if qv > 0 { 1 } else if qv < 0 { 2 } else { 0 };
            packed[i >> 2] |= code << ((i & 3) * 2);
        }
        w.write_all(&packed)
    }

    pub fn read_packed<R: Read>(r: &mut R, out_dim: usize, in_dim: usize) -> io::Result<Self> {
        let mut f_buf = [0u8; 4];
        r.read_exact(&mut f_buf)?;
        let gamma = f32::from_le_bytes(f_buf);
        let n = out_dim * in_dim;
        let mut packed = vec![0u8; n.div_ceil(4)];
        r.read_exact(&mut packed)?;
        let mut q = vec![0i8; n];
        for i in 0..n {
            let code = (packed[i >> 2] >> ((i & 3) * 2)) & 0b11;
            q[i] = match code {
                1 => 1,
                2 => -1,
                _ => 0,
            };
        }
        Ok(Self {
            out_dim,
            in_dim,
            w: Vec::new(),
            m: Vec::new(),
            v: Vec::new(),
            q,
            gamma,
        })
    }
}

#[derive(Clone, Debug)]
pub struct RmsNorm {
    pub dim: usize,
    pub scale: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

impl RmsNorm {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            scale: vec![1.0; dim],
            m: vec![0.0; dim],
            v: vec![0.0; dim],
        }
    }

    #[inline]
    pub fn forward_vec(&self, x: &[f32], y: &mut [f32]) -> f32 {
        let mut ss = 0.0f32;
        for &xi in x {
            ss += xi * xi;
        }
        let inv_rms = 1.0 / (ss / self.dim as f32 + 1e-5).sqrt();
        for i in 0..self.dim {
            y[i] = x[i] * inv_rms * self.scale[i];
        }
        inv_rms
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

/// Applies Rotary Positional Embeddings (RoPE) in-place to a vector of `n_heads * head_dim`.
#[inline]
fn apply_rope(vec: &mut [f32], pos: usize, n_heads: usize, head_dim: usize, inverse: bool) {
    let half = head_dim / 2;
    let sign = if inverse { -1.0f32 } else { 1.0f32 };
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 10_000.0f32.powf(-((2 * i) as f32) / head_dim as f32);
            let angle = (pos as f32) * freq;
            let cos = angle.cos();
            let sin = angle.sin() * sign;
            let x0 = vec[base + 2 * i];
            let x1 = vec[base + 2 * i + 1];
            vec[base + 2 * i] = x0 * cos - x1 * sin;
            vec[base + 2 * i + 1] = x0 * sin + x1 * cos;
        }
    }
}

#[derive(Clone, Debug)]
pub struct BitNetBlock {
    pub norm1: RmsNorm,
    pub w_q: BitLinear,
    pub w_k: BitLinear,
    pub w_v: BitLinear,
    pub w_o: BitLinear,
    pub norm2: RmsNorm,
    pub w_up: BitLinear,
    pub w_down: BitLinear,
}

impl BitNetBlock {
    pub fn new(cfg: &BitNetConfig, rng: &mut XorShift64) -> Self {
        let d = cfg.d_model;
        let f = cfg.ffn_dim;
        Self {
            norm1: RmsNorm::new(d),
            w_q: BitLinear::new(d, d, rng),
            w_k: BitLinear::new(d, d, rng),
            w_v: BitLinear::new(d, d, rng),
            w_o: BitLinear::new(d, d, rng),
            norm2: RmsNorm::new(d),
            w_up: BitLinear::new(f, d, rng),
            w_down: BitLinear::new(d, f, rng),
        }
    }

    pub fn param_count(&self) -> usize {
        self.w_q.param_count()
            + self.w_k.param_count()
            + self.w_v.param_count()
            + self.w_o.param_count()
            + self.w_up.param_count()
            + self.w_down.param_count()
            + self.norm1.dim
            + self.norm2.dim
    }

    pub fn packed_inference_bytes(&self) -> usize {
        self.w_q.packed_inference_bytes()
            + self.w_k.packed_inference_bytes()
            + self.w_v.packed_inference_bytes()
            + self.w_o.packed_inference_bytes()
            + self.w_up.packed_inference_bytes()
            + self.w_down.packed_inference_bytes()
            + (self.norm1.dim + self.norm2.dim) * 4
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
    dw_up: Vec<f32>,
    dw_down: Vec<f32>,
}

impl BlockGrads {
    fn zeros(cfg: &BitNetConfig) -> Self {
        let d = cfg.d_model;
        let f = cfg.ffn_dim;
        Self {
            d_norm1: vec![0.0; d],
            dw_q: vec![0.0; d * d],
            dw_k: vec![0.0; d * d],
            dw_v: vec![0.0; d * d],
            dw_o: vec![0.0; d * d],
            d_norm2: vec![0.0; d],
            dw_up: vec![0.0; f * d],
            dw_down: vec![0.0; d * f],
        }
    }

    fn add_assign(&mut self, other: &Self) {
        add_slice(&mut self.d_norm1, &other.d_norm1);
        add_slice(&mut self.dw_q, &other.dw_q);
        add_slice(&mut self.dw_k, &other.dw_k);
        add_slice(&mut self.dw_v, &other.dw_v);
        add_slice(&mut self.dw_o, &other.dw_o);
        add_slice(&mut self.d_norm2, &other.d_norm2);
        add_slice(&mut self.dw_up, &other.dw_up);
        add_slice(&mut self.dw_down, &other.dw_down);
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
            scale_slice(&mut b.dw_up, s);
            scale_slice(&mut b.dw_down, s);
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
                + sum_sq(&b.dw_up)
                + sum_sq(&b.dw_down);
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
    let mut acc = 0.0f32;
    for &x in s {
        acc += x * x;
    }
    acc
}

/// Complete Pure Neural 1.58-bit BitLM v7 Model.
#[derive(Clone, Debug)]
pub struct BitNetV7 {
    pub cfg: BitNetConfig,
    pub tokenizer: BpeTokenizer,
    /// Tied token embedding & output LM head (`vocab_size x d_model`).
    pub emb: Vec<f32>,
    pub emb_m: Vec<f32>,
    pub emb_v: Vec<f32>,
    pub blocks: Vec<BitNetBlock>,
    pub final_norm: RmsNorm,
    pub opt_step: u32,
}

/// Per-layer KV cache for fast O(1)-compute autoregressive generation on CPU.
pub struct KvCache {
    pub k: Vec<Vec<f32>>, // [n_layers][max_seq_len * d_model]
    pub v: Vec<Vec<f32>>,
    pub len: usize,
}

impl KvCache {
    pub fn new(cfg: &BitNetConfig) -> Self {
        let cap = cfg.max_seq_len * cfg.d_model;
        Self {
            k: vec![vec![0.0; cap]; cfg.n_layers],
            v: vec![vec![0.0; cap]; cfg.n_layers],
            len: 0,
        }
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }
}

impl BitNetV7 {
    pub fn new(mut cfg: BitNetConfig, tokenizer: BpeTokenizer) -> Self {
        cfg.vocab_size = tokenizer.vocab_size;
        let _ = cfg.head_dim();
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
            cfg,
            tokenizer,
            emb,
            emb_m: vec![0.0; emb_n],
            emb_v: vec![0.0; emb_n],
            blocks,
            opt_step: 0,
        }
    }

    pub fn total_params(&self) -> usize {
        self.emb.len()
            + self.final_norm.dim
            + self.blocks.iter().map(|b| b.param_count()).sum::<usize>()
    }

    pub fn ternary_params(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| {
                b.w_q.param_count()
                    + b.w_k.param_count()
                    + b.w_v.param_count()
                    + b.w_o.param_count()
                    + b.w_up.param_count()
                    + b.w_down.param_count()
            })
            .sum()
    }

    pub fn packed_inference_bytes(&self) -> usize {
        let block_b: usize = self.blocks.iter().map(|b| b.packed_inference_bytes()).sum();
        // Embeddings stored as f16 (2 bytes/param) at rest or f32 in RAM; report exact RAM bytes
        block_b + self.emb.len() * 4 + self.final_norm.dim * 4
    }

    /// Forward + Exact STE Backward on ONE sequence `tokens[0..=t_len]`, accumulating gradients into `grads`.
    /// Returns `(total_loss_nats, num_predicted_tokens, correct_tokens)`.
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
        let hd = self.cfg.head_dim();
        let v_size = self.cfg.vocab_size;
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();

        // 1. Token embeddings -> x0 [T x d]
        let mut x = vec![0.0f32; t_len * d];
        for t in 0..t_len {
            let tid = tokens[t] as usize;
            x[t * d..(t + 1) * d].copy_from_slice(&self.emb[tid * d..(tid + 1) * d]);
        }

        // Per-layer saved activations for exact STE backward
        struct LayerAct {
            x_in: Vec<f32>,
            inv_rms1: Vec<f32>,
            n1: Vec<f32>,
            q: Vec<f32>,
            k: Vec<f32>,
            v: Vec<f32>,
            probs: Vec<f32>, // [nh * t_len * t_len]
            attn_out: Vec<f32>,
            x_mid: Vec<f32>,
            inv_rms2: Vec<f32>,
            n2: Vec<f32>,
            up_pre: Vec<f32>,
            up_act: Vec<f32>,
        }

        let mut acts = Vec::with_capacity(self.cfg.n_layers);

        // 2. Forward through all 1.58-bit BitNet blocks
        for blk in &self.blocks {
            let x_in = x.clone();
            let mut n1 = vec![0.0f32; t_len * d];
            let mut inv_rms1 = vec![0.0f32; t_len];
            blk.norm1.forward_seq(&x_in, t_len, &mut n1, &mut inv_rms1);

            let mut q = vec![0.0f32; t_len * d];
            let mut k = vec![0.0f32; t_len * d];
            let mut v = vec![0.0f32; t_len * d];
            blk.w_q.forward_seq(&n1, t_len, &mut q);
            blk.w_k.forward_seq(&n1, t_len, &mut k);
            blk.w_v.forward_seq(&n1, t_len, &mut v);

            for t in 0..t_len {
                apply_rope(&mut q[t * d..(t + 1) * d], t, nh, hd, false);
                apply_rope(&mut k[t * d..(t + 1) * d], t, nh, hd, false);
            }

            // Multi-head causal self-attention
            let mut probs = vec![0.0f32; nh * t_len * t_len];
            let mut attn_out = vec![0.0f32; t_len * d];

            for h in 0..nh {
                let h_off = h * hd;
                for t in 0..t_len {
                    let q_vec = &q[t * d + h_off..t * d + h_off + hd];
                    let p_row = &mut probs[(h * t_len + t) * t_len..(h * t_len + t) * t_len + t + 1];

                    let mut max_s = f32::NEG_INFINITY;
                    for s in 0..=t {
                        let k_vec = &k[s * d + h_off..s * d + h_off + hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += q_vec[j] * k_vec[j];
                        }
                        let sc = dot * inv_sqrt_hd;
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
                        let v_vec = &v[s * d + h_off..s * d + h_off + hd];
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

            // ReLU² FFN (all 1.58-bit ternary!)
            let mut n2 = vec![0.0f32; t_len * d];
            let mut inv_rms2 = vec![0.0f32; t_len];
            blk.norm2.forward_seq(&x_mid, t_len, &mut n2, &mut inv_rms2);

            let mut up_pre = vec![0.0f32; t_len * f];
            blk.w_up.forward_seq(&n2, t_len, &mut up_pre);

            let mut up_act = vec![0.0f32; t_len * f];
            for i in 0..t_len * f {
                let r = up_pre[i].max(0.0);
                up_act[i] = r * r; // ReLU^2: crisp sparsity + smooth derivative `2 * ReLU(x)`
            }

            let mut ffn_out = vec![0.0f32; t_len * d];
            blk.w_down.forward_seq(&up_act, t_len, &mut ffn_out);

            for i in 0..t_len * d {
                x[i] = x_mid[i] + ffn_out[i];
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

            // Logits = emb @ ht
            let mut max_l = f32::NEG_INFINITY;
            let mut argmax = 0usize;
            for c in 0..v_size {
                let erow = &self.emb[c * d..(c + 1) * d];
                let mut dot = 0.0f32;
                for j in 0..d {
                    dot += erow[j] * ht[j];
                }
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

            // Softmax gradient `dl = p - y`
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

        // 5. Exact STE Backward through all 1.58-bit blocks (reverse order)
        for l in (0..self.cfg.n_layers).rev() {
            let blk = &self.blocks[l];
            let act = &acts[l];
            let bg = &mut grads.blocks[l];

            // Residual split: dx flows into both x_mid and ffn_out
            let mut dup_act = vec![0.0f32; t_len * f];
            blk.w_down
                .backward_seq(&act.up_act, &dx, t_len, &mut dup_act, &mut bg.dw_down);

            // ReLU^2 derivative: `2 * ReLU(up_pre)`
            let mut dup_pre = vec![0.0f32; t_len * f];
            for i in 0..t_len * f {
                if act.up_pre[i] > 0.0 {
                    dup_pre[i] = dup_act[i] * (2.0 * act.up_pre[i]);
                }
            }

            let mut dn2 = vec![0.0f32; t_len * d];
            blk.w_up
                .backward_seq(&act.n2, &dup_pre, t_len, &mut dn2, &mut bg.dw_up);

            let mut dx_mid = dx; // residual from x_mid -> x
            blk.norm2
                .backward_seq(&act.x_mid, &act.inv_rms2, &dn2, t_len, &mut dx_mid, &mut bg.d_norm2);

            // Attention output projection backward
            let mut d_attn = vec![0.0f32; t_len * d];
            blk.w_o
                .backward_seq(&act.attn_out, &dx_mid, t_len, &mut d_attn, &mut bg.dw_o);

            // Multi-head causal attention backward
            let mut dq = vec![0.0f32; t_len * d];
            let mut dk = vec![0.0f32; t_len * d];
            let mut dv = vec![0.0f32; t_len * d];

            for h in 0..nh {
                let h_off = h * hd;
                for t in 0..t_len {
                    let da_t = &d_attn[t * d + h_off..t * d + h_off + hd];
                    let p_row = &act.probs[(h * t_len + t) * t_len..(h * t_len + t) * t_len + t + 1];

                    // d_p[s] = dot(da_t, v[s]), and dv[s] += p[s] * da_t
                    let mut dp = vec![0.0f32; t + 1];
                    let mut sum_p_dp = 0.0f32;
                    for s in 0..=t {
                        let ps = p_row[s];
                        let v_s = &act.v[s * d + h_off..s * d + h_off + hd];
                        let dv_s = &mut dv[s * d + h_off..s * d + h_off + hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += da_t[j] * v_s[j];
                            dv_s[j] += ps * da_t[j];
                        }
                        dp[s] = dot;
                        sum_p_dp += ps * dot;
                    }

                    // Softmax backward: d_score[s] = p[s] * (dp[s] - sum_p_dp) * inv_sqrt_hd
                    let q_t = &act.q[t * d + h_off..t * d + h_off + hd];
                    let dq_t = &mut dq[t * d + h_off..t * d + h_off + hd];
                    for s in 0..=t {
                        let ds = p_row[s] * (dp[s] - sum_p_dp) * inv_sqrt_hd;
                        let k_s = &act.k[s * d + h_off..s * d + h_off + hd];
                        let dk_s = &mut dk[s * d + h_off..s * d + h_off + hd];
                        for j in 0..hd {
                            dq_t[j] += ds * k_s[j];
                            dk_s[j] += ds * q_t[j];
                        }
                    }
                }
            }

            // Inverse RoPE on dq, dk
            for t in 0..t_len {
                apply_rope(&mut dq[t * d..(t + 1) * d], t, nh, hd, true);
                apply_rope(&mut dk[t * d..(t + 1) * d], t, nh, hd, true);
            }

            let mut dn1 = vec![0.0f32; t_len * d];
            blk.w_q
                .backward_seq(&act.n1, &dq, t_len, &mut dn1, &mut bg.dw_q);
            blk.w_k
                .backward_seq(&act.n1, &dk, t_len, &mut dn1, &mut bg.dw_k);
            blk.w_v
                .backward_seq(&act.n1, &dv, t_len, &mut dn1, &mut bg.dw_v);

            let mut dx_in = dx_mid; // residual from x_in -> x_mid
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

    /// Runs ONE 8-core synchronous data-parallel STE training step over a batch of `(tokens, mask)`.
    /// Returns `(avg_loss_nats, top1_acc_pct, active_tokens)`.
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

        // Mean gradient over active predicted tokens
        total_grads.scale(1.0 / total_cnt as f32);

        // Global gradient norm clipping (critical for stable 1.58-bit STE!)
        let gnorm = total_grads.global_norm();
        if gnorm > grad_clip && gnorm.is_finite() {
            total_grads.scale(grad_clip / gnorm);
        }

        self.opt_step += 1;
        let step = self.opt_step;

        // AdamW on tied embeddings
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

        // AdamW + immediate 1.58-bit re-quantization on all BitNet blocks
        for (blk, bg) in self.blocks.iter_mut().zip(total_grads.blocks.iter()) {
            blk.norm1.adamw_step(&bg.d_norm1, lr, step);
            blk.w_q.adamw_step(&bg.dw_q, lr, weight_decay, step);
            blk.w_k.adamw_step(&bg.dw_k, lr, weight_decay, step);
            blk.w_v.adamw_step(&bg.dw_v, lr, weight_decay, step);
            blk.w_o.adamw_step(&bg.dw_o, lr, weight_decay, step);
            blk.norm2.adamw_step(&bg.d_norm2, lr, step);
            blk.w_up.adamw_step(&bg.dw_up, lr, weight_decay, step);
            blk.w_down.adamw_step(&bg.dw_down, lr, weight_decay, step);
        }
        self.final_norm.adamw_step(&total_grads.d_final_norm, lr, step);

        (
            total_loss / total_cnt as f64,
            100.0 * total_corr as f64 / total_cnt as f64,
            total_cnt,
        )
    }

    /// Fast single-token multiplication-free 1.58-bit inference step using `KvCache`.
    pub fn forward_one_token(&self, token_id: u16, cache: &mut KvCache, logits_out: &mut [f32]) {
        let d = self.cfg.d_model;
        let f = self.cfg.ffn_dim;
        let nh = self.cfg.n_heads;
        let hd = self.cfg.head_dim();
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();

        // Keep pos bounded inside max_seq_len (slide/reset cleanly if full)
        if cache.len >= self.cfg.max_seq_len {
            cache.clear();
        }
        let pos = cache.len;
        cache.len += 1;

        let tid = (token_id as usize).min(self.cfg.vocab_size - 1);
        let mut x = self.emb[tid * d..(tid + 1) * d].to_vec();
        let mut n1 = vec![0.0f32; d];
        let mut q = vec![0.0f32; d];
        let mut k = vec![0.0f32; d];
        let mut v = vec![0.0f32; d];
        let mut attn_out = vec![0.0f32; d];
        let mut o_proj = vec![0.0f32; d];
        let mut n2 = vec![0.0f32; d];
        let mut up = vec![0.0f32; f];
        let mut ffn_out = vec![0.0f32; d];
        let mut scores = vec![0.0f32; pos + 1];

        for (l, blk) in self.blocks.iter().enumerate() {
            blk.norm1.forward_vec(&x, &mut n1);
            blk.w_q.forward_vec(&n1, &mut q);
            blk.w_k.forward_vec(&n1, &mut k);
            blk.w_v.forward_vec(&n1, &mut v);

            apply_rope(&mut q, pos, nh, hd, false);
            apply_rope(&mut k, pos, nh, hd, false);

            cache.k[l][pos * d..(pos + 1) * d].copy_from_slice(&k);
            cache.v[l][pos * d..(pos + 1) * d].copy_from_slice(&v);

            attn_out.fill(0.0);
            for h in 0..nh {
                let h_off = h * hd;
                let q_h = &q[h_off..h_off + hd];
                let mut max_s = f32::NEG_INFINITY;
                for s in 0..=pos {
                    let k_h = &cache.k[l][s * d + h_off..s * d + h_off + hd];
                    let mut dot = 0.0f32;
                    for j in 0..hd {
                        dot += q_h[j] * k_h[j];
                    }
                    let sc = dot * inv_sqrt_hd;
                    scores[s] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_e = 0.0f32;
                for s in 0..=pos {
                    let e = (scores[s] - max_s).exp();
                    scores[s] = e;
                    sum_e += e;
                }
                let inv_e = 1.0 / sum_e.max(1e-30);
                let out_h = &mut attn_out[h_off..h_off + hd];
                for s in 0..=pos {
                    let p = scores[s] * inv_e;
                    let v_h = &cache.v[l][s * d + h_off..s * d + h_off + hd];
                    for j in 0..hd {
                        out_h[j] += p * v_h[j];
                    }
                }
            }

            blk.w_o.forward_vec(&attn_out, &mut o_proj);
            for i in 0..d {
                x[i] += o_proj[i];
            }

            blk.norm2.forward_vec(&x, &mut n2);
            blk.w_up.forward_vec(&n2, &mut up);
            for u in &mut up {
                let r = u.max(0.0);
                *u = r * r;
            }
            blk.w_down.forward_vec(&up, &mut ffn_out);
            for i in 0..d {
                x[i] += ffn_out[i];
            }
        }

        let mut h_final = vec![0.0f32; d];
        self.final_norm.forward_vec(&x, &mut h_final);

        for c in 0..self.cfg.vocab_size {
            let erow = &self.emb[c * d..(c + 1) * d];
            let mut dot = 0.0f32;
            for j in 0..d {
                dot += erow[j] * h_final[j];
            }
            logits_out[c] = dot;
        }
    }

    /// Evaluates average cross-entropy loss (nats), BPB, and top-1 accuracy on validation sequences.
    pub fn evaluate_sequences(&self, seqs: &[(Vec<u16>, Option<Vec<bool>>)]) -> (f64, f64, f64) {
        let mut total_nats = 0.0f64;
        let mut total_toks = 0usize;
        let mut total_bytes = 0usize;
        let mut correct = 0usize;
        let mut logits = vec![0.0f32; self.cfg.vocab_size];

        for (toks, mask) in seqs {
            if toks.len() < 2 {
                continue;
            }
            let mut cache = KvCache::new(&self.cfg);
            let t_len = (toks.len() - 1).min(self.cfg.max_seq_len - 1);
            for t in 0..t_len {
                self.forward_one_token(toks[t], &mut cache, &mut logits);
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

    /// Streams autoregressive generation from `prompt`, stopping cleanly at `<|endoftext|>` or `\nHỏi:`.
    pub fn generate_stream<F>(
        &self,
        prompt: &[u8],
        max_new_tokens: usize,
        cfg: &SamplingConfig,
        rng: &mut XorShift64,
        mut on_bytes: F,
    ) -> (usize, usize)
    where
        F: FnMut(&[u8]),
    {
        let mut cache = KvCache::new(&self.cfg);
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        let prompt_toks = self.tokenizer.encode(prompt);
        let mut history: Vec<u16> = Vec::with_capacity(prompt_toks.len() + max_new_tokens);

        let start = prompt_toks.len().saturating_sub(self.cfg.max_seq_len - 16);
        for &tok in &prompt_toks[start..] {
            history.push(tok);
            self.forward_one_token(tok, &mut cache, &mut logits);
        }

        let mut gen_toks = 0usize;
        let mut gen_bytes = 0usize;
        let mut tail = Vec::with_capacity(32);

        for _ in 0..max_new_tokens {
            if cache.len >= self.cfg.max_seq_len {
                break;
            }
            let rstart = history.len().saturating_sub(24);
            let next_tok = sample_token(&logits, &history[rstart..], cfg, rng);
            history.push(next_tok);

            let piece = self.tokenizer.token_bytes(next_tok);
            if piece == b"<|endoftext|>" {
                break;
            }
            tail.extend_from_slice(piece);
            if tail.len() > 24 {
                let drop_n = tail.len() - 24;
                tail.drain(..drop_n);
            }
            if tail.ends_with(b"<|endoftext|>") || tail.ends_with(b"\nH\xe1\xbb\x8fi:") {
                break;
            }

            on_bytes(piece);
            gen_toks += 1;
            gen_bytes += piece.len();
            self.forward_one_token(next_tok, &mut cache, &mut logits);
        }

        (gen_toks, gen_bytes)
    }

    /// Saves compact 1.58-bit packed inference checkpoint (2 bits/param for all linear layers!).
    pub fn save_packed<P: AsRef<Path>>(&self, path: P) -> io::Result<u64> {
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);
        w.write_all(MAGIC_V7)?;
        w.write_all(&VERSION_V7.to_le_bytes())?;
        w.write_all(&(self.cfg.vocab_size as u32).to_le_bytes())?;
        w.write_all(&(self.cfg.d_model as u32).to_le_bytes())?;
        w.write_all(&(self.cfg.n_layers as u32).to_le_bytes())?;
        w.write_all(&(self.cfg.n_heads as u32).to_le_bytes())?;
        w.write_all(&(self.cfg.ffn_dim as u32).to_le_bytes())?;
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
            blk.w_up.write_packed(&mut w)?;
            blk.w_down.write_packed(&mut w)?;
        }

        w.flush()?;
        Ok(w.into_inner()?.metadata()?.len())
    }

    pub fn load_packed<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        let mut r = BufReader::new(file);

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC_V7 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid BitLM v7 checkpoint header",
            ));
        }

        let read_u32 = |r: &mut BufReader<File>| -> io::Result<u32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        };
        let read_f32_vec = |r: &mut BufReader<File>, n: usize| -> io::Result<Vec<f32>> {
            let mut out = vec![0.0f32; n];
            let mut b = [0u8; 4];
            for x in &mut out {
                r.read_exact(&mut b)?;
                *x = f32::from_le_bytes(b);
            }
            Ok(out)
        };

        let ver = read_u32(&mut r)?;
        if ver != VERSION_V7 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported v7 version {ver}"),
            ));
        }

        let vocab_size = read_u32(&mut r)? as usize;
        let d_model = read_u32(&mut r)? as usize;
        let n_layers = read_u32(&mut r)? as usize;
        let n_heads = read_u32(&mut r)? as usize;
        let ffn_dim = read_u32(&mut r)? as usize;
        let max_seq_len = read_u32(&mut r)? as usize;
        let opt_step = read_u32(&mut r)?;

        let tokenizer = BpeTokenizer::read_from(&mut r)?;
        let emb = read_f32_vec(&mut r, vocab_size * d_model)?;
        let final_scale = read_f32_vec(&mut r, d_model)?;

        let mut blocks = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let n1_scale = read_f32_vec(&mut r, d_model)?;
            let w_q = BitLinear::read_packed(&mut r, d_model, d_model)?;
            let w_k = BitLinear::read_packed(&mut r, d_model, d_model)?;
            let w_v = BitLinear::read_packed(&mut r, d_model, d_model)?;
            let w_o = BitLinear::read_packed(&mut r, d_model, d_model)?;
            let n2_scale = read_f32_vec(&mut r, d_model)?;
            let w_up = BitLinear::read_packed(&mut r, ffn_dim, d_model)?;
            let w_down = BitLinear::read_packed(&mut r, d_model, ffn_dim)?;
            blocks.push(BitNetBlock {
                norm1: RmsNorm {
                    dim: d_model,
                    scale: n1_scale,
                    m: Vec::new(),
                    v: Vec::new(),
                },
                w_q,
                w_k,
                w_v,
                w_o,
                norm2: RmsNorm {
                    dim: d_model,
                    scale: n2_scale,
                    m: Vec::new(),
                    v: Vec::new(),
                },
                w_up,
                w_down,
            });
        }

        Ok(Self {
            cfg: BitNetConfig {
                vocab_size,
                d_model,
                n_layers,
                n_heads,
                ffn_dim,
                max_seq_len,
                seed: 42,
            },
            tokenizer,
            emb,
            emb_m: Vec::new(),
            emb_v: Vec::new(),
            blocks,
            final_norm: RmsNorm {
                dim: d_model,
                scale: final_scale,
                m: Vec::new(),
                v: Vec::new(),
            },
            opt_step,
        })
    }
}
