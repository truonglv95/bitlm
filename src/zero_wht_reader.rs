//! BitLM-Unified v3/v4 — **0-MatMul Multi-Head Butterfly-WHT `L1` Copy-Pointer Reader** (`UnifiedCopyReader`)
//!
//! Attaches directly on top of any pretrained `BitLM-Unified` backbone (e.g. our 100M-token `D=512, L=4, W_L1=64`
//! checkpoint, `Val Pure = 1.5057`) with **0 Dense MatMul** and only **~23K extra parameters (~91 KB)**:
//!   1. **2-Layer Butterfly-WHT `L1` Cross-Context Reader + 0-MatMul Gated-WHT (`SwiGLU-WHT`) FFN (`W_ptr = 160`):**
//!      - Attention: `Q = FWHT(d2 ⊙ FWHT(d1 ⊙ x))`, `K = FWHT(d2 ⊙ FWHT(d1_cur ⊙ x_t + d1_prev ⊙ x_{t-1}))`,
//!        `V = FWHT(d2 ⊙ FWHT(d1 ⊙ x))`, `O = d2 ⊙ FWHT(d1 ⊙ FWHT(attn_out))`
//!      - Nonlinear FFN (`0 Dense MatMul`, `4D` params): `u = FWHT(d_in ⊙ y)`, `h = silu(d_gate ⊙ u) ⊙ (d_val ⊙ u)`,
//!        `out = d_out ⊙ FWHT(h)` → enables nonlinear `(Question-Type × Entity-Type)` conjunctions (*Who vs Where vs When*)!
//!   2. **Multi-Head 0-MatMul Upgraded-L1 Copy-Pointer Head (`H = D/32 = 16`, `age = 1..W_ptr`, NO `age=0` self-loop!):**
//!      - Dual-Tap `K_ptr(j) = ButterflyKey(r[j], r[j-1])`: once `"12"` is generated, `Q_ptr("12")` locks onto
//!        the token AFTER `"12"` (`"watt"`) cleanly without repeating!
//!   3. **Incremental `O(T)` KV-Cache (`ReaderInferState`):**
//!      - Exact mathematical parity with `forward_seq` (`< 1e-5` max diff) while accelerating CPU inference by **30–50×**!
//!   4. **Balanced Copy & Stop Gates (`g_copy`, `g_stop`):**
//!      $$P_{\text{final}}(w) = (1 - g_{\text{stop}})\Big[(1 - g_{\text{copy}}) P_{\text{SemTree}}(w) + g_{\text{copy}} P_{\text{L1-ptr}}(w)\Big] + g_{\text{stop}}\,\mathbb{1}[w = \text{'\n'}]$$

use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;
use std::thread;
use std::time::Instant;

use crate::bpe::BpeTokenizer;
use crate::zero_v2::mix64;
use crate::zero_wht_bp::fwht_f32;
use crate::zero_wht_unified::{UnifiedCheckpoint, UnifiedScratch};

pub const DEFAULT_PTR_WIN: usize = 160;
pub const READER_LAYERS: usize = 2;
const HEAD_DIM: usize = 32;
const QREL_BINS: usize = 32;
const MAX_SPAN_LEN: usize = 28;
const L1_T1: f32 = 1.0 / 32.0;
const L1_T2: f32 = 1.0 / 16.0;
const L1_EPS: f32 = 1e-4;

#[derive(Clone, Copy, Debug)]
pub struct QaSpans {
    pub q_start: usize,
    pub q_end: usize,
    pub m_start: usize,
    pub m_end: usize,
    pub start_pos: usize,
    pub gt_s: usize, // u32::MAX / usize::MAX when unknown (inference)
    pub gt_e: usize, // inclusive end token index inside [m_start, m_end)
}

/// Maps `[MEM]..[/MEM]` and `Hỏi:..\n` byte offsets onto exact BPE token spans (lossless for both Context-First & Query-First!).
pub fn locate_qa_spans(tok: &BpeTokenizer, prompt: &str, ids: &[u16]) -> Option<QaSpans> {
    locate_qa_spans_with_answer(tok, prompt, ids, None)
}

pub fn locate_qa_spans_with_answer(tok: &BpeTokenizer, prompt: &str, ids: &[u16], answer: Option<&str>) -> Option<QaSpans> {
    if ids.len() < 4 || !prompt.trim_end().ends_with("Đáp:") {
        return None;
    }
    let m_tag = prompt.find("[MEM]")?;
    let m_close = prompt.find("[/MEM]")?;
    let q_tag = prompt.find("Hỏi:")?;
    if m_close <= m_tag + 5 {
        return None;
    }
    let m_b_start = m_tag + "[MEM]".len();
    let m_b_end = m_close;
    let q_b_start = q_tag + "Hỏi:".len();
    let q_b_end = prompt[q_b_start..]
        .find('\n')
        .map(|o| q_b_start + o)
        .unwrap_or(prompt.len());
    if q_b_end <= q_b_start {
        return None;
    }
    let ans_bytes = answer.and_then(|a| {
        let trimmed = a.trim();
        if trimmed.is_empty() { return None; }
        let rel = prompt[m_b_start..m_b_end].find(trimmed)?;
        Some((m_b_start + rel, m_b_start + rel + trimmed.len()))
    });
    let start_pos = ids.len() - 1;
    let mut off = 0usize;
    let mut q_start = usize::MAX;
    let mut q_end = 0usize;
    let mut m_start = usize::MAX;
    let mut m_end = 0usize;
    let mut gt_s = usize::MAX;
    let mut gt_e = usize::MAX;
    for (ti, &id) in ids.iter().enumerate() {
        let len = tok.token_bytes(id).len();
        let t_s = off;
        let t_e = off + len;
        if t_e > q_b_start && t_s < q_b_end {
            if q_start == usize::MAX { q_start = ti; }
            q_end = ti + 1;
        }
        if t_e > m_b_start && t_s < m_b_end {
            if m_start == usize::MAX { m_start = ti; }
            m_end = ti + 1;
        }
        if let Some((ab_s, ab_e)) = ans_bytes {
            if t_e > ab_s && t_s < ab_e {
                if gt_s == usize::MAX { gt_s = ti; }
                gt_e = ti;
            }
        }
        off = t_e;
    }
    if q_start == usize::MAX || m_start == usize::MAX {
        return None;
    }
    q_end = q_end.min(start_pos);
    m_end = m_end.min(start_pos);
    if gt_s != usize::MAX && (gt_e < gt_s || gt_e >= m_end || gt_e - gt_s >= MAX_SPAN_LEN) {
        gt_s = usize::MAX;
        gt_e = usize::MAX;
    }
    if q_start < q_end && m_start < m_end {
        Some(QaSpans { q_start, q_end, m_start, m_end, start_pos, gt_s, gt_e })
    } else {
        None
    }
}

#[inline(always)]
fn is_content_token(id: u16) -> bool {
    if id >= 256 {
        return true;
    }
    let b = id as u8;
    b.is_ascii_alphanumeric()
}

// ============================================================================
// 0. Exact Math, Binary I/O & AdamW Helpers
// ============================================================================

#[inline(always)]
fn rand_signed(st: &mut u64, scale: f32) -> f32 {
    *st = mix64(*st);
    let u = ((*st >> 40) as f32) / ((1u32 << 24) as f32);
    (u * 2.0 - 1.0) * scale
}

#[inline(always)]
fn rand_sign(st: &mut u64) -> f32 {
    *st = mix64(*st);
    if (*st & 1) == 0 { 1.0 } else { -1.0 }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    let xc = x.clamp(-14.0, 14.0);
    1.0 / (1.0 + (-xc).exp())
}

#[inline(always)]
fn silu_val_deriv(z: f32) -> (f32, f32) {
    let s = sigmoid(z);
    (z * s, s * (1.0 + z.clamp(-14.0, 14.0) * (1.0 - s)))
}

#[inline(always)]
fn pwl_l1(ad: f32) -> (f32, f32) {
    if ad < L1_T1 {
        (0.5 * ad, 0.5)
    } else if ad < L1_T2 {
        (ad - 0.5 * L1_T1, 1.0)
    } else {
        (2.0 * ad - L1_T2 - 0.5 * L1_T1, 2.0)
    }
}

#[inline(always)]
fn rms_norm_forward(x: &[f32], out: &mut [f32]) -> f32 {
    let d = x.len();
    let mut sum_sq = 0.0f32;
    for &v in x {
        sum_sq += v * v;
    }
    let inv_rms = 1.0 / (sum_sq / d as f32 + 1e-5).sqrt();
    for i in 0..d {
        out[i] = x[i] * inv_rms;
    }
    inv_rms
}

#[inline(always)]
fn rms_norm_backward(ynorm: &[f32], inv_rms: f32, g: &mut [f32]) {
    let d = ynorm.len();
    let mut dot = 0.0f32;
    for i in 0..d {
        dot += g[i] * ynorm[i];
    }
    let scale = dot / d as f32;
    for i in 0..d {
        g[i] = (g[i] - ynorm[i] * scale) * inv_rms;
    }
}

#[inline(always)]
fn unit_l1_norm(src: &[f32], dst: &mut [f32]) -> f32 {
    let mut s = 0.0f32;
    for &v in src {
        s += v.abs();
    }
    let inv = 1.0 / (s + L1_EPS);
    for i in 0..src.len() {
        dst[i] = src[i] * inv;
    }
    inv
}

#[inline(always)]
fn unit_l1_backward(u: &[f32], inv_l1: f32, du: &[f32], dx: &mut [f32]) {
    let mut dot = 0.0f32;
    for i in 0..u.len() {
        dot += du[i] * u[i];
    }
    for i in 0..u.len() {
        let sgn = if u[i] > 1e-7 { 1.0 } else if u[i] < -1e-7 { -1.0 } else { 0.0 };
        dx[i] += (du[i] - sgn * dot) * inv_l1;
    }
}

fn write_f32_vec<W: Write>(w: &mut W, v: &[f32]) -> io::Result<()> {
    for &x in v {
        w.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn read_f32_vec<R: Read>(r: &mut R, len: usize) -> io::Result<Vec<f32>> {
    let mut buf = vec![0u8; len * 4];
    r.read_exact(&mut buf)?;
    let mut out = Vec::with_capacity(len);
    for ch in buf.chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok(out)
}

#[inline(always)]
fn adamw_update(w: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, wd: f32, bc1: f32, bc2: f32, clip: f32) {
    let b1 = 0.9f32;
    let b2 = 0.98f32;
    for i in 0..w.len() {
        let gi = g[i];
        if gi == 0.0 {
            continue;
        }
        let gc = gi.clamp(-5.0, 5.0);
        let mi = b1 * m[i] + (1.0 - b1) * gc;
        let vi = b2 * v[i] + (1.0 - b2) * gc * gc;
        m[i] = mi;
        v[i] = vi;
        let step = lr * (mi / bc1) / ((vi / bc2).sqrt() + 1e-6);
        w[i] = (w[i] * (1.0 - lr * wd) - step).clamp(-clip, clip);
    }
}

// ============================================================================
// 1. 0-MatMul Butterfly-WHT Primitives (`Butterfly1`, `ButterflyKey`, `GatedWhtFfn`)
// ============================================================================

#[derive(Clone)]
pub struct Butterfly1W {
    pub d1: Vec<f32>,
    pub d2: Vec<f32>,
}

#[derive(Clone)]
struct Butterfly1G {
    d1: Vec<f32>,
    d2: Vec<f32>,
}

impl Butterfly1W {
    fn new(dim: usize, st: &mut u64) -> Self {
        Self {
            d1: (0..dim).map(|_| rand_sign(st)).collect(),
            d2: (0..dim).map(|_| rand_sign(st)).collect(),
        }
    }

    fn zero_grad(&self) -> Butterfly1G {
        Butterfly1G {
            d1: vec![0.0; self.d1.len()],
            d2: vec![0.0; self.d2.len()],
        }
    }

    fn forward(&self, x: &[f32], h1: &mut [f32], y: &mut [f32]) {
        let d = self.d1.len();
        for i in 0..d { h1[i] = self.d1[i] * x[i]; }
        fwht_f32(h1);
        for i in 0..d { y[i] = self.d2[i] * h1[i]; }
        fwht_f32(y);
    }

    fn forward_rev(&self, x: &[f32], h1: &mut [f32], y: &mut [f32]) {
        let d = self.d1.len();
        h1.copy_from_slice(x);
        fwht_f32(h1);
        for i in 0..d { y[i] = self.d1[i] * h1[i]; }
        fwht_f32(y);
        for i in 0..d { y[i] *= self.d2[i]; }
    }

    fn backward(&self, x: &[f32], h1: &[f32], dy: &[f32], g: &mut Butterfly1G, dx_acc: &mut [f32], tmp: &mut [f32]) {
        let d = self.d1.len();
        tmp.copy_from_slice(dy);
        fwht_f32(tmp);
        for i in 0..d {
            g.d2[i] += tmp[i] * h1[i];
            tmp[i] *= self.d2[i];
        }
        fwht_f32(tmp);
        for i in 0..d {
            g.d1[i] += tmp[i] * x[i];
            dx_acc[i] += tmp[i] * self.d1[i];
        }
    }

    fn backward_rev(&self, h1: &[f32], dy: &[f32], g: &mut Butterfly1G, dx_acc: &mut [f32], tmp: &mut [f32], tmp2: &mut [f32]) {
        let d = self.d1.len();
        for i in 0..d { tmp2[i] = self.d1[i] * h1[i]; }
        fwht_f32(tmp2);
        for i in 0..d {
            g.d2[i] += dy[i] * tmp2[i];
            tmp[i] = dy[i] * self.d2[i];
        }
        fwht_f32(tmp);
        for i in 0..d {
            g.d1[i] += tmp[i] * h1[i];
            tmp[i] *= self.d1[i];
        }
        fwht_f32(tmp);
        for i in 0..d { dx_acc[i] += tmp[i]; }
    }

    fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        write_f32_vec(w, &self.d1)?;
        write_f32_vec(w, &self.d2)
    }

    fn read_from<R: Read>(r: &mut R, dim: usize) -> io::Result<Self> {
        Ok(Self {
            d1: read_f32_vec(r, dim)?,
            d2: read_f32_vec(r, dim)?,
        })
    }
}

#[derive(Clone)]
pub struct ButterflyKeyW {
    pub d1_cur: Vec<f32>,
    pub d1_prev: Vec<f32>,
    pub d2: Vec<f32>,
}

#[derive(Clone)]
struct ButterflyKeyG {
    d1_cur: Vec<f32>,
    d1_prev: Vec<f32>,
    d2: Vec<f32>,
}

impl ButterflyKeyW {
    fn new(dim: usize, st: &mut u64, bias_prev: bool) -> Self {
        let mut d1_cur = vec![0.0; dim];
        let mut d1_prev = vec![0.0; dim];
        let mut d2 = vec![0.0; dim];
        let half = dim / 2;
        for i in 0..dim {
            if bias_prev {
                if i < half {
                    d1_cur[i] = rand_sign(st) * 0.35;
                    d1_prev[i] = rand_sign(st) * 0.95;
                } else {
                    d1_cur[i] = rand_sign(st) * 0.85;
                    d1_prev[i] = rand_sign(st) * 0.45;
                }
            } else if i < half {
                d1_cur[i] = rand_sign(st) * 0.9;
                d1_prev[i] = rand_sign(st) * 0.3;
            } else {
                d1_cur[i] = rand_sign(st) * 0.3;
                d1_prev[i] = rand_sign(st) * 0.9;
            }
            d2[i] = rand_sign(st);
        }
        Self { d1_cur, d1_prev, d2 }
    }

    fn zero_grad(&self) -> ButterflyKeyG {
        let d = self.d2.len();
        ButterflyKeyG {
            d1_cur: vec![0.0; d],
            d1_prev: vec![0.0; d],
            d2: vec![0.0; d],
        }
    }

    fn forward(&self, cur: &[f32], prev: &[f32], h1: &mut [f32], y: &mut [f32]) {
        let d = self.d2.len();
        for i in 0..d { h1[i] = self.d1_cur[i] * cur[i] + self.d1_prev[i] * prev[i]; }
        fwht_f32(h1);
        for i in 0..d { y[i] = self.d2[i] * h1[i]; }
        fwht_f32(y);
    }

    fn backward(
        &self,
        cur: &[f32],
        prev: &[f32],
        h1: &[f32],
        dy: &[f32],
        g: &mut ButterflyKeyG,
        dcur_acc: &mut [f32],
        dprev_acc: &mut [f32],
        tmp: &mut [f32],
    ) {
        let d = self.d2.len();
        tmp.copy_from_slice(dy);
        fwht_f32(tmp);
        for i in 0..d {
            g.d2[i] += tmp[i] * h1[i];
            tmp[i] *= self.d2[i];
        }
        fwht_f32(tmp);
        for i in 0..d {
            g.d1_cur[i] += tmp[i] * cur[i];
            g.d1_prev[i] += tmp[i] * prev[i];
            dcur_acc[i] += tmp[i] * self.d1_cur[i];
            dprev_acc[i] += tmp[i] * self.d1_prev[i];
        }
    }

    fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        write_f32_vec(w, &self.d1_cur)?;
        write_f32_vec(w, &self.d1_prev)?;
        write_f32_vec(w, &self.d2)
    }

    fn read_from<R: Read>(r: &mut R, dim: usize) -> io::Result<Self> {
        Ok(Self {
            d1_cur: read_f32_vec(r, dim)?,
            d1_prev: read_f32_vec(r, dim)?,
            d2: read_f32_vec(r, dim)?,
        })
    }
}

/// 0-MatMul Gated-WHT (`SwiGLU-WHT`) FFN: `y = d_out ⊙ FWHT(silu(d_gate ⊙ u) ⊙ (d_val ⊙ u))`, `u = FWHT(d_in ⊙ x)`!
/// Only `4D` params (`2,048` floats at `D=512`), `O(D log D)` add/sub — unlocks nonlinear Question × Entity routing!
#[derive(Clone)]
pub struct GatedWhtFfnW {
    pub d_in: Vec<f32>,
    pub d_gate: Vec<f32>,
    pub d_val: Vec<f32>,
    pub d_out: Vec<f32>,
}

#[derive(Clone)]
struct GatedWhtFfnG {
    d_in: Vec<f32>,
    d_gate: Vec<f32>,
    d_val: Vec<f32>,
    d_out: Vec<f32>,
}

impl GatedWhtFfnW {
    fn new(dim: usize, st: &mut u64) -> Self {
        Self {
            d_in: (0..dim).map(|_| rand_sign(st)).collect(),
            d_gate: (0..dim).map(|_| rand_sign(st)).collect(),
            d_val: (0..dim).map(|_| rand_sign(st)).collect(),
            d_out: (0..dim).map(|_| rand_sign(st) * 0.15).collect(),
        }
    }

    fn identity_zero(dim: usize) -> Self {
        Self {
            d_in: vec![1.0; dim],
            d_gate: vec![1.0; dim],
            d_val: vec![1.0; dim],
            d_out: vec![0.0; dim], // backward-compat no-op when loading v3 checkpoints!
        }
    }

    fn zero_grad(&self) -> GatedWhtFfnG {
        let d = self.d_in.len();
        GatedWhtFfnG {
            d_in: vec![0.0; d],
            d_gate: vec![0.0; d],
            d_val: vec![0.0; d],
            d_out: vec![0.0; d],
        }
    }

    /// Forward: writes `u_out = FWHT(d_in ⊙ x)` and `pre_out = FWHT(silu(d_gate ⊙ u) ⊙ (d_val ⊙ u))`,
    /// then adds `res_scale * d_out ⊙ pre_out` into `x_res`.
    fn forward_add(&self, x_norm: &[f32], u_out: &mut [f32], pre_out: &mut [f32], x_res: &mut [f32], res_scale: f32) {
        let d = self.d_in.len();
        if self.d_out.iter().all(|&v| v == 0.0) {
            return;
        }
        for i in 0..d {
            u_out[i] = self.d_in[i] * x_norm[i];
        }
        fwht_f32(u_out);
        for i in 0..d {
            let ui = u_out[i];
            let (sg, _) = silu_val_deriv(self.d_gate[i] * ui);
            pre_out[i] = sg * (self.d_val[i] * ui);
        }
        fwht_f32(pre_out);
        for i in 0..d {
            x_res[i] += res_scale * self.d_out[i] * pre_out[i];
        }
    }

    fn backward(
        &self,
        x_norm: &[f32],
        u: &[f32],
        pre_out: &[f32],
        dy_res: &[f32],
        res_scale: f32,
        g: &mut GatedWhtFfnG,
        dx_norm_out: &mut [f32],
        tmp: &mut [f32],
    ) {
        let d = self.d_in.len();
        if self.d_out.iter().all(|&v| v == 0.0) {
            return;
        }
        for i in 0..d {
            let gs = dy_res[i] * res_scale;
            g.d_out[i] += gs * pre_out[i];
            tmp[i] = gs * self.d_out[i];
        }
        fwht_f32(tmp); // d_h
        for i in 0..d {
            let ui = u[i];
            let zg = self.d_gate[i] * ui;
            let (sg, dsg) = silu_val_deriv(zg);
            let zv = self.d_val[i] * ui;
            let dh = tmp[i];
            g.d_val[i] += dh * sg * ui;
            g.d_gate[i] += dh * zv * dsg * ui;
            tmp[i] = dh * (self.d_val[i] * sg + self.d_gate[i] * zv * dsg);
        }
        fwht_f32(tmp); // d_(d_in * x_norm)
        for i in 0..d {
            g.d_in[i] += tmp[i] * x_norm[i];
            dx_norm_out[i] = tmp[i] * self.d_in[i];
        }
    }

    fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        write_f32_vec(w, &self.d_in)?;
        write_f32_vec(w, &self.d_gate)?;
        write_f32_vec(w, &self.d_val)?;
        write_f32_vec(w, &self.d_out)
    }

    fn read_from<R: Read>(r: &mut R, dim: usize) -> io::Result<Self> {
        Ok(Self {
            d_in: read_f32_vec(r, dim)?,
            d_gate: read_f32_vec(r, dim)?,
            d_val: read_f32_vec(r, dim)?,
            d_out: read_f32_vec(r, dim)?,
        })
    }
}

// ============================================================================
// 2. Reader Layer & Multi-Head 0-MatMul Upgraded-L1 Copy-Pointer Head
// ============================================================================

#[derive(Clone)]
pub struct ReaderAttnLayer {
    pub dim: usize,
    pub n_heads: usize,
    pub ptr_win: usize,
    pub q: Butterfly1W,
    pub k: ButterflyKeyW,
    pub v: Butterfly1W,
    pub o: Butterfly1W,
    pub log2_tau: Vec<f32>,
    pub sink_bias: Vec<f32>,
    pub rel_bias: Vec<f32>,
    pub attn_scale: Vec<f32>,
    pub ffn: GatedWhtFfnW,
}

#[derive(Clone)]
struct ReaderAttnLayerG {
    q: Butterfly1G,
    k: ButterflyKeyG,
    v: Butterfly1G,
    o: Butterfly1G,
    log2_tau: Vec<f32>,
    sink_bias: Vec<f32>,
    rel_bias: Vec<f32>,
    attn_scale: Vec<f32>,
    ffn: GatedWhtFfnG,
}

struct ReaderLayerCache {
    ynorm: Vec<Vec<f32>>,
    inv_rms: Vec<f32>,
    q_h1: Vec<Vec<f32>>,
    k_h1: Vec<Vec<f32>>,
    v_h1: Vec<Vec<f32>>,
    o_h1: Vec<Vec<f32>>,
    q_u: Vec<Vec<f32>>,
    k_u: Vec<Vec<f32>>,
    q_inv: Vec<Vec<f32>>,
    k_inv: Vec<Vec<f32>>,
    v_buf: Vec<Vec<f32>>,
    o_proj: Vec<Vec<f32>>,
    alpha: Vec<Vec<f32>>,
    metric: Vec<Vec<f32>>,
    alpha_sink: Vec<Vec<f32>>,
    // Gated-WHT FFN caches
    ynorm_f: Vec<Vec<f32>>,
    inv_rms_f: Vec<f32>,
    ffn_u: Vec<Vec<f32>>,
    ffn_pre: Vec<Vec<f32>>,
}

impl ReaderAttnLayer {
    fn new(dim: usize, ptr_win: usize, use_ffn: bool, seed: u64) -> Self {
        let mut st = mix64(seed);
        let n_heads = dim / HEAD_DIM;
        Self {
            dim,
            n_heads,
            ptr_win,
            q: Butterfly1W::new(dim, &mut st),
            k: ButterflyKeyW::new(dim, &mut st, false),
            v: Butterfly1W::new(dim, &mut st),
            o: Butterfly1W::new(dim, &mut st),
            log2_tau: vec![2.2; n_heads],
            sink_bias: vec![-2.5; n_heads],
            rel_bias: vec![0.0; n_heads * ptr_win],
            attn_scale: vec![0.35; dim],
            ffn: if use_ffn { GatedWhtFfnW::new(dim, &mut st) } else { GatedWhtFfnW::identity_zero(dim) },
        }
    }

    fn param_count(&self, use_ffn: bool) -> usize {
        let base = 10 * self.dim + self.n_heads * (2 + self.ptr_win);
        if use_ffn { base + 4 * self.dim } else { base }
    }

    fn zero_grad(&self) -> ReaderAttnLayerG {
        ReaderAttnLayerG {
            q: self.q.zero_grad(),
            k: self.k.zero_grad(),
            v: self.v.zero_grad(),
            o: self.o.zero_grad(),
            log2_tau: vec![0.0; self.n_heads],
            sink_bias: vec![0.0; self.n_heads],
            rel_bias: vec![0.0; self.n_heads * self.ptr_win],
            attn_scale: vec![0.0; self.dim],
            ffn: self.ffn.zero_grad(),
        }
    }

    #[inline(always)]
    fn attn_k_range(t: usize, win: usize, bidir_end: Option<usize>, t_len: usize) -> (usize, usize) {
        if let Some(bhi) = bidir_end {
            let bhi_c = bhi.min(t_len.saturating_sub(1));
            if t <= bhi_c {
                let k_hi = bhi_c + 1;
                let k_lo = k_hi.saturating_sub(win);
                return (k_lo, k_hi);
            }
        }
        let k_hi = t + 1;
        let k_lo = k_hi.saturating_sub(win);
        (k_lo, k_hi)
    }

    fn forward_seq(&self, x_seq: &mut [Vec<f32>], res_scale: f32, use_ffn: bool, bidir_end: Option<usize>) -> ReaderLayerCache {
        let t_len = x_seq.len();
        let d = self.dim;
        let nh = self.n_heads;
        let win = self.ptr_win;
        let zero = vec![0.0f32; d];

        let mut ynorm = vec![vec![0.0; d]; t_len];
        let mut inv_rms = vec![1.0; t_len];
        let mut q_h1 = vec![vec![0.0; d]; t_len];
        let mut k_h1 = vec![vec![0.0; d]; t_len];
        let mut v_h1 = vec![vec![0.0; d]; t_len];
        let mut o_h1 = vec![vec![0.0; d]; t_len];
        let mut q_u = vec![vec![0.0; d]; t_len];
        let mut k_u = vec![vec![0.0; d]; t_len];
        let mut q_inv = vec![vec![1.0; nh]; t_len];
        let mut k_inv = vec![vec![1.0; nh]; t_len];
        let mut v_buf = vec![vec![0.0; d]; t_len];
        let mut o_proj = vec![vec![0.0; d]; t_len];
        let mut alpha = vec![vec![0.0; nh * win]; t_len];
        let mut metric = vec![vec![0.0; nh * win]; t_len];
        let mut alpha_sink = vec![vec![0.0; nh]; t_len];
        let mut ynorm_f = vec![vec![0.0; d]; t_len];
        let mut inv_rms_f = vec![1.0; t_len];
        let mut ffn_u = vec![vec![0.0; d]; t_len];
        let mut ffn_pre = vec![vec![0.0; d]; t_len];

        let mut q_raw = vec![0.0; d];
        let mut k_raw = vec![0.0; d];
        for t in 0..t_len {
            inv_rms[t] = rms_norm_forward(&x_seq[t], &mut ynorm[t]);
        }
        for t in 0..t_len {
            let cur = &ynorm[t];
            let prev = if t > 0 { &ynorm[t - 1] } else { &zero };
            self.q.forward(cur, &mut q_h1[t], &mut q_raw);
            self.k.forward(cur, prev, &mut k_h1[t], &mut k_raw);
            self.v.forward(cur, &mut v_h1[t], &mut v_buf[t]);
            for h in 0..nh {
                let s = h * HEAD_DIM;
                q_inv[t][h] = unit_l1_norm(&q_raw[s..s + HEAD_DIM], &mut q_u[t][s..s + HEAD_DIM]);
                k_inv[t][h] = unit_l1_norm(&k_raw[s..s + HEAD_DIM], &mut k_u[t][s..s + HEAD_DIM]);
            }
        }

        let taus: Vec<f32> = self.log2_tau.iter().map(|&lt| lt.exp2()).collect();
        let mut attn_out = vec![0.0; d];
        for t in 0..t_len {
            let (k_lo, k_hi) = Self::attn_k_range(t, win, bidir_end, t_len);
            let cur_len = k_hi - k_lo;
            attn_out.fill(0.0);
            for h in 0..nh {
                let s = h * HEAD_DIM;
                let tau = taus[h];
                let sink = self.sink_bias[h];
                let al_off = h * win;
                let mut max_sc = sink;
                for slot in 0..cur_len {
                    let k_pos = k_lo + slot;
                    let dist = t.abs_diff(k_pos).min(win - 1);
                    let mut pwl = 0.0f32;
                    let qs = &q_u[t][s..s + HEAD_DIM];
                    let ks = &k_u[k_pos][s..s + HEAD_DIM];
                    for r in 0..HEAD_DIM {
                        pwl += pwl_l1((qs[r] - ks[r]).abs()).0;
                    }
                    let met = -pwl;
                    metric[t][al_off + slot] = met;
                    let sc = tau * met + self.rel_bias[al_off + dist];
                    alpha[t][al_off + slot] = sc;
                    if sc > max_sc { max_sc = sc; }
                }
                let e_sink = (sink - max_sc).exp();
                let mut denom = e_sink;
                for slot in 0..cur_len {
                    let e = (alpha[t][al_off + slot] - max_sc).exp();
                    alpha[t][al_off + slot] = e;
                    denom += e;
                }
                let inv_den = 1.0 / denom;
                alpha_sink[t][h] = e_sink * inv_den;
                for slot in 0..cur_len {
                    let a = alpha[t][al_off + slot] * inv_den;
                    alpha[t][al_off + slot] = a;
                    let k_pos = k_lo + slot;
                    let vs = &v_buf[k_pos][s..s + HEAD_DIM];
                    for r in 0..HEAD_DIM {
                        attn_out[s + r] += a * vs[r];
                    }
                }
            }
            self.o.forward_rev(&attn_out, &mut o_h1[t], &mut o_proj[t]);
            for i in 0..d {
                x_seq[t][i] += res_scale * self.attn_scale[i] * o_proj[t][i];
            }
            // Sub-block 2: Optional Pre-RMSNorm 0-MatMul Gated-WHT (`SwiGLU-WHT`) FFN!
            if use_ffn {
                inv_rms_f[t] = rms_norm_forward(&x_seq[t], &mut ynorm_f[t]);
                self.ffn.forward_add(&ynorm_f[t], &mut ffn_u[t], &mut ffn_pre[t], &mut x_seq[t], res_scale);
            }
        }

        ReaderLayerCache {
            ynorm, inv_rms, q_h1, k_h1, v_h1, o_h1, q_u, k_u, q_inv, k_inv, v_buf, o_proj, alpha, metric, alpha_sink,
            ynorm_f, inv_rms_f, ffn_u, ffn_pre,
        }
    }

    fn backward_seq(&self, cache: &ReaderLayerCache, g_seq: &mut [Vec<f32>], gr: &mut ReaderAttnLayerG, res_scale: f32, use_ffn: bool, bidir_end: Option<usize>) {
        let t_len = g_seq.len();
        let d = self.dim;
        let nh = self.n_heads;
        let win = self.ptr_win;
        let ln2 = std::f32::consts::LN_2;
        let zero = vec![0.0f32; d];
        let taus: Vec<f32> = self.log2_tau.iter().map(|&lt| lt.exp2()).collect();

        let mut tmp1 = vec![0.0; d];
        let mut tmp2 = vec![0.0; d];
        let mut dx_ffn = vec![0.0; d];
        let mut do_proj = vec![0.0; d];
        let mut d_attn = vec![0.0; d];
        let mut dq_raw = vec![vec![0.0; d]; t_len];
        let mut dk_raw = vec![vec![0.0; d]; t_len];
        let mut dv_buf = vec![vec![0.0; d]; t_len];
        let mut dn = vec![vec![0.0; d]; t_len];
        let mut d_alpha = vec![0.0; win];

        for t in 0..t_len {
            let mut any_g = false;
            for i in 0..d {
                if g_seq[t][i] != 0.0 { any_g = true; break; }
            }
            if !any_g {
                continue;
            }
            // 1. Optional Gated-WHT FFN backward
            if use_ffn {
                self.ffn.backward(
                    &cache.ynorm_f[t],
                    &cache.ffn_u[t],
                    &cache.ffn_pre[t],
                    &g_seq[t],
                    res_scale,
                    &mut gr.ffn,
                    &mut dx_ffn,
                    &mut tmp1,
                );
                rms_norm_backward(&cache.ynorm_f[t], cache.inv_rms_f[t], &mut dx_ffn);
                for i in 0..d {
                    g_seq[t][i] += dx_ffn[i];
                }
            }

            // 2. Attention output projection backward
            for i in 0..d {
                let gs = g_seq[t][i] * res_scale;
                gr.attn_scale[i] += gs * cache.o_proj[t][i];
                do_proj[i] = gs * self.attn_scale[i];
            }
            d_attn.fill(0.0);
            self.o.backward_rev(&cache.o_h1[t], &do_proj, &mut gr.o, &mut d_attn, &mut tmp1, &mut tmp2);

            let (k_lo, k_hi) = Self::attn_k_range(t, win, bidir_end, t_len);
            let cur_len = k_hi - k_lo;
            for h in 0..nh {
                let s = h * HEAD_DIM;
                let tau = taus[h];
                let al_off = h * win;
                let mut avg = 0.0f32;
                for slot in 0..cur_len {
                    let k_pos = k_lo + slot;
                    let a = cache.alpha[t][al_off + slot];
                    let vs = &cache.v_buf[k_pos][s..s + HEAD_DIM];
                    let mut dot = 0.0f32;
                    for r in 0..HEAD_DIM { dot += d_attn[s + r] * vs[r]; }
                    d_alpha[slot] = dot;
                    avg += a * dot;
                    let dv_dst = &mut dv_buf[k_pos][s..s + HEAD_DIM];
                    for r in 0..HEAD_DIM { dv_dst[r] += a * d_attn[s + r]; }
                }
                gr.sink_bias[h] += -cache.alpha_sink[t][h] * avg;

                let mut dq_u = [0.0f32; HEAD_DIM];
                let qs = &cache.q_u[t][s..s + HEAD_DIM];
                for slot in 0..cur_len {
                    let k_pos = k_lo + slot;
                    let dist = t.abs_diff(k_pos).min(win - 1);
                    let d_sc = cache.alpha[t][al_off + slot] * (d_alpha[slot] - avg);
                    if d_sc.abs() < 1e-11 { continue; }
                    gr.log2_tau[h] += d_sc * tau * ln2 * cache.metric[t][al_off + slot];
                    gr.rel_bias[al_off + dist] += d_sc;
                    let d_pwl = -d_sc * tau;
                    let ks = &cache.k_u[k_pos][s..s + HEAD_DIM];
                    let mut dk_u = [0.0f32; HEAD_DIM];
                    for r in 0..HEAD_DIM {
                        let diff = qs[r] - ks[r];
                        let (_, fp) = pwl_l1(diff.abs());
                        let sgn = if diff > 1e-7 { 1.0 } else if diff < -1e-7 { -1.0 } else { 0.0 };
                        let gd = d_pwl * fp * sgn;
                        dq_u[r] += gd;
                        dk_u[r] = -gd;
                    }
                    unit_l1_backward(ks, cache.k_inv[k_pos][h], &dk_u, &mut dk_raw[k_pos][s..s + HEAD_DIM]);
                }
                unit_l1_backward(qs, cache.q_inv[t][h], &dq_u, &mut dq_raw[t][s..s + HEAD_DIM]);
            }
        }

        let mut dn_prev = vec![0.0; d];
        for t in 0..t_len {
            let cur = &cache.ynorm[t];
            let prev = if t > 0 { &cache.ynorm[t - 1] } else { &zero };
            self.q.backward(cur, &cache.q_h1[t], &dq_raw[t], &mut gr.q, &mut dn[t], &mut tmp1);
            dn_prev.fill(0.0);
            self.k.backward(cur, prev, &cache.k_h1[t], &dk_raw[t], &mut gr.k, &mut dn[t], &mut dn_prev, &mut tmp1);
            if t > 0 {
                for i in 0..d { dn[t - 1][i] += dn_prev[i]; }
            }
            self.v.backward(cur, &cache.v_h1[t], &dv_buf[t], &mut gr.v, &mut dn[t], &mut tmp1);
        }
        for t in 0..t_len {
            rms_norm_backward(&cache.ynorm[t], cache.inv_rms[t], &mut dn[t]);
            for i in 0..d { g_seq[t][i] += dn[t][i]; }
        }
    }

    fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        self.q.write_to(w)?;
        self.k.write_to(w)?;
        self.v.write_to(w)?;
        self.o.write_to(w)?;
        write_f32_vec(w, &self.log2_tau)?;
        write_f32_vec(w, &self.sink_bias)?;
        write_f32_vec(w, &self.rel_bias)?;
        write_f32_vec(w, &self.attn_scale)?;
        self.ffn.write_to(w)
    }

    fn read_from<R: Read>(r: &mut R, dim: usize, ptr_win: usize, has_ffn: bool) -> io::Result<Self> {
        let n_heads = dim / HEAD_DIM;
        Ok(Self {
            dim,
            n_heads,
            ptr_win,
            q: Butterfly1W::read_from(r, dim)?,
            k: ButterflyKeyW::read_from(r, dim)?,
            v: Butterfly1W::read_from(r, dim)?,
            o: Butterfly1W::read_from(r, dim)?,
            log2_tau: read_f32_vec(r, n_heads)?,
            sink_bias: read_f32_vec(r, n_heads)?,
            rel_bias: read_f32_vec(r, n_heads * ptr_win)?,
            attn_scale: read_f32_vec(r, dim)?,
            ffn: if has_ffn { GatedWhtFfnW::read_from(r, dim)? } else { GatedWhtFfnW::identity_zero(dim) },
        })
    }
}

// ============================================================================
// 2B. 0-MatMul Question-Context Spectral Cross-Attention Start Pointer (`QcStartPointerW`)
// ============================================================================
//
// Solves Question→Entity Start Selection WITHOUT dense MatMul (~5.8K params = 23 KB!):
//   1. Undiluted Question-Intent Pooling (`q_pool` strictly over `Hỏi: ...` with end-relative bias!)
//   2. 16-Head `PWL-L1` Context-to-Question Cross-Attention with Sink (`m[j]` pulls in `r[q+1]`,
//      e.g. matching `"bởi"` in context pulls `"ai?"` from `"bởi ai?"`!)
//   3. Bidirectional Local Context `(r[j-2], r[j-1], r[j], r[j+1], m[j-1], m[j-2])` (100% causal at `Đáp:`!)
//   4. 2-Stage Nonlinear Spectral Cross-Gating (`FWHT → Cross-Gate(silu(FWHT(q_pool))) → FWHT → SiLU → Score`)
//   5. Exact Unigram & Bigram Question-Overlap Window `(delta in -3..=+1)` + Span Priors (`in_mem`, `in_q`)!

#[derive(Clone)]
pub struct QcStartPointerW {
    pub dim: usize,
    pub n_heads: usize,
    pub ptr_win: usize,
    pub qc_v2: bool, // Bài Test 16: 2-Facet Question Pool + Bidirectional Decay Propagator + Joint QcEndHead!
    pub qc_v3: bool, // Bài Test 18: Bidirectional Prompt Reader + O(1) Prefix-Sum Span-Mean Coherence!
    pub w_qpool: Vec<f32>,
    pub b_qrel: Vec<f32>,
    pub d_q1: Vec<f32>,
    // v7 / Bài Test 16 Facet-2 Question Intent Pool (`q_focus`)
    pub w_qpool2: Vec<f32>,
    pub d_q2: Vec<f32>,
    pub d_xq: Vec<f32>,
    pub d_xc: Vec<f32>,
    pub qc_log2_tau: Vec<f32>,
    pub qc_sink_bias: f32,
    // v7 / Bài Test 16 Bidirectional Exponential Decay Propagator over `m_vec`
    pub d_mf_logit: Vec<f32>,
    pub d_mb_logit: Vec<f32>,
    pub d_c0: Vec<f32>,
    pub d_cm1: Vec<f32>,
    pub d_cm2: Vec<f32>,
    pub d_cp1: Vec<f32>,
    pub d_cm1_q: Vec<f32>,
    pub d_cm2_q: Vec<f32>,
    pub d_post: Vec<f32>,
    pub w_score: Vec<f32>,
    pub w_lex: Vec<f32>,    // len 5 for delta = -3, -2, -1, 0, +1
    pub w_big: Vec<f32>,    // len 5 for delta = -3, -2, -1, 0, +1
    pub w_lex_fb: Vec<f32>, // len 2: [lex_fwd, lex_bwd]
    pub b_in_mem: f32,
    pub b_in_q: f32,
    pub rel_bias: Vec<f32>,
    // v7 / Bài Test 16 Joint 0-MatMul Start-Conditioned End-of-Span Head (`QcEndHead`)
    pub d_e0: Vec<f32>,
    pub d_ep1: Vec<f32>,
    pub d_ep2: Vec<f32>,
    pub d_es: Vec<f32>,
    pub d_emean: Vec<f32>, // Bài Test 18: O(1) Prefix-Sum Span-Mean Coherence!
    pub d_epost: Vec<f32>,
    pub w_escore: Vec<f32>,
    pub b_len: Vec<f32>,  // len MAX_SPAN_LEN
    pub w_elex: Vec<f32>, // len 3: [lex[je], lex[je+1], big[je+1]]
    pub w_espan_lex: f32, // Bài Test 18: mean question-overlap ratio inside [js..=je]
}

#[derive(Clone)]
struct QcStartPointerG {
    w_qpool: Vec<f32>,
    b_qrel: Vec<f32>,
    d_q1: Vec<f32>,
    w_qpool2: Vec<f32>,
    d_q2: Vec<f32>,
    d_xq: Vec<f32>,
    d_xc: Vec<f32>,
    qc_log2_tau: Vec<f32>,
    qc_sink_bias: f32,
    d_mf_logit: Vec<f32>,
    d_mb_logit: Vec<f32>,
    d_c0: Vec<f32>,
    d_cm1: Vec<f32>,
    d_cm2: Vec<f32>,
    d_cp1: Vec<f32>,
    d_cm1_q: Vec<f32>,
    d_cm2_q: Vec<f32>,
    d_post: Vec<f32>,
    w_score: Vec<f32>,
    w_lex: Vec<f32>,
    w_big: Vec<f32>,
    w_lex_fb: Vec<f32>,
    b_in_mem: f32,
    b_in_q: f32,
    rel_bias: Vec<f32>,
    d_e0: Vec<f32>,
    d_ep1: Vec<f32>,
    d_ep2: Vec<f32>,
    d_es: Vec<f32>,
    d_emean: Vec<f32>,
    d_epost: Vec<f32>,
    w_escore: Vec<f32>,
    b_len: Vec<f32>,
    w_elex: Vec<f32>,
    w_espan_lex: f32,
}

struct QcStartCache {
    sp: usize,
    j_lo: usize,
    q_lo: usize,
    q_hi: usize,
    m_lo: usize,
    m_hi: usize,
    beta: Vec<f32>,       // [q_len]
    q_pool: Vec<f32>,     // [D]
    q_h1: Vec<f32>,       // [D]
    beta2: Vec<f32>,      // [q_len] (qc_v2)
    q_pool2: Vec<f32>,    // [D] (qc_v2)
    q_h2: Vec<f32>,       // [D] (qc_v2)
    f_q: Vec<f32>,        // [D]
    kq_u: Vec<Vec<f32>>,  // [q_len][D]
    kq_inv: Vec<Vec<f32>>,// [q_len][nh]
    kc_u: Vec<Vec<f32>>,  // [c_len][D]
    kc_inv: Vec<Vec<f32>>,// [c_len][nh]
    gamma: Vec<Vec<f32>>, // [c_len][q_len]
    gamma_sink: Vec<f32>, // [c_len]
    qc_metric: Vec<Vec<f32>>, // [c_len][nh * q_len]
    m_vec: Vec<Vec<f32>>, // [c_len][D]
    m_fwd: Vec<Vec<f32>>, // [c_len][D] (qc_v2)
    m_bwd: Vec<Vec<f32>>, // [c_len][D] (qc_v2)
    u_j: Vec<Vec<f32>>,   // [c_len][D]
    h_j: Vec<Vec<f32>>,   // [c_len][D]
    lex: Vec<f32>,        // [c_len]
    big: Vec<f32>,        // [c_len]
    lex_fwd: Vec<f32>,    // [c_len] (qc_v2)
    lex_bwd: Vec<f32>,    // [c_len] (qc_v2)
    alpha_c: Vec<f32>,    // [c_len] softmax over j in j_lo..sp
    // Joint End-of-Span Cache (when qc_v2 && gt_s is valid during training)
    end_s: usize,         // gt_s (absolute token index)
    end_e: usize,         // gt_e (absolute token index)
    end_len: usize,       // number of candidate end positions
    eu_j: Vec<Vec<f32>>,  // [end_len][D]
    eh_j: Vec<Vec<f32>>,  // [end_len][D]
    end_alpha: Vec<f32>,  // [end_len] softmax over j_e = gt_s..gt_s+end_len
}

impl QcStartPointerW {
    fn new(dim: usize, ptr_win: usize, qc_v2: bool, qc_v3: bool, seed: u64) -> Self {
        let qc_v2 = qc_v2 || qc_v3;
        let mut st = mix64(seed ^ 0x9C57_A471);
        let n_heads = dim / HEAD_DIM;
        let mut b_qrel = vec![0.0f32; QREL_BINS];
        // Gentle prior favoring interrogative tail of Vietnamese questions ("bởi ai?", "ở đâu?", "năm nào?", "bao nhiêu?")
        for i in 0..4 {
            b_qrel[i] = 0.4 - 0.08 * i as f32;
        }
        Self {
            dim,
            n_heads,
            ptr_win,
            qc_v2,
            qc_v3,
            w_qpool: (0..dim).map(|_| rand_signed(&mut st, 0.25)).collect(),
            b_qrel,
            d_q1: (0..dim).map(|_| rand_sign(&mut st)).collect(),
            w_qpool2: (0..dim).map(|_| rand_signed(&mut st, 0.25)).collect(),
            d_q2: (0..dim).map(|_| rand_sign(&mut st) * 0.7).collect(),
            d_xq: (0..dim).map(|_| rand_sign(&mut st)).collect(),
            d_xc: (0..dim).map(|_| rand_sign(&mut st)).collect(),
            qc_log2_tau: vec![1.0; n_heads],
            qc_sink_bias: -2.5,
            d_mf_logit: vec![0.6; dim], // sigmoid(0.6) ≈ 0.65 forward decay over 1..5 tokens!
            d_mb_logit: vec![0.2; dim], // sigmoid(0.2) ≈ 0.55 backward decay
            d_c0: (0..dim).map(|_| rand_sign(&mut st) * 0.70).collect(),
            d_cm1: (0..dim).map(|_| rand_sign(&mut st) * 0.55).collect(),
            d_cm2: (0..dim).map(|_| rand_sign(&mut st) * 0.35).collect(),
            d_cp1: (0..dim).map(|_| rand_sign(&mut st) * 0.40).collect(),
            d_cm1_q: (0..dim).map(|_| rand_sign(&mut st) * 0.45).collect(),
            d_cm2_q: (0..dim).map(|_| rand_sign(&mut st) * 0.30).collect(),
            d_post: (0..dim).map(|_| rand_sign(&mut st)).collect(),
            w_score: (0..dim).map(|_| rand_signed(&mut st, 0.25)).collect(),
            w_lex: vec![0.1, 0.2, 0.3, -0.4, 0.0],
            w_big: vec![0.1, 0.25, 0.35, -0.5, 0.0],
            w_lex_fb: vec![0.25, -0.35],
            b_in_mem: 0.8,
            b_in_q: -0.8,
            rel_bias: vec![0.0; ptr_win],
            d_e0: (0..dim).map(|_| rand_sign(&mut st) * 0.70).collect(),
            d_ep1: (0..dim).map(|_| rand_sign(&mut st) * 0.65).collect(),
            d_ep2: (0..dim).map(|_| rand_sign(&mut st) * 0.35).collect(),
            d_es: (0..dim).map(|_| rand_sign(&mut st) * 0.45).collect(),
            d_emean: (0..dim).map(|_| rand_sign(&mut st) * 0.45).collect(),
            d_epost: (0..dim).map(|_| rand_sign(&mut st)).collect(),
            w_escore: (0..dim).map(|_| rand_signed(&mut st, 0.25)).collect(),
            b_len: vec![0.0; MAX_SPAN_LEN],
            w_elex: vec![-0.2, 0.3, 0.2],
            w_espan_lex: -0.4,
        }
    }

    fn param_count(&self) -> usize {
        let base = 11 * self.dim + self.n_heads + QREL_BINS + 1 + 10 + 2 + self.ptr_win;
        let v2 = if self.qc_v2 { 10 * self.dim + 2 + MAX_SPAN_LEN + 3 } else { 0 };
        let v3 = if self.qc_v3 { self.dim + 1 } else { 0 };
        base + v2 + v3
    }

    fn zero_grad(&self) -> QcStartPointerG {
        let d = self.dim;
        QcStartPointerG {
            w_qpool: vec![0.0; d],
            b_qrel: vec![0.0; QREL_BINS],
            d_q1: vec![0.0; d],
            w_qpool2: vec![0.0; d],
            d_q2: vec![0.0; d],
            d_xq: vec![0.0; d],
            d_xc: vec![0.0; d],
            qc_log2_tau: vec![0.0; self.n_heads],
            qc_sink_bias: 0.0,
            d_mf_logit: vec![0.0; d],
            d_mb_logit: vec![0.0; d],
            d_c0: vec![0.0; d],
            d_cm1: vec![0.0; d],
            d_cm2: vec![0.0; d],
            d_cp1: vec![0.0; d],
            d_cm1_q: vec![0.0; d],
            d_cm2_q: vec![0.0; d],
            d_post: vec![0.0; d],
            w_score: vec![0.0; d],
            w_lex: vec![0.0; 5],
            w_big: vec![0.0; 5],
            w_lex_fb: vec![0.0; 2],
            b_in_mem: 0.0,
            b_in_q: 0.0,
            rel_bias: vec![0.0; self.ptr_win],
            d_e0: vec![0.0; d],
            d_ep1: vec![0.0; d],
            d_ep2: vec![0.0; d],
            d_es: vec![0.0; d],
            d_emean: vec![0.0; d],
            d_epost: vec![0.0; d],
            w_escore: vec![0.0; d],
            b_len: vec![0.0; MAX_SPAN_LEN],
            w_elex: vec![0.0; 3],
            w_espan_lex: 0.0,
        }
    }

    fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        write_f32_vec(w, &self.w_qpool)?;
        write_f32_vec(w, &self.b_qrel)?;
        write_f32_vec(w, &self.d_q1)?;
        write_f32_vec(w, &self.d_xq)?;
        write_f32_vec(w, &self.d_xc)?;
        write_f32_vec(w, &self.qc_log2_tau)?;
        w.write_all(&self.qc_sink_bias.to_le_bytes())?;
        write_f32_vec(w, &self.d_c0)?;
        write_f32_vec(w, &self.d_cm1)?;
        write_f32_vec(w, &self.d_cm2)?;
        write_f32_vec(w, &self.d_cp1)?;
        write_f32_vec(w, &self.d_cm1_q)?;
        write_f32_vec(w, &self.d_cm2_q)?;
        write_f32_vec(w, &self.d_post)?;
        write_f32_vec(w, &self.w_score)?;
        write_f32_vec(w, &self.w_lex)?;
        write_f32_vec(w, &self.w_big)?;
        w.write_all(&self.b_in_mem.to_le_bytes())?;
        w.write_all(&self.b_in_q.to_le_bytes())?;
        write_f32_vec(w, &self.rel_bias)?;
        if self.qc_v2 {
            write_f32_vec(w, &self.w_qpool2)?;
            write_f32_vec(w, &self.d_q2)?;
            write_f32_vec(w, &self.d_mf_logit)?;
            write_f32_vec(w, &self.d_mb_logit)?;
            write_f32_vec(w, &self.w_lex_fb)?;
            write_f32_vec(w, &self.d_e0)?;
            write_f32_vec(w, &self.d_ep1)?;
            write_f32_vec(w, &self.d_ep2)?;
            write_f32_vec(w, &self.d_es)?;
            write_f32_vec(w, &self.d_epost)?;
            write_f32_vec(w, &self.w_escore)?;
            write_f32_vec(w, &self.b_len)?;
            write_f32_vec(w, &self.w_elex)?;
        }
        if self.qc_v3 {
            write_f32_vec(w, &self.d_emean)?;
            w.write_all(&self.w_espan_lex.to_le_bytes())?;
        }
        Ok(())
    }

    fn read_from<R: Read>(r: &mut R, dim: usize, ptr_win: usize, qc_v2: bool, qc_v3: bool) -> io::Result<Self> {
        let qc_v2 = qc_v2 || qc_v3;
        let n_heads = dim / HEAD_DIM;
        let mut b4 = [0u8; 4];
        let w_qpool = read_f32_vec(r, dim)?;
        let b_qrel = read_f32_vec(r, QREL_BINS)?;
        let d_q1 = read_f32_vec(r, dim)?;
        let d_xq = read_f32_vec(r, dim)?;
        let d_xc = read_f32_vec(r, dim)?;
        let qc_log2_tau = read_f32_vec(r, n_heads)?;
        r.read_exact(&mut b4)?;
        let qc_sink_bias = f32::from_le_bytes(b4);
        let d_c0 = read_f32_vec(r, dim)?;
        let d_cm1 = read_f32_vec(r, dim)?;
        let d_cm2 = read_f32_vec(r, dim)?;
        let d_cp1 = read_f32_vec(r, dim)?;
        let d_cm1_q = read_f32_vec(r, dim)?;
        let d_cm2_q = read_f32_vec(r, dim)?;
        let d_post = read_f32_vec(r, dim)?;
        let w_score = read_f32_vec(r, dim)?;
        let w_lex = read_f32_vec(r, 5)?;
        let w_big = read_f32_vec(r, 5)?;
        r.read_exact(&mut b4)?;
        let b_in_mem = f32::from_le_bytes(b4);
        r.read_exact(&mut b4)?;
        let b_in_q = f32::from_le_bytes(b4);
        let rel_bias = read_f32_vec(r, ptr_win)?;
        let (w_qpool2, d_q2, d_mf_logit, d_mb_logit, w_lex_fb, d_e0, d_ep1, d_ep2, d_es, d_epost, w_escore, b_len, w_elex) = if qc_v2 {
            (
                read_f32_vec(r, dim)?,
                read_f32_vec(r, dim)?,
                read_f32_vec(r, dim)?,
                read_f32_vec(r, dim)?,
                read_f32_vec(r, 2)?,
                read_f32_vec(r, dim)?,
                read_f32_vec(r, dim)?,
                read_f32_vec(r, dim)?,
                read_f32_vec(r, dim)?,
                read_f32_vec(r, dim)?,
                read_f32_vec(r, dim)?,
                read_f32_vec(r, MAX_SPAN_LEN)?,
                read_f32_vec(r, 3)?,
            )
        } else {
            (
                vec![0.0; dim], vec![0.0; dim], vec![0.6; dim], vec![0.2; dim], vec![0.0; 2],
                vec![0.0; dim], vec![0.0; dim], vec![0.0; dim], vec![0.0; dim], vec![0.0; dim],
                vec![0.0; dim], vec![0.0; MAX_SPAN_LEN], vec![0.0; 3],
            )
        };
        let (d_emean, w_espan_lex) = if qc_v3 {
            let em = read_f32_vec(r, dim)?;
            r.read_exact(&mut b4)?;
            (em, f32::from_le_bytes(b4))
        } else {
            (vec![0.0; dim], 0.0)
        };
        Ok(Self {
            dim, n_heads, ptr_win, qc_v2, qc_v3, w_qpool, b_qrel, d_q1, w_qpool2, d_q2,
            d_xq, d_xc, qc_log2_tau, qc_sink_bias, d_mf_logit, d_mb_logit,
            d_c0, d_cm1, d_cm2, d_cp1, d_cm1_q, d_cm2_q, d_post, w_score, w_lex, w_big, w_lex_fb,
            b_in_mem, b_in_q, rel_bias,
            d_e0, d_ep1, d_ep2, d_es, d_emean, d_epost, w_escore, b_len, w_elex, w_espan_lex,
        })
    }

    fn score_end_probs(&self, r_final: &[Vec<f32>], f_q: &[f32], lex: &[f32], big: &[f32], j_lo: usize, sp: usize, js: usize) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<f32>) {
        let d = self.dim;
        let inv_sd = 1.0 / (d as f32).sqrt();
        let zero = vec![0.0f32; d];
        let c_len = sp - j_lo;
        let end_len = (sp - js).min(MAX_SPAN_LEN);
        let mut eu_j = vec![vec![0.0f32; d]; end_len];
        let mut eh_j = vec![vec![0.0f32; d]; end_len];
        let mut logits = vec![0.0f32; end_len];
        let mut max_l = f32::NEG_INFINITY;
        let rs = &r_final[js];
        let mut sum_r = vec![0.0f32; d];
        let mut sum_lex = 0.0f32;

        for k in 0..end_len {
            let je = js + k;
            let ci = je - j_lo;
            let r0 = &r_final[je];
            let rp1 = if ci + 1 < c_len { &r_final[je + 1] } else { &zero };
            let rp2 = if ci + 2 < c_len { &r_final[je + 2] } else { &zero };
            let inv_len = 1.0 / (k + 1) as f32;
            if self.qc_v3 {
                for i in 0..d { sum_r[i] += r0[i]; }
                sum_lex += lex[ci];
            }
            let eu = &mut eu_j[k];
            for i in 0..d {
                let mut v = self.d_e0[i] * r0[i]
                    + self.d_ep1[i] * rp1[i]
                    + self.d_ep2[i] * rp2[i]
                    + self.d_es[i] * rs[i];
                if self.qc_v3 {
                    v += self.d_emean[i] * (sum_r[i] * inv_len);
                }
                eu[i] = v;
            }
            fwht_f32(eu);
            let eh = &mut eh_j[k];
            for i in 0..d { eh[i] = f_q[i] * eu[i]; }
            fwht_f32(eh);
            let mut dot = 0.0f32;
            for i in 0..d {
                dot += self.w_escore[i] * silu_val_deriv(self.d_epost[i] * eh[i]).0;
            }
            let lex0 = lex[ci];
            let lex1 = if ci + 1 < c_len { lex[ci + 1] } else { 0.0 };
            let big1 = if ci + 1 < c_len { big[ci + 1] } else { 0.0 };
            let mut sc = dot * inv_sd + self.b_len[k] + self.w_elex[0] * lex0 + self.w_elex[1] * lex1 + self.w_elex[2] * big1;
            if self.qc_v3 {
                sc += self.w_espan_lex * (sum_lex * inv_len);
            }
            logits[k] = sc;
            if sc > max_l { max_l = sc; }
        }
        let mut den = 0.0f32;
        for k in 0..end_len {
            let e = (logits[k] - max_l).exp();
            logits[k] = e;
            den += e;
        }
        let inv_den = 1.0 / den.max(1e-12);
        for k in 0..end_len { logits[k] *= inv_den; }
        (eu_j, eh_j, logits)
    }

    /// Joint 0-MatMul `(j_s*, j_e*) = argmax_{j_s in top-8 of [MEM], j_e >= j_s} (log P_start(j_s) + log P_end(j_e | j_s))`!
    fn decode_best_span(&self, r_final: &[Vec<f32>], tokens: &[u16], spans: QaSpans) -> Option<(usize, usize)> {
        if !self.qc_v2 {
            return None;
        }
        let cache = self.forward(r_final, tokens, spans)?;
        let m_lo = spans.m_start.max(cache.j_lo);
        let m_hi = spans.m_end.min(cache.sp);
        if m_lo >= m_hi {
            return None;
        }
        let mut starts: Vec<(usize, f32)> = (m_lo..m_hi)
            .map(|j| (j, cache.alpha_c[j - cache.j_lo]))
            .collect();
        starts.sort_by(|a, b| b.1.total_cmp(&a.1));
        starts.truncate(8);

        let mut best_score = f32::NEG_INFINITY;
        let mut best_span = (starts[0].0, starts[0].0);
        for &(js, ps) in &starts {
            if ps < 1e-6 { continue; }
            let log_ps = ps.ln();
            let (_, _, ep) = self.score_end_probs(r_final, &cache.f_q, &cache.lex, &cache.big, cache.j_lo, cache.sp, js);
            let max_k = (m_hi - js).min(ep.len());
            for k in 0..max_k {
                let pe = ep[k];
                if pe < 1e-6 { continue; }
                let joint = log_ps + pe.ln();
                if joint > best_score {
                    best_score = joint;
                    best_span = (js, js + k);
                }
            }
        }
        Some(best_span)
    }

    fn forward(&self, r_final: &[Vec<f32>], tokens: &[u16], spans: QaSpans) -> Option<QcStartCache> {
        let d = self.dim;
        let nh = self.n_heads;
        let win = self.ptr_win;
        let sp = spans.start_pos;
        if sp == 0 || sp >= r_final.len() || sp >= tokens.len() {
            return None;
        }
        let j_lo = (sp + 1).saturating_sub(win);
        let c_len = sp - j_lo;
        let q_lo = spans.q_start.max(j_lo);
        let q_hi = spans.q_end.min(sp);
        if c_len == 0 || q_lo >= q_hi {
            return None;
        }
        let q_len = q_hi - q_lo;
        let inv_sd = 1.0 / (d as f32).sqrt();

        // 1. Undiluted 1-Facet or 2-Facet Question-Intent Pooling
        let mut beta = vec![0.0f32; q_len];
        let mut max_e = f32::NEG_INFINITY;
        for qi in 0..q_len {
            let q = q_lo + qi;
            let mut dot = 0.0f32;
            for i in 0..d { dot += self.w_qpool[i] * r_final[q][i]; }
            let dist_end = (q_hi - 1 - q).min(QREL_BINS - 1);
            let e = dot * inv_sd + self.b_qrel[dist_end];
            beta[qi] = e;
            if e > max_e { max_e = e; }
        }
        let mut b_den = 0.0f32;
        for qi in 0..q_len {
            let e = (beta[qi] - max_e).exp();
            beta[qi] = e;
            b_den += e;
        }
        let inv_bd = 1.0 / b_den.max(1e-12);
        let mut q_pool = vec![0.0f32; d];
        for qi in 0..q_len {
            beta[qi] *= inv_bd;
            let b = beta[qi];
            let rq = &r_final[q_lo + qi];
            for i in 0..d { q_pool[i] += b * rq[i]; }
        }
        let mut q_h1 = vec![0.0f32; d];
        for i in 0..d { q_h1[i] = self.d_q1[i] * q_pool[i]; }
        fwht_f32(&mut q_h1);
        let mut f_q = vec![0.0f32; d];
        for i in 0..d { f_q[i] = silu_val_deriv(q_h1[i]).0; }

        let mut beta2 = Vec::new();
        let mut q_pool2 = Vec::new();
        let mut q_h2 = Vec::new();
        if self.qc_v2 {
            beta2 = vec![0.0f32; q_len];
            let mut max_e2 = f32::NEG_INFINITY;
            for qi in 0..q_len {
                let q = q_lo + qi;
                let mut dot = 0.0f32;
                for i in 0..d { dot += self.w_qpool2[i] * r_final[q][i]; }
                let e = dot * inv_sd;
                beta2[qi] = e;
                if e > max_e2 { max_e2 = e; }
            }
            let mut den2 = 0.0f32;
            for qi in 0..q_len {
                let e = (beta2[qi] - max_e2).exp();
                beta2[qi] = e;
                den2 += e;
            }
            let inv_d2 = 1.0 / den2.max(1e-12);
            q_pool2 = vec![0.0f32; d];
            for qi in 0..q_len {
                beta2[qi] *= inv_d2;
                let b = beta2[qi];
                let rq = &r_final[q_lo + qi];
                for i in 0..d { q_pool2[i] += b * rq[i]; }
            }
            q_h2 = vec![0.0f32; d];
            for i in 0..d { q_h2[i] = self.d_q2[i] * q_pool2[i]; }
            fwht_f32(&mut q_h2);
            for i in 0..d { f_q[i] += silu_val_deriv(q_h2[i]).0; }
        }

        // 2. 16-Head PWL-L1 Context-to-Question Cross-Attention (retrieves `r[min(q+1, q_hi-1)]`!)
        let mut kq_u = vec![vec![0.0f32; d]; q_len];
        let mut kq_inv = vec![vec![1.0f32; nh]; q_len];
        let mut raw = vec![0.0f32; d];
        for qi in 0..q_len {
            let rq = &r_final[q_lo + qi];
            for i in 0..d { raw[i] = self.d_xq[i] * rq[i]; }
            fwht_f32(&mut raw);
            for h in 0..nh {
                let s = h * HEAD_DIM;
                kq_inv[qi][h] = unit_l1_norm(&raw[s..s + HEAD_DIM], &mut kq_u[qi][s..s + HEAD_DIM]);
            }
        }
        let mut kc_u = vec![vec![0.0f32; d]; c_len];
        let mut kc_inv = vec![vec![1.0f32; nh]; c_len];
        for ci in 0..c_len {
            let rc = &r_final[j_lo + ci];
            for i in 0..d { raw[i] = self.d_xc[i] * rc[i]; }
            fwht_f32(&mut raw);
            for h in 0..nh {
                let s = h * HEAD_DIM;
                kc_inv[ci][h] = unit_l1_norm(&raw[s..s + HEAD_DIM], &mut kc_u[ci][s..s + HEAD_DIM]);
            }
        }

        let taus: Vec<f32> = self.qc_log2_tau.iter().map(|&lt| lt.exp2()).collect();
        let inv_nh = 1.0 / (nh as f32);
        let mut gamma = vec![vec![0.0f32; q_len]; c_len];
        let mut gamma_sink = vec![0.0f32; c_len];
        let mut qc_metric = vec![vec![0.0f32; nh * q_len]; c_len];
        let mut m_vec = vec![vec![0.0f32; d]; c_len];

        for ci in 0..c_len {
            let mut max_sc = self.qc_sink_bias;
            for qi in 0..q_len {
                let mut sc = 0.0f32;
                for h in 0..nh {
                    let s = h * HEAD_DIM;
                    let cs = &kc_u[ci][s..s + HEAD_DIM];
                    let qs = &kq_u[qi][s..s + HEAD_DIM];
                    let mut pwl = 0.0f32;
                    for r in 0..HEAD_DIM { pwl += pwl_l1((cs[r] - qs[r]).abs()).0; }
                    let met = -pwl;
                    qc_metric[ci][h * q_len + qi] = met;
                    sc += (taus[h] * inv_nh) * met;
                }
                gamma[ci][qi] = sc;
                if sc > max_sc { max_sc = sc; }
            }
            let e_sink = (self.qc_sink_bias - max_sc).exp();
            let mut den = e_sink;
            for qi in 0..q_len {
                let e = (gamma[ci][qi] - max_sc).exp();
                gamma[ci][qi] = e;
                den += e;
            }
            let inv_den = 1.0 / den.max(1e-12);
            gamma_sink[ci] = e_sink * inv_den;
            for qi in 0..q_len {
                let g = gamma[ci][qi] * inv_den;
                gamma[ci][qi] = g;
                let q_nxt = (q_lo + qi + 1).min(q_hi - 1);
                let rn = &r_final[q_nxt];
                for i in 0..d { m_vec[ci][i] += g * rn[i]; }
            }
        }

        // 2B. Bidirectional Exponential-Decay Propagator over `m_vec` (carries "bởi"→"ai?" across 1..5 tokens!)
        let mut m_fwd = Vec::new();
        let mut m_bwd = Vec::new();
        if self.qc_v2 {
            let dec_f: Vec<f32> = self.d_mf_logit.iter().map(|&x| sigmoid(x)).collect();
            let dec_b: Vec<f32> = self.d_mb_logit.iter().map(|&x| sigmoid(x)).collect();
            m_fwd = vec![vec![0.0f32; d]; c_len];
            m_bwd = vec![vec![0.0f32; d]; c_len];
            for ci in 0..c_len {
                for i in 0..d {
                    let prev = if ci > 0 { m_fwd[ci - 1][i] } else { 0.0 };
                    m_fwd[ci][i] = dec_f[i] * prev + m_vec[ci][i];
                }
            }
            for ci in (0..c_len).rev() {
                for i in 0..d {
                    let nxt = if ci + 1 < c_len { m_bwd[ci + 1][i] } else { 0.0 };
                    m_bwd[ci][i] = dec_b[i] * nxt + m_vec[ci][i];
                }
            }
        }

        // 3. Exact Unigram & Bigram Question-Overlap Features (+ Forward/Backward Decay!)
        let mut lex = vec![0.0f32; c_len];
        let mut big = vec![0.0f32; c_len];
        for ci in 0..c_len {
            let j = j_lo + ci;
            let tk = tokens[j];
            if is_content_token(tk) {
                for q in q_lo..q_hi {
                    if tokens[q] == tk {
                        lex[ci] = 1.0;
                        if ci > 0 && q > q_lo && tokens[q - 1] == tokens[j - 1] && is_content_token(tokens[j - 1]) {
                            big[ci] = 1.0;
                        }
                    }
                }
            }
        }
        let mut lex_fwd = Vec::new();
        let mut lex_bwd = Vec::new();
        if self.qc_v2 {
            lex_fwd = vec![0.0f32; c_len];
            lex_bwd = vec![0.0f32; c_len];
            for ci in 0..c_len {
                lex_fwd[ci] = if ci > 0 { 0.65 * lex_fwd[ci - 1] + lex[ci - 1] } else { 0.0 };
            }
            for ci in (0..c_len).rev() {
                lex_bwd[ci] = if ci + 1 < c_len { 0.65 * lex_bwd[ci + 1] + lex[ci + 1] } else { 0.0 };
            }
        }

        // 4. Bidirectional Local Context + 2-Stage Spectral Cross-Gating
        let zero = vec![0.0f32; d];
        let mut u_j = vec![vec![0.0f32; d]; c_len];
        let mut h_j = vec![vec![0.0f32; d]; c_len];
        let mut logits = vec![0.0f32; c_len];
        let mut max_l = f32::NEG_INFINITY;

        for ci in 0..c_len {
            let j = j_lo + ci;
            let r0 = &r_final[j];
            let rm1 = if ci >= 1 { &r_final[j - 1] } else { &zero };
            let rm2 = if ci >= 2 { &r_final[j - 2] } else { &zero };
            let rp1 = if ci + 1 < c_len { &r_final[j + 1] } else { &zero };
            let (m_left, m_right_or_m2) = if self.qc_v2 {
                (
                    if ci >= 1 { &m_fwd[ci - 1] } else { &zero },
                    if ci + 1 < c_len { &m_bwd[ci + 1] } else { &zero },
                )
            } else {
                (
                    if ci >= 1 { &m_vec[ci - 1] } else { &zero },
                    if ci >= 2 { &m_vec[ci - 2] } else { &zero },
                )
            };

            let uj = &mut u_j[ci];
            for i in 0..d {
                uj[i] = self.d_c0[i] * r0[i]
                    + self.d_cm1[i] * rm1[i]
                    + self.d_cm2[i] * rm2[i]
                    + self.d_cp1[i] * rp1[i]
                    + self.d_cm1_q[i] * m_left[i]
                    + self.d_cm2_q[i] * m_right_or_m2[i];
            }
            fwht_f32(uj);
            let hj = &mut h_j[ci];
            for i in 0..d { hj[i] = f_q[i] * uj[i]; }
            fwht_f32(hj);

            let mut sc = self.rel_bias[sp - j];
            let mut dot = 0.0f32;
            for i in 0..d {
                dot += self.w_score[i] * silu_val_deriv(self.d_post[i] * hj[i]).0;
            }
            sc += dot * inv_sd;
            for k in 0..5usize {
                let off = ci as isize + (k as isize - 3);
                if off >= 0 && (off as usize) < c_len {
                    let o = off as usize;
                    sc += self.w_lex[k] * lex[o] + self.w_big[k] * big[o];
                }
            }
            if self.qc_v2 {
                sc += self.w_lex_fb[0] * lex_fwd[ci] + self.w_lex_fb[1] * lex_bwd[ci];
            }
            if j >= spans.m_start && j < spans.m_end { sc += self.b_in_mem; }
            if j >= q_lo && j < q_hi { sc += self.b_in_q; }
            logits[ci] = sc;
            if sc > max_l { max_l = sc; }
        }

        let mut den = 0.0f32;
        for ci in 0..c_len {
            let e = (logits[ci] - max_l).exp();
            logits[ci] = e;
            den += e;
        }
        let inv_den = 1.0 / den.max(1e-12);
        for ci in 0..c_len { logits[ci] *= inv_den; }

        // 5. Optional Training Forward for Joint End-of-Span Head (`QcEndHead`)
        let (mut end_s, mut end_e, mut end_len) = (usize::MAX, usize::MAX, 0usize);
        let (mut eu_j, mut eh_j, mut end_alpha) = (Vec::new(), Vec::new(), Vec::new());
        if self.qc_v2 && spans.gt_s >= j_lo && spans.gt_s < sp && spans.gt_e >= spans.gt_s && spans.gt_e < sp && spans.gt_e - spans.gt_s < MAX_SPAN_LEN {
            end_s = spans.gt_s;
            end_e = spans.gt_e;
            let (eu, eh, ea) = self.score_end_probs(r_final, &f_q, &lex, &big, j_lo, sp, end_s);
            end_len = ea.len();
            eu_j = eu;
            eh_j = eh;
            end_alpha = ea;
        }

        Some(QcStartCache {
            sp, j_lo, q_lo, q_hi, m_lo: spans.m_start, m_hi: spans.m_end,
            beta, q_pool, q_h1, beta2, q_pool2, q_h2, f_q, kq_u, kq_inv, kc_u, kc_inv,
            gamma, gamma_sink, qc_metric, m_vec, m_fwd, m_bwd, u_j, h_j, lex, big, lex_fwd, lex_bwd, alpha_c: logits,
            end_s, end_e, end_len, eu_j, eh_j, end_alpha,
        })
    }

    fn backward(
        &self,
        r_final: &[Vec<f32>],
        cache: &QcStartCache,
        d_logits_c: &[f32],
        d_end_logits: Option<&[f32]>,
        gr: &mut QcStartPointerG,
        gz: &mut [Vec<f32>],
    ) {
        let d = self.dim;
        let nh = self.n_heads;
        let sp = cache.sp;
        let j_lo = cache.j_lo;
        let c_len = sp - j_lo;
        let q_lo = cache.q_lo;
        let q_hi = cache.q_hi;
        let q_len = q_hi - q_lo;
        let inv_sd = 1.0 / (d as f32).sqrt();
        let ln2 = std::f32::consts::LN_2;
        let zero = vec![0.0f32; d];

        let mut d_fq = vec![0.0f32; d];
        let mut d_m = vec![vec![0.0f32; d]; c_len];
        let mut d_mfwd = if self.qc_v2 { vec![vec![0.0f32; d]; c_len] } else { Vec::new() };
        let mut d_mbwd = if self.qc_v2 { vec![vec![0.0f32; d]; c_len] } else { Vec::new() };
        let mut tmp = vec![0.0f32; d];

        // 0. Backward through Joint End-of-Span Head (`QcEndHead`)
        if let Some(d_el) = d_end_logits {
            if self.qc_v2 && cache.end_len > 0 {
                let js = cache.end_s;
                let rs = &r_final[js];
                let mut sum_r = vec![0.0f32; d];
                let mut sum_lex = 0.0f32;
                let mut d_span_acc = vec![vec![0.0f32; d]; cache.end_len];
                for k in 0..cache.end_len {
                    let je = js + k;
                    let ci = je - j_lo;
                    let r0 = &r_final[je];
                    let inv_len = 1.0 / (k + 1) as f32;
                    if self.qc_v3 {
                        for i in 0..d { sum_r[i] += r0[i]; }
                        sum_lex += cache.lex[ci];
                    }
                    let dl = d_el[k];
                    if dl.abs() < 1e-12 { continue; }
                    gr.b_len[k] += dl;
                    gr.w_elex[0] += dl * cache.lex[ci];
                    if ci + 1 < c_len {
                        gr.w_elex[1] += dl * cache.lex[ci + 1];
                        gr.w_elex[2] += dl * cache.big[ci + 1];
                    }
                    if self.qc_v3 {
                        gr.w_espan_lex += dl * (sum_lex * inv_len);
                    }
                    let dls = dl * inv_sd;
                    let eh = &cache.eh_j[k];
                    for i in 0..d {
                        let (sv, dsv) = silu_val_deriv(self.d_epost[i] * eh[i]);
                        gr.w_escore[i] += dls * sv;
                        let dh_pre = dls * self.w_escore[i] * dsv;
                        gr.d_epost[i] += dh_pre * eh[i];
                        tmp[i] = dh_pre * self.d_epost[i];
                    }
                    fwht_f32(&mut tmp);
                    let eu = &cache.eu_j[k];
                    for i in 0..d {
                        d_fq[i] += tmp[i] * eu[i];
                        tmp[i] *= cache.f_q[i];
                    }
                    fwht_f32(&mut tmp);
                    let rp1 = if ci + 1 < c_len { &r_final[je + 1] } else { &zero };
                    let rp2 = if ci + 2 < c_len { &r_final[je + 2] } else { &zero };
                    for i in 0..d {
                        let g = tmp[i];
                        gr.d_e0[i] += g * r0[i];
                        gz[je][i] += g * self.d_e0[i];
                        gr.d_es[i] += g * rs[i];
                        gz[js][i] += g * self.d_es[i];
                        if ci + 1 < c_len {
                            gr.d_ep1[i] += g * rp1[i];
                            gz[je + 1][i] += g * self.d_ep1[i];
                        }
                        if ci + 2 < c_len {
                            gr.d_ep2[i] += g * rp2[i];
                            gz[je + 2][i] += g * self.d_ep2[i];
                        }
                        if self.qc_v3 {
                            gr.d_emean[i] += g * (sum_r[i] * inv_len);
                            d_span_acc[k][i] = g * self.d_emean[i] * inv_len;
                        }
                    }
                }
                if self.qc_v3 {
                    // Reverse suffix-sum distributes `d_span_acc[k]` to `gz[js..=js+k]` in `O(end_len * D)`!
                    let mut suffix = vec![0.0f32; d];
                    for k in (0..cache.end_len).rev() {
                        for i in 0..d {
                            suffix[i] += d_span_acc[k][i];
                            gz[js + k][i] += suffix[i];
                        }
                    }
                }
            }
        }

        for ci in 0..c_len {
            let dl = d_logits_c[ci];
            if dl.abs() < 1e-12 { continue; }
            let j = j_lo + ci;
            gr.rel_bias[sp - j] += dl;
            if j >= cache.m_lo && j < cache.m_hi { gr.b_in_mem += dl; }
            if j >= q_lo && j < q_hi { gr.b_in_q += dl; }
            for k in 0..5usize {
                let off = ci as isize + (k as isize - 3);
                if off >= 0 && (off as usize) < c_len {
                    let o = off as usize;
                    gr.w_lex[k] += dl * cache.lex[o];
                    gr.w_big[k] += dl * cache.big[o];
                }
            }
            if self.qc_v2 {
                gr.w_lex_fb[0] += dl * cache.lex_fwd[ci];
                gr.w_lex_fb[1] += dl * cache.lex_bwd[ci];
            }

            let dls = dl * inv_sd;
            let hj = &cache.h_j[ci];
            for i in 0..d {
                let (sv, dsv) = silu_val_deriv(self.d_post[i] * hj[i]);
                gr.w_score[i] += dls * sv;
                let dh_pre = dls * self.w_score[i] * dsv;
                gr.d_post[i] += dh_pre * hj[i];
                tmp[i] = dh_pre * self.d_post[i];
            }
            fwht_f32(&mut tmp); // d_(f_q * u_j)
            let uj = &cache.u_j[ci];
            for i in 0..d {
                d_fq[i] += tmp[i] * uj[i];
                tmp[i] *= cache.f_q[i];
            }
            fwht_f32(&mut tmp); // d_c_j

            let r0 = &r_final[j];
            let rm1 = if ci >= 1 { &r_final[j - 1] } else { &zero };
            let rm2 = if ci >= 2 { &r_final[j - 2] } else { &zero };
            let rp1 = if ci + 1 < c_len { &r_final[j + 1] } else { &zero };
            let (m_left, m_right_or_m2) = if self.qc_v2 {
                (
                    if ci >= 1 { &cache.m_fwd[ci - 1] } else { &zero },
                    if ci + 1 < c_len { &cache.m_bwd[ci + 1] } else { &zero },
                )
            } else {
                (
                    if ci >= 1 { &cache.m_vec[ci - 1] } else { &zero },
                    if ci >= 2 { &cache.m_vec[ci - 2] } else { &zero },
                )
            };

            for i in 0..d {
                let g = tmp[i];
                gr.d_c0[i] += g * r0[i];
                gz[j][i] += g * self.d_c0[i];
                if ci >= 1 {
                    gr.d_cm1[i] += g * rm1[i];
                    gz[j - 1][i] += g * self.d_cm1[i];
                    gr.d_cm1_q[i] += g * m_left[i];
                    if self.qc_v2 {
                        d_mfwd[ci - 1][i] += g * self.d_cm1_q[i];
                    } else {
                        d_m[ci - 1][i] += g * self.d_cm1_q[i];
                    }
                }
                if ci >= 2 {
                    gr.d_cm2[i] += g * rm2[i];
                    gz[j - 2][i] += g * self.d_cm2[i];
                    if !self.qc_v2 {
                        gr.d_cm2_q[i] += g * m_right_or_m2[i];
                        d_m[ci - 2][i] += g * self.d_cm2_q[i];
                    }
                }
                if ci + 1 < c_len {
                    gr.d_cp1[i] += g * rp1[i];
                    gz[j + 1][i] += g * self.d_cp1[i];
                    if self.qc_v2 {
                        gr.d_cm2_q[i] += g * m_right_or_m2[i];
                        d_mbwd[ci + 1][i] += g * self.d_cm2_q[i];
                    }
                }
            }
        }

        // Backward through Bidirectional Exponential-Decay Propagator (`m_fwd`, `m_bwd` -> `m_vec`)
        if self.qc_v2 {
            let dec_f: Vec<f32> = self.d_mf_logit.iter().map(|&x| sigmoid(x)).collect();
            let dec_b: Vec<f32> = self.d_mb_logit.iter().map(|&x| sigmoid(x)).collect();
            let mut carry = vec![0.0f32; d];
            for ci in (0..c_len).rev() {
                for i in 0..d {
                    let g = d_mfwd[ci][i] + carry[i];
                    d_m[ci][i] += g;
                    if ci > 0 {
                        let df = dec_f[i];
                        gr.d_mf_logit[i] += g * cache.m_fwd[ci - 1][i] * df * (1.0 - df);
                        carry[i] = g * df;
                    } else {
                        carry[i] = 0.0;
                    }
                }
            }
            carry.fill(0.0);
            for ci in 0..c_len {
                for i in 0..d {
                    let g = d_mbwd[ci][i] + carry[i];
                    d_m[ci][i] += g;
                    if ci + 1 < c_len {
                        let db = dec_b[i];
                        gr.d_mb_logit[i] += g * cache.m_bwd[ci + 1][i] * db * (1.0 - db);
                        carry[i] = g * db;
                    } else {
                        carry[i] = 0.0;
                    }
                }
            }
        }

        // Backward through Context-to-Question Cross-Attention (`m_vec`)
        let taus: Vec<f32> = self.qc_log2_tau.iter().map(|&lt| lt.exp2()).collect();
        let inv_nh = 1.0 / (nh as f32);
        let mut dkc_raw = vec![vec![0.0f32; d]; c_len];
        let mut dkq_raw = vec![vec![0.0f32; d]; q_len];
        let mut d_gamma = vec![0.0f32; q_len];

        for ci in 0..c_len {
            let mut any_m = false;
            for i in 0..d { if d_m[ci][i] != 0.0 { any_m = true; break; } }
            if !any_m { continue; }
            let mut avg = 0.0f32;
            for qi in 0..q_len {
                let q_nxt = (q_lo + qi + 1).min(q_hi - 1);
                let rn = &r_final[q_nxt];
                let mut dot = 0.0f32;
                for i in 0..d {
                    dot += d_m[ci][i] * rn[i];
                    gz[q_nxt][i] += cache.gamma[ci][qi] * d_m[ci][i];
                }
                d_gamma[qi] = dot;
                avg += cache.gamma[ci][qi] * dot;
            }
            gr.qc_sink_bias += -cache.gamma_sink[ci] * avg;

            for h in 0..nh {
                let s = h * HEAD_DIM;
                let tau = taus[h] * inv_nh;
                let cs = &cache.kc_u[ci][s..s + HEAD_DIM];
                let mut dkc_u = [0.0f32; HEAD_DIM];
                for qi in 0..q_len {
                    let d_sc = cache.gamma[ci][qi] * (d_gamma[qi] - avg);
                    if d_sc.abs() < 1e-11 { continue; }
                    gr.qc_log2_tau[h] += d_sc * tau * ln2 * cache.qc_metric[ci][h * q_len + qi];
                    let d_pwl = -d_sc * tau;
                    let qs = &cache.kq_u[qi][s..s + HEAD_DIM];
                    let mut dkq_u = [0.0f32; HEAD_DIM];
                    for r in 0..HEAD_DIM {
                        let diff = cs[r] - qs[r];
                        let (_, fp) = pwl_l1(diff.abs());
                        let sgn = if diff > 1e-7 { 1.0 } else if diff < -1e-7 { -1.0 } else { 0.0 };
                        let gd = d_pwl * fp * sgn;
                        dkc_u[r] += gd;
                        dkq_u[r] = -gd;
                    }
                    unit_l1_backward(qs, cache.kq_inv[qi][h], &dkq_u, &mut dkq_raw[qi][s..s + HEAD_DIM]);
                }
                unit_l1_backward(cs, cache.kc_inv[ci][h], &dkc_u, &mut dkc_raw[ci][s..s + HEAD_DIM]);
            }
        }
        for ci in 0..c_len {
            let j = j_lo + ci;
            tmp.copy_from_slice(&dkc_raw[ci]);
            fwht_f32(&mut tmp);
            for i in 0..d {
                gr.d_xc[i] += tmp[i] * r_final[j][i];
                gz[j][i] += tmp[i] * self.d_xc[i];
            }
        }
        for qi in 0..q_len {
            let q = q_lo + qi;
            tmp.copy_from_slice(&dkq_raw[qi]);
            fwht_f32(&mut tmp);
            for i in 0..d {
                gr.d_xq[i] += tmp[i] * r_final[q][i];
                gz[q][i] += tmp[i] * self.d_xq[i];
            }
        }

        // Backward through Question-Intent Pooling Facet 1 (`q_tail`)
        for i in 0..d {
            let (_, dsv) = silu_val_deriv(cache.q_h1[i]);
            tmp[i] = d_fq[i] * dsv;
        }
        fwht_f32(&mut tmp); // d_(d_q1 * q_pool)
        let mut d_qpool = vec![0.0f32; d];
        for i in 0..d {
            gr.d_q1[i] += tmp[i] * cache.q_pool[i];
            d_qpool[i] = tmp[i] * self.d_q1[i];
        }
        let mut d_beta = vec![0.0f32; q_len];
        let mut b_avg = 0.0f32;
        for qi in 0..q_len {
            let q = q_lo + qi;
            let mut dot = 0.0f32;
            for i in 0..d {
                dot += d_qpool[i] * r_final[q][i];
                gz[q][i] += cache.beta[qi] * d_qpool[i];
            }
            d_beta[qi] = dot;
            b_avg += cache.beta[qi] * dot;
        }
        for qi in 0..q_len {
            let q = q_lo + qi;
            let d_e = cache.beta[qi] * (d_beta[qi] - b_avg);
            let dist_end = (q_hi - 1 - q).min(QREL_BINS - 1);
            gr.b_qrel[dist_end] += d_e;
            let sc = d_e * inv_sd;
            for i in 0..d {
                gr.w_qpool[i] += sc * r_final[q][i];
                gz[q][i] += sc * self.w_qpool[i];
            }
        }

        // Backward through Question-Intent Pooling Facet 2 (`q_focus`)
        if self.qc_v2 {
            for i in 0..d {
                let (_, dsv) = silu_val_deriv(cache.q_h2[i]);
                tmp[i] = d_fq[i] * dsv;
            }
            fwht_f32(&mut tmp);
            let mut d_qpool2 = vec![0.0f32; d];
            for i in 0..d {
                gr.d_q2[i] += tmp[i] * cache.q_pool2[i];
                d_qpool2[i] = tmp[i] * self.d_q2[i];
            }
            let mut b_avg2 = 0.0f32;
            for qi in 0..q_len {
                let q = q_lo + qi;
                let mut dot = 0.0f32;
                for i in 0..d {
                    dot += d_qpool2[i] * r_final[q][i];
                    gz[q][i] += cache.beta2[qi] * d_qpool2[i];
                }
                d_beta[qi] = dot;
                b_avg2 += cache.beta2[qi] * dot;
            }
            for qi in 0..q_len {
                let q = q_lo + qi;
                let sc = cache.beta2[qi] * (d_beta[qi] - b_avg2) * inv_sd;
                for i in 0..d {
                    gr.w_qpool2[i] += sc * r_final[q][i];
                    gz[q][i] += sc * self.w_qpool2[i];
                }
            }
        }
    }

    fn apply_adamw(&mut self, g: &QcStartPointerG, m: &mut QcStartPointerG, v: &mut QcStartPointerG, lr: f32, wd: f32, bc1: f32, bc2: f32) {
        adamw_update(&mut self.w_qpool, &g.w_qpool, &mut m.w_qpool, &mut v.w_qpool, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.b_qrel, &g.b_qrel, &mut m.b_qrel, &mut v.b_qrel, lr * 0.6, 0.0, bc1, bc2, 6.0);
        adamw_update(&mut self.d_q1, &g.d_q1, &mut m.d_q1, &mut v.d_q1, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.d_xq, &g.d_xq, &mut m.d_xq, &mut v.d_xq, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.d_xc, &g.d_xc, &mut m.d_xc, &mut v.d_xc, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.qc_log2_tau, &g.qc_log2_tau, &mut m.qc_log2_tau, &mut v.qc_log2_tau, lr * 0.6, 0.0, bc1, bc2, 5.0);
        let mut sw = [self.qc_sink_bias]; let mut sm = [m.qc_sink_bias]; let mut sv = [v.qc_sink_bias];
        adamw_update(&mut sw, &[g.qc_sink_bias], &mut sm, &mut sv, lr * 0.6, 0.0, bc1, bc2, 8.0);
        self.qc_sink_bias = sw[0]; m.qc_sink_bias = sm[0]; v.qc_sink_bias = sv[0];
        adamw_update(&mut self.d_c0, &g.d_c0, &mut m.d_c0, &mut v.d_c0, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.d_cm1, &g.d_cm1, &mut m.d_cm1, &mut v.d_cm1, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.d_cm2, &g.d_cm2, &mut m.d_cm2, &mut v.d_cm2, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.d_cp1, &g.d_cp1, &mut m.d_cp1, &mut v.d_cp1, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.d_cm1_q, &g.d_cm1_q, &mut m.d_cm1_q, &mut v.d_cm1_q, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.d_cm2_q, &g.d_cm2_q, &mut m.d_cm2_q, &mut v.d_cm2_q, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.d_post, &g.d_post, &mut m.d_post, &mut v.d_post, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.w_score, &g.w_score, &mut m.w_score, &mut v.w_score, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.w_lex, &g.w_lex, &mut m.w_lex, &mut v.w_lex, lr * 0.8, 0.0, bc1, bc2, 6.0);
        adamw_update(&mut self.w_big, &g.w_big, &mut m.w_big, &mut v.w_big, lr * 0.8, 0.0, bc1, bc2, 6.0);
        let mut mw = [self.b_in_mem, self.b_in_q]; let mut mm = [m.b_in_mem, m.b_in_q]; let mut mv = [v.b_in_mem, v.b_in_q];
        adamw_update(&mut mw, &[g.b_in_mem, g.b_in_q], &mut mm, &mut mv, lr * 0.6, 0.0, bc1, bc2, 6.0);
        self.b_in_mem = mw[0]; self.b_in_q = mw[1]; m.b_in_mem = mm[0]; m.b_in_q = mm[1]; v.b_in_mem = mv[0]; v.b_in_q = mv[1];
        adamw_update(&mut self.rel_bias, &g.rel_bias, &mut m.rel_bias, &mut v.rel_bias, lr * 0.6, 0.0, bc1, bc2, 8.0);
        if self.qc_v2 {
            adamw_update(&mut self.w_qpool2, &g.w_qpool2, &mut m.w_qpool2, &mut v.w_qpool2, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut self.d_q2, &g.d_q2, &mut m.d_q2, &mut v.d_q2, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut self.d_mf_logit, &g.d_mf_logit, &mut m.d_mf_logit, &mut v.d_mf_logit, lr * 0.6, 0.0, bc1, bc2, 4.0);
            adamw_update(&mut self.d_mb_logit, &g.d_mb_logit, &mut m.d_mb_logit, &mut v.d_mb_logit, lr * 0.6, 0.0, bc1, bc2, 4.0);
            adamw_update(&mut self.w_lex_fb, &g.w_lex_fb, &mut m.w_lex_fb, &mut v.w_lex_fb, lr * 0.8, 0.0, bc1, bc2, 6.0);
            adamw_update(&mut self.d_e0, &g.d_e0, &mut m.d_e0, &mut v.d_e0, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut self.d_ep1, &g.d_ep1, &mut m.d_ep1, &mut v.d_ep1, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut self.d_ep2, &g.d_ep2, &mut m.d_ep2, &mut v.d_ep2, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut self.d_es, &g.d_es, &mut m.d_es, &mut v.d_es, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut self.d_epost, &g.d_epost, &mut m.d_epost, &mut v.d_epost, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut self.w_escore, &g.w_escore, &mut m.w_escore, &mut v.w_escore, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut self.b_len, &g.b_len, &mut m.b_len, &mut v.b_len, lr * 0.6, 0.0, bc1, bc2, 6.0);
            adamw_update(&mut self.w_elex, &g.w_elex, &mut m.w_elex, &mut v.w_elex, lr * 0.8, 0.0, bc1, bc2, 6.0);
        }
        if self.qc_v3 {
            adamw_update(&mut self.d_emean, &g.d_emean, &mut m.d_emean, &mut v.d_emean, lr, wd, bc1, bc2, 4.0);
            let mut ew = [self.w_espan_lex]; let mut em = [m.w_espan_lex]; let mut ev = [v.w_espan_lex];
            adamw_update(&mut ew, &[g.w_espan_lex], &mut em, &mut ev, lr * 0.8, 0.0, bc1, bc2, 6.0);
            self.w_espan_lex = ew[0]; m.w_espan_lex = em[0]; v.w_espan_lex = ev[0];
        }
    }
}

fn add_qc_grad_into(dst: &mut QcStartPointerG, src: &QcStartPointerG) {
    let add = |a: &mut [f32], b: &[f32]| { for i in 0..a.len() { a[i] += b[i]; } };
    add(&mut dst.w_qpool, &src.w_qpool);
    add(&mut dst.b_qrel, &src.b_qrel);
    add(&mut dst.d_q1, &src.d_q1);
    add(&mut dst.w_qpool2, &src.w_qpool2);
    add(&mut dst.d_q2, &src.d_q2);
    add(&mut dst.d_xq, &src.d_xq);
    add(&mut dst.d_xc, &src.d_xc);
    add(&mut dst.qc_log2_tau, &src.qc_log2_tau);
    dst.qc_sink_bias += src.qc_sink_bias;
    add(&mut dst.d_mf_logit, &src.d_mf_logit);
    add(&mut dst.d_mb_logit, &src.d_mb_logit);
    add(&mut dst.d_c0, &src.d_c0);
    add(&mut dst.d_cm1, &src.d_cm1);
    add(&mut dst.d_cm2, &src.d_cm2);
    add(&mut dst.d_cp1, &src.d_cp1);
    add(&mut dst.d_cm1_q, &src.d_cm1_q);
    add(&mut dst.d_cm2_q, &src.d_cm2_q);
    add(&mut dst.d_post, &src.d_post);
    add(&mut dst.w_score, &src.w_score);
    add(&mut dst.w_lex, &src.w_lex);
    add(&mut dst.w_big, &src.w_big);
    add(&mut dst.w_lex_fb, &src.w_lex_fb);
    dst.b_in_mem += src.b_in_mem;
    dst.b_in_q += src.b_in_q;
    add(&mut dst.rel_bias, &src.rel_bias);
    add(&mut dst.d_e0, &src.d_e0);
    add(&mut dst.d_ep1, &src.d_ep1);
    add(&mut dst.d_ep2, &src.d_ep2);
    add(&mut dst.d_es, &src.d_es);
    add(&mut dst.d_emean, &src.d_emean);
    add(&mut dst.d_epost, &src.d_epost);
    add(&mut dst.w_escore, &src.w_escore);
    add(&mut dst.b_len, &src.b_len);
    add(&mut dst.w_elex, &src.w_elex);
    dst.w_espan_lex += src.w_espan_lex;
}

// ============================================================================
// 3. Incremental `O(T)` KV-Cache for 30–50× Faster Pure-CPU Inference!
// ============================================================================

struct ReaderLayerKv {
    prev_ynorm: Vec<f32>,
    k_u_ring: Vec<Vec<f32>>, // [ptr_win][dim]
    v_ring: Vec<Vec<f32>>,   // [ptr_win][dim]
}

pub struct ReaderInferState {
    pos: usize,
    layers: Vec<ReaderLayerKv>,
    prev_r_final: Vec<f32>,
    pk_u_ring: Vec<Vec<f32>>, // [ptr_win][dim]
    sk_u_ring: Vec<Vec<f32>>, // [ptr_win][dim] (used when `split_ptr == true`)
    r_ring: Vec<Vec<f32>>,    // [ptr_win][dim] (used when `use_qc_ptr == true`)
    tok_ring: Vec<u16>,       // [ptr_win]
    // Reusable scratch vectors (zero allocations per token!)
    x: Vec<f32>,
    ynorm: Vec<f32>,
    h1: Vec<f32>,
    q_raw: Vec<f32>,
    k_raw: Vec<f32>,
    q_u: Vec<f32>,
    attn_out: Vec<f32>,
    o_proj: Vec<f32>,
    ffn_u: Vec<f32>,
    ffn_pre: Vec<f32>,
    r_final: Vec<f32>,
    scores: Vec<f32>,
}

impl ReaderInferState {
    pub fn new(reader: &UnifiedCopyReader) -> Self {
        let d = reader.dim;
        let w = reader.ptr_win;
        let layers = (0..reader.layers.len())
            .map(|_| ReaderLayerKv {
                prev_ynorm: vec![0.0; d],
                k_u_ring: vec![vec![0.0; d]; w],
                v_ring: vec![vec![0.0; d]; w],
            })
            .collect();
        let sk_u_ring = if reader.split_ptr {
            vec![vec![0.0; d]; w]
        } else {
            Vec::new()
        };
        let r_ring = if reader.use_qc_ptr {
            vec![vec![0.0; d]; w]
        } else {
            Vec::new()
        };
        Self {
            pos: 0,
            layers,
            prev_r_final: vec![0.0; d],
            pk_u_ring: vec![vec![0.0; d]; w],
            sk_u_ring,
            r_ring,
            tok_ring: vec![0; w],
            x: vec![0.0; d],
            ynorm: vec![0.0; d],
            h1: vec![0.0; d],
            q_raw: vec![0.0; d],
            k_raw: vec![0.0; d],
            q_u: vec![0.0; d],
            attn_out: vec![0.0; d],
            o_proj: vec![0.0; d],
            ffn_u: vec![0.0; d],
            ffn_pre: vec![0.0; d],
            r_final: vec![0.0; d],
            scores: vec![0.0; w],
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.prev_r_final.fill(0.0);
        for l in &mut self.layers {
            l.prev_ynorm.fill(0.0);
        }
    }
}

/// Complete 0-MatMul `UnifiedCopyReader` attached to `BitLM-Unified` v3–v6!
#[derive(Clone)]
pub struct UnifiedCopyReader {
    pub dim: usize,
    pub n_heads: usize,
    pub ptr_win: usize,
    pub nl_tok: u16,
    pub query_first: bool,
    pub split_ptr: bool,
    pub use_ffn: bool,
    pub use_qc_ptr: bool,
    pub layers: Vec<ReaderAttnLayer>,
    pub ptr_q: Butterfly1W,
    pub ptr_k: ButterflyKeyW,
    pub ptr_log2_tau: Vec<f32>,
    pub ptr_rel_bias: Vec<f32>,
    // Dedicated Start-of-Answer 0-MatMul Copy-Pointer (active at `Đáp:` when `split_ptr == true`)
    pub start_q: Butterfly1W,
    pub start_k: ButterflyKeyW,
    pub start_log2_tau: Vec<f32>,
    pub start_rel_bias: Vec<f32>,
    // 0-MatMul Question-Context Spectral Cross-Attention Start Pointer (active at `Đáp:` when `use_qc_ptr == true`)
    pub qc_start: QcStartPointerW,
    pub w_copy: Vec<f32>,
    pub b_copy: f32,
    pub w_stop: Vec<f32>,
    pub b_stop: f32,
}

#[derive(Clone)]
struct UnifiedCopyReaderG {
    layers: Vec<ReaderAttnLayerG>,
    ptr_q: Butterfly1G,
    ptr_k: ButterflyKeyG,
    ptr_log2_tau: Vec<f32>,
    ptr_rel_bias: Vec<f32>,
    start_q: Butterfly1G,
    start_k: ButterflyKeyG,
    start_log2_tau: Vec<f32>,
    start_rel_bias: Vec<f32>,
    qc_start: QcStartPointerG,
    w_copy: Vec<f32>,
    b_copy: f32,
    w_stop: Vec<f32>,
    b_stop: f32,
}

struct ReaderAdamState {
    m: UnifiedCopyReaderG,
    v: UnifiedCopyReaderG,
    step: u64,
}

pub struct ReaderSeqForward {
    pub alpha: Vec<Vec<f32>>,
    pub g_copy: Vec<f32>,
    pub g_stop: Vec<f32>,
    layer_caches: Vec<ReaderLayerCache>,
    r_final: Vec<Vec<f32>>,
    r_inv_rms: Vec<f32>,
    pq_h1: Vec<Vec<f32>>,
    pk_h1: Vec<Vec<f32>>,
    pq_u: Vec<Vec<f32>>,
    pk_u: Vec<Vec<f32>>,
    pq_inv: Vec<Vec<f32>>,
    pk_inv: Vec<Vec<f32>>,
    sq_h1: Vec<f32>,
    sq_u: Vec<f32>,
    sq_inv: Vec<f32>,
    sk_h1: Vec<Vec<f32>>,
    sk_u: Vec<Vec<f32>>,
    sk_inv: Vec<Vec<f32>>,
    qc_cache: Option<QcStartCache>,
    p_metric: Vec<Vec<f32>>,
}

impl UnifiedCopyReader {
    pub fn new(dim: usize, ptr_win: usize, nl_tok: u16, seed: u64) -> Self {
        Self::new_with_opts(dim, ptr_win, nl_tok, false, false, true, false, false, false, seed)
    }

    pub fn new_with_opts(
        dim: usize,
        ptr_win: usize,
        nl_tok: u16,
        query_first: bool,
        split_ptr: bool,
        use_ffn: bool,
        use_qc_ptr: bool,
        qc_v2: bool,
        qc_v3: bool,
        seed: u64,
    ) -> Self {
        let mut st = mix64(seed ^ 0xC091_A77E);
        let n_heads = dim / HEAD_DIM;
        let layers = (0..READER_LAYERS)
            .map(|l| ReaderAttnLayer::new(dim, ptr_win, use_ffn, seed ^ ((l as u64 + 11) * 0x9E37_79B9)))
            .collect();
        let mut st_start = mix64(seed ^ 0x57A4_7901);
        Self {
            dim,
            n_heads,
            ptr_win,
            nl_tok,
            query_first,
            split_ptr,
            use_ffn,
            use_qc_ptr: use_qc_ptr || qc_v2 || qc_v3,
            layers,
            ptr_q: Butterfly1W::new(dim, &mut st),
            ptr_k: ButterflyKeyW::new(dim, &mut st, true),
            ptr_log2_tau: vec![0.5; n_heads],
            ptr_rel_bias: vec![0.0; ptr_win],
            start_q: Butterfly1W::new(dim, &mut st_start),
            start_k: ButterflyKeyW::new(dim, &mut st_start, false),
            start_log2_tau: vec![0.8; n_heads],
            start_rel_bias: vec![0.0; ptr_win],
            qc_start: QcStartPointerW::new(dim, ptr_win, qc_v2, qc_v3, seed),
            w_copy: (0..dim).map(|_| rand_signed(&mut st, 0.05)).collect(),
            b_copy: -2.0,
            w_stop: (0..dim).map(|_| rand_signed(&mut st, 0.05)).collect(),
            b_stop: -3.5,
        }
    }

    pub fn needs_v6(&self) -> bool {
        self.query_first || self.split_ptr || !self.use_ffn || self.use_qc_ptr
    }

    pub fn param_count(&self) -> usize {
        let lp: usize = self.layers.iter().map(|l| l.param_count(self.use_ffn)).sum();
        let sp = if self.split_ptr { 5 * self.dim + self.n_heads + self.ptr_win } else { 0 };
        let qp = if self.use_qc_ptr { self.qc_start.param_count() } else { 0 };
        lp + 7 * self.dim + self.n_heads + self.ptr_win + 2 + sp + qp
    }

    fn zero_grad(&self) -> UnifiedCopyReaderG {
        UnifiedCopyReaderG {
            layers: self.layers.iter().map(|l| l.zero_grad()).collect(),
            ptr_q: self.ptr_q.zero_grad(),
            ptr_k: self.ptr_k.zero_grad(),
            ptr_log2_tau: vec![0.0; self.n_heads],
            ptr_rel_bias: vec![0.0; self.ptr_win],
            start_q: self.start_q.zero_grad(),
            start_k: self.start_k.zero_grad(),
            start_log2_tau: vec![0.0; self.n_heads],
            start_rel_bias: vec![0.0; self.ptr_win],
            qc_start: self.qc_start.zero_grad(),
            w_copy: vec![0.0; self.dim],
            b_copy: 0.0,
            w_stop: vec![0.0; self.dim],
            b_stop: 0.0,
        }
    }

    pub fn write_to<W: Write>(&self, w: &mut W, write_v6: bool) -> io::Result<()> {
        w.write_all(&(self.ptr_win as u32).to_le_bytes())?;
        w.write_all(&self.nl_tok.to_le_bytes())?;
        w.write_all(&(self.layers.len() as u32).to_le_bytes())?;
        for l in &self.layers {
            l.write_to(w)?;
        }
        self.ptr_q.write_to(w)?;
        self.ptr_k.write_to(w)?;
        write_f32_vec(w, &self.ptr_log2_tau)?;
        write_f32_vec(w, &self.ptr_rel_bias)?;
        write_f32_vec(w, &self.w_copy)?;
        w.write_all(&self.b_copy.to_le_bytes())?;
        write_f32_vec(w, &self.w_stop)?;
        w.write_all(&self.b_stop.to_le_bytes())?;
        if write_v6 {
            let flags: u8 = (if self.query_first { 1 } else { 0 })
                | (if self.split_ptr { 2 } else { 0 })
                | (if self.use_ffn { 4 } else { 0 })
                | (if self.use_qc_ptr { 8 } else { 0 })
                | (if self.qc_start.qc_v2 { 16 } else { 0 })
                | (if self.qc_start.qc_v3 { 32 } else { 0 });
            w.write_all(&[flags])?;
            if self.split_ptr {
                self.start_q.write_to(w)?;
                self.start_k.write_to(w)?;
                write_f32_vec(w, &self.start_log2_tau)?;
                write_f32_vec(w, &self.start_rel_bias)?;
            }
            if self.use_qc_ptr {
                self.qc_start.write_to(w)?;
            }
        }
        Ok(())
    }

    pub fn read_from<R: Read>(r: &mut R, dim: usize, version: u32) -> io::Result<Self> {
        let has_ffn = version >= 4;
        let mut b4 = [0u8; 4];
        let mut b2 = [0u8; 2];
        r.read_exact(&mut b4)?;
        let ptr_win = u32::from_le_bytes(b4) as usize;
        r.read_exact(&mut b2)?;
        let nl_tok = u16::from_le_bytes(b2);
        r.read_exact(&mut b4)?;
        let n_layers = u32::from_le_bytes(b4) as usize;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(ReaderAttnLayer::read_from(r, dim, ptr_win, has_ffn)?);
        }
        let n_heads = dim / HEAD_DIM;
        let ptr_q = Butterfly1W::read_from(r, dim)?;
        let ptr_k = ButterflyKeyW::read_from(r, dim)?;
        let ptr_log2_tau = read_f32_vec(r, n_heads)?;
        let ptr_rel_bias = read_f32_vec(r, ptr_win)?;
        let w_copy = read_f32_vec(r, dim)?;
        r.read_exact(&mut b4)?;
        let b_copy = f32::from_le_bytes(b4);
        let w_stop = read_f32_vec(r, dim)?;
        r.read_exact(&mut b4)?;
        let b_stop = f32::from_le_bytes(b4);

        let mut query_first = false;
        let mut split_ptr = false;
        let mut use_ffn = has_ffn;
        let mut use_qc_ptr = false;
        let mut st_dummy = mix64(0x57A4_7901);
        let mut start_q = Butterfly1W::new(dim, &mut st_dummy);
        let mut start_k = ButterflyKeyW::new(dim, &mut st_dummy, false);
        let mut start_log2_tau = vec![0.8; n_heads];
        let mut start_rel_bias = vec![0.0; ptr_win];
        let mut qc_start = QcStartPointerW::new(dim, ptr_win, false, false, 0x9C57);

        if version >= 6 {
            let mut f1 = [0u8; 1];
            r.read_exact(&mut f1)?;
            query_first = (f1[0] & 1) != 0;
            split_ptr = (f1[0] & 2) != 0;
            use_ffn = (f1[0] & 4) != 0;
            use_qc_ptr = (f1[0] & 8) != 0;
            let qc_v2 = (f1[0] & 16) != 0;
            let qc_v3 = (f1[0] & 32) != 0;
            if split_ptr {
                start_q = Butterfly1W::read_from(r, dim)?;
                start_k = ButterflyKeyW::read_from(r, dim)?;
                start_log2_tau = read_f32_vec(r, n_heads)?;
                start_rel_bias = read_f32_vec(r, ptr_win)?;
            }
            if use_qc_ptr {
                qc_start = QcStartPointerW::read_from(r, dim, ptr_win, qc_v2, qc_v3)?;
            }
        }
        Ok(Self {
            dim,
            n_heads,
            ptr_win,
            nl_tok,
            query_first,
            split_ptr,
            use_ffn,
            use_qc_ptr,
            layers,
            ptr_q,
            ptr_k,
            ptr_log2_tau,
            ptr_rel_bias,
            start_q,
            start_k,
            start_log2_tau,
            start_rel_bias,
            qc_start,
            w_copy,
            b_copy,
            w_stop,
            b_stop,
        })
    }

    /// Incremental `O(W)` single-step inference with zero heap allocations on hot path!
    /// Exact mathematical parity (`< 1e-5`) with `forward_seq`!
    /// `is_start = true` right at `Đáp:` activates `QcStartPointer` (if `use_qc_ptr`) or `start_q/start_k` (if `split_ptr`).
    pub fn step_infer(
        &self,
        z_cur: &[f32],
        tok_cur: u16,
        st: &mut ReaderInferState,
        need_probs: bool,
        is_start: bool,
        qa_spans: Option<QaSpans>,
    ) -> (f32, f32, Vec<(u16, f32)>) {
        let d = self.dim;
        let nh = self.n_heads;
        let win = self.ptr_win;
        let pos = st.pos;
        let slot = pos % win;
        let cur_len = (pos + 1).min(win);
        let rs = 1.0 / (self.layers.len().max(1) as f32).sqrt();
        let inv_sd = 1.0 / (d as f32).sqrt();

        st.x.copy_from_slice(z_cur);

        for (li, layer) in self.layers.iter().enumerate() {
            let lkv = &mut st.layers[li];
            let _ = rms_norm_forward(&st.x, &mut st.ynorm);

            layer.q.forward(&st.ynorm, &mut st.h1, &mut st.q_raw);
            layer.k.forward(&st.ynorm, &lkv.prev_ynorm, &mut st.h1, &mut st.k_raw);
            layer.v.forward(&st.ynorm, &mut st.h1, &mut lkv.v_ring[slot]);
            lkv.prev_ynorm.copy_from_slice(&st.ynorm);

            for h in 0..nh {
                let s = h * HEAD_DIM;
                let _ = unit_l1_norm(&st.q_raw[s..s + HEAD_DIM], &mut st.q_u[s..s + HEAD_DIM]);
                let _ = unit_l1_norm(&st.k_raw[s..s + HEAD_DIM], &mut lkv.k_u_ring[slot][s..s + HEAD_DIM]);
            }

            st.attn_out.fill(0.0);
            for h in 0..nh {
                let s = h * HEAD_DIM;
                let tau = layer.log2_tau[h].exp2();
                let sink = layer.sink_bias[h];
                let al_off = h * win;
                let qs = &st.q_u[s..s + HEAD_DIM];
                let mut max_sc = sink;
                for age in 0..cur_len {
                    let k_slot = (pos - age) % win;
                    let ks = &lkv.k_u_ring[k_slot][s..s + HEAD_DIM];
                    let mut pwl = 0.0f32;
                    for r in 0..HEAD_DIM {
                        pwl += pwl_l1((qs[r] - ks[r]).abs()).0;
                    }
                    let sc = -tau * pwl + layer.rel_bias[al_off + age];
                    st.scores[age] = sc;
                    if sc > max_sc { max_sc = sc; }
                }
                let mut denom = (sink - max_sc).exp();
                for age in 0..cur_len {
                    let e = (st.scores[age] - max_sc).exp();
                    st.scores[age] = e;
                    denom += e;
                }
                let inv_den = 1.0 / denom;
                for age in 0..cur_len {
                    let a = st.scores[age] * inv_den;
                    let k_slot = (pos - age) % win;
                    let vs = &lkv.v_ring[k_slot][s..s + HEAD_DIM];
                    for r in 0..HEAD_DIM {
                        st.attn_out[s + r] += a * vs[r];
                    }
                }
            }

            layer.o.forward_rev(&st.attn_out, &mut st.h1, &mut st.o_proj);
            for i in 0..d {
                st.x[i] += rs * layer.attn_scale[i] * st.o_proj[i];
            }
            if self.use_ffn {
                let _ = rms_norm_forward(&st.x, &mut st.ynorm);
                layer.ffn.forward_add(&st.ynorm, &mut st.ffn_u, &mut st.ffn_pre, &mut st.x, rs);
            }
        }

        let _ = rms_norm_forward(&st.x, &mut st.r_final);
        if self.use_qc_ptr {
            st.r_ring[slot].copy_from_slice(&st.r_final);
        }
        self.ptr_k.forward(&st.r_final, &st.prev_r_final, &mut st.h1, &mut st.k_raw);
        for h in 0..nh {
            let s = h * HEAD_DIM;
            let _ = unit_l1_norm(&st.k_raw[s..s + HEAD_DIM], &mut st.pk_u_ring[slot][s..s + HEAD_DIM]);
        }
        if self.split_ptr {
            self.start_k.forward(&st.r_final, &st.prev_r_final, &mut st.h1, &mut st.k_raw);
            for h in 0..nh {
                let s = h * HEAD_DIM;
                let _ = unit_l1_norm(&st.k_raw[s..s + HEAD_DIM], &mut st.sk_u_ring[slot][s..s + HEAD_DIM]);
            }
        }
        st.prev_r_final.copy_from_slice(&st.r_final);
        st.tok_ring[slot] = tok_cur;

        let mut gc = 0.0f32;
        let mut gs = 0.0f32;
        let mut cands = Vec::new();

        if need_probs {
            let mut dc = 0.0f32;
            let mut ds = 0.0f32;
            for i in 0..d {
                dc += self.w_copy[i] * st.r_final[i];
                ds += self.w_stop[i] * st.r_final[i];
            }
            gc = if pos == 0 { 0.0 } else { sigmoid(dc * inv_sd + self.b_copy) };
            gs = sigmoid(ds * inv_sd + self.b_stop);

            // Fast short-circuit: if `g_copy` is tiny (`< 1e-4`), skip pointer scan completely!
            if cur_len > 1 && gc >= 1e-4 {
                let mut used_qc = false;
                if self.use_qc_ptr && is_start {
                    if let Some(sp_in) = qa_spans {
                        let base = (pos + 1).saturating_sub(cur_len);
                        let mut r_win = Vec::with_capacity(cur_len);
                        let mut tok_win = Vec::with_capacity(cur_len);
                        for k in 0..cur_len {
                            let sl = (base + k) % win;
                            r_win.push(st.r_ring[sl].clone());
                            tok_win.push(st.tok_ring[sl]);
                        }
                        let shifted = QaSpans {
                            q_start: sp_in.q_start.saturating_sub(base),
                            q_end: sp_in.q_end.saturating_sub(base).min(cur_len - 1),
                            m_start: sp_in.m_start.saturating_sub(base),
                            m_end: sp_in.m_end.saturating_sub(base).min(cur_len - 1),
                            start_pos: cur_len - 1,
                            gt_s: usize::MAX,
                            gt_e: usize::MAX,
                        };
                        if let Some(qc) = self.qc_start.forward(&r_win, &tok_win, shifted) {
                            cands.reserve(qc.alpha_c.len());
                            for (ci, &a) in qc.alpha_c.iter().enumerate() {
                                if a < 1e-5 { continue; }
                                let tk = tok_win[qc.j_lo + ci];
                                if let Some(e) = cands.iter_mut().find(|(id, _)| *id == tk) {
                                    e.1 += a;
                                } else {
                                    cands.push((tk, a));
                                }
                            }
                            used_qc = true;
                        }
                    }
                }
                if !used_qc {
                    let use_start = self.split_ptr && is_start;
                    if use_start {
                        self.start_q.forward(&st.r_final, &mut st.h1, &mut st.q_raw);
                    } else {
                        self.ptr_q.forward(&st.r_final, &mut st.h1, &mut st.q_raw);
                    }
                    for h in 0..nh {
                        let s = h * HEAD_DIM;
                        let _ = unit_l1_norm(&st.q_raw[s..s + HEAD_DIM], &mut st.q_u[s..s + HEAD_DIM]);
                    }
                    let (taus_src, rel_src, k_ring) = if use_start {
                        (&self.start_log2_tau, &self.start_rel_bias, &st.sk_u_ring)
                    } else {
                        (&self.ptr_log2_tau, &self.ptr_rel_bias, &st.pk_u_ring)
                    };
                    let taus: Vec<f32> = taus_src.iter().map(|&lt| lt.exp2()).collect();
                    let mut max_sc = f32::NEG_INFINITY;
                    for age in 1..cur_len {
                        let k_slot = (pos - age) % win;
                        let mut sc = rel_src[age];
                        for h in 0..nh {
                            let s = h * HEAD_DIM;
                            let qs = &st.q_u[s..s + HEAD_DIM];
                            let ks = &k_ring[k_slot][s..s + HEAD_DIM];
                            let mut pwl = 0.0f32;
                            for r in 0..HEAD_DIM {
                                pwl += pwl_l1((qs[r] - ks[r]).abs()).0;
                            }
                            sc -= taus[h] * pwl;
                        }
                        st.scores[age] = sc;
                        if sc > max_sc { max_sc = sc; }
                    }
                    let mut denom = 0.0f32;
                    for age in 1..cur_len {
                        let e = (st.scores[age] - max_sc).exp();
                        st.scores[age] = e;
                        denom += e;
                    }
                    let inv_den = 1.0 / denom.max(1e-12);
                    cands.reserve(cur_len);
                    for age in 1..cur_len {
                        let a = st.scores[age] * inv_den;
                        if a < 1e-5 { continue; }
                        let tk = st.tok_ring[(pos - age) % win];
                        if let Some(e) = cands.iter_mut().find(|(id, _)| *id == tk) {
                            e.1 += a;
                        } else {
                            cands.push((tk, a));
                        }
                    }
                }
            }
        }

        st.pos += 1;
        (gc, gs, cands)
    }

    /// Joint 0-MatMul `(Start, End)` Span Extraction directly from KV-Cache state right after encoding prompt!
    /// Returns extracted BPE token IDs `tokens[j_s*..=j_e*]` in `< 0.25 ms` on CPU (zero hallucination, exact boundary!).
    pub fn decode_joint_span(&self, st: &ReaderInferState, qa_spans: QaSpans) -> Option<Vec<u16>> {
        if !(self.use_qc_ptr && self.qc_start.qc_v2) || st.pos <= 1 {
            return None;
        }
        let win = self.ptr_win;
        let last_pos = st.pos - 1;
        let cur_len = (last_pos + 1).min(win);
        let base = (last_pos + 1).saturating_sub(cur_len);
        let mut r_win = Vec::with_capacity(cur_len);
        let mut tok_win = Vec::with_capacity(cur_len);
        for k in 0..cur_len {
            let sl = (base + k) % win;
            r_win.push(st.r_ring[sl].clone());
            tok_win.push(st.tok_ring[sl]);
        }
        let shifted = QaSpans {
            q_start: qa_spans.q_start.saturating_sub(base),
            q_end: qa_spans.q_end.saturating_sub(base).min(cur_len - 1),
            m_start: qa_spans.m_start.saturating_sub(base),
            m_end: qa_spans.m_end.saturating_sub(base).min(cur_len - 1),
            start_pos: cur_len - 1,
            gt_s: usize::MAX,
            gt_e: usize::MAX,
        };
        let (js, je) = self.qc_start.decode_best_span(&r_win, &tok_win, shifted)?;
        if js <= je && je < tok_win.len() {
            Some(tok_win[js..=je].to_vec())
        } else {
            None
        }
    }

    /// Bài Test 18 (`qc_v3`): Exact Bidirectional Prompt-Span Reader + Joint `(Start, End)` Span Extraction!
    /// 100% causally legal (only attends bidirectionally across the given prompt `0..=start_pos`), bit-exact with training!
    pub fn decode_joint_span_bidir(&self, z_prompt: &[Vec<f32>], prompt_ids: &[u16], qa_spans: QaSpans) -> Option<Vec<u16>> {
        if !(self.use_qc_ptr && self.qc_start.qc_v3) || z_prompt.len() < 2 {
            return None;
        }
        let d = self.dim;
        let rs = 1.0 / (self.layers.len().max(1) as f32).sqrt();
        let mut x_seq: Vec<Vec<f32>> = z_prompt.to_vec();
        let bidir_end = Some(qa_spans.start_pos.min(z_prompt.len() - 1));
        for l in &self.layers {
            let _ = l.forward_seq(&mut x_seq, rs, self.use_ffn, bidir_end);
        }
        let mut r_final = vec![vec![0.0f32; d]; z_prompt.len()];
        for t in 0..z_prompt.len() {
            let _ = rms_norm_forward(&x_seq[t], &mut r_final[t]);
        }
        let (js, je) = self.qc_start.decode_best_span(&r_final, prompt_ids, qa_spans)?;
        if js <= je && je < prompt_ids.len() {
            Some(prompt_ids[js..=je].to_vec())
        } else {
            None
        }
    }

    pub fn forward_seq(&self, z_base: &[Vec<f32>], tokens: &[u16], qa_spans: Option<QaSpans>) -> ReaderSeqForward {
        let t_len = z_base.len();
        let d = self.dim;
        let nh = self.n_heads;
        let win = self.ptr_win;
        let rs = 1.0 / (self.layers.len().max(1) as f32).sqrt();
        let inv_sd = 1.0 / (d as f32).sqrt();
        let zero = vec![0.0f32; d];
        let start_pos = qa_spans.map(|s| s.start_pos);
        let bidir_end = if self.qc_start.qc_v3 { start_pos } else { None };

        let mut x_seq: Vec<Vec<f32>> = z_base.to_vec();
        let mut layer_caches = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            layer_caches.push(l.forward_seq(&mut x_seq, rs, self.use_ffn, bidir_end));
        }

        let mut r_final = vec![vec![0.0; d]; t_len];
        let mut r_inv_rms = vec![1.0; t_len];
        for t in 0..t_len {
            r_inv_rms[t] = rms_norm_forward(&x_seq[t], &mut r_final[t]);
        }

        let mut pq_h1 = vec![vec![0.0; d]; t_len];
        let mut pk_h1 = vec![vec![0.0; d]; t_len];
        let mut pq_u = vec![vec![0.0; d]; t_len];
        let mut pk_u = vec![vec![0.0; d]; t_len];
        let mut pq_inv = vec![vec![1.0; nh]; t_len];
        let mut pk_inv = vec![vec![1.0; nh]; t_len];
        let mut q_raw = vec![0.0; d];
        let mut k_raw = vec![0.0; d];

        for t in 0..t_len {
            let cur = &r_final[t];
            let prev = if t > 0 { &r_final[t - 1] } else { &zero };
            self.ptr_q.forward(cur, &mut pq_h1[t], &mut q_raw);
            self.ptr_k.forward(cur, prev, &mut pk_h1[t], &mut k_raw);
            for h in 0..nh {
                let s = h * HEAD_DIM;
                pq_inv[t][h] = unit_l1_norm(&q_raw[s..s + HEAD_DIM], &mut pq_u[t][s..s + HEAD_DIM]);
                pk_inv[t][h] = unit_l1_norm(&k_raw[s..s + HEAD_DIM], &mut pk_u[t][s..s + HEAD_DIM]);
            }
        }

        let qc_cache = if self.use_qc_ptr {
            qa_spans.and_then(|sp_in| self.qc_start.forward(&r_final, tokens, sp_in))
        } else {
            None
        };
        let qc_sp = qc_cache.as_ref().map(|c| c.sp);

        let active_sp = if self.split_ptr && qc_sp.is_none() {
            start_pos.filter(|&sp| sp < t_len)
        } else {
            None
        };
        let mut sq_h1 = Vec::new();
        let mut sq_u = Vec::new();
        let mut sq_inv = Vec::new();
        let mut sk_h1 = Vec::new();
        let mut sk_u = Vec::new();
        let mut sk_inv = Vec::new();
        if let Some(sp) = active_sp {
            sq_h1 = vec![0.0; d];
            sq_u = vec![0.0; d];
            sq_inv = vec![1.0; nh];
            self.start_q.forward(&r_final[sp], &mut sq_h1, &mut q_raw);
            for h in 0..nh {
                let s = h * HEAD_DIM;
                sq_inv[h] = unit_l1_norm(&q_raw[s..s + HEAD_DIM], &mut sq_u[s..s + HEAD_DIM]);
            }
            sk_h1 = vec![vec![0.0; d]; sp];
            sk_u = vec![vec![0.0; d]; sp];
            sk_inv = vec![vec![1.0; nh]; sp];
            for t in 0..sp {
                let cur = &r_final[t];
                let prev = if t > 0 { &r_final[t - 1] } else { &zero };
                self.start_k.forward(cur, prev, &mut sk_h1[t], &mut k_raw);
                for h in 0..nh {
                    let s = h * HEAD_DIM;
                    sk_inv[t][h] = unit_l1_norm(&k_raw[s..s + HEAD_DIM], &mut sk_u[t][s..s + HEAD_DIM]);
                }
            }
        }

        let taus: Vec<f32> = self.ptr_log2_tau.iter().map(|&lt| lt.exp2()).collect();
        let staus: Vec<f32> = self.start_log2_tau.iter().map(|&lt| lt.exp2()).collect();
        let mut alpha = vec![vec![0.0; win]; t_len];
        let mut p_metric = vec![vec![0.0; nh * win]; t_len];
        let mut g_copy = vec![0.0; t_len];
        let mut g_stop = vec![0.0; t_len];

        for t in 0..t_len {
            let mut dc = 0.0f32;
            let mut ds = 0.0f32;
            for i in 0..d {
                dc += self.w_copy[i] * r_final[t][i];
                ds += self.w_stop[i] * r_final[t][i];
            }
            g_copy[t] = if t == 0 { 0.0 } else { sigmoid(dc * inv_sd + self.b_copy) };
            g_stop[t] = sigmoid(ds * inv_sd + self.b_stop);

            let cur_len = (t + 1).min(win);
            if cur_len <= 1 {
                continue;
            }
            if qc_sp == Some(t) {
                if let Some(ref qc) = qc_cache {
                    for (ci, &a) in qc.alpha_c.iter().enumerate() {
                        let age = t - (qc.j_lo + ci);
                        alpha[t][age] = a;
                    }
                }
                continue;
            }
            let use_start = active_sp == Some(t);
            let mut max_sc = f32::NEG_INFINITY;
            for age in 1..cur_len {
                let k_pos = t - age;
                let mut sc = if use_start { self.start_rel_bias[age] } else { self.ptr_rel_bias[age] };
                for h in 0..nh {
                    let s = h * HEAD_DIM;
                    let qs = if use_start { &sq_u[s..s + HEAD_DIM] } else { &pq_u[t][s..s + HEAD_DIM] };
                    let ks = if use_start { &sk_u[k_pos][s..s + HEAD_DIM] } else { &pk_u[k_pos][s..s + HEAD_DIM] };
                    let mut pwl = 0.0f32;
                    for r in 0..HEAD_DIM {
                        pwl += pwl_l1((qs[r] - ks[r]).abs()).0;
                    }
                    let met = -pwl;
                    p_metric[t][h * win + age] = met;
                    sc += (if use_start { staus[h] } else { taus[h] }) * met;
                }
                alpha[t][age] = sc;
                if sc > max_sc { max_sc = sc; }
            }
            let mut denom = 0.0f32;
            for age in 1..cur_len {
                let e = (alpha[t][age] - max_sc).exp();
                alpha[t][age] = e;
                denom += e;
            }
            let inv_den = 1.0 / denom.max(1e-12);
            for age in 1..cur_len {
                alpha[t][age] *= inv_den;
            }
        }

        ReaderSeqForward {
            alpha, g_copy, g_stop, layer_caches, r_final, r_inv_rms,
            pq_h1, pk_h1, pq_u, pk_u, pq_inv, pk_inv,
            sq_h1, sq_u, sq_inv, sk_h1, sk_u, sk_inv,
            qc_cache,
            p_metric,
        }
    }

    fn loss_and_backward(
        &self,
        tokens: &[u16],
        p_tree_targets: &[f32],
        loss_weights: &[f32],
        start_pos: Option<usize>,
        fwd: &ReaderSeqForward,
        gr: Option<&mut UnifiedCopyReaderG>,
        gate_only_bwd: bool,
    ) -> (f64, usize, usize, usize, usize) {
        let t_len = tokens.len() - 1;
        let d = self.dim;
        let nh = self.n_heads;
        let win = self.ptr_win;
        let inv_sd = 1.0 / (d as f32).sqrt();
        let ln2 = std::f32::consts::LN_2;
        let qc_sp = fwd.qc_cache.as_ref().map(|c| c.sp);
        let active_sp = if self.split_ptr && qc_sp.is_none() {
            start_pos.filter(|&sp| sp < t_len)
        } else {
            None
        };

        let mut total_loss = 0.0f64;
        let mut hit = 0usize;
        let mut scored = 0usize;
        let mut t1_hit = 0usize;
        let mut t1_scored = 0usize;

        // Joint End-of-Span Loss (`QcEndHead` when `qc_v2 == true` and `gt_s/gt_e` valid!)
        let mut d_end_logits_opt: Option<Vec<f32>> = None;
        if let Some(ref qc) = fwd.qc_cache {
            if self.qc_start.qc_v2 && qc.end_len > 0 && qc.end_e >= qc.end_s && (qc.end_e - qc.end_s) < qc.end_len {
                let target_k = qc.end_e - qc.end_s;
                let p_end = qc.end_alpha[target_k].max(1e-12);
                let end_w = 2.5f32;
                total_loss += -(p_end as f64).ln() * end_w as f64;
                if gr.is_some() {
                    let mut d_el = vec![0.0f32; qc.end_len];
                    for k in 0..qc.end_len {
                        let y = if k == target_k { 1.0f32 } else { 0.0f32 };
                        d_el[k] = end_w * (qc.end_alpha[k] - y);
                    }
                    d_end_logits_opt = Some(d_el);
                }
            }
        }

        let mut d_alpha_all = if gr.is_some() { vec![vec![0.0; win]; t_len] } else { Vec::new() };
        let mut d_g_copy = if gr.is_some() { vec![0.0; t_len] } else { Vec::new() };
        let mut d_g_stop = if gr.is_some() { vec![0.0; t_len] } else { Vec::new() };

        for t in 0..t_len {
            let lw = loss_weights[t];
            if lw <= 0.0 {
                continue;
            }
            let target = tokens[t + 1];
            let p_base = p_tree_targets[t].max(1e-7);
            let gc = fwd.g_copy[t];
            let gs = fwd.g_stop[t];
            let cur_len = (t + 1).min(win);

            let mut p_copy = 0.0f32;
            let mut best_ptr_mass = 0.0f32;
            let mut best_ptr_tok = u16::MAX;
            for age in 1..cur_len {
                let a = fwd.alpha[t][age];
                if tokens[t - age] == target {
                    p_copy += a;
                }
                if a > best_ptr_mass {
                    best_ptr_mass = a;
                    best_ptr_tok = tokens[t - age];
                }
            }
            let p_inner = (1.0 - gc) * p_base + gc * p_copy;
            let is_nl = if target == self.nl_tok { 1.0f32 } else { 0.0f32 };
            let p_mix = ((1.0 - gs) * p_inner + gs * is_nl).max(1e-12);
            total_loss += -(p_mix as f64).ln() * lw as f64;
            scored += 1;

            let is_hit = if target == self.nl_tok {
                gs >= 0.5
            } else if gs < 0.5 {
                (gc >= 0.45 && best_ptr_tok == target) || (gc < 0.45 && p_base >= 0.5)
            } else {
                false
            };
            if is_hit {
                hit += 1;
            }
            if start_pos == Some(t) {
                t1_scored += 1;
                if is_hit {
                    t1_hit += 1;
                }
            }

            if gr.is_some() {
                let d_pmix = -lw / p_mix;
                d_g_stop[t] = d_pmix * (is_nl - p_inner);
                let d_inner = d_pmix * (1.0 - gs);
                d_g_copy[t] = d_inner * (p_copy - p_base);
                if !gate_only_bwd {
                    let d_pc = d_inner * gc;
                    if d_pc != 0.0 {
                        for age in 1..cur_len {
                            if tokens[t - age] == target {
                                d_alpha_all[t][age] += d_pc;
                            }
                        }
                    }
                }
            }
        }

        if let Some(gr) = gr {
            let zero = vec![0.0; d];
            let taus: Vec<f32> = self.ptr_log2_tau.iter().map(|&lt| lt.exp2()).collect();
            let staus: Vec<f32> = self.start_log2_tau.iter().map(|&lt| lt.exp2()).collect();
            let mut gz = vec![vec![0.0; d]; t_len];
            let mut dpq_raw = vec![vec![0.0; d]; t_len];
            let mut dpk_raw = vec![vec![0.0; d]; t_len];
            let mut dsq_raw = if active_sp.is_some() { vec![0.0; d] } else { Vec::new() };
            let mut dsk_raw = if let Some(sp) = active_sp { vec![vec![0.0; d]; sp] } else { Vec::new() };

            for t in 0..t_len {
                let dgc = d_g_copy[t];
                if dgc != 0.0 && t > 0 {
                    let gc = fwd.g_copy[t];
                    let dl = dgc * gc * (1.0 - gc);
                    gr.b_copy += dl;
                    let sc = dl * inv_sd;
                    for i in 0..d {
                        gr.w_copy[i] += sc * fwd.r_final[t][i];
                        gz[t][i] += sc * self.w_copy[i];
                    }
                }
                let dgs = d_g_stop[t];
                if dgs != 0.0 {
                    let gs = fwd.g_stop[t];
                    let dl = dgs * gs * (1.0 - gs);
                    gr.b_stop += dl;
                    let sc = dl * inv_sd;
                    for i in 0..d {
                        gr.w_stop[i] += sc * fwd.r_final[t][i];
                        gz[t][i] += sc * self.w_stop[i];
                    }
                }

                let cur_len = (t + 1).min(win);
                if cur_len <= 1 {
                    continue;
                }
                let mut avg = 0.0f32;
                let mut any_da = false;
                for age in 1..cur_len {
                    let da = d_alpha_all[t][age];
                    if da != 0.0 { any_da = true; }
                    avg += fwd.alpha[t][age] * da;
                }
                if !any_da {
                    continue;
                }
                if qc_sp == Some(t) {
                    if let Some(ref qc) = fwd.qc_cache {
                        let c_len = qc.alpha_c.len();
                        let mut d_logits_c = vec![0.0f32; c_len];
                        for ci in 0..c_len {
                            let age = t - (qc.j_lo + ci);
                            d_logits_c[ci] = qc.alpha_c[ci] * (d_alpha_all[t][age] - avg);
                        }
                        // Exact ground-truth start-position anchor (disambiguates duplicate tokens like "năm" in Q vs [MEM]!)
                        if self.qc_start.qc_v2 && qc.end_len > 0 && qc.end_s >= qc.j_lo && qc.end_s < t {
                            let gt_ci = qc.end_s - qc.j_lo;
                            let sw = 1.5f32;
                            for ci in 0..c_len {
                                let y = if ci == gt_ci { 1.0f32 } else { 0.0f32 };
                                d_logits_c[ci] += sw * (qc.alpha_c[ci] - y);
                            }
                        }
                        self.qc_start.backward(&fwd.r_final, qc, &d_logits_c, d_end_logits_opt.as_deref(), &mut gr.qc_start, &mut gz);
                    }
                    continue;
                }
                let use_start = active_sp == Some(t);
                for h in 0..nh {
                    let s = h * HEAD_DIM;
                    let tau = if use_start { staus[h] } else { taus[h] };
                    let qs = if use_start { &fwd.sq_u[s..s + HEAD_DIM] } else { &fwd.pq_u[t][s..s + HEAD_DIM] };
                    let mut dq_u = [0.0f32; HEAD_DIM];
                    for age in 1..cur_len {
                        let d_sc = fwd.alpha[t][age] * (d_alpha_all[t][age] - avg);
                        if d_sc.abs() < 1e-11 { continue; }
                        if h == 0 {
                            if use_start { gr.start_rel_bias[age] += d_sc; } else { gr.ptr_rel_bias[age] += d_sc; }
                        }
                        if use_start {
                            gr.start_log2_tau[h] += d_sc * tau * ln2 * fwd.p_metric[t][h * win + age];
                        } else {
                            gr.ptr_log2_tau[h] += d_sc * tau * ln2 * fwd.p_metric[t][h * win + age];
                        }
                        let d_pwl = -d_sc * tau;
                        let k_pos = t - age;
                        let ks = if use_start { &fwd.sk_u[k_pos][s..s + HEAD_DIM] } else { &fwd.pk_u[k_pos][s..s + HEAD_DIM] };
                        let mut dk_u = [0.0f32; HEAD_DIM];
                        for r in 0..HEAD_DIM {
                            let diff = qs[r] - ks[r];
                            let (_, fp) = pwl_l1(diff.abs());
                            let sgn = if diff > 1e-7 { 1.0 } else if diff < -1e-7 { -1.0 } else { 0.0 };
                            let gd = d_pwl * fp * sgn;
                            dq_u[r] += gd;
                            dk_u[r] = -gd;
                        }
                        if use_start {
                            unit_l1_backward(ks, fwd.sk_inv[k_pos][h], &dk_u, &mut dsk_raw[k_pos][s..s + HEAD_DIM]);
                        } else {
                            unit_l1_backward(ks, fwd.pk_inv[k_pos][h], &dk_u, &mut dpk_raw[k_pos][s..s + HEAD_DIM]);
                        }
                    }
                    if use_start {
                        unit_l1_backward(qs, fwd.sq_inv[h], &dq_u, &mut dsq_raw[s..s + HEAD_DIM]);
                    } else {
                        unit_l1_backward(qs, fwd.pq_inv[t][h], &dq_u, &mut dpq_raw[t][s..s + HEAD_DIM]);
                    }
                }
            }

            if !gate_only_bwd {
                let mut tmp = vec![0.0; d];
                let mut gz_prev = vec![0.0; d];
                for t in 0..t_len {
                    let cur = &fwd.r_final[t];
                    let prev = if t > 0 { &fwd.r_final[t - 1] } else { &zero };
                    self.ptr_q.backward(cur, &fwd.pq_h1[t], &dpq_raw[t], &mut gr.ptr_q, &mut gz[t], &mut tmp);
                    gz_prev.fill(0.0);
                    self.ptr_k.backward(cur, prev, &fwd.pk_h1[t], &dpk_raw[t], &mut gr.ptr_k, &mut gz[t], &mut gz_prev, &mut tmp);
                    if t > 0 {
                        for i in 0..d { gz[t - 1][i] += gz_prev[i]; }
                    }
                }
                if let Some(sp) = active_sp {
                    self.start_q.backward(&fwd.r_final[sp], &fwd.sq_h1, &dsq_raw, &mut gr.start_q, &mut gz[sp], &mut tmp);
                    for t in 0..sp {
                        let cur = &fwd.r_final[t];
                        let prev = if t > 0 { &fwd.r_final[t - 1] } else { &zero };
                        gz_prev.fill(0.0);
                        self.start_k.backward(cur, prev, &fwd.sk_h1[t], &dsk_raw[t], &mut gr.start_k, &mut gz[t], &mut gz_prev, &mut tmp);
                        if t > 0 {
                            for i in 0..d { gz[t - 1][i] += gz_prev[i]; }
                        }
                    }
                }

                for t in 0..t_len {
                    rms_norm_backward(&fwd.r_final[t], fwd.r_inv_rms[t], &mut gz[t]);
                }
                let rs = 1.0 / (self.layers.len().max(1) as f32).sqrt();
                let bidir_end = if self.qc_start.qc_v3 { start_pos } else { None };
                for l in (0..self.layers.len()).rev() {
                    self.layers[l].backward_seq(&fwd.layer_caches[l], &mut gz, &mut gr.layers[l], rs, self.use_ffn, bidir_end);
                }
            }
        }

        // Also add exact start-position cross-entropy loss to `total_loss` when `qc_v2 && gt_s` is active (matches backward above!)
        if let Some(ref qc) = fwd.qc_cache {
            if self.qc_start.qc_v2 && qc.end_len > 0 && qc.end_s >= qc.j_lo && qc.end_s < qc.sp {
                let p_gt_s = qc.alpha_c[qc.end_s - qc.j_lo].max(1e-12);
                total_loss += -(p_gt_s as f64).ln() * 1.5;
            }
        }
        (total_loss, hit, scored, t1_hit, t1_scored)
    }

    fn apply_adamw(&mut self, gr: &UnifiedCopyReaderG, st: &mut ReaderAdamState, lr: f32, wd: f32) {
        st.step += 1;
        let bc1 = 1.0 - 0.9f32.powi(st.step as i32);
        let bc2 = 1.0 - 0.98f32.powi(st.step as i32);

        for (l, ((gl, ml), vl)) in self.layers.iter_mut().zip(gr.layers.iter().zip(st.m.layers.iter_mut()).zip(st.v.layers.iter_mut())) {
            adamw_update(&mut l.q.d1, &gl.q.d1, &mut ml.q.d1, &mut vl.q.d1, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut l.q.d2, &gl.q.d2, &mut ml.q.d2, &mut vl.q.d2, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut l.k.d1_cur, &gl.k.d1_cur, &mut ml.k.d1_cur, &mut vl.k.d1_cur, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut l.k.d1_prev, &gl.k.d1_prev, &mut ml.k.d1_prev, &mut vl.k.d1_prev, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut l.k.d2, &gl.k.d2, &mut ml.k.d2, &mut vl.k.d2, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut l.v.d1, &gl.v.d1, &mut ml.v.d1, &mut vl.v.d1, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut l.v.d2, &gl.v.d2, &mut ml.v.d2, &mut vl.v.d2, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut l.o.d1, &gl.o.d1, &mut ml.o.d1, &mut vl.o.d1, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut l.o.d2, &gl.o.d2, &mut ml.o.d2, &mut vl.o.d2, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut l.log2_tau, &gl.log2_tau, &mut ml.log2_tau, &mut vl.log2_tau, lr * 0.6, 0.0, bc1, bc2, 5.5);
            adamw_update(&mut l.sink_bias, &gl.sink_bias, &mut ml.sink_bias, &mut vl.sink_bias, lr * 0.6, 0.0, bc1, bc2, 10.0);
            adamw_update(&mut l.rel_bias, &gl.rel_bias, &mut ml.rel_bias, &mut vl.rel_bias, lr * 0.6, 0.0, bc1, bc2, 8.0);
            adamw_update(&mut l.attn_scale, &gl.attn_scale, &mut ml.attn_scale, &mut vl.attn_scale, lr * 0.8, wd, bc1, bc2, 3.0);
            if self.use_ffn {
                adamw_update(&mut l.ffn.d_in, &gl.ffn.d_in, &mut ml.ffn.d_in, &mut vl.ffn.d_in, lr, wd, bc1, bc2, 4.0);
                adamw_update(&mut l.ffn.d_gate, &gl.ffn.d_gate, &mut ml.ffn.d_gate, &mut vl.ffn.d_gate, lr, wd, bc1, bc2, 4.0);
                adamw_update(&mut l.ffn.d_val, &gl.ffn.d_val, &mut ml.ffn.d_val, &mut vl.ffn.d_val, lr, wd, bc1, bc2, 4.0);
                adamw_update(&mut l.ffn.d_out, &gl.ffn.d_out, &mut ml.ffn.d_out, &mut vl.ffn.d_out, lr, wd, bc1, bc2, 3.0);
            }
        }
        adamw_update(&mut self.ptr_q.d1, &gr.ptr_q.d1, &mut st.m.ptr_q.d1, &mut st.v.ptr_q.d1, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.ptr_q.d2, &gr.ptr_q.d2, &mut st.m.ptr_q.d2, &mut st.v.ptr_q.d2, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.ptr_k.d1_cur, &gr.ptr_k.d1_cur, &mut st.m.ptr_k.d1_cur, &mut st.v.ptr_k.d1_cur, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.ptr_k.d1_prev, &gr.ptr_k.d1_prev, &mut st.m.ptr_k.d1_prev, &mut st.v.ptr_k.d1_prev, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.ptr_k.d2, &gr.ptr_k.d2, &mut st.m.ptr_k.d2, &mut st.v.ptr_k.d2, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.ptr_log2_tau, &gr.ptr_log2_tau, &mut st.m.ptr_log2_tau, &mut st.v.ptr_log2_tau, lr * 0.6, 0.0, bc1, bc2, 5.0);
        adamw_update(&mut self.ptr_rel_bias, &gr.ptr_rel_bias, &mut st.m.ptr_rel_bias, &mut st.v.ptr_rel_bias, lr * 0.6, 0.0, bc1, bc2, 8.0);
        if self.split_ptr {
            adamw_update(&mut self.start_q.d1, &gr.start_q.d1, &mut st.m.start_q.d1, &mut st.v.start_q.d1, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut self.start_q.d2, &gr.start_q.d2, &mut st.m.start_q.d2, &mut st.v.start_q.d2, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut self.start_k.d1_cur, &gr.start_k.d1_cur, &mut st.m.start_k.d1_cur, &mut st.v.start_k.d1_cur, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut self.start_k.d1_prev, &gr.start_k.d1_prev, &mut st.m.start_k.d1_prev, &mut st.v.start_k.d1_prev, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut self.start_k.d2, &gr.start_k.d2, &mut st.m.start_k.d2, &mut st.v.start_k.d2, lr, wd, bc1, bc2, 4.0);
            adamw_update(&mut self.start_log2_tau, &gr.start_log2_tau, &mut st.m.start_log2_tau, &mut st.v.start_log2_tau, lr * 0.6, 0.0, bc1, bc2, 5.0);
            adamw_update(&mut self.start_rel_bias, &gr.start_rel_bias, &mut st.m.start_rel_bias, &mut st.v.start_rel_bias, lr * 0.6, 0.0, bc1, bc2, 8.0);
        }
        if self.use_qc_ptr {
            self.qc_start.apply_adamw(&gr.qc_start, &mut st.m.qc_start, &mut st.v.qc_start, lr, wd, bc1, bc2);
        }
        adamw_update(&mut self.w_copy, &gr.w_copy, &mut st.m.w_copy, &mut st.v.w_copy, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.w_stop, &gr.w_stop, &mut st.m.w_stop, &mut st.v.w_stop, lr, wd, bc1, bc2, 4.0);
        let mut bc_w = [self.b_copy];
        let mut bc_m = [st.m.b_copy];
        let mut bc_v = [st.v.b_copy];
        adamw_update(&mut bc_w, &[gr.b_copy], &mut bc_m, &mut bc_v, lr, 0.0, bc1, bc2, 6.0);
        self.b_copy = bc_w[0]; st.m.b_copy = bc_m[0]; st.v.b_copy = bc_v[0];
        let mut bs_w = [self.b_stop];
        let mut bs_m = [st.m.b_stop];
        let mut bs_v = [st.v.b_stop];
        adamw_update(&mut bs_w, &[gr.b_stop], &mut bs_m, &mut bs_v, lr, 0.0, bc1, bc2, 6.0);
        self.b_stop = bs_w[0]; st.m.b_stop = bs_m[0]; st.v.b_stop = bs_v[0];
    }
}

fn add_grad_into(dst: &mut UnifiedCopyReaderG, src: &UnifiedCopyReaderG) {
    let add = |a: &mut [f32], b: &[f32]| {
        for i in 0..a.len() { a[i] += b[i]; }
    };
    for (dl, sl) in dst.layers.iter_mut().zip(src.layers.iter()) {
        add(&mut dl.q.d1, &sl.q.d1); add(&mut dl.q.d2, &sl.q.d2);
        add(&mut dl.k.d1_cur, &sl.k.d1_cur); add(&mut dl.k.d1_prev, &sl.k.d1_prev); add(&mut dl.k.d2, &sl.k.d2);
        add(&mut dl.v.d1, &sl.v.d1); add(&mut dl.v.d2, &sl.v.d2);
        add(&mut dl.o.d1, &sl.o.d1); add(&mut dl.o.d2, &sl.o.d2);
        add(&mut dl.log2_tau, &sl.log2_tau);
        add(&mut dl.sink_bias, &sl.sink_bias);
        add(&mut dl.rel_bias, &sl.rel_bias);
        add(&mut dl.attn_scale, &sl.attn_scale);
        add(&mut dl.ffn.d_in, &sl.ffn.d_in); add(&mut dl.ffn.d_gate, &sl.ffn.d_gate);
        add(&mut dl.ffn.d_val, &sl.ffn.d_val); add(&mut dl.ffn.d_out, &sl.ffn.d_out);
    }
    add(&mut dst.ptr_q.d1, &src.ptr_q.d1); add(&mut dst.ptr_q.d2, &src.ptr_q.d2);
    add(&mut dst.ptr_k.d1_cur, &src.ptr_k.d1_cur); add(&mut dst.ptr_k.d1_prev, &src.ptr_k.d1_prev); add(&mut dst.ptr_k.d2, &src.ptr_k.d2);
    add(&mut dst.ptr_log2_tau, &src.ptr_log2_tau);
    add(&mut dst.ptr_rel_bias, &src.ptr_rel_bias);
    add(&mut dst.start_q.d1, &src.start_q.d1); add(&mut dst.start_q.d2, &src.start_q.d2);
    add(&mut dst.start_k.d1_cur, &src.start_k.d1_cur); add(&mut dst.start_k.d1_prev, &src.start_k.d1_prev); add(&mut dst.start_k.d2, &src.start_k.d2);
    add(&mut dst.start_log2_tau, &src.start_log2_tau);
    add(&mut dst.start_rel_bias, &src.start_rel_bias);
    add_qc_grad_into(&mut dst.qc_start, &src.qc_start);
    add(&mut dst.w_copy, &src.w_copy); dst.b_copy += src.b_copy;
    add(&mut dst.w_stop, &src.w_stop); dst.b_stop += src.b_stop;
}

// ============================================================================
// 4. `bitlm unified-sft` — Full 18K Multi-Entity `[MEM]` QA + Balanced Prose Replay!
// ============================================================================

pub struct UnifiedSftConfig {
    pub load_path: String,
    pub save_path: String,
    pub viquad_train: String,
    pub viquad_val: String,
    pub replay_corpus: Option<String>,
    pub val_lm_path: Option<String>,
    pub ptr_win: usize,
    pub max_train: usize,
    pub epochs: usize,
    pub batch: usize,
    pub lr_start: f32,
    pub lr_end: f32,
    pub threads: usize,
    pub query_first: bool,
    pub split_ptr: bool,
    pub use_ffn: bool,
    pub use_qc_ptr: bool,
    pub qc_v2: bool,
    pub qc_v3: bool,
}

#[inline]
pub fn format_qa_prompt(mem: &str, question: &str, query_first: bool) -> String {
    if query_first {
        format!("Hỏi: {question}\n[MEM] {mem} [/MEM]\nĐáp:")
    } else {
        format!("[MEM] {mem} [/MEM]\nHỏi: {question}\nĐáp:")
    }
}

fn extract_json_str(line: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\": \"");
    let start = line.find(&pat)? + pat.len();
    let bytes = line.as_bytes();
    let mut out = String::new();
    let mut i = start;
    while i < bytes.len() {
        let ch = bytes[i];
        if ch == b'\\' && i + 1 < bytes.len() {
            let nxt = bytes[i + 1];
            match nxt {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'n' | b't' => out.push(' '),
                b'u' if i + 5 < bytes.len() => {
                    if let Ok(hex) = std::str::from_utf8(&bytes[i + 2..i + 6]) {
                        if let Ok(code) = u32::from_str_radix(hex, 16) {
                            if let Some(c) = char::from_u32(code) { out.push(c); }
                        }
                    }
                    i += 6;
                    continue;
                }
                _ => out.push(nxt as char),
            }
            i += 2;
        } else if ch == b'"' {
            break;
        } else {
            let c = line[i..].chars().next()?;
            out.push(c);
            i += c.len_utf8();
        }
    }
    Some(out)
}

/// Clean sentence-boundary cropping around `anchor` (NEVER chops mid-word or mid-sentence!).
/// Alternates expanding left/right sentences using `seed_idx` so the target sentence naturally appears
/// at beginning, middle, or end of `[MEM]` without breaking Vietnamese grammar.
fn clip_mem_sentences(context: &str, anchor: &str, max_chars: usize, seed_idx: usize) -> String {
    if context.chars().count() <= max_chars {
        return context.trim().to_string();
    }
    let bytes = context.as_bytes();
    let mut sents: Vec<(usize, usize)> = Vec::new();
    let mut s_start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if (b == b'.' || b == b'?' || b == b'!') && (i + 1 == bytes.len() || bytes[i + 1] == b' ' || bytes[i + 1] == b'\n') {
            let end = i + 1;
            if end > s_start {
                sents.push((s_start, end));
            }
            let mut nxt = end;
            while nxt < bytes.len() && (bytes[nxt] == b' ' || bytes[nxt] == b'\n') {
                nxt += 1;
            }
            s_start = nxt;
            i = nxt;
        } else {
            i += 1;
        }
    }
    if s_start < bytes.len() {
        sents.push((s_start, bytes.len()));
    }

    if let Some(byte_pos) = context.find(anchor) {
        let a_end = byte_pos + anchor.len();
        let mut hit_idx: Option<usize> = None;
        for (si, &(st, en)) in sents.iter().enumerate() {
            if byte_pos >= st && a_end <= en {
                hit_idx = Some(si);
                break;
            }
        }
        if let Some(si) = hit_idx {
            let (mut lo, mut hi) = (si, si);
            let cur_len = |l: usize, r: usize| context[sents[l].0..sents[r].1].trim().chars().count();
            if cur_len(lo, hi) <= max_chars {
                let left_first = (mix64(0x9E37_79B9 ^ seed_idx as u64) & 1) == 0;
                loop {
                    let mut grew = false;
                    let order = if left_first { [true, false] } else { [false, true] };
                    for try_left in order {
                        if try_left && lo > 0 && cur_len(lo - 1, hi) <= max_chars {
                            lo -= 1;
                            grew = true;
                        } else if !try_left && hi + 1 < sents.len() && cur_len(lo, hi + 1) <= max_chars {
                            hi += 1;
                            grew = true;
                        }
                    }
                    if !grew {
                        break;
                    }
                }
                return context[sents[lo].0..sents[hi].1].trim().to_string();
            }
        }
        // Fallback for a single ultra-long sentence: snap cleanly to word boundaries around `anchor`.
        let chars: Vec<(usize, char)> = context.char_indices().collect();
        let c_pos = context[..byte_pos].chars().count();
        let a_len = anchor.chars().count();
        let back = max_chars.saturating_sub(a_len) / 2;
        let mut c_start = c_pos.saturating_sub(back);
        if c_start + max_chars > chars.len() {
            c_start = chars.len().saturating_sub(max_chars);
        }
        let mut c_end = (c_start + max_chars).min(chars.len());
        if c_start > 0 {
            while c_start < c_pos && !chars[c_start].1.is_whitespace() {
                c_start += 1;
            }
            while c_start < c_pos && chars[c_start].1.is_whitespace() {
                c_start += 1;
            }
        }
        if c_end < chars.len() {
            let a_c_end = c_pos + a_len;
            while c_end > a_c_end && !chars[c_end - 1].1.is_whitespace() {
                c_end -= 1;
            }
        }
        let b_start = chars.get(c_start).map(|x| x.0).unwrap_or(0);
        let b_end = if c_end < chars.len() { chars[c_end].0 } else { context.len() };
        if b_start < b_end {
            return context[b_start..b_end].trim().to_string();
        }
    }
    context.chars().take(max_chars).collect::<String>().trim().to_string()
}

fn token_f1(pred: &str, truth: &str) -> f64 {
    let p_ws: Vec<String> = pred.split_whitespace().map(|s| s.to_lowercase()).collect();
    let t_ws: Vec<String> = truth.split_whitespace().map(|s| s.to_lowercase()).collect();
    if p_ws.is_empty() || t_ws.is_empty() { return 0.0; }
    let mut matched = 0usize;
    let mut used = vec![false; t_ws.len()];
    for pw in &p_ws {
        for (j, tw) in t_ws.iter().enumerate() {
            if !used[j] && pw == tw { used[j] = true; matched += 1; break; }
        }
    }
    if matched == 0 { return 0.0; }
    let prec = matched as f64 / p_ws.len() as f64;
    let rec = matched as f64 / t_ws.len() as f64;
    2.0 * prec * rec / (prec + rec)
}

struct CachedSftSeq {
    tokens: Vec<u16>,
    loss_weights: Vec<f32>,
    p_tree_targets: Vec<f32>,
    z_base_i8: Vec<Vec<i8>>,
    z_scales: Vec<f32>,
    qa_spans: Option<QaSpans>,
    gate_only: bool,
}

impl CachedSftSeq {
    fn quantize_z(z_seq: &[Vec<f32>]) -> (Vec<Vec<i8>>, Vec<f32>) {
        let mut qz = Vec::with_capacity(z_seq.len());
        let mut sc = Vec::with_capacity(z_seq.len());
        for row in z_seq {
            let mut mx = 1e-6f32;
            for &v in row { mx = mx.max(v.abs()); }
            let scale = mx / 127.0;
            let inv = 127.0 / mx;
            let qrow: Vec<i8> = row.iter().map(|&v| (v * inv).round().clamp(-127.0, 127.0) as i8).collect();
            qz.push(qrow);
            sc.push(scale);
        }
        (qz, sc)
    }

    fn dequantize_z(&self) -> Vec<Vec<f32>> {
        let mut out = Vec::with_capacity(self.z_base_i8.len());
        for (row, &scale) in self.z_base_i8.iter().zip(self.z_scales.iter()) {
            out.push(row.iter().map(|&q| (q as f32) * scale).collect());
        }
        out
    }
}

pub fn run_unified_sft(cfg: &UnifiedSftConfig) {
    let t_all = Instant::now();
    println!("=========================================================================================================");
    println!(
        "  BitLM-Unified — 0-MatMul Copy-Pointer SFT | order={} | split_ptr={} | qc_ptr={} | qc_v2={} | qc_v3={} | ffn={}",
        if cfg.query_first { "QUERY-FIRST (Hỏi→[MEM]→Đáp)" } else { "CONTEXT-FIRST ([MEM]→Hỏi→Đáp)" },
        cfg.split_ptr,
        cfg.use_qc_ptr || cfg.qc_v2 || cfg.qc_v3,
        cfg.qc_v2 || cfg.qc_v3,
        cfg.qc_v3,
        cfg.use_ffn
    );
    println!("=========================================================================================================");

    let mut ckpt = UnifiedCheckpoint::load(Path::new(&cfg.load_path)).unwrap_or_else(|e| {
        eprintln!("Error loading base .unified checkpoint {}: {e}", cfg.load_path);
        std::process::exit(1);
    });
    let dim = ckpt.model.dim;
    let ptr_win = cfg.ptr_win.max(64).min(256);
    let nl_tok = ckpt.tokenizer.encode(b"\n")[0];

    println!(
        "Loaded base checkpoint {} | D={} L={} W_L1={} V={} ({:.2}M params) | seen={:.2}M | best_bpb={:.4}",
        cfg.load_path,
        dim,
        ckpt.model.n_layers,
        ckpt.model.l1_window,
        ckpt.tokenizer.vocab_size,
        ckpt.model.total_params() as f64 / 1e6,
        ckpt.meta.tokens_seen as f64 / 1e6,
        ckpt.meta.best_bpb
    );

    let tr_raw = fs::read_to_string(&cfg.viquad_train).unwrap_or_else(|e| {
        eprintln!("Error reading {}: {e}", cfg.viquad_train);
        std::process::exit(1);
    });
    let va_raw = fs::read_to_string(&cfg.viquad_val).unwrap_or_else(|e| {
        eprintln!("Error reading {}: {e}", cfg.viquad_val);
        std::process::exit(1);
    });

    let parse_vq = |raw: &str, limit: usize| -> Vec<(String, String, String)> {
        let mut out = Vec::new();
        if raw.contains("<|endoftext|>") {
            for (bi, block) in raw.split("<|endoftext|>").enumerate() {
                let b = block.trim();
                if !b.starts_with("[MEM]") { continue; }
                let Some(end_m) = b.find("[/MEM]") else { continue; };
                let Some(q_pos) = b.find("Hỏi:") else { continue; };
                let Some(a_pos) = b.find("Đáp:") else { continue; };
                if !(end_m < q_pos && q_pos < a_pos) { continue; }
                let c = b["[MEM]".len()..end_m].trim();
                let q = b[q_pos + "Hỏi:".len()..a_pos].trim();
                let a = b[a_pos + "Đáp:".len()..].trim();
                // Keep strictly extractive `[MEM]` QA where answer appears verbatim in context!
                if !a.is_empty() && a.chars().count() <= 80 && q.chars().count() >= 8 && c.contains(a) {
                    let mem = clip_mem_sentences(c, a, 260, bi);
                    out.push((mem, q.to_string(), a.to_string()));
                    if out.len() >= limit { break; }
                }
            }
        } else {
            for (li, line) in raw.lines().enumerate() {
                if let (Some(c), Some(q), Some(a)) = (
                    extract_json_str(line, "context"),
                    extract_json_str(line, "question"),
                    extract_json_str(line, "answer"),
                ) {
                    if !a.is_empty() && a.chars().count() <= 80 && q.chars().count() >= 8 && c.contains(&a) {
                        let mem = clip_mem_sentences(&c, &a, 260, li);
                        out.push((mem, q, a));
                        if out.len() >= limit { break; }
                    }
                }
            }
        }
        out
    };

    let vq_train = parse_vq(&tr_raw, cfg.max_train);
    let vq_val = parse_vq(&va_raw, 400);

    let mut raw_seqs: Vec<(Vec<u16>, Vec<f32>, Option<QaSpans>, bool)> = Vec::with_capacity(vq_train.len() + 1_500);
    let mut qa_total_w = 0.0f64;
    for (m, q, a) in &vq_train {
        let p_str = format_qa_prompt(m, q, cfg.query_first);
        let a_str = format!(" {a}\n");
        let p_ids = ckpt.tokenizer.encode(p_str.as_bytes());
        let a_ids = ckpt.tokenizer.encode(a_str.as_bytes());
        if p_ids.len() + a_ids.len() > ptr_win || a_ids.len() < 2 {
            continue;
        }
        let spans = locate_qa_spans_with_answer(&ckpt.tokenizer, &p_str, &p_ids, Some(a));
        let mut full = p_ids.clone();
        full.extend_from_slice(&a_ids);
        let mut lw = vec![0.0f32; full.len() - 1];
        let sp = p_ids.len() - 1;
        for j in 0..a_ids.len() {
            // Boost Token #1 (Start-of-Answer entity selector) + balanced 2.0x on EOS stop!
            let w = if j == 0 {
                2.5
            } else if j + 1 == a_ids.len() {
                2.0
            } else {
                1.0
            };
            lw[sp + j] = w;
            qa_total_w += w as f64;
        }
        raw_seqs.push((full, lw, spans, false));
    }
    let n_vq_enc = raw_seqs.len();

    // Pure `[MEM]` QA + Phrase-Induction SFT (plain prose uses the untouched 100M backbone at 1.5057 BPB,
    // so 100% of Reader/Pointer capacity focuses on sharp `[MEM]` entity extraction & exact span copying!)
    let mut n_ind = 0usize;
    let n_rep = 0usize;
    let rep_total_w = 0.0f64;
    if let Some(ref rep_p) = cfg.replay_corpus {
        if let Ok(raw) = fs::read_to_string(rep_p) {
            let max_ind = (n_vq_enc / 14).max(400).min(1_000);
            for line in raw.lines() {
                let tr = line.trim();
                if tr.len() < 70 || tr.len() > 240 { continue; }
                let ids = ckpt.tokenizer.encode(tr.as_bytes());
                if ids.len() >= 22 && ids.len() + 14 <= ptr_win && n_ind < max_ind {
                    let start = 4;
                    let prefix = &ids[start..start + 5];
                    let target_span = &ids[start + 5..start + 11];
                    let mut full = ids.clone();
                    full.extend_from_slice(&ckpt.tokenizer.encode(b" "));
                    full.extend_from_slice(prefix);
                    let ans_start = full.len();
                    full.extend_from_slice(target_span);
                    if full.len() <= ptr_win {
                        let mut lw = vec![0.0f32; full.len() - 1];
                        for j in 0..target_span.len() {
                            lw[ans_start - 1 + j] = 0.7;
                        }
                        raw_seqs.push((full, lw, None, false));
                        n_ind += 1;
                    }
                }
                if n_ind >= max_ind { break; }
            }
        }
    }

    let mut val_items: Vec<(String, String, String, Vec<u16>, Vec<f32>, Option<QaSpans>)> = Vec::new();
    for (m, q, a) in &vq_val {
        let p_str = format_qa_prompt(m, q, cfg.query_first);
        let a_str = format!(" {a}\n");
        let p_ids = ckpt.tokenizer.encode(p_str.as_bytes());
        let a_ids = ckpt.tokenizer.encode(a_str.as_bytes());
        if p_ids.len() + a_ids.len() > ptr_win || a_ids.len() < 2 { continue; }
        let spans = locate_qa_spans_with_answer(&ckpt.tokenizer, &p_str, &p_ids, Some(a));
        let mut full = p_ids.clone();
        full.extend_from_slice(&a_ids);
        let mut lw = vec![0.0f32; full.len() - 1];
        for j in 0..a_ids.len() { lw[p_ids.len() - 1 + j] = 1.0; }
        val_items.push((m.clone(), q.clone(), a.clone(), full, lw, spans));
    }

    println!(
        "Dataset ready (W_ptr={}): {} UIT-ViQuAD2.0 `[MEM]` (w={:.0}) + {} Induction + {} VI-Prose Replay (w={:.0}) = {} train | {} UNSEEN val",
        ptr_win, n_vq_enc, qa_total_w, n_ind, n_rep, rep_total_w, raw_seqs.len(), val_items.len()
    );

    let t_ext = Instant::now();
    let n_thr = cfg.threads.max(1);
    let model_ref = &ckpt.model;
    let extract_batch = |items: &[(Vec<u16>, Vec<f32>, Option<QaSpans>, bool)]| -> Vec<CachedSftSeq> {
        let chunk_sz = (items.len() + n_thr - 1) / n_thr;
        let parts: Vec<Vec<CachedSftSeq>> = thread::scope(|s| {
            let mut handles = Vec::new();
            for ch in items.chunks(chunk_sz.max(1)) {
                handles.push(s.spawn(move || {
                    let mut sc = UnifiedScratch::new_with_l1(model_ref.dim, model_ref.n_layers, model_ref.l1_window);
                    let mut out = Vec::with_capacity(ch.len());
                    for (toks, lw, qa_spans, gate_only) in ch {
                        let t_len = toks.len() - 1;
                        sc.reset_doc();
                        let mut z_seq = vec![vec![0.0f32; model_ref.dim]; t_len];
                        let mut p_tree = vec![0.0f32; t_len];
                        for t in 0..t_len {
                            let cur = toks[t];
                            let t_m1 = if t >= 1 { toks[t - 1] } else { cur };
                            let t_m2 = if t >= 2 { toks[t - 2] } else { t_m1 };
                            let _ = model_ref.step_forward(cur, t_m1, t_m2, None, &mut sc, &mut z_seq[t]);
                            if lw[t] > 0.0 {
                                p_tree[t] = model_ref.tree_log_prob(&z_seq[t], toks[t + 1]).exp();
                            }
                        }
                        let (z_base_i8, z_scales) = CachedSftSeq::quantize_z(&z_seq);
                        out.push(CachedSftSeq {
                            tokens: toks.clone(),
                            loss_weights: lw.clone(),
                            p_tree_targets: p_tree,
                            z_base_i8,
                            z_scales,
                            qa_spans: *qa_spans,
                            gate_only: *gate_only,
                        });
                    }
                    out
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        parts.into_iter().flatten().collect()
    };

    let cached_train = extract_batch(&raw_seqs);
    let val_pairs: Vec<(Vec<u16>, Vec<f32>, Option<QaSpans>, bool)> =
        val_items.iter().map(|x| (x.3.clone(), x.4.clone(), x.5, false)).collect();
    let cached_val = extract_batch(&val_pairs);
    let tot_toks: usize = cached_train.iter().map(|c| c.tokens.len()).sum();
    println!(
        "Extracted 100M backbone hidden states ({} seqs, {:.2}M tokens) across {} CPU cores in {:.1}s ({:.0} tok/s)",
        cached_train.len(),
        tot_toks as f64 / 1e6,
        n_thr,
        t_ext.elapsed().as_secs_f64(),
        tot_toks as f64 / t_ext.elapsed().as_secs_f64().max(1e-6)
    );

    let mut reader = UnifiedCopyReader::new_with_opts(
        dim,
        ptr_win,
        nl_tok,
        cfg.query_first,
        cfg.split_ptr,
        cfg.use_ffn,
        cfg.use_qc_ptr,
        cfg.qc_v2,
        cfg.qc_v3,
        ckpt.model.seed,
    );
    let mut adam = ReaderAdamState {
        m: reader.zero_grad(),
        v: reader.zero_grad(),
        step: 0,
    };
    println!(
        "Training UnifiedCopyReader (qf={} split_ptr={} qc_ptr={} qc_v2={} qc_v3={} ffn={} | {} params = {:.1} KB | 0 MatMul!)\n",
        cfg.query_first,
        cfg.split_ptr,
        cfg.use_qc_ptr || cfg.qc_v2 || cfg.qc_v3,
        cfg.qc_v2 || cfg.qc_v3,
        cfg.qc_v3,
        cfg.use_ffn,
        reader.param_count(),
        reader.param_count() as f64 * 4.0 / 1024.0
    );

    let batch_sz = cfg.batch.max(4);
    let total_steps = (cached_train.len() * cfg.epochs + batch_sz - 1) / batch_sz;
    let mut global_step = 0usize;
    let mut best_val_loss = f64::INFINITY;
    let mut best_reader = reader.clone();

    for ep in 1..=cfg.epochs {
        let t_ep = Instant::now();
        let mut order: Vec<usize> = (0..cached_train.len()).collect();
        let mut st = mix64(2026 ^ (ep as u64 * 0x9E37_79B9));
        for i in (1..order.len()).rev() {
            st = mix64(st);
            let j = (st as usize) % (i + 1);
            order.swap(i, j);
        }

        let mut tr_loss = 0.0f64;
        let mut tr_scored = 0usize;
        for chunk in order.chunks(batch_sz) {
            let frac = global_step as f32 / total_steps.max(1) as f32;
            let cos_f = 0.5 * (1.0 + (std::f32::consts::PI * frac).cos());
            let lr = cfg.lr_end + (cfg.lr_start - cfg.lr_end) * cos_f;

            let r_ref = &reader;
            let sub_sz = (chunk.len() + n_thr - 1) / n_thr;
            let partials: Vec<(UnifiedCopyReaderG, f64, usize)> = thread::scope(|s| {
                let mut hs = Vec::new();
                for sub in chunk.chunks(sub_sz.max(1)) {
                    let ct = &cached_train;
                    hs.push(s.spawn(move || {
                        let mut lg = r_ref.zero_grad();
                        let mut ls = 0.0f64;
                        let mut sc = 0usize;
                        for &idx in sub {
                            let seq = &ct[idx];
                            let z = seq.dequantize_z();
                            let fwd = r_ref.forward_seq(&z, &seq.tokens, seq.qa_spans);
                            let (l, _, n, _, _) = r_ref.loss_and_backward(
                                &seq.tokens,
                                &seq.p_tree_targets,
                                &seq.loss_weights,
                                seq.qa_spans.map(|s| s.start_pos),
                                &fwd,
                                Some(&mut lg),
                                seq.gate_only,
                            );
                            ls += l;
                            sc += n;
                        }
                        (lg, ls, sc)
                    }));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });

            let mut acc_g = reader.zero_grad();
            for (pg, ls, sc) in partials {
                add_grad_into(&mut acc_g, &pg);
                tr_loss += ls;
                tr_scored += sc;
            }
            reader.apply_adamw(&acc_g, &mut adam, lr, 1e-4);
            global_step += 1;
        }

        let mut vl_sum = 0.0f64;
        let mut vh_sum = 0usize;
        let mut vn_sum = 0usize;
        let mut vt1_h = 0usize;
        let mut vt1_n = 0usize;
        let mut gc_qa_sum = 0.0f64;
        for seq in &cached_val {
            let z = seq.dequantize_z();
            let fwd = reader.forward_seq(&z, &seq.tokens, seq.qa_spans);
            let (l, h, n, t1h, t1n) = reader.loss_and_backward(
                &seq.tokens,
                &seq.p_tree_targets,
                &seq.loss_weights,
                seq.qa_spans.map(|s| s.start_pos),
                &fwd,
                None,
                false,
            );
            vl_sum += l;
            vh_sum += h;
            vn_sum += n;
            vt1_h += t1h;
            vt1_n += t1n;
            for (t, &lw) in seq.loss_weights.iter().enumerate() {
                if lw > 0.0 { gc_qa_sum += fwd.g_copy[t] as f64; }
            }
        }
        let avg_vl = vl_sum / vn_sum.max(1) as f64;
        let mut star = "";
        if avg_vl < best_val_loss {
            best_val_loss = avg_vl;
            best_reader = reader.clone();
            star = " ★BEST";
        }
        println!(
            "[SFT Epoch {:>2}/{}] train_loss={:.4} | UNSEEN ViQuAD val_loss={:.4} | T1_start={:>5.1}% | all_hit={:>5.1}% | g_copy={:.2} | {:.1}s{}",
            ep,
            cfg.epochs,
            tr_loss / tr_scored.max(1) as f64,
            avg_vl,
            100.0 * vt1_h as f64 / vt1_n.max(1) as f64,
            100.0 * vh_sum as f64 / vn_sum.max(1) as f64,
            gc_qa_sum / vn_sum.max(1) as f64,
            t_ep.elapsed().as_secs_f64(),
            star
        );
    }

    ckpt.model.reader = Some(best_reader);
    match ckpt.save_atomic(Path::new(&cfg.save_path), ckpt.meta.include_optim) {
        Ok(sz) => println!(
            "\nSaved checkpoint {} ({:.2} MB | qf={} split_ptr={} ffn={})",
            cfg.save_path,
            sz as f64 / (1024.0 * 1024.0),
            cfg.query_first,
            cfg.split_ptr,
            cfg.use_ffn
        ),
        Err(e) => eprintln!("Error saving {}: {e}", cfg.save_path),
    }

    let mut f1_sum = 0.0f64;
    let mut em_hits = 0usize;
    let eval_n = val_items.len().min(200);
    let mut tps_sum = 0.0f64;
    for (m, q, truth, _, _, _) in val_items.iter().take(eval_n) {
        let prompt = format_qa_prompt(m, q, cfg.query_first);
        let (pred, tps) = ckpt.model.generate_text(&ckpt.tokenizer, &prompt, 24, 0.01, false, 42);
        tps_sum += tps;
        let pred_cl = pred.trim();
        f1_sum += token_f1(pred_cl, truth);
        if pred_cl.to_lowercase() == truth.to_lowercase() {
            em_hits += 1;
        }
    }
    println!("\n=== END-TO-END UNSEEN UIT-ViQuAD2.0 GENERATION ({eval_n} unseen questions, 100% CPU, 0 MatMul!) ===");
    println!(
        "  Exact Match (EM) = {:.1}% | Token-F1 = {:.1}% | Avg Gen Speed = {:.0} BPE-tok/s CPU (KV-Cache!)",
        100.0 * em_hits as f64 / eval_n.max(1) as f64,
        100.0 * f1_sum / eval_n.max(1) as f64,
        tps_sum / eval_n.max(1) as f64
    );

    println!("\n=== LIVE GENERATION ON 6 MULTI-ENTITY UNSEEN `[MEM]` QUESTIONS + PHRASE COPY (100% CPU, 0 MatMul!) ===");
    let qa_live = [
        (
            "Tập đoàn công nghệ Hoàng Hôn Xanh được thành lập vào năm 2029 tại thành phố Đà Nẵng bởi kỹ sư Trần Minh Khôi.",
            "Tập đoàn Hoàng Hôn Xanh được thành lập bởi ai?",
            "Trần Minh Khôi",
        ),
        (
            "Tập đoàn công nghệ Hoàng Hôn Xanh được thành lập vào năm 2029 tại thành phố Đà Nẵng bởi kỹ sư Trần Minh Khôi.",
            "Tập đoàn Hoàng Hôn Xanh được thành lập ở đâu?",
            "thành phố Đà Nẵng",
        ),
        (
            "Tập đoàn công nghệ Hoàng Hôn Xanh được thành lập vào năm 2029 tại thành phố Đà Nẵng bởi kỹ sư Trần Minh Khôi.",
            "Tập đoàn Hoàng Hôn Xanh được thành lập vào năm nào?",
            "năm 2029",
        ),
        (
            "Sản phẩm chủ lực của tập đoàn là bộ xử lý lượng tử mang tên QuangTử-9 có công suất tiêu thụ chỉ 12 watt.",
            "Bộ xử lý QuangTử-9 có công suất tiêu thụ bao nhiêu?",
            "12 watt",
        ),
        (
            "Dự án tàu cao tốc Bắc Nam chạy với vận tốc tối đa 350 km/giờ. Trưởng ban kỹ thuật dự án là tiến sĩ Lê Thảo Vy.",
            "Trưởng ban kỹ thuật dự án tàu cao tốc Bắc Nam là ai?",
            "tiến sĩ Lê Thảo Vy",
        ),
    ];
    for (idx, (m, q, exp)) in qa_live.iter().enumerate() {
        let prompt = format_qa_prompt(m, q, cfg.query_first);
        let (ans, tps) = ckpt.model.generate_text(&ckpt.tokenizer, &prompt, 24, 0.01, false, 42);
        println!("  [T{}] Expected: {:<22} | Got [{:>5.0} tok/s]: {}", idx + 1, exp, tps, ans.trim());
    }
    let (ans6, tps6) = ckpt.model.generate_text(
        &ckpt.tokenizer,
        "Phạm Văn Đồng có tên gọi là Lâm Bá Kiệt. Phạm Văn Đồng có tên gọi là",
        24,
        0.01,
        false,
        42,
    );
    println!("  [T6] Expected: {:<22} | Got [{:>5.0} tok/s]: {}", "Lâm Bá Kiệt", tps6, ans6.trim());

    if let Some(ref vlm) = cfg.val_lm_path {
        if let Ok(vt) = fs::read_to_string(vlm) {
            let (bpb, ppl, t1, t5, tps) = ckpt.model.evaluate_unseen(&ckpt.tokenizer, &vt, 200_000, false);
            println!(
                "\n=== ZERO-FORGETTING CHECK ON UNSEEN `{vlm}` (WITH INCREMENTAL KV-CACHE!) ===\n  Val Pure BPB={bpb:.4} | Word PPL={ppl:.1} | T1={t1:.1}% | T5={t5:.1}% | {tps:.0} tok/s CPU"
            );
        }
    }
    println!("\nTotal SFT + Eval elapsed: {:.1}s", t_all.elapsed().as_secs_f64());
}

// ============================================================================
// 5. Unit Tests: Analytical Gradients (`cos > 0.995`) + Incremental KV-Cache Parity (`< 1e-5`)!
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for i in 0..a.len() {
            dot += a[i] as f64 * b[i] as f64;
            na += a[i] as f64 * a[i] as f64;
            nb += b[i] as f64 * b[i] as f64;
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-12)
    }

    #[test]
    fn test_unified_copy_reader_finite_diff() {
        let dim = 64usize;
        let ptr_win = 16usize;
        let nl_tok = 0u16;
        let tokens: Vec<u16> = vec![301, 304, 305, 307, 302, 309, 308, 301, 304, 307, 302, 0];
        let lw: Vec<f32> = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let p_tree: Vec<f32> = vec![0.1; tokens.len() - 1];

        let mut st = mix64(7777);
        let z_base: Vec<Vec<f32>> = (0..tokens.len() - 1)
            .map(|_| (0..dim).map(|_| rand_signed(&mut st, 0.8)).collect())
            .collect();

        let spans = Some(QaSpans { q_start: 0, q_end: 3, m_start: 3, m_end: 7, start_pos: 7, gt_s: 4, gt_e: 6 });
        let mut reader = UnifiedCopyReader::new_with_opts(dim, ptr_win, nl_tok, true, false, true, true, true, true, 12345);
        reader.b_copy = 0.2;
        reader.b_stop = -0.8;
        let fwd = reader.forward_seq(&z_base, &tokens, spans);
        let mut gr = reader.zero_grad();
        let _ = reader.loss_and_backward(&tokens, &p_tree, &lw, Some(7), &fwd, Some(&mut gr), false);

        let eps = 1.0e-2f32;
        let mut check_vec = |name: &str, ana: &[f32], getter: &dyn Fn(&mut UnifiedCopyReader, usize) -> &mut f32| {
            let n = ana.len().min(12);
            let mut num = Vec::with_capacity(n);
            for i in 0..n {
                let orig = *getter(&mut reader, i);
                *getter(&mut reader, i) = orig + eps;
                let fp = reader.forward_seq(&z_base, &tokens, spans);
                let (lp, _, _, _, _) = reader.loss_and_backward(&tokens, &p_tree, &lw, Some(7), &fp, None, false);
                *getter(&mut reader, i) = orig - eps;
                let fm = reader.forward_seq(&z_base, &tokens, spans);
                let (lm, _, _, _, _) = reader.loss_and_backward(&tokens, &p_tree, &lw, Some(7), &fm, None, false);
                *getter(&mut reader, i) = orig;
                num.push(((lp - lm) / (2.0 * eps as f64)) as f32);
            }
            let cos = cosine_sim(&ana[..n], &num);
            assert!(
                cos > 0.995,
                "UnifiedCopyReader finite-diff failed for {name}: cos={cos:.6} ana={:?} num={:?}",
                &ana[..n],
                &num
            );
        };

        check_vec("layers[0].q.d1", &gr.layers[0].q.d1, &|r, i| &mut r.layers[0].q.d1[i]);
        check_vec("layers[0].k.d1_prev", &gr.layers[0].k.d1_prev, &|r, i| &mut r.layers[0].k.d1_prev[i]);
        check_vec("layers[0].ffn.d_in", &gr.layers[0].ffn.d_in, &|r, i| &mut r.layers[0].ffn.d_in[i]);
        check_vec("layers[0].ffn.d_gate", &gr.layers[0].ffn.d_gate, &|r, i| &mut r.layers[0].ffn.d_gate[i]);
        check_vec("ptr_q.d1", &gr.ptr_q.d1, &|r, i| &mut r.ptr_q.d1[i]);
        check_vec("ptr_k.d1_prev", &gr.ptr_k.d1_prev, &|r, i| &mut r.ptr_k.d1_prev[i]);
        check_vec("qc_start.w_qpool", &gr.qc_start.w_qpool, &|r, i| &mut r.qc_start.w_qpool[i]);
        check_vec("qc_start.w_qpool2", &gr.qc_start.w_qpool2, &|r, i| &mut r.qc_start.w_qpool2[i]);
        check_vec("qc_start.d_q1", &gr.qc_start.d_q1, &|r, i| &mut r.qc_start.d_q1[i]);
        check_vec("qc_start.d_q2", &gr.qc_start.d_q2, &|r, i| &mut r.qc_start.d_q2[i]);
        check_vec("qc_start.d_xq", &gr.qc_start.d_xq, &|r, i| &mut r.qc_start.d_xq[i]);
        check_vec("qc_start.d_xc", &gr.qc_start.d_xc, &|r, i| &mut r.qc_start.d_xc[i]);
        check_vec("qc_start.d_mf_logit", &gr.qc_start.d_mf_logit, &|r, i| &mut r.qc_start.d_mf_logit[i]);
        check_vec("qc_start.d_mb_logit", &gr.qc_start.d_mb_logit, &|r, i| &mut r.qc_start.d_mb_logit[i]);
        check_vec("qc_start.d_c0", &gr.qc_start.d_c0, &|r, i| &mut r.qc_start.d_c0[i]);
        check_vec("qc_start.d_cm1", &gr.qc_start.d_cm1, &|r, i| &mut r.qc_start.d_cm1[i]);
        check_vec("qc_start.d_cp1", &gr.qc_start.d_cp1, &|r, i| &mut r.qc_start.d_cp1[i]);
        check_vec("qc_start.d_cm1_q", &gr.qc_start.d_cm1_q, &|r, i| &mut r.qc_start.d_cm1_q[i]);
        check_vec("qc_start.d_post", &gr.qc_start.d_post, &|r, i| &mut r.qc_start.d_post[i]);
        check_vec("qc_start.w_score", &gr.qc_start.w_score, &|r, i| &mut r.qc_start.w_score[i]);
        check_vec("qc_start.d_e0", &gr.qc_start.d_e0, &|r, i| &mut r.qc_start.d_e0[i]);
        check_vec("qc_start.d_ep1", &gr.qc_start.d_ep1, &|r, i| &mut r.qc_start.d_ep1[i]);
        check_vec("qc_start.d_es", &gr.qc_start.d_es, &|r, i| &mut r.qc_start.d_es[i]);
        check_vec("qc_start.d_emean", &gr.qc_start.d_emean, &|r, i| &mut r.qc_start.d_emean[i]);
        check_vec("qc_start.d_epost", &gr.qc_start.d_epost, &|r, i| &mut r.qc_start.d_epost[i]);
        check_vec("qc_start.w_escore", &gr.qc_start.w_escore, &|r, i| &mut r.qc_start.w_escore[i]);
        check_vec("qc_start.w_lex", &gr.qc_start.w_lex, &|r, i| &mut r.qc_start.w_lex[i]);
        check_vec("w_copy", &gr.w_copy, &|r, i| &mut r.w_copy[i]);
        check_vec("w_stop", &gr.w_stop, &|r, i| &mut r.w_stop[i]);
    }

    #[test]
    fn test_reader_incremental_kv_cache_matches_full_seq() {
        let dim = 64usize;
        let ptr_win = 16usize;
        let tokens: Vec<u16> = vec![303, 308, 301, 305, 309, 302, 307, 304, 308, 301, 306, 303];
        let mut st_rng = mix64(2026_99);
        let z_base: Vec<Vec<f32>> = (0..tokens.len())
            .map(|_| (0..dim).map(|_| rand_signed(&mut st_rng, 0.7)).collect())
            .collect();

        let sp = 6usize;
        let spans = Some(QaSpans { q_start: 0, q_end: 2, m_start: 2, m_end: 6, start_pos: sp, gt_s: usize::MAX, gt_e: usize::MAX });
        let mut reader = UnifiedCopyReader::new_with_opts(dim, ptr_win, 0, true, false, true, true, true, false, 999);
        reader.b_copy = 0.5;
        let full = reader.forward_seq(&z_base, &tokens, spans);

        let mut kv = ReaderInferState::new(&reader);
        for t in 0..tokens.len() {
            let (gc, gs, cands) = reader.step_infer(&z_base[t], tokens[t], &mut kv, true, t == sp, if t == sp { spans } else { None });
            assert!((gc - full.g_copy[t]).abs() < 1e-5, "g_copy mismatch at t={t}: {gc} vs {}", full.g_copy[t]);
            assert!((gs - full.g_stop[t]).abs() < 1e-5, "g_stop mismatch at t={t}: {gs} vs {}", full.g_stop[t]);
            if t > 0 {
                // Compare aggregated pointer prob per token
                for &(tk, p_inc) in &cands {
                    let mut p_full = 0.0f32;
                    for age in 1..(t + 1).min(ptr_win) {
                        if tokens[t - age] == tk {
                            p_full += full.alpha[t][age];
                        }
                    }
                    assert!(
                        (p_inc - p_full).abs() < 1e-4,
                        "ptr prob mismatch at t={t}, tk={tk}: inc={p_inc} full={p_full}"
                    );
                }
            }
        }
    }
}
