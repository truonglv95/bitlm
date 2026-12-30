//! Bài Test 14 — Unlocking True In-Context Copying & Semantic `[MEM]` QA with 0 Dense MatMul!
//!
//! Tests the exact architectural upgrades needed to close the `[MEM]` & Induction Copy gap uncovered on
//! our 100M-token `BitLM-Unified` model (`Val Pure = 1.5057`, `+FW = 1.4251`, `3,000+ tok/s` CPU):
//!   1. **Learnable 2-Stage Butterfly-WHT (`Fastfood`) `Q / K(cur+prev) / V / O` (0 Dense MatMul!):**
//!      - `Q(t) = FWHT(d_q2 ⊙ FWHT(d_q1 ⊙ n_cur))`
//!      - `K(t) = FWHT(d_k2 ⊙ FWHT(d_k1_cur ⊙ n_cur + d_k1_prev ⊙ n_m1))`
//!      - `V(t) = FWHT(d_v2 ⊙ FWHT(d_v1 ⊙ n_cur))`
//!      - `O(t) = d_o2 ⊙ FWHT(d_o1 ⊙ FWHT(attn_out))`
//!   2. **Full-Window Causal BPTT (`BPTT_CHUNK = W` instead of `16`)** so gradients flow from `Đáp:`
//!      all the way back into `[MEM]` keys & values.
//!   3. **0-MatMul Upgraded-L1 Copy-Pointer Head (`P_final = (1 - g_copy) P_base + g_copy * P_L1_copy`):**
//!      - Computes a dedicated multi-head Upgraded-L1 pointer distribution over the `W` context tokens
//!        using Learnable Butterfly-WHT `Q_ptr` & `K_ptr(cur+prev)` (**0 Dense MatMul, `O(W)` add!**).
//!      - Solves the untied `BinaryOutputTree` bottleneck: enables **exact zero-shot copying** of brand-new
//!        unseen names/numbers (*"Trần Minh Khôi"*, *"QuangTử-9"*, *"12 watt"*, *"Lê Thảo Vy"*) directly from `[MEM]`!
//!
//! Evaluates 3 zero-leakage scientific suites (100% Safe Rust CPU, 0 external crates):
//!   - **Suite 14A (Unit Test):** Central finite-difference verification (`cos > 0.995`) of Butterfly-WHT,
//!     Dense Transformer, and 0-MatMul L1 Copy-Pointer gradients!
//!   - **Suite 14B (Multi-Token Copy + Role-Swapped Semantic `[MEM]` QA, UNSEEN Entity & Value IDs!):**
//!     5-way controlled ablation with Weight-Tied Softmax (`out_w == in_emb`):
//!       `14-0: Frozen+BPTT16` | `14-1: Frozen+BPTT64` | `14-2: Butterfly-WHT (0-MatMul)` |
//!       `14-2P: Butterfly-WHT + L1 Copy-Pointer (0-MatMul!)` | `14-3: Dense MatMul Transformer (Ceiling)`.
//!   - **Suite 14C (Real Unseen Vietnamese `UIT-ViQuAD2.0` + Our Exact 3 Fictional `[MEM]` Questions!):**
//!     Tests `Frozen+BPTT16`, `Butterfly-WHT`, `Butterfly-WHT + 0-MatMul Copy-Pointer`, and `Dense Transformer`
//!     with `BinaryOutputTree` (`O(log V)`), measuring unseen `UIT-ViQuAD2.0` Answer Loss, Token-F1, EM,
//!     and live answers on *Hoàng Hôn Xanh / QuangTử-9 / Lê Thảo Vy*!

use std::fs;
use std::time::Instant;

use crate::bpe::BpeTokenizer;
use crate::zero_v2::mix64;
use crate::zero_wht_bp::fwht_f32;
use crate::zero_wht_unified::BinaryOutputTree;

const HEAD_DIM: usize = 32;
const L1_T1: f32 = 1.0 / 32.0;
const L1_T2: f32 = 1.0 / 16.0;
const L1_EPS: f32 = 1e-4;
const LUT_C: usize = 4;
const LUT_M: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjKind {
    FrozenBptt16,
    FrozenBpttFull,
    ButterflyL1Full,
    ButterflyL1Pointer,
    DenseDotFull,
}

impl ProjKind {
    fn label(&self) -> &'static str {
        match self {
            Self::FrozenBptt16 => "14-0: Frozen-WHT + L1 + BPTT=16 (Current 100M)",
            Self::FrozenBpttFull => "14-1: Frozen-WHT + L1 + Full-BPTT",
            Self::ButterflyL1Full => "14-2: Butterfly-WHT Q/K/V/O + L1 (0-MatMul)",
            Self::ButterflyL1Pointer => "14-2P: Butterfly-WHT + L1 Copy-Pointer (0-Mul!)",
            Self::DenseDotFull => "14-3: Dense MatMul Transformer (FP32 Ceiling)",
        }
    }

    fn uses_butterfly(&self) -> bool {
        matches!(self, Self::ButterflyL1Full | Self::ButterflyL1Pointer)
    }

    fn uses_pointer(&self) -> bool {
        matches!(self, Self::ButterflyL1Pointer)
    }
}

// ============================================================================
// 0. Math & AdamW Helpers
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
fn squash_val(t: f32) -> (f32, f32) {
    let inv = 1.0 / (1.0 + t.abs());
    (0.5 * (1.0 + t * inv), 0.5 * inv * inv)
}

#[inline(always)]
fn smoothstep_val(f: f32) -> (f32, f32) {
    (f * f * (3.0 - 2.0 * f), 6.0 * f * (1.0 - f))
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

#[inline(always)]
fn adamw_slice(w: &mut [f32], g: &mut [f32], m: &mut [f32], v: &mut [f32], lr: f32, wd: f32, bc1: f32, bc2: f32, clip: f32) {
    let b1 = 0.9f32;
    let b2 = 0.98f32;
    for i in 0..w.len() {
        let gi = g[i];
        if gi == 0.0 {
            continue;
        }
        g[i] = 0.0;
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
// 1. Learnable 2-Stage Butterfly-WHT Projections (0 Dense MatMul!)
// ============================================================================

struct Butterfly1 {
    d1: Vec<f32>,
    d2: Vec<f32>,
    g_d1: Vec<f32>,
    g_d2: Vec<f32>,
    m_d1: Vec<f32>,
    v_d1: Vec<f32>,
    m_d2: Vec<f32>,
    v_d2: Vec<f32>,
}

impl Butterfly1 {
    fn new(dim: usize, st: &mut u64) -> Self {
        Self {
            d1: (0..dim).map(|_| rand_sign(st)).collect(),
            d2: (0..dim).map(|_| rand_sign(st)).collect(),
            g_d1: vec![0.0; dim],
            g_d2: vec![0.0; dim],
            m_d1: vec![0.0; dim],
            v_d1: vec![0.0; dim],
            m_d2: vec![0.0; dim],
            v_d2: vec![0.0; dim],
        }
    }

    fn forward(&self, x: &[f32], h1_out: &mut [f32], y_out: &mut [f32]) {
        let d = self.d1.len();
        for i in 0..d {
            h1_out[i] = self.d1[i] * x[i];
        }
        fwht_f32(h1_out);
        for i in 0..d {
            y_out[i] = self.d2[i] * h1_out[i];
        }
        fwht_f32(y_out);
    }

    fn forward_rev(&self, x: &[f32], h1_out: &mut [f32], y_out: &mut [f32]) {
        let d = self.d1.len();
        h1_out.copy_from_slice(x);
        fwht_f32(h1_out);
        for i in 0..d {
            y_out[i] = self.d1[i] * h1_out[i];
        }
        fwht_f32(y_out);
        for i in 0..d {
            y_out[i] *= self.d2[i];
        }
    }

    fn backward(&mut self, x: &[f32], h1: &[f32], dy: &[f32], dx_acc: &mut [f32], tmp: &mut [f32]) {
        let d = self.d1.len();
        tmp.copy_from_slice(dy);
        fwht_f32(tmp);
        for i in 0..d {
            self.g_d2[i] += tmp[i] * h1[i];
            tmp[i] *= self.d2[i];
        }
        fwht_f32(tmp);
        for i in 0..d {
            self.g_d1[i] += tmp[i] * x[i];
            dx_acc[i] += tmp[i] * self.d1[i];
        }
    }

    fn backward_rev(&mut self, h1: &[f32], dy: &[f32], dx_acc: &mut [f32], tmp: &mut [f32], tmp2: &mut [f32]) {
        let d = self.d1.len();
        for i in 0..d {
            tmp2[i] = self.d1[i] * h1[i];
        }
        fwht_f32(tmp2);
        for i in 0..d {
            self.g_d2[i] += dy[i] * tmp2[i];
            tmp[i] = dy[i] * self.d2[i];
        }
        fwht_f32(tmp);
        for i in 0..d {
            self.g_d1[i] += tmp[i] * h1[i];
            tmp[i] *= self.d1[i];
        }
        fwht_f32(tmp);
        for i in 0..d {
            dx_acc[i] += tmp[i];
        }
    }

    fn step_adamw(&mut self, lr: f32, wd: f32, bc1: f32, bc2: f32) {
        adamw_slice(&mut self.d1, &mut self.g_d1, &mut self.m_d1, &mut self.v_d1, lr, wd, bc1, bc2, 4.0);
        adamw_slice(&mut self.d2, &mut self.g_d2, &mut self.m_d2, &mut self.v_d2, lr, wd, bc1, bc2, 4.0);
    }
}

struct ButterflyKey {
    d1_cur: Vec<f32>,
    d1_prev: Vec<f32>,
    d2: Vec<f32>,
    g_d1_cur: Vec<f32>,
    g_d1_prev: Vec<f32>,
    g_d2: Vec<f32>,
    m_d1_cur: Vec<f32>,
    v_d1_cur: Vec<f32>,
    m_d1_prev: Vec<f32>,
    v_d1_prev: Vec<f32>,
    m_d2: Vec<f32>,
    v_d2: Vec<f32>,
}

impl ButterflyKey {
    fn new(dim: usize, st: &mut u64) -> Self {
        let mut d1_cur = vec![0.0; dim];
        let mut d1_prev = vec![0.0; dim];
        let mut d2 = vec![0.0; dim];
        let half = dim / 2;
        for i in 0..dim {
            if i < half {
                d1_cur[i] = rand_sign(st) * 0.9;
                d1_prev[i] = rand_sign(st) * 0.3;
            } else {
                d1_cur[i] = rand_sign(st) * 0.3;
                d1_prev[i] = rand_sign(st) * 0.9;
            }
            d2[i] = rand_sign(st);
        }
        Self {
            d1_cur,
            d1_prev,
            d2,
            g_d1_cur: vec![0.0; dim],
            g_d1_prev: vec![0.0; dim],
            g_d2: vec![0.0; dim],
            m_d1_cur: vec![0.0; dim],
            v_d1_cur: vec![0.0; dim],
            m_d1_prev: vec![0.0; dim],
            v_d1_prev: vec![0.0; dim],
            m_d2: vec![0.0; dim],
            v_d2: vec![0.0; dim],
        }
    }

    fn forward(&self, n_cur: &[f32], n_m1: &[f32], h1_out: &mut [f32], y_out: &mut [f32]) {
        let d = self.d2.len();
        for i in 0..d {
            h1_out[i] = self.d1_cur[i] * n_cur[i] + self.d1_prev[i] * n_m1[i];
        }
        fwht_f32(h1_out);
        for i in 0..d {
            y_out[i] = self.d2[i] * h1_out[i];
        }
        fwht_f32(y_out);
    }

    fn backward(
        &mut self,
        n_cur: &[f32],
        n_m1: &[f32],
        h1: &[f32],
        dy: &[f32],
        dn_cur_acc: &mut [f32],
        dn_m1_acc: &mut [f32],
        tmp: &mut [f32],
    ) {
        let d = self.d2.len();
        tmp.copy_from_slice(dy);
        fwht_f32(tmp);
        for i in 0..d {
            self.g_d2[i] += tmp[i] * h1[i];
            tmp[i] *= self.d2[i];
        }
        fwht_f32(tmp);
        for i in 0..d {
            self.g_d1_cur[i] += tmp[i] * n_cur[i];
            self.g_d1_prev[i] += tmp[i] * n_m1[i];
            dn_cur_acc[i] += tmp[i] * self.d1_cur[i];
            dn_m1_acc[i] += tmp[i] * self.d1_prev[i];
        }
    }

    fn step_adamw(&mut self, lr: f32, wd: f32, bc1: f32, bc2: f32) {
        adamw_slice(&mut self.d1_cur, &mut self.g_d1_cur, &mut self.m_d1_cur, &mut self.v_d1_cur, lr, wd, bc1, bc2, 4.0);
        adamw_slice(&mut self.d1_prev, &mut self.g_d1_prev, &mut self.m_d1_prev, &mut self.v_d1_prev, lr, wd, bc1, bc2, 4.0);
        adamw_slice(&mut self.d2, &mut self.g_d2, &mut self.m_d2, &mut self.v_d2, lr, wd, bc1, bc2, 4.0);
    }
}

struct DenseLinear {
    d: usize,
    w: Vec<f32>,
    g: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl DenseLinear {
    fn new(d: usize, st: &mut u64) -> Self {
        let sc = (1.0 / d as f32).sqrt() * 1.2;
        Self {
            d,
            w: (0..d * d).map(|_| rand_signed(st, sc)).collect(),
            g: vec![0.0; d * d],
            m: vec![0.0; d * d],
            v: vec![0.0; d * d],
        }
    }

    fn forward(&self, x: &[f32], y: &mut [f32]) {
        let d = self.d;
        for r in 0..d {
            let row = &self.w[r * d..(r + 1) * d];
            let mut acc = 0.0f32;
            for c in 0..d {
                acc += row[c] * x[c];
            }
            y[r] = acc;
        }
    }

    fn backward(&mut self, x: &[f32], dy: &[f32], dx_acc: &mut [f32]) {
        let d = self.d;
        for r in 0..d {
            let dyr = dy[r];
            let w_row = &self.w[r * d..(r + 1) * d];
            let g_row = &mut self.g[r * d..(r + 1) * d];
            for c in 0..d {
                g_row[c] += dyr * x[c];
                dx_acc[c] += dyr * w_row[c];
            }
        }
    }

    fn step_adamw(&mut self, lr: f32, wd: f32, bc1: f32, bc2: f32) {
        adamw_slice(&mut self.w, &mut self.g, &mut self.m, &mut self.v, lr, wd, bc1, bc2, 4.0);
    }
}

// ============================================================================
// 2. Smooth 2-Res LUT FFN (0 Dense MatMul — Identical Across All Variants!)
// ============================================================================

struct Smooth2ResLut {
    n_groups: usize,
    c_val: Vec<[f32; 2]>,
    m_val: Vec<[f32; 2]>,
    c_g: Vec<[f32; 2]>,
    m_g: Vec<[f32; 2]>,
    c_m: Vec<[f32; 2]>,
    c_v: Vec<[f32; 2]>,
    m_m: Vec<[f32; 2]>,
    m_v: Vec<[f32; 2]>,
}

impl Smooth2ResLut {
    fn new(dim: usize, st: &mut u64) -> Self {
        let ng = dim / 2;
        let nc = ng * LUT_C * LUT_C;
        let nm = ng * LUT_M * LUT_M;
        Self {
            n_groups: ng,
            c_val: (0..nc).map(|_| [rand_signed(st, 0.04), rand_signed(st, 0.04)]).collect(),
            m_val: vec![[0.0; 2]; nm],
            c_g: vec![[0.0; 2]; nc],
            m_g: vec![[0.0; 2]; nm],
            c_m: vec![[0.0; 2]; nc],
            c_v: vec![[0.0; 2]; nc],
            m_m: vec![[0.0; 2]; nm],
            m_v: vec![[0.0; 2]; nm],
        }
    }

    #[inline(always)]
    fn eval_grid(vals: &[[f32; 2]], base: usize, res: usize, su: f32, sv: f32) -> (f32, f32) {
        let u = (su * (res - 1) as f32).clamp(0.0, (res - 1) as f32 - 1e-4);
        let v = (sv * (res - 1) as f32).clamp(0.0, (res - 1) as f32 - 1e-4);
        let iu = u as usize;
        let iv = v as usize;
        let (wu, _) = smoothstep_val(u - iu as f32);
        let (wv, _) = smoothstep_val(v - iv as f32);
        let w00 = (1.0 - wu) * (1.0 - wv);
        let w10 = wu * (1.0 - wv);
        let w01 = (1.0 - wu) * wv;
        let w11 = wu * wv;
        let c00 = vals[base + iv * res + iu];
        let c10 = vals[base + iv * res + iu + 1];
        let c01 = vals[base + (iv + 1) * res + iu];
        let c11 = vals[base + (iv + 1) * res + iu + 1];
        (
            w00 * c00[0] + w10 * c10[0] + w01 * c01[0] + w11 * c11[0],
            w00 * c00[1] + w10 * c10[1] + w01 * c01[1] + w11 * c11[1],
        )
    }

    #[inline(always)]
    fn bwd_grid(vals: &[[f32; 2]], grads: &mut [[f32; 2]], base: usize, res: usize, su: f32, sv: f32, go0: f32, go1: f32) -> (f32, f32) {
        let rf = (res - 1) as f32;
        let u = (su * rf).clamp(0.0, rf - 1e-4);
        let v = (sv * rf).clamp(0.0, rf - 1e-4);
        let iu = u as usize;
        let iv = v as usize;
        let (wu, dwu) = smoothstep_val(u - iu as f32);
        let (wv, dwv) = smoothstep_val(v - iv as f32);
        let i00 = base + iv * res + iu;
        let i10 = i00 + 1;
        let i01 = i00 + res;
        let i11 = i01 + 1;
        let c00 = vals[i00];
        let c10 = vals[i10];
        let c01 = vals[i01];
        let c11 = vals[i11];
        let du0 = (1.0 - wv) * (c10[0] - c00[0]) + wv * (c11[0] - c01[0]);
        let du1 = (1.0 - wv) * (c10[1] - c00[1]) + wv * (c11[1] - c01[1]);
        let dv0 = (1.0 - wu) * (c01[0] - c00[0]) + wu * (c11[0] - c10[0]);
        let dv1 = (1.0 - wu) * (c01[1] - c00[1]) + wu * (c11[1] - c10[1]);
        let dsu = (go0 * du0 + go1 * du1) * dwu * rf;
        let dsv = (go0 * dv0 + go1 * dv1) * dwv * rf;
        let w00 = (1.0 - wu) * (1.0 - wv);
        let w10 = wu * (1.0 - wv);
        let w01 = (1.0 - wu) * wv;
        let w11 = wu * wv;
        grads[i00][0] += w00 * go0; grads[i00][1] += w00 * go1;
        grads[i10][0] += w10 * go0; grads[i10][1] += w10 * go1;
        grads[i01][0] += w01 * go0; grads[i01][1] += w01 * go1;
        grads[i11][0] += w11 * go0; grads[i11][1] += w11 * go1;
        (dsu, dsv)
    }

    fn forward(&self, z: &[f32], out: &mut [f32]) {
        for g in 0..self.n_groups {
            let (su, _) = squash_val(z[2 * g]);
            let (sv, _) = squash_val(z[2 * g + 1]);
            let (c0, c1) = Self::eval_grid(&self.c_val, g * LUT_C * LUT_C, LUT_C, su, sv);
            let (m0, m1) = Self::eval_grid(&self.m_val, g * LUT_M * LUT_M, LUT_M, su, sv);
            out[2 * g] = c0 + m0;
            out[2 * g + 1] = c1 + m1;
        }
    }

    fn backward(&mut self, z: &[f32], dout: &[f32], dz: &mut [f32]) {
        for g in 0..self.n_groups {
            let (su, dsu_dz) = squash_val(z[2 * g]);
            let (sv, dsv_dz) = squash_val(z[2 * g + 1]);
            let go0 = dout[2 * g];
            let go1 = dout[2 * g + 1];
            let (dc_u, dc_v) = Self::bwd_grid(&self.c_val, &mut self.c_g, g * LUT_C * LUT_C, LUT_C, su, sv, go0, go1);
            let (dm_u, dm_v) = Self::bwd_grid(&self.m_val, &mut self.m_g, g * LUT_M * LUT_M, LUT_M, su, sv, go0, go1);
            dz[2 * g] = (dc_u + dm_u) * dsu_dz;
            dz[2 * g + 1] = (dc_v + dm_v) * dsv_dz;
        }
    }

    fn step_adamw(&mut self, lr: f32, wd: f32, bc1: f32, bc2: f32) {
        let upd = |w: &mut [[f32; 2]], g: &mut [[f32; 2]], m: &mut [[f32; 2]], v: &mut [[f32; 2]]| {
            let b1 = 0.9f32;
            let b2 = 0.98f32;
            for i in 0..w.len() {
                for k in 0..2 {
                    let gi = g[i][k];
                    if gi == 0.0 { continue; }
                    g[i][k] = 0.0;
                    let gc = gi.clamp(-5.0, 5.0);
                    m[i][k] = b1 * m[i][k] + (1.0 - b1) * gc;
                    v[i][k] = b2 * v[i][k] + (1.0 - b2) * gc * gc;
                    let step = lr * (m[i][k] / bc1) / ((v[i][k] / bc2).sqrt() + 1e-6);
                    w[i][k] = (w[i][k] * (1.0 - lr * wd) - step).clamp(-3.0, 3.0);
                }
            }
        };
        upd(&mut self.c_val, &mut self.c_g, &mut self.c_m, &mut self.c_v);
        upd(&mut self.m_val, &mut self.m_g, &mut self.m_m, &mut self.m_v);
    }
}

// ============================================================================
// 3. Attention Layer (Frozen / Butterfly-WHT / Dense MatMul)
// ============================================================================

struct ButterflyLayer {
    kind: ProjKind,
    dim: usize,
    n_heads: usize,
    win_len: usize,
    s_qk: Vec<f32>,
    s_v: Vec<f32>,
    s_o: Vec<f32>,
    s_cin: Vec<f32>,
    s_cout: Vec<f32>,
    bf_q: Option<Butterfly1>,
    bf_k: Option<ButterflyKey>,
    bf_v: Option<Butterfly1>,
    bf_o: Option<Butterfly1>,
    dn_q: Option<DenseLinear>,
    dn_k: Option<DenseLinear>,
    dn_v: Option<DenseLinear>,
    dn_o: Option<DenseLinear>,
    log2_tau: Vec<f32>,
    g_log2_tau: Vec<f32>,
    m_log2_tau: Vec<f32>,
    v_log2_tau: Vec<f32>,
    sink_bias: Vec<f32>,
    g_sink_bias: Vec<f32>,
    m_sink_bias: Vec<f32>,
    v_sink_bias: Vec<f32>,
    rel_bias: Vec<f32>,
    g_rel_bias: Vec<f32>,
    m_rel_bias: Vec<f32>,
    v_rel_bias: Vec<f32>,
    attn_scale: Vec<f32>,
    g_attn_scale: Vec<f32>,
    m_attn_scale: Vec<f32>,
    v_attn_scale: Vec<f32>,
    lut: Smooth2ResLut,
}

impl ButterflyLayer {
    fn new(kind: ProjKind, dim: usize, win_len: usize, seed: u64) -> Self {
        let mut st = mix64(seed);
        let n_heads = dim / HEAD_DIM;
        let s_qk = (0..dim).map(|_| rand_sign(&mut st)).collect();
        let s_v = (0..dim).map(|_| rand_sign(&mut st)).collect();
        let s_o = (0..dim).map(|_| rand_sign(&mut st)).collect();
        let s_cin = (0..dim).map(|_| rand_sign(&mut st)).collect();
        let s_cout = (0..dim).map(|_| rand_sign(&mut st)).collect();

        let (bf_q, bf_k, bf_v, bf_o) = if kind.uses_butterfly() {
            (
                Some(Butterfly1::new(dim, &mut st)),
                Some(ButterflyKey::new(dim, &mut st)),
                Some(Butterfly1::new(dim, &mut st)),
                Some(Butterfly1::new(dim, &mut st)),
            )
        } else {
            (None, None, None, None)
        };
        let (dn_q, dn_k, dn_v, dn_o) = if kind == ProjKind::DenseDotFull {
            (
                Some(DenseLinear::new(dim, &mut st)),
                Some(DenseLinear::new(dim, &mut st)),
                Some(DenseLinear::new(dim, &mut st)),
                Some(DenseLinear::new(dim, &mut st)),
            )
        } else {
            (None, None, None, None)
        };

        let init_log2_tau = if kind == ProjKind::DenseDotFull { 0.0 } else { 2.0 };
        let init_sink = if kind == ProjKind::DenseDotFull { -0.5 } else { -2.5 };

        Self {
            kind,
            dim,
            n_heads,
            win_len,
            s_qk,
            s_v,
            s_o,
            s_cin,
            s_cout,
            bf_q,
            bf_k,
            bf_v,
            bf_o,
            dn_q,
            dn_k,
            dn_v,
            dn_o,
            log2_tau: vec![init_log2_tau; n_heads],
            g_log2_tau: vec![0.0; n_heads],
            m_log2_tau: vec![0.0; n_heads],
            v_log2_tau: vec![0.0; n_heads],
            sink_bias: vec![init_sink; n_heads],
            g_sink_bias: vec![0.0; n_heads],
            m_sink_bias: vec![0.0; n_heads],
            v_sink_bias: vec![0.0; n_heads],
            rel_bias: vec![0.0; n_heads * win_len],
            g_rel_bias: vec![0.0; n_heads * win_len],
            m_rel_bias: vec![0.0; n_heads * win_len],
            v_rel_bias: vec![0.0; n_heads * win_len],
            attn_scale: vec![0.45; dim],
            g_attn_scale: vec![0.0; dim],
            m_attn_scale: vec![0.0; dim],
            v_attn_scale: vec![0.0; dim],
            lut: Smooth2ResLut::new(dim, &mut st),
        }
    }

    fn proj_param_count(&self) -> usize {
        match self.kind {
            ProjKind::FrozenBptt16 | ProjKind::FrozenBpttFull => self.dim + 2 * self.n_heads,
            ProjKind::ButterflyL1Full | ProjKind::ButterflyL1Pointer => 9 * self.dim + self.n_heads * (2 + self.win_len),
            ProjKind::DenseDotFull => 4 * self.dim * self.dim + self.dim + self.n_heads * (2 + self.win_len),
        }
    }

    fn step_adamw(&mut self, lr: f32, wd: f32, bc1: f32, bc2: f32) {
        if let Some(ref mut b) = self.bf_q { b.step_adamw(lr, wd, bc1, bc2); }
        if let Some(ref mut b) = self.bf_k { b.step_adamw(lr, wd, bc1, bc2); }
        if let Some(ref mut b) = self.bf_v { b.step_adamw(lr, wd, bc1, bc2); }
        if let Some(ref mut b) = self.bf_o { b.step_adamw(lr, wd, bc1, bc2); }
        if let Some(ref mut d) = self.dn_q { d.step_adamw(lr, wd, bc1, bc2); }
        if let Some(ref mut d) = self.dn_k { d.step_adamw(lr, wd, bc1, bc2); }
        if let Some(ref mut d) = self.dn_v { d.step_adamw(lr, wd, bc1, bc2); }
        if let Some(ref mut d) = self.dn_o { d.step_adamw(lr, wd, bc1, bc2); }
        adamw_slice(&mut self.log2_tau, &mut self.g_log2_tau, &mut self.m_log2_tau, &mut self.v_log2_tau, lr * 0.6, 0.0, bc1, bc2, 5.5);
        adamw_slice(&mut self.sink_bias, &mut self.g_sink_bias, &mut self.m_sink_bias, &mut self.v_sink_bias, lr * 0.6, 0.0, bc1, bc2, 10.0);
        adamw_slice(&mut self.rel_bias, &mut self.g_rel_bias, &mut self.m_rel_bias, &mut self.v_rel_bias, lr * 0.6, 0.0, bc1, bc2, 8.0);
        adamw_slice(&mut self.attn_scale, &mut self.g_attn_scale, &mut self.m_attn_scale, &mut self.v_attn_scale, lr * 0.8, wd, bc1, bc2, 3.0);
        self.lut.step_adamw(lr * 1.2, wd, bc1, bc2);
    }
}

struct LayerSeqCache {
    ynorm_a: Vec<Vec<f32>>,
    inv_rms_a: Vec<f32>,
    q_h1: Vec<Vec<f32>>,
    k_h1: Vec<Vec<f32>>,
    v_h1: Vec<Vec<f32>>,
    o_h1: Vec<Vec<f32>>,
    q_raw: Vec<Vec<f32>>,
    k_raw: Vec<Vec<f32>>,
    q_u: Vec<Vec<f32>>,
    k_u: Vec<Vec<f32>>,
    q_inv: Vec<Vec<f32>>,
    k_inv: Vec<Vec<f32>>,
    v_buf: Vec<Vec<f32>>,
    attn_out: Vec<Vec<f32>>,
    o_proj: Vec<Vec<f32>>,
    alpha: Vec<Vec<f32>>,
    metric: Vec<Vec<f32>>,
    alpha_sink: Vec<Vec<f32>>,
    ynorm_c: Vec<Vec<f32>>,
    inv_rms_c: Vec<f32>,
    z_c: Vec<Vec<f32>>,
}

impl LayerSeqCache {
    fn new(max_t: usize, dim: usize, win_len: usize) -> Self {
        let nh = dim / HEAD_DIM;
        Self {
            ynorm_a: vec![vec![0.0; dim]; max_t],
            inv_rms_a: vec![1.0; max_t],
            q_h1: vec![vec![0.0; dim]; max_t],
            k_h1: vec![vec![0.0; dim]; max_t],
            v_h1: vec![vec![0.0; dim]; max_t],
            o_h1: vec![vec![0.0; dim]; max_t],
            q_raw: vec![vec![0.0; dim]; max_t],
            k_raw: vec![vec![0.0; dim]; max_t],
            q_u: vec![vec![0.0; dim]; max_t],
            k_u: vec![vec![0.0; dim]; max_t],
            q_inv: vec![vec![1.0; nh]; max_t],
            k_inv: vec![vec![1.0; nh]; max_t],
            v_buf: vec![vec![0.0; dim]; max_t],
            attn_out: vec![vec![0.0; dim]; max_t],
            o_proj: vec![vec![0.0; dim]; max_t],
            alpha: vec![vec![0.0; nh * win_len]; max_t],
            metric: vec![vec![0.0; nh * win_len]; max_t],
            alpha_sink: vec![vec![0.0; nh]; max_t],
            ynorm_c: vec![vec![0.0; dim]; max_t],
            inv_rms_c: vec![1.0; max_t],
            z_c: vec![vec![0.0; dim]; max_t],
        }
    }
}

impl ButterflyLayer {
    fn forward_seq(&self, x_seq: &mut [Vec<f32>], cache: &mut LayerSeqCache, res_scale: f32) {
        let t_len = x_seq.len();
        let d = self.dim;
        let nh = self.n_heads;
        let win = self.win_len;
        let zero_vec = vec![0.0f32; d];
        let inv_shd = 1.0 / (HEAD_DIM as f32).sqrt();

        for t in 0..t_len {
            cache.inv_rms_a[t] = rms_norm_forward(&x_seq[t], &mut cache.ynorm_a[t]);
            let cur = &cache.ynorm_a[t];
            let prev = if t > 0 { &cache.ynorm_a[t - 1] } else { &zero_vec };

            if self.kind.uses_butterfly() {
                self.bf_q.as_ref().unwrap().forward(cur, &mut cache.q_h1[t], &mut cache.q_raw[t]);
                self.bf_k.as_ref().unwrap().forward(cur, prev, &mut cache.k_h1[t], &mut cache.k_raw[t]);
                self.bf_v.as_ref().unwrap().forward(cur, &mut cache.v_h1[t], &mut cache.v_buf[t]);
            } else if self.kind == ProjKind::DenseDotFull {
                self.dn_q.as_ref().unwrap().forward(cur, &mut cache.q_raw[t]);
                self.dn_k.as_ref().unwrap().forward(cur, &mut cache.k_raw[t]);
                self.dn_v.as_ref().unwrap().forward(cur, &mut cache.v_buf[t]);
            } else {
                for i in 0..d {
                    cache.q_raw[t][i] = cur[i] * self.s_qk[i];
                    cache.k_raw[t][i] = prev[i] * self.s_qk[i];
                    cache.v_buf[t][i] = cur[i] * self.s_v[i];
                }
                fwht_f32(&mut cache.q_raw[t]);
                fwht_f32(&mut cache.k_raw[t]);
                fwht_f32(&mut cache.v_buf[t]);
            }

            if self.kind != ProjKind::DenseDotFull {
                for h in 0..nh {
                    let s = h * HEAD_DIM;
                    cache.q_inv[t][h] = unit_l1_norm(&cache.q_raw[t][s..s + HEAD_DIM], &mut cache.q_u[t][s..s + HEAD_DIM]);
                    cache.k_inv[t][h] = unit_l1_norm(&cache.k_raw[t][s..s + HEAD_DIM], &mut cache.k_u[t][s..s + HEAD_DIM]);
                }
            }
        }

        let mut tmp_lut = vec![0.0f32; d];
        for t in 0..t_len {
            let cur_len = (t + 1).min(win);
            cache.attn_out[t].fill(0.0);

            for h in 0..nh {
                let s = h * HEAD_DIM;
                let tau = self.log2_tau[h].exp2();
                let sink = self.sink_bias[h];
                let al_off = h * win;

                let mut max_sc = sink;
                for age in 0..cur_len {
                    let k_pos = t - age;
                    let met = if self.kind == ProjKind::DenseDotFull {
                        let mut dot = 0.0f32;
                        for r in 0..HEAD_DIM {
                            dot += cache.q_raw[t][s + r] * cache.k_raw[k_pos][s + r];
                        }
                        dot * inv_shd
                    } else {
                        let mut pwl = 0.0f32;
                        for r in 0..HEAD_DIM {
                            pwl += pwl_l1((cache.q_u[t][s + r] - cache.k_u[k_pos][s + r]).abs()).0;
                        }
                        -pwl
                    };
                    cache.metric[t][al_off + age] = met;
                    let rb = if self.kind.uses_butterfly() || self.kind == ProjKind::DenseDotFull {
                        self.rel_bias[al_off + age]
                    } else {
                        0.0
                    };
                    let sc = tau * met + rb;
                    cache.alpha[t][al_off + age] = sc;
                    if sc > max_sc { max_sc = sc; }
                }
                let e_sink = (sink - max_sc).exp();
                let mut denom = e_sink;
                for age in 0..cur_len {
                    let e = (cache.alpha[t][al_off + age] - max_sc).exp();
                    cache.alpha[t][al_off + age] = e;
                    denom += e;
                }
                let inv_den = 1.0 / denom;
                cache.alpha_sink[t][h] = e_sink * inv_den;
                for age in 0..cur_len {
                    let a = cache.alpha[t][al_off + age] * inv_den;
                    cache.alpha[t][al_off + age] = a;
                    let k_pos = t - age;
                    for r in 0..HEAD_DIM {
                        cache.attn_out[t][s + r] += a * cache.v_buf[k_pos][s + r];
                    }
                }
            }

            if self.kind.uses_butterfly() {
                self.bf_o.as_ref().unwrap().forward_rev(&cache.attn_out[t], &mut cache.o_h1[t], &mut cache.o_proj[t]);
            } else if self.kind == ProjKind::DenseDotFull {
                self.dn_o.as_ref().unwrap().forward(&cache.attn_out[t], &mut cache.o_proj[t]);
            } else {
                cache.o_proj[t].copy_from_slice(&cache.attn_out[t]);
                fwht_f32(&mut cache.o_proj[t]);
                for i in 0..d {
                    cache.o_proj[t][i] *= self.s_o[i];
                }
            }

            for i in 0..d {
                x_seq[t][i] += res_scale * self.attn_scale[i] * cache.o_proj[t][i];
            }

            cache.inv_rms_c[t] = rms_norm_forward(&x_seq[t], &mut cache.ynorm_c[t]);
            for i in 0..d {
                cache.z_c[t][i] = cache.ynorm_c[t][i] * self.s_cin[i];
            }
            fwht_f32(&mut cache.z_c[t]);
            self.lut.forward(&cache.z_c[t], &mut tmp_lut);
            fwht_f32(&mut tmp_lut);
            for i in 0..d {
                x_seq[t][i] += res_scale * self.s_cout[i] * tmp_lut[i];
            }
        }
    }

    fn backward_seq(&mut self, cache: &LayerSeqCache, g_seq: &mut [Vec<f32>], res_scale: f32, bptt_limit: usize) {
        let t_len = g_seq.len();
        let d = self.dim;
        let nh = self.n_heads;
        let win = self.win_len;
        let ln2 = std::f32::consts::LN_2;
        let inv_shd = 1.0 / (HEAD_DIM as f32).sqrt();
        let zero_vec = vec![0.0f32; d];

        let mut tmp1 = vec![0.0f32; d];
        let mut tmp2 = vec![0.0f32; d];
        let mut dq_raw = vec![vec![0.0f32; d]; t_len];
        let mut dk_raw = vec![vec![0.0f32; d]; t_len];
        let mut dv_buf = vec![vec![0.0f32; d]; t_len];
        let mut dn_a = vec![vec![0.0f32; d]; t_len];

        for t in 0..t_len {
            for i in 0..d {
                tmp1[i] = g_seq[t][i] * res_scale * self.s_cout[i];
            }
            fwht_f32(&mut tmp1);
            self.lut.backward(&cache.z_c[t], &tmp1, &mut tmp2);
            fwht_f32(&mut tmp2);
            for i in 0..d {
                tmp2[i] *= self.s_cin[i];
            }
            rms_norm_backward(&cache.ynorm_c[t], cache.inv_rms_c[t], &mut tmp2);
            for i in 0..d {
                g_seq[t][i] += tmp2[i];
            }

            let mut do_proj = vec![0.0f32; d];
            for i in 0..d {
                let gs = g_seq[t][i] * res_scale;
                self.g_attn_scale[i] += gs * cache.o_proj[t][i];
                do_proj[i] = gs * self.attn_scale[i];
            }
            let mut d_attn = vec![0.0f32; d];
            if self.kind.uses_butterfly() {
                self.bf_o.as_mut().unwrap().backward_rev(&cache.o_h1[t], &do_proj, &mut d_attn, &mut tmp1, &mut tmp2);
            } else if self.kind == ProjKind::DenseDotFull {
                self.dn_o.as_mut().unwrap().backward(&cache.attn_out[t], &do_proj, &mut d_attn);
            } else {
                for i in 0..d { d_attn[i] = do_proj[i] * self.s_o[i]; }
                fwht_f32(&mut d_attn);
            }

            let cur_len = (t + 1).min(win);
            let chunk_start = (t / bptt_limit) * bptt_limit;
            for h in 0..nh {
                let s = h * HEAD_DIM;
                let tau = self.log2_tau[h].exp2();
                let al_off = h * win;

                let mut d_alpha = [0.0f32; 160];
                let mut avg = 0.0f32;
                for age in 0..cur_len {
                    let k_pos = t - age;
                    let a = cache.alpha[t][al_off + age];
                    let mut dot = 0.0f32;
                    for r in 0..HEAD_DIM {
                        dot += d_attn[s + r] * cache.v_buf[k_pos][s + r];
                    }
                    d_alpha[age] = dot;
                    avg += a * dot;
                    if k_pos >= chunk_start {
                        for r in 0..HEAD_DIM {
                            dv_buf[k_pos][s + r] += a * d_attn[s + r];
                        }
                    }
                }
                self.g_sink_bias[h] += -cache.alpha_sink[t][h] * avg;

                let mut dq_u = [0.0f32; HEAD_DIM];
                for age in 0..cur_len {
                    let k_pos = t - age;
                    let a = cache.alpha[t][al_off + age];
                    let d_sc = a * (d_alpha[age] - avg);
                    self.g_log2_tau[h] += d_sc * tau * ln2 * cache.metric[t][al_off + age];
                    if self.kind.uses_butterfly() || self.kind == ProjKind::DenseDotFull {
                        self.g_rel_bias[al_off + age] += d_sc;
                    }
                    let d_met = d_sc * tau;
                    if self.kind == ProjKind::DenseDotFull {
                        let sc = d_met * inv_shd;
                        for r in 0..HEAD_DIM {
                            dq_raw[t][s + r] += sc * cache.k_raw[k_pos][s + r];
                            if k_pos >= chunk_start {
                                dk_raw[k_pos][s + r] += sc * cache.q_raw[t][s + r];
                            }
                        }
                    } else {
                        let d_pwl = -d_met;
                        let mut dk_u = [0.0f32; HEAD_DIM];
                        for r in 0..HEAD_DIM {
                            let diff = cache.q_u[t][s + r] - cache.k_u[k_pos][s + r];
                            let (_, fp) = pwl_l1(diff.abs());
                            let sgn = if diff > 1e-7 { 1.0 } else if diff < -1e-7 { -1.0 } else { 0.0 };
                            let gdiff = d_pwl * fp * sgn;
                            dq_u[r] += gdiff;
                            dk_u[r] = -gdiff;
                        }
                        if k_pos >= chunk_start {
                            unit_l1_backward(&cache.k_u[k_pos][s..s + HEAD_DIM], cache.k_inv[k_pos][h], &dk_u, &mut dk_raw[k_pos][s..s + HEAD_DIM]);
                        }
                    }
                }
                if self.kind != ProjKind::DenseDotFull {
                    unit_l1_backward(&cache.q_u[t][s..s + HEAD_DIM], cache.q_inv[t][h], &dq_u, &mut dq_raw[t][s..s + HEAD_DIM]);
                }
            }
        }

        for t in 0..t_len {
            let cur = &cache.ynorm_a[t];
            let prev = if t > 0 { &cache.ynorm_a[t - 1] } else { &zero_vec };
            if self.kind.uses_butterfly() {
                self.bf_q.as_mut().unwrap().backward(cur, &cache.q_h1[t], &dq_raw[t], &mut dn_a[t], &mut tmp1);
                let mut dn_prev_tmp = vec![0.0f32; d];
                self.bf_k.as_mut().unwrap().backward(cur, prev, &cache.k_h1[t], &dk_raw[t], &mut dn_a[t], &mut dn_prev_tmp, &mut tmp1);
                if t > 0 {
                    for i in 0..d { dn_a[t - 1][i] += dn_prev_tmp[i]; }
                }
                self.bf_v.as_mut().unwrap().backward(cur, &cache.v_h1[t], &dv_buf[t], &mut dn_a[t], &mut tmp1);
            } else if self.kind == ProjKind::DenseDotFull {
                self.dn_q.as_mut().unwrap().backward(cur, &dq_raw[t], &mut dn_a[t]);
                self.dn_k.as_mut().unwrap().backward(cur, &dk_raw[t], &mut dn_a[t]);
                self.dn_v.as_mut().unwrap().backward(cur, &dv_buf[t], &mut dn_a[t]);
            } else {
                tmp1.copy_from_slice(&dq_raw[t]);
                fwht_f32(&mut tmp1);
                for i in 0..d { dn_a[t][i] += tmp1[i] * self.s_qk[i]; }
                tmp1.copy_from_slice(&dk_raw[t]);
                fwht_f32(&mut tmp1);
                if t > 0 {
                    for i in 0..d { dn_a[t - 1][i] += tmp1[i] * self.s_qk[i]; }
                }
                tmp1.copy_from_slice(&dv_buf[t]);
                fwht_f32(&mut tmp1);
                for i in 0..d { dn_a[t][i] += tmp1[i] * self.s_v[i]; }
            }
        }
        for t in 0..t_len {
            rms_norm_backward(&cache.ynorm_a[t], cache.inv_rms_a[t], &mut dn_a[t]);
            for i in 0..d { g_seq[t][i] += dn_a[t][i]; }
        }
    }
}

// ============================================================================
// 4. 0-MatMul Upgraded-L1 Copy-Pointer Head (`P_final = (1-g) P_base + g * P_L1_copy`)
// ============================================================================

/// Pure 0-MatMul Copy-Pointer Head:
/// - `Q_ptr(t) = Butterfly1(z_final[t])`
/// - `K_ptr(j) = ButterflyKey(z_final[j], z_final[j-1])` (matches context token `tok[j]` to copy!)
/// - Score `s(t, j) = -tau * sum_i pwl_l1(|Q_u[t][i] - K_u[j][i]|) + rel_bias[t - j]` (`j = 0..t`!)
/// - `alpha_ptr(t, j) = softmax_j(s(t, j))` -> directly copies `tokens[j]` into output distribution!
/// - `g_copy(t) = sigmoid(<w_gate, z_final[t]> + b_gate)`!
struct L1CopyPointerHead {
    dim: usize,
    win_len: usize,
    bf_q: Butterfly1,
    bf_k: ButterflyKey,
    log2_tau: Vec<f32>, // 1 scalar in Vec for `adamw_slice`
    g_log2_tau: Vec<f32>,
    m_log2_tau: Vec<f32>,
    v_log2_tau: Vec<f32>,
    rel_bias: Vec<f32>,
    g_rel_bias: Vec<f32>,
    m_rel_bias: Vec<f32>,
    v_rel_bias: Vec<f32>,
    w_gate: Vec<f32>,
    g_w_gate: Vec<f32>,
    m_w_gate: Vec<f32>,
    v_w_gate: Vec<f32>,
    b_gate: Vec<f32>,
    g_b_gate: Vec<f32>,
    m_b_gate: Vec<f32>,
    v_b_gate: Vec<f32>,
}

struct PointerCache {
    q_h1: Vec<Vec<f32>>,
    k_h1: Vec<Vec<f32>>,
    q_u: Vec<Vec<f32>>,
    k_u: Vec<Vec<f32>>,
    q_inv: Vec<f32>,
    k_inv: Vec<f32>,
    alpha: Vec<Vec<f32>>,  // [T][win_len]
    metric: Vec<Vec<f32>>, // [T][win_len]
    g_copy: Vec<f32>,
}

impl L1CopyPointerHead {
    fn new(dim: usize, win_len: usize, seed: u64) -> Self {
        let mut st = mix64(seed);
        Self {
            dim,
            win_len,
            bf_q: Butterfly1::new(dim, &mut st),
            bf_k: ButterflyKey::new(dim, &mut st),
            log2_tau: vec![3.0], // `tau = 8.0` for Unit-L1 across D dims
            g_log2_tau: vec![0.0],
            m_log2_tau: vec![0.0],
            v_log2_tau: vec![0.0],
            rel_bias: vec![0.0; win_len],
            g_rel_bias: vec![0.0; win_len],
            m_rel_bias: vec![0.0; win_len],
            v_rel_bias: vec![0.0; win_len],
            w_gate: (0..dim).map(|_| rand_signed(&mut st, 0.08)).collect(),
            g_w_gate: vec![0.0; dim],
            m_w_gate: vec![0.0; dim],
            v_w_gate: vec![0.0; dim],
            b_gate: vec![0.0],
            g_b_gate: vec![0.0],
            m_b_gate: vec![0.0],
            v_b_gate: vec![0.0],
        }
    }

    fn param_count(&self) -> usize {
        6 * self.dim + self.win_len + 2
    }

    fn forward_seq(&self, z_final: &[Vec<f32>]) -> PointerCache {
        let t_len = z_final.len();
        let d = self.dim;
        let win = self.win_len;
        let zero = vec![0.0f32; d];
        let mut q_h1 = vec![vec![0.0; d]; t_len];
        let mut k_h1 = vec![vec![0.0; d]; t_len];
        let mut q_u = vec![vec![0.0; d]; t_len];
        let mut k_u = vec![vec![0.0; d]; t_len];
        let mut q_inv = vec![1.0; t_len];
        let mut k_inv = vec![1.0; t_len];
        let mut q_raw = vec![0.0; d];
        let mut k_raw = vec![0.0; d];

        for t in 0..t_len {
            let cur = &z_final[t];
            let prev = if t > 0 { &z_final[t - 1] } else { &zero };
            self.bf_q.forward(cur, &mut q_h1[t], &mut q_raw);
            self.bf_k.forward(cur, prev, &mut k_h1[t], &mut k_raw);
            q_inv[t] = unit_l1_norm(&q_raw, &mut q_u[t]);
            k_inv[t] = unit_l1_norm(&k_raw, &mut k_u[t]);
        }

        let tau = self.log2_tau[0].exp2();
        let inv_sd = 1.0 / (d as f32).sqrt();
        let mut alpha = vec![vec![0.0; win]; t_len];
        let mut metric = vec![vec![0.0; win]; t_len];
        let mut g_copy = vec![0.0; t_len];

        for t in 0..t_len {
            let mut dot_g = 0.0f32;
            for i in 0..d {
                dot_g += self.w_gate[i] * z_final[t][i];
            }
            g_copy[t] = sigmoid(dot_g * inv_sd + self.b_gate[0]);

            let cur_len = (t + 1).min(win);
            let mut max_sc = f32::NEG_INFINITY;
            for age in 0..cur_len {
                let k_pos = t - age;
                let mut pwl = 0.0f32;
                for i in 0..d {
                    pwl += pwl_l1((q_u[t][i] - k_u[k_pos][i]).abs()).0;
                }
                let met = -pwl;
                metric[t][age] = met;
                let sc = tau * met + self.rel_bias[age];
                alpha[t][age] = sc;
                if sc > max_sc { max_sc = sc; }
            }
            let mut denom = 0.0f32;
            for age in 0..cur_len {
                let e = (alpha[t][age] - max_sc).exp();
                alpha[t][age] = e;
                denom += e;
            }
            let inv_d = 1.0 / denom.max(1e-12);
            for age in 0..cur_len {
                alpha[t][age] *= inv_d;
            }
        }

        PointerCache { q_h1, k_h1, q_u, k_u, q_inv, k_inv, alpha, metric, g_copy }
    }

    fn backward_seq(
        &mut self,
        z_final: &[Vec<f32>],
        pc: &PointerCache,
        d_alpha_all: &[Vec<f32>],
        d_g_copy_all: &[f32],
        gz_acc: &mut [Vec<f32>],
    ) {
        let t_len = z_final.len();
        let d = self.dim;
        let win = self.win_len;
        let tau = self.log2_tau[0].exp2();
        let ln2 = std::f32::consts::LN_2;
        let inv_sd = 1.0 / (d as f32).sqrt();
        let zero = vec![0.0f32; d];

        let mut dq_raw = vec![vec![0.0f32; d]; t_len];
        let mut dk_raw = vec![vec![0.0f32; d]; t_len];
        let mut tmp = vec![0.0f32; d];

        for t in 0..t_len {
            let dg = d_g_copy_all[t];
            if dg != 0.0 {
                let gc = pc.g_copy[t];
                let d_lgt = dg * gc * (1.0 - gc);
                self.g_b_gate[0] += d_lgt;
                let sc = d_lgt * inv_sd;
                for i in 0..d {
                    self.g_w_gate[i] += sc * z_final[t][i];
                    gz_acc[t][i] += sc * self.w_gate[i];
                }
            }

            let cur_len = (t + 1).min(win);
            let mut avg = 0.0f32;
            let mut any_da = false;
            for age in 0..cur_len {
                let da = d_alpha_all[t][age];
                if da != 0.0 { any_da = true; }
                avg += pc.alpha[t][age] * da;
            }
            if !any_da {
                continue;
            }
            let mut dq_u = vec![0.0f32; d];
            let mut dk_u = vec![0.0f32; d];
            for age in 0..cur_len {
                let k_pos = t - age;
                let d_sc = pc.alpha[t][age] * (d_alpha_all[t][age] - avg);
                if d_sc.abs() < 1e-12 {
                    continue;
                }
                self.g_log2_tau[0] += d_sc * tau * ln2 * pc.metric[t][age];
                self.g_rel_bias[age] += d_sc;
                let d_pwl = -d_sc * tau;
                for i in 0..d {
                    let diff = pc.q_u[t][i] - pc.k_u[k_pos][i];
                    let (_, fp) = pwl_l1(diff.abs());
                    let sgn = if diff > 1e-7 { 1.0 } else if diff < -1e-7 { -1.0 } else { 0.0 };
                    let gd = d_pwl * fp * sgn;
                    dq_u[i] += gd;
                    dk_u[i] = -gd;
                }
                unit_l1_backward(&pc.k_u[k_pos], pc.k_inv[k_pos], &dk_u, &mut dk_raw[k_pos]);
            }
            unit_l1_backward(&pc.q_u[t], pc.q_inv[t], &dq_u, &mut dq_raw[t]);
        }

        for t in 0..t_len {
            let cur = &z_final[t];
            let prev = if t > 0 { &z_final[t - 1] } else { &zero };
            self.bf_q.backward(cur, &pc.q_h1[t], &dq_raw[t], &mut gz_acc[t], &mut tmp);
            let mut gz_prev = vec![0.0f32; d];
            self.bf_k.backward(cur, prev, &pc.k_h1[t], &dk_raw[t], &mut gz_acc[t], &mut gz_prev, &mut tmp);
            if t > 0 {
                for i in 0..d { gz_acc[t - 1][i] += gz_prev[i]; }
            }
        }
    }

    fn step_adamw(&mut self, lr: f32, wd: f32, bc1: f32, bc2: f32) {
        self.bf_q.step_adamw(lr, wd, bc1, bc2);
        self.bf_k.step_adamw(lr, wd, bc1, bc2);
        adamw_slice(&mut self.log2_tau, &mut self.g_log2_tau, &mut self.m_log2_tau, &mut self.v_log2_tau, lr * 0.6, 0.0, bc1, bc2, 6.0);
        adamw_slice(&mut self.rel_bias, &mut self.g_rel_bias, &mut self.m_rel_bias, &mut self.v_rel_bias, lr * 0.6, 0.0, bc1, bc2, 8.0);
        adamw_slice(&mut self.w_gate, &mut self.g_w_gate, &mut self.m_w_gate, &mut self.v_w_gate, lr, wd, bc1, bc2, 4.0);
        adamw_slice(&mut self.b_gate, &mut self.g_b_gate, &mut self.m_b_gate, &mut self.v_b_gate, lr, 0.0, bc1, bc2, 6.0);
    }
}

// ============================================================================
// 5. Full Model (Weight-Tied Flat Softmax for 14B & SemanticTree + Pointer for 14C!)
// ============================================================================

enum OutputHead {
    /// Weight-Tied Softmax (`out_w === in_emb`, standard in GPT/Qwen/Llama — enables zero-shot unseen token copy!)
    TiedFlatSoftmax {
        vocab: usize,
        b: Vec<f32>,
        g_b: Vec<f32>,
        m_b: Vec<f32>,
        v_b: Vec<f32>,
    },
    /// 0-MatMul `O(log V)` Semantic Tree (exact production `BitLM-Unified` head!)
    SemanticTree {
        tree: BinaryOutputTree,
        w: Vec<f32>,
        b: Vec<f32>,
        g_w: Vec<f32>,
        g_b: Vec<f32>,
        m_w: Vec<f32>,
        v_w: Vec<f32>,
        m_b: Vec<f32>,
        v_b: Vec<f32>,
    },
}

struct ButterflyLM {
    kind: ProjKind,
    dim: usize,
    n_layers: usize,
    win_len: usize,
    in_emb: Vec<f32>,
    g_in_emb: Vec<f32>,
    m_in_emb: Vec<f32>,
    v_in_emb: Vec<f32>,
    layers: Vec<ButterflyLayer>,
    head: OutputHead,
    pointer: Option<L1CopyPointerHead>,
    step_count: u64,
}

impl ButterflyLM {
    fn new_tied_flat(kind: ProjKind, dim: usize, n_layers: usize, win_len: usize, vocab: usize, seed: u64) -> Self {
        let mut st = mix64(seed);
        let in_emb = (0..vocab * dim).map(|_| rand_signed(&mut st, 0.5)).collect();
        let layers = (0..n_layers)
            .map(|l| ButterflyLayer::new(kind, dim, win_len, seed ^ ((l as u64 + 1) * 0x9E37_79B9)))
            .collect();
        let pointer = if kind.uses_pointer() {
            Some(L1CopyPointerHead::new(dim, win_len, seed ^ 0x517C_C1B7))
        } else {
            None
        };
        Self {
            kind,
            dim,
            n_layers,
            win_len,
            in_emb,
            g_in_emb: vec![0.0; vocab * dim],
            m_in_emb: vec![0.0; vocab * dim],
            v_in_emb: vec![0.0; vocab * dim],
            layers,
            head: OutputHead::TiedFlatSoftmax {
                vocab,
                b: vec![0.0; vocab],
                g_b: vec![0.0; vocab],
                m_b: vec![0.0; vocab],
                v_b: vec![0.0; vocab],
            },
            pointer,
            step_count: 0,
        }
    }

    fn new_tree(kind: ProjKind, dim: usize, n_layers: usize, win_len: usize, tree: BinaryOutputTree, seed: u64) -> Self {
        let mut st = mix64(seed);
        let vocab = tree.vocab_size;
        let n_int = tree.nodes.len();
        let in_emb = (0..vocab * dim).map(|_| rand_signed(&mut st, 0.25)).collect();
        let layers = (0..n_layers)
            .map(|l| ButterflyLayer::new(kind, dim, win_len, seed ^ ((l as u64 + 1) * 0x9E37_79B9)))
            .collect();
        let pointer = if kind.uses_pointer() {
            Some(L1CopyPointerHead::new(dim, win_len, seed ^ 0x517C_C1B7))
        } else {
            None
        };
        let init_b: Vec<f32> = tree.nodes.iter().map(|n| n.init_bias).collect();
        Self {
            kind,
            dim,
            n_layers,
            win_len,
            in_emb,
            g_in_emb: vec![0.0; vocab * dim],
            m_in_emb: vec![0.0; vocab * dim],
            v_in_emb: vec![0.0; vocab * dim],
            layers,
            head: OutputHead::SemanticTree {
                tree,
                w: (0..n_int * dim).map(|_| rand_signed(&mut st, 0.12)).collect(),
                b: init_b,
                g_w: vec![0.0; n_int * dim],
                g_b: vec![0.0; n_int],
                m_w: vec![0.0; n_int * dim],
                v_w: vec![0.0; n_int * dim],
                m_b: vec![0.0; n_int],
                v_b: vec![0.0; n_int],
            },
            pointer,
            step_count: 0,
        }
    }

    fn total_proj_params(&self) -> usize {
        let lp: usize = self.layers.iter().map(|l| l.proj_param_count()).sum();
        let pp = self.pointer.as_ref().map(|p| p.param_count()).unwrap_or(0);
        lp + pp
    }

    fn bptt_limit(&self) -> usize {
        if self.kind == ProjKind::FrozenBptt16 { 16 } else { self.win_len }
    }

    fn forward_backward_seq(&mut self, tokens: &[u16], loss_weights: &[f32], do_backward: bool) -> (f64, usize, usize) {
        let t_len = tokens.len() - 1;
        let d = self.dim;
        let rs = 1.0 / (self.n_layers as f32).sqrt();
        let inv_sd = 1.0 / (d as f32).sqrt();

        let mut x_seq = vec![vec![0.0f32; d]; t_len];
        for t in 0..t_len {
            let e_off = (tokens[t] as usize) * d;
            x_seq[t].copy_from_slice(&self.in_emb[e_off..e_off + d]);
        }

        let mut caches: Vec<LayerSeqCache> = (0..self.n_layers)
            .map(|_| LayerSeqCache::new(t_len, d, self.win_len))
            .collect();
        for l in 0..self.n_layers {
            self.layers[l].forward_seq(&mut x_seq, &mut caches[l], rs);
        }

        let mut z_final = vec![vec![0.0f32; d]; t_len];
        let mut final_inv_rms = vec![1.0f32; t_len];
        for t in 0..t_len {
            final_inv_rms[t] = rms_norm_forward(&x_seq[t], &mut z_final[t]);
        }

        let ptr_cache = self.pointer.as_ref().map(|p| p.forward_seq(&z_final));
        let mut d_ptr_alpha = if ptr_cache.is_some() { vec![vec![0.0f32; self.win_len]; t_len] } else { Vec::new() };
        let mut d_ptr_g = if ptr_cache.is_some() { vec![0.0f32; t_len] } else { Vec::new() };

        let mut gz_final = vec![vec![0.0f32; d]; t_len];
        let mut total_loss = 0.0f64;
        let mut correct = 0usize;
        let mut scored = 0usize;

        for t in 0..t_len {
            let lw = loss_weights[t];
            if lw <= 0.0 {
                continue;
            }
            let target = tokens[t + 1] as usize;
            scored += 1;

            // Compute pointer probability for `target` if enabled
            let mut p_copy_t = 0.0f32;
            let mut g_c = 0.0f32;
            if let Some(ref pc) = ptr_cache {
                g_c = pc.g_copy[t];
                let cur_len = (t + 1).min(self.win_len);
                for age in 0..cur_len {
                    if tokens[t - age] as usize == target {
                        p_copy_t += pc.alpha[t][age];
                    }
                }
            }

            match &mut self.head {
                OutputHead::TiedFlatSoftmax { vocab, b, g_b, .. } => {
                    let v = *vocab;
                    let z = &z_final[t];
                    let mut probs = vec![0.0f32; v];
                    let mut max_l = f32::NEG_INFINITY;
                    for k in 0..v {
                        let row = &self.in_emb[k * d..(k + 1) * d];
                        let mut dot = 0.0f32;
                        for i in 0..d { dot += row[i] * z[i]; }
                        let lgt = dot * inv_sd + b[k];
                        probs[k] = lgt;
                        if lgt > max_l { max_l = lgt; }
                    }
                    let mut sum_e = 0.0f32;
                    for k in 0..v {
                        probs[k] = (probs[k] - max_l).exp();
                        sum_e += probs[k];
                    }
                    let inv_s = 1.0 / sum_e;
                    for k in 0..v { probs[k] *= inv_s; }

                    let p_base_t = probs[target];
                    let p_mix = if ptr_cache.is_some() {
                        ((1.0 - g_c) * p_base_t + g_c * p_copy_t).max(1e-12)
                    } else {
                        p_base_t.max(1e-12)
                    };
                    total_loss += -(p_mix.ln() as f64) * lw as f64;

                    // Compute exact argmax on mixed distribution
                    let mut best_id = 0usize;
                    let mut best_p = -1.0f32;
                    if let Some(ref pc) = ptr_cache {
                        let mut mix_p: Vec<f32> = probs.iter().map(|&p| (1.0 - g_c) * p).collect();
                        let cur_len = (t + 1).min(self.win_len);
                        for age in 0..cur_len {
                            mix_p[tokens[t - age] as usize] += g_c * pc.alpha[t][age];
                        }
                        for (k, &pk) in mix_p.iter().enumerate() {
                            if pk > best_p { best_p = pk; best_id = k; }
                        }
                    } else {
                        for (k, &pk) in probs.iter().enumerate() {
                            if pk > best_p { best_p = pk; best_id = k; }
                        }
                    }
                    if best_id == target { correct += 1; }

                    if do_backward {
                        // Scale factor on base-model log-prob gradient:
                        // d(-ln P_mix) / d(ln P_base) = - (1 - g_c) * P_base / P_mix
                        let base_scale = if ptr_cache.is_some() {
                            let bs = ((1.0 - g_c) * p_base_t / p_mix) * lw;
                            d_ptr_g[t] += -((p_copy_t - p_base_t) / p_mix) * lw;
                            let cur_len = (t + 1).min(self.win_len);
                            let d_pc = -(g_c / p_mix) * lw;
                            for age in 0..cur_len {
                                if tokens[t - age] as usize == target {
                                    d_ptr_alpha[t][age] += d_pc;
                                }
                            }
                            bs
                        } else {
                            lw
                        };
                        for k in 0..v {
                            let mut dk = probs[k];
                            if k == target { dk -= 1.0; }
                            let dkl = dk * base_scale;
                            g_b[k] += dkl;
                            let sc = dkl * inv_sd;
                            let w_row = &self.in_emb[k * d..(k + 1) * d];
                            let gw_row = &mut self.g_in_emb[k * d..(k + 1) * d];
                            for i in 0..d {
                                gw_row[i] += sc * z[i];
                                gz_final[t][i] += sc * w_row[i];
                            }
                        }
                    }
                }
                OutputHead::SemanticTree { tree, w, b, g_w, g_b, .. } => {
                    let z = &z_final[t];
                    let path = &tree.paths[target];
                    let mut lp = 0.0f64;
                    let mut node_ps = [0.0f32; 32];
                    let mut all_right = true;
                    for (pi, &(nid_u32, bit)) in path.iter().enumerate() {
                        let nid = nid_u32 as usize;
                        let off = nid * d;
                        let mut dot = 0.0f32;
                        for i in 0..d { dot += w[off + i] * z[i]; }
                        let lgt = (dot * inv_sd + b[nid]).clamp(-14.0, 14.0);
                        let p = 1.0 / (1.0 + (-lgt).exp());
                        node_ps[pi] = p;
                        let pb = if bit == 1 { p } else { 1.0 - p };
                        if pb < 0.5 { all_right = false; }
                        lp += (pb.max(1e-7)).ln() as f64;
                    }
                    let p_base_t = (lp.exp() as f32).max(1e-12);
                    let p_mix = if ptr_cache.is_some() {
                        ((1.0 - g_c) * p_base_t + g_c * p_copy_t).max(1e-12)
                    } else {
                        p_base_t
                    };
                    total_loss += -(p_mix.ln() as f64) * lw as f64;

                    if let Some(ref pc) = ptr_cache {
                        if g_c * p_copy_t > 0.5 {
                            correct += 1;
                        } else if g_c < 0.5 && all_right {
                            correct += 1;
                        } else {
                            // Check if top pointer token == target when copy dominates
                            let cur_len = (t + 1).min(self.win_len);
                            let mut best_a = 0.0f32;
                            let mut best_tk = usize::MAX;
                            for age in 0..cur_len {
                                if pc.alpha[t][age] > best_a {
                                    best_a = pc.alpha[t][age];
                                    best_tk = tokens[t - age] as usize;
                                }
                            }
                            if g_c >= 0.5 && best_tk == target {
                                correct += 1;
                            }
                        }
                    } else if all_right {
                        correct += 1;
                    }

                    if do_backward {
                        let base_scale = if ptr_cache.is_some() {
                            let bs = ((1.0 - g_c) * p_base_t / p_mix) * lw;
                            d_ptr_g[t] += -((p_copy_t - p_base_t) / p_mix) * lw;
                            let cur_len = (t + 1).min(self.win_len);
                            let d_pc = -(g_c / p_mix) * lw;
                            for age in 0..cur_len {
                                if tokens[t - age] as usize == target {
                                    d_ptr_alpha[t][age] += d_pc;
                                }
                            }
                            bs
                        } else {
                            lw
                        };
                        for (pi, &(nid_u32, bit)) in path.iter().enumerate() {
                            let nid = nid_u32 as usize;
                            let off = nid * d;
                            let d_lgt = (node_ps[pi] - bit as f32) * base_scale;
                            g_b[nid] += d_lgt;
                            let sc = d_lgt * inv_sd;
                            for i in 0..d {
                                g_w[off + i] += sc * z[i];
                                gz_final[t][i] += sc * w[off + i];
                            }
                        }
                    }
                }
            }
        }

        if do_backward {
            if let (Some(ptr), Some(pc)) = (&mut self.pointer, &ptr_cache) {
                ptr.backward_seq(&z_final, pc, &d_ptr_alpha, &d_ptr_g, &mut gz_final);
            }
            for t in 0..t_len {
                rms_norm_backward(&z_final[t], final_inv_rms[t], &mut gz_final[t]);
            }
            let bptt_lim = self.bptt_limit();
            for l in (0..self.n_layers).rev() {
                self.layers[l].backward_seq(&caches[l], &mut gz_final, rs, bptt_lim);
            }
            for t in 0..t_len {
                let e_off = (tokens[t] as usize) * d;
                for i in 0..d {
                    self.g_in_emb[e_off + i] += gz_final[t][i];
                }
            }
        }

        (total_loss, correct, scored)
    }

    fn step_adamw(&mut self, lr: f32, wd: f32) {
        self.step_count += 1;
        let bc1 = 1.0 - 0.9f32.powi(self.step_count as i32);
        let bc2 = 1.0 - 0.98f32.powi(self.step_count as i32);
        adamw_slice(&mut self.in_emb, &mut self.g_in_emb, &mut self.m_in_emb, &mut self.v_in_emb, lr * 1.2, wd, bc1, bc2, 4.0);
        for l in 0..self.n_layers {
            self.layers[l].step_adamw(lr, wd, bc1, bc2);
        }
        if let Some(ref mut ptr) = self.pointer {
            ptr.step_adamw(lr, wd, bc1, bc2);
        }
        match &mut self.head {
            OutputHead::TiedFlatSoftmax { b, g_b, m_b, v_b, .. } => {
                adamw_slice(b, g_b, m_b, v_b, lr * 0.6, 0.0, bc1, bc2, 8.0);
            }
            OutputHead::SemanticTree { w, b, g_w, g_b, m_w, v_w, m_b, v_b, .. } => {
                adamw_slice(w, g_w, m_w, v_w, lr, wd, bc1, bc2, 4.0);
                adamw_slice(b, g_b, m_b, v_b, lr * 0.6, 0.0, bc1, bc2, 8.0);
            }
        }
    }

    fn generate_greedy(&self, prompt: &[u16], n_gen: usize, stop_tok: Option<u16>) -> (Vec<u16>, f64) {
        let t0 = Instant::now();
        let d = self.dim;
        let rs = 1.0 / (self.n_layers as f32).sqrt();
        let inv_sd = 1.0 / (d as f32).sqrt();
        let mut toks = prompt.to_vec();
        let mut out = Vec::with_capacity(n_gen);

        for _ in 0..n_gen {
            let start = toks.len().saturating_sub(self.win_len);
            let slice = &toks[start..];
            let t_len = slice.len();
            let mut x_seq = vec![vec![0.0f32; d]; t_len];
            for t in 0..t_len {
                let e_off = (slice[t] as usize) * d;
                x_seq[t].copy_from_slice(&self.in_emb[e_off..e_off + d]);
            }
            for l in 0..self.n_layers {
                let mut cache = LayerSeqCache::new(t_len, d, self.win_len);
                self.layers[l].forward_seq(&mut x_seq, &mut cache, rs);
            }
            let mut z_final = vec![vec![0.0f32; d]; t_len];
            for t in 0..t_len {
                rms_norm_forward(&x_seq[t], &mut z_final[t]);
            }
            let ptr_cache = self.pointer.as_ref().map(|p| p.forward_seq(&z_final));
            let last = t_len - 1;
            let z = &z_final[last];

            let nxt: u16 = match &self.head {
                OutputHead::TiedFlatSoftmax { vocab, b, .. } => {
                    let v = *vocab;
                    let mut probs = vec![0.0f32; v];
                    let mut max_l = f32::NEG_INFINITY;
                    for k in 0..v {
                        let row = &self.in_emb[k * d..(k + 1) * d];
                        let mut dot = 0.0f32;
                        for i in 0..d { dot += row[i] * z[i]; }
                        let lgt = dot * inv_sd + b[k];
                        probs[k] = lgt;
                        if lgt > max_l { max_l = lgt; }
                    }
                    let mut sum_e = 0.0f32;
                    for k in 0..v { probs[k] = (probs[k] - max_l).exp(); sum_e += probs[k]; }
                    let inv_s = 1.0 / sum_e;
                    for k in 0..v { probs[k] *= inv_s; }
                    if let Some(ref pc) = ptr_cache {
                        let gc = pc.g_copy[last];
                        for p in &mut probs { *p *= 1.0 - gc; }
                        let cur_len = t_len.min(self.win_len);
                        for age in 0..cur_len {
                            probs[slice[last - age] as usize] += gc * pc.alpha[last][age];
                        }
                    }
                    let mut best = 0usize;
                    let mut best_p = -1.0f32;
                    for (k, &pk) in probs.iter().enumerate() {
                        if pk > best_p { best_p = pk; best = k; }
                    }
                    best as u16
                }
                OutputHead::SemanticTree { tree, w, b, .. } => {
                    // Exact greedy descent for tree base candidate + exact pointer candidates in `slice`!
                    let v = tree.vocab_size as u32;
                    let mut cur = v + tree.root;
                    let mut tree_lp = 0.0f32;
                    loop {
                        if cur < v { break; }
                        let nid = (cur - v) as usize;
                        let tn = &tree.nodes[nid];
                        let off = nid * d;
                        let mut dot = 0.0f32;
                        for i in 0..d { dot += w[off + i] * z[i]; }
                        let lgt = (dot * inv_sd + b[nid]).clamp(-14.0, 14.0);
                        let p = 1.0 / (1.0 + (-lgt).exp());
                        if lgt >= 0.0 {
                            tree_lp += p.max(1e-7).ln();
                            cur = tn.right;
                        } else {
                            tree_lp += (1.0 - p).max(1e-7).ln();
                            cur = tn.left;
                        }
                    }
                    let tree_tok = cur as u16;
                    if let Some(ref pc) = ptr_cache {
                        let gc = pc.g_copy[last];
                        let cur_len = t_len.min(self.win_len);
                        // Aggregate pointer mass per unique token in window (O(W)!)
                        let mut cands: Vec<(u16, f32)> = Vec::with_capacity(cur_len + 1);
                        for age in 0..cur_len {
                            let tk = slice[last - age];
                            let mass = gc * pc.alpha[last][age];
                            if let Some(slot) = cands.iter_mut().find(|(id, _)| *id == tk) {
                                slot.1 += mass;
                            } else {
                                cands.push((tk, mass));
                            }
                        }
                        // Add `(1 - gc) * P_tree(tk)` for each candidate + `tree_tok`
                        let eval_tree_p = |tk: u16| -> f32 {
                            let mut lp = 0.0f32;
                            for &(nid_u32, bit) in &tree.paths[tk as usize] {
                                let nid = nid_u32 as usize;
                                let off = nid * d;
                                let mut dot = 0.0f32;
                                for i in 0..d { dot += w[off + i] * z[i]; }
                                let lgt = (dot * inv_sd + b[nid]).clamp(-14.0, 14.0);
                                let p = 1.0 / (1.0 + (-lgt).exp());
                                lp += (if bit == 1 { p } else { 1.0 - p }).max(1e-7).ln();
                            }
                            lp.exp()
                        };
                        let mut best_tk = tree_tok;
                        let mut best_p = (1.0 - gc) * tree_lp.exp();
                        for (tk, ptr_m) in cands {
                            let tot_p = ptr_m + (1.0 - gc) * eval_tree_p(tk);
                            if tot_p > best_p {
                                best_p = tot_p;
                                best_tk = tk;
                            }
                        }
                        best_tk
                    } else {
                        tree_tok
                    }
                }
            };
            if stop_tok == Some(nxt) {
                break;
            }
            out.push(nxt);
            toks.push(nxt);
        }
        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        let tps = out.len() as f64 / dt;
        (out, tps)
    }
}

// ============================================================================
// 6. Suite 14B: Multi-Token Copy + Role-Swapped Semantic `[MEM]` QA (UNSEEN IDs!)
// ============================================================================

const T_MEM: u16 = 0;
const T_ENDMEM: u16 = 1;
const T_ORG: u16 = 2;
const T_LOC: u16 = 3;
const T_BOSS: u16 = 4;
const T_Q_WHERE: u16 = 5;
const T_Q_WHO: u16 = 6;
const T_ANS: u16 = 7;
const T_SEP: u16 = 8;
const T_COPY: u16 = 9;

struct SyntheticEpisode {
    tokens: Vec<u16>,
    loss_weights: Vec<f32>,
    is_semantic_qa: bool,
    ans_start: usize,
    ans_len: usize,
}

fn gen_suite14b_episode(st: &mut u64, is_test: bool, is_semantic_qa: bool) -> SyntheticEpisode {
    let pick = |st: &mut u64, lo: u16, hi: u16| -> u16 {
        *st = mix64(*st);
        lo + ((*st as usize) % (hi - lo) as usize) as u16
    };
    // 100% DISJOINT ZERO-SHOT UNSEEN TOKEN IDs IN TEST (`120..140` & `220..250` NEVER SEEN IN TRAIN!)
    let (e_lo, e_hi) = if is_test { (120u16, 140u16) } else { (60u16, 120u16) };
    let (v_lo, v_hi) = if is_test { (220u16, 250u16) } else { (140u16, 220u16) };

    let mut toks = Vec::with_capacity(64);
    toks.push(T_MEM);

    if !is_semantic_qa {
        let mut facts: Vec<([u16; 2], [u16; 3])> = Vec::with_capacity(3);
        for _ in 0..3 {
            let e = [pick(st, e_lo, e_hi), pick(st, e_lo, e_hi)];
            let v = [pick(st, v_lo, v_hi), pick(st, v_lo, v_hi), pick(st, v_lo, v_hi)];
            toks.push(T_ORG);
            toks.extend_from_slice(&e);
            toks.extend_from_slice(&v);
            let n_dist = pick(st, 3, 7) as usize;
            for _ in 0..n_dist { toks.push(pick(st, 10, 60)); }
            toks.push(T_SEP);
            facts.push((e, v));
        }
        toks.push(T_ENDMEM);
        let pad = pick(st, 4, 10) as usize;
        for _ in 0..pad { toks.push(pick(st, 10, 60)); }
        let target_i = pick(st, 0, 3) as usize;
        let (e, v) = facts[target_i];
        toks.push(T_COPY);
        toks.push(T_ORG);
        toks.extend_from_slice(&e);
        let ans_start = toks.len();
        toks.extend_from_slice(&v);
        let mut lw = vec![0.0f32; toks.len() - 1];
        for j in 0..3 { lw[ans_start - 1 + j] = 1.0; }
        SyntheticEpisode { tokens: toks, loss_weights: lw, is_semantic_qa: false, ans_start, ans_len: 3 }
    } else {
        let mut facts: Vec<(u16, [u16; 2], [u16; 2])> = Vec::with_capacity(3);
        let mut used_orgs = Vec::new();
        for _ in 0..3 {
            let mut e = pick(st, e_lo, e_hi);
            while used_orgs.contains(&e) { e = pick(st, e_lo, e_hi); }
            used_orgs.push(e);
            let loc = [pick(st, v_lo, v_hi), pick(st, v_lo, v_hi)];
            let boss = [pick(st, v_lo, v_hi), pick(st, v_lo, v_hi)];
            toks.push(T_ORG);
            toks.push(e);
            toks.push(T_LOC);
            toks.extend_from_slice(&loc);
            toks.push(T_BOSS);
            toks.extend_from_slice(&boss);
            let n_dist = pick(st, 2, 5) as usize;
            for _ in 0..n_dist { toks.push(pick(st, 10, 60)); }
            toks.push(T_SEP);
            facts.push((e, loc, boss));
        }
        toks.push(T_ENDMEM);
        let target_i = pick(st, 0, 3) as usize;
        let ask_who = pick(st, 0, 2) == 1;
        let (e, loc, boss) = facts[target_i];
        toks.push(if ask_who { T_Q_WHO } else { T_Q_WHERE });
        toks.push(T_ORG);
        toks.push(e);
        toks.push(T_ANS);
        let ans_start = toks.len();
        if ask_who { toks.extend_from_slice(&boss); } else { toks.extend_from_slice(&loc); }
        let mut lw = vec![0.0f32; toks.len() - 1];
        for j in 0..2 { lw[ans_start - 1 + j] = 1.0; }
        SyntheticEpisode { tokens: toks, loss_weights: lw, is_semantic_qa: true, ans_start, ans_len: 2 }
    }
}

fn run_suite_14b() {
    println!("\n=========================================================================================================");
    println!("  SUITE 14B: Zero-Shot Unseen-Token Multi-Token Copy + Role-Swapped Semantic `[MEM]` QA (Weight-Tied!)");
    println!("=========================================================================================================");
    println!("  Config: D=128, L=2, H=4 (hd=32), W=64, V=256 (Tied) | Train: 4,800 eps | Test: 240 ZERO-SHOT UNSEEN-ID eps");
    println!("  Tasks : (1) 3-Token Induction `A1 A2 -> V1 V2 V3` (2) Role-Swapped `Q_WHO<->BOSS / Q_WHERE<->LOC`\n");

    let mut st_eval = mix64(999_1401);
    let mut test_eps = Vec::with_capacity(240);
    for idx in 0..240 {
        test_eps.push(gen_suite14b_episode(&mut st_eval, true, idx % 2 == 1));
    }

    let modes = [
        ProjKind::FrozenBptt16,
        ProjKind::FrozenBpttFull,
        ProjKind::ButterflyL1Full,
        ProjKind::ButterflyL1Pointer,
        ProjKind::DenseDotFull,
    ];

    println!(
        "{:<48} | {:>7} | {:>8} | {:>8} | {:>8} | {:>8} | {:>7}",
        "Variant", "ProjPar", "CopyTok%", "CopyEM%", "SemQA%", "SemEM%", "Time(s)"
    );
    println!("{}", "-".repeat(114));

    let n_train = 4_800usize;
    let batch = 8usize;
    for &kind in &modes {
        let t0 = Instant::now();
        let mut model = ButterflyLM::new_tied_flat(kind, 128, 2, 64, 256, 2026);
        let proj_params = model.total_proj_params();
        let mut st_tr = mix64(2026_1401);

        let n_steps = n_train / batch;
        for step in 0..n_steps {
            let frac = step as f32 / n_steps as f32;
            let cos_f = 0.5 * (1.0 + (std::f32::consts::PI * frac).cos());
            let lr = 0.0008 + (0.008 - 0.0008) * cos_f;
            for b in 0..batch {
                let ep = gen_suite14b_episode(&mut st_tr, false, (step * batch + b) % 2 == 1);
                model.forward_backward_seq(&ep.tokens, &ep.loss_weights, true);
            }
            model.step_adamw(lr, 1e-4);
        }

        let (mut c_tok, mut c_tot, mut c_em, mut c_n) = (0usize, 0usize, 0usize, 0usize);
        let (mut s_tok, mut s_tot, mut s_em, mut s_n) = (0usize, 0usize, 0usize, 0usize);
        for ep in &test_eps {
            let prompt = &ep.tokens[..ep.ans_start];
            let target = &ep.tokens[ep.ans_start..ep.ans_start + ep.ans_len];
            let (pred, _) = model.generate_greedy(prompt, ep.ans_len, None);
            let mut hit = 0usize;
            for j in 0..ep.ans_len {
                if pred.get(j) == Some(&target[j]) { hit += 1; }
            }
            if ep.is_semantic_qa {
                s_tok += hit; s_tot += ep.ans_len;
                if hit == ep.ans_len { s_em += 1; }
                s_n += 1;
            } else {
                c_tok += hit; c_tot += ep.ans_len;
                if hit == ep.ans_len { c_em += 1; }
                c_n += 1;
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "{:<48} | {:>7} | {:>7.1}% | {:>7.1}% | {:>7.1}% | {:>7.1}% | {:>6.1}s",
            kind.label(),
            proj_params,
            100.0 * c_tok as f64 / c_tot.max(1) as f64,
            100.0 * c_em as f64 / c_n.max(1) as f64,
            100.0 * s_tok as f64 / s_tot.max(1) as f64,
            100.0 * s_em as f64 / s_n.max(1) as f64,
            dt
        );
    }
}

// ============================================================================
// 7. Suite 14C: Real Unseen Vietnamese `UIT-ViQuAD2.0` + 3 Fictional `[MEM]` Prompts!
// ============================================================================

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

fn clip_mem_window(context: &str, anchor: &str, max_chars: usize) -> String {
    if context.chars().count() <= max_chars {
        return context.to_string();
    }
    let chars: Vec<char> = context.chars().collect();
    if let Some(byte_pos) = context.find(anchor) {
        let c_pos = context[..byte_pos].chars().count();
        let start = c_pos.saturating_sub(max_chars / 3);
        let end = (start + max_chars).min(chars.len());
        return chars[start..end].iter().collect();
    }
    chars[..max_chars.min(chars.len())].iter().collect()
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

fn run_suite_14c(train_path: &str, val_path: &str) {
    println!("\n=========================================================================================================");
    println!("  SUITE 14C: Real Unseen Vietnamese `[MEM]` Extractive QA (`UIT-ViQuAD2.0` + 3 Fictional `[MEM]` Tests!)");
    println!("=========================================================================================================");

    let Ok(tr_raw) = fs::read_to_string(train_path) else {
        println!("  [SKIP] {train_path} not found.");
        return;
    };
    let Ok(va_raw) = fs::read_to_string(val_path) else {
        println!("  [SKIP] {val_path} not found.");
        return;
    };

    let parse_items = |raw: &str, limit: usize| -> Vec<(String, String, String)> {
        let mut out = Vec::new();
        for line in raw.lines() {
            if let (Some(c), Some(q), Some(a)) = (
                extract_json_str(line, "context"),
                extract_json_str(line, "question"),
                extract_json_str(line, "answer"),
            ) {
                if !a.is_empty() && a.chars().count() <= 48 && q.chars().count() >= 8 {
                    let mem = clip_mem_window(&c, &a, 140);
                    out.push((mem, q, a));
                    if out.len() >= limit { break; }
                }
            }
        }
        out
    };

    let train_items = parse_items(&tr_raw, 4_000);
    let val_items = parse_items(&va_raw, 150);

    let mut bpe_bytes = Vec::with_capacity(1_500_000);
    for (m, q, a) in &train_items {
        bpe_bytes.extend_from_slice(format!("[MEM] {m} [/MEM]\nHỏi: {q}\nĐáp: {a}\n").as_bytes());
    }
    let tok = BpeTokenizer::train(&bpe_bytes, 2048);
    let sample_ids = tok.encode(&bpe_bytes);
    let mut counts = vec![0u64; tok.vocab_size];
    for &id in &sample_ids { counts[id as usize] += 1; }
    let tree = BinaryOutputTree::build_semantic_from_tokens(&sample_ids, &counts);
    let nl_tok = tok.encode(b"\n")[0];
    let win_len = 128usize;

    let encode_qa = |m: &str, q: &str, a: &str| -> Option<(Vec<u16>, Vec<f32>, usize, usize)> {
        let p_str = format!("[MEM] {m} [/MEM]\nHỏi: {q}\nĐáp: ");
        let a_str = format!("{a}\n");
        let p_ids = tok.encode(p_str.as_bytes());
        let a_ids = tok.encode(a_str.as_bytes());
        if p_ids.len() + a_ids.len() > win_len || a_ids.len() < 2 {
            return None;
        }
        let mut full = p_ids.clone();
        full.extend_from_slice(&a_ids);
        let mut lw = vec![0.0f32; full.len() - 1];
        for j in 0..a_ids.len() {
            lw[p_ids.len() - 1 + j] = 1.0; // Pure Answer-Only SFT loss (standard extractive QA!)
        }
        Some((full, lw, p_ids.len(), a_ids.len()))
    };

    let train_enc: Vec<_> = train_items.iter().filter_map(|(m, q, a)| encode_qa(m, q, a)).collect();
    let val_enc: Vec<_> = val_items
        .iter()
        .filter_map(|(m, q, a)| encode_qa(m, q, a).map(|x| (x, a.clone())))
        .collect();
    println!(
        "  Encoded {} train + {} unseen val UIT-ViQuAD2.0 `[MEM]` sequences inside W={win_len} BPE-2048 (SemTree depth={:.2})\n",
        train_enc.len(),
        val_enc.len(),
        tree.avg_depth
    );

    let modes = [
        ProjKind::FrozenBptt16,
        ProjKind::ButterflyL1Full,
        ProjKind::ButterflyL1Pointer,
        ProjKind::DenseDotFull,
    ];
    println!(
        "{:<48} | {:>7} | {:>8} | {:>8} | {:>8} | {:>7}",
        "Variant (D=128, L=2, W=128, V=2048 SemTree)", "ProjPar", "AnsLoss", "AnsTok%", "ValF1%", "Time(s)"
    );
    println!("{}", "-".repeat(102));

    let fictional_tests = [
        (
            "Tập đoàn công nghệ Hoàng Hôn Xanh được thành lập vào năm 2029 tại thành phố Đà Nẵng bởi kỹ sư Trần Minh Khôi.",
            "Tập đoàn Hoàng Hôn Xanh được thành lập bởi ai?",
            "Trần Minh Khôi",
        ),
        (
            "Sản phẩm chủ lực của tập đoàn là bộ xử lý lượng tử mang tên QuangTử-9 có công suất tiêu thụ chỉ 12 watt.",
            "Bộ xử lý QuangTử-9 có công suất tiêu thụ bao nhiêu?",
            "12 watt",
        ),
        (
            "Trưởng ban kỹ thuật dự án tàu cao tốc Bắc Nam là tiến sĩ Lê Thảo Vy.",
            "Trưởng ban kỹ thuật dự án tàu cao tốc Bắc Nam là ai?",
            "Lê Thảo Vy",
        ),
    ];

    let mut fictional_outputs: Vec<(&'static str, Vec<String>)> = Vec::new();
    let n_epochs = 2usize;
    let batch = 8usize;

    for &kind in &modes {
        let t0 = Instant::now();
        let mut model = ButterflyLM::new_tree(kind, 128, 2, win_len, tree.clone(), 2026);
        let proj_params = model.total_proj_params();
        let total_steps = (train_enc.len() * n_epochs) / batch;
        let mut step = 0usize;
        for ep in 0..n_epochs {
            let mut order: Vec<usize> = (0..train_enc.len()).collect();
            let mut st = mix64(2026 ^ (ep as u64 + 1));
            for i in (1..order.len()).rev() {
                st = mix64(st);
                let j = (st as usize) % (i + 1);
                order.swap(i, j);
            }
            for chunk in order.chunks(batch) {
                let frac = step as f32 / total_steps.max(1) as f32;
                let cos_f = 0.5 * (1.0 + (std::f32::consts::PI * frac).cos());
                let lr = 0.0008 + (0.007 - 0.0008) * cos_f;
                for &idx in chunk {
                    let (ref seq, ref lw, _, _) = train_enc[idx];
                    model.forward_backward_seq(seq, lw, true);
                }
                model.step_adamw(lr, 1e-4);
                step += 1;
            }
        }

        let mut ans_loss_sum = 0.0f64;
        let mut ans_tok_hit = 0usize;
        let mut ans_tok_tot = 0usize;
        let mut f1_sum = 0.0f64;
        for ((seq, lw, p_len, _), truth) in &val_enc {
            let (l_sum, hit, tot) = model.forward_backward_seq(seq, lw, false);
            ans_loss_sum += l_sum;
            ans_tok_hit += hit;
            ans_tok_tot += tot;

            let (pred_ids, _) = model.generate_greedy(&seq[..*p_len], 14, Some(nl_tok));
            let pred_str = String::from_utf8_lossy(&tok.decode(&pred_ids)).trim().to_string();
            f1_sum += token_f1(&pred_str, truth);
        }
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "{:<48} | {:>7} | {:>8.3} | {:>7.1}% | {:>7.1}% | {:>6.1}s",
            kind.label(),
            proj_params,
            ans_loss_sum / ans_tok_tot.max(1) as f64,
            100.0 * ans_tok_hit as f64 / ans_tok_tot.max(1) as f64,
            100.0 * f1_sum / val_enc.len().max(1) as f64,
            dt
        );

        let mut outs = Vec::new();
        for (m, q, _) in &fictional_tests {
            let p_str = format!("[MEM] {m} [/MEM]\nHỏi: {q}\nĐáp: ");
            let p_ids = tok.encode(p_str.as_bytes());
            let (pred_ids, _) = model.generate_greedy(&p_ids, 14, Some(nl_tok));
            outs.push(String::from_utf8_lossy(&tok.decode(&pred_ids)).trim().to_string());
        }
        fictional_outputs.push((kind.label(), outs));
    }

    println!("\n  --- Live Generation on Our 3 Fictional UNSEEN `[MEM]` Questions ---");
    for (qi, (_, q, truth)) in fictional_tests.iter().enumerate() {
        println!("  Q{}: {} (Expected: \"{}\")", qi + 1, q, truth);
        for (lbl, outs) in &fictional_outputs {
            println!("    {:<48} => {}", lbl, outs[qi]);
        }
    }
}

pub fn run_zero_wht_butterfly_test(bench_dir: &str) {
    println!("=========================================================================================================");
    println!("  BÀI TEST 14 — Learnable Butterfly-WHT + 0-MatMul L1 Copy-Pointer + Full-Window BPTT");
    println!("=========================================================================================================");
    run_suite_14b();
    let tr = format!("{bench_dir}/viquad_train.jsonl");
    let va = format!("{bench_dir}/viquad_validation.jsonl");
    run_suite_14c(&tr, &va);
}

// ============================================================================
// 8. Suite 14A: Central Finite-Difference Analytical Gradient Verification!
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
    fn test_suite14a_butterfly_and_dense_bptt_finite_diff() {
        // Repeat tokens so Copy-Pointer target appears in history!
        let tokens: Vec<u16> = vec![1, 5, 9, 2, 7, 1, 5, 9, 2, 7, 5, 9];
        let lw: Vec<f32> = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let eps = 3e-3f32;

        for kind in [ProjKind::ButterflyL1Pointer, ProjKind::DenseDotFull] {
            let mut m = ButterflyLM::new_tied_flat(kind, 64, 2, 16, 16, 4242);
            for v in &mut m.layers[0].rel_bias { *v = 0.05; }
            let _ = m.forward_backward_seq(&tokens, &lw, true);

            let mut checks: Vec<(&str, Vec<f32>, Vec<f32>)> = Vec::new();
            if kind == ProjKind::ButterflyL1Pointer {
                let g_q1 = m.layers[0].bf_q.as_ref().unwrap().g_d1[..12].to_vec();
                let g_kc = m.layers[0].bf_k.as_ref().unwrap().g_d1_cur[..12].to_vec();
                let g_kp = m.layers[0].bf_k.as_ref().unwrap().g_d1_prev[..12].to_vec();
                let g_o1 = m.layers[0].bf_o.as_ref().unwrap().g_d1[..12].to_vec();
                let g_pq1 = m.pointer.as_ref().unwrap().bf_q.g_d1[..12].to_vec();
                let g_pkp = m.pointer.as_ref().unwrap().bf_k.g_d1_prev[..12].to_vec();
                let g_pwg = m.pointer.as_ref().unwrap().g_w_gate[..12].to_vec();

                let mut num = |getter: &dyn Fn(&mut ButterflyLM, usize) -> &mut f32| -> Vec<f32> {
                    let mut out = Vec::with_capacity(12);
                    for i in 0..12 {
                        let orig = *getter(&mut m, i);
                        *getter(&mut m, i) = orig + eps;
                        let (lp, _, _) = m.forward_backward_seq(&tokens, &lw, false);
                        *getter(&mut m, i) = orig - eps;
                        let (lm, _, _) = m.forward_backward_seq(&tokens, &lw, false);
                        *getter(&mut m, i) = orig;
                        out.push(((lp - lm) / (2.0 * eps as f64)) as f32);
                    }
                    out
                };

                checks.push(("bf_q.d1", g_q1, num(&|mm, i| &mut mm.layers[0].bf_q.as_mut().unwrap().d1[i])));
                checks.push(("bf_k.d1_cur", g_kc, num(&|mm, i| &mut mm.layers[0].bf_k.as_mut().unwrap().d1_cur[i])));
                checks.push(("bf_k.d1_prev", g_kp, num(&|mm, i| &mut mm.layers[0].bf_k.as_mut().unwrap().d1_prev[i])));
                checks.push(("bf_o.d1", g_o1, num(&|mm, i| &mut mm.layers[0].bf_o.as_mut().unwrap().d1[i])));
                checks.push(("ptr.bf_q.d1", g_pq1, num(&|mm, i| &mut mm.pointer.as_mut().unwrap().bf_q.d1[i])));
                checks.push(("ptr.bf_k.d1_prev", g_pkp, num(&|mm, i| &mut mm.pointer.as_mut().unwrap().bf_k.d1_prev[i])));
                checks.push(("ptr.w_gate", g_pwg, num(&|mm, i| &mut mm.pointer.as_mut().unwrap().w_gate[i])));
            } else {
                let g_wq = m.layers[0].dn_q.as_ref().unwrap().g[..12].to_vec();
                let g_wo = m.layers[0].dn_o.as_ref().unwrap().g[..12].to_vec();
                let mut num = |getter: &dyn Fn(&mut ButterflyLM, usize) -> &mut f32| -> Vec<f32> {
                    let mut out = Vec::with_capacity(12);
                    for i in 0..12 {
                        let orig = *getter(&mut m, i);
                        *getter(&mut m, i) = orig + eps;
                        let (lp, _, _) = m.forward_backward_seq(&tokens, &lw, false);
                        *getter(&mut m, i) = orig - eps;
                        let (lm, _, _) = m.forward_backward_seq(&tokens, &lw, false);
                        *getter(&mut m, i) = orig;
                        out.push(((lp - lm) / (2.0 * eps as f64)) as f32);
                    }
                    out
                };
                checks.push(("dn_q.w", g_wq, num(&|mm, i| &mut mm.layers[0].dn_q.as_mut().unwrap().w[i])));
                checks.push(("dn_o.w", g_wo, num(&|mm, i| &mut mm.layers[0].dn_o.as_mut().unwrap().w[i])));
            }

            for (name, ana, num) in checks {
                let cos = cosine_sim(&ana, &num);
                assert!(
                    cos > 0.995,
                    "Suite 14A finite-diff failed for {kind:?}.{name}: cos={cos:.6} ana={ana:?} num={num:?}"
                );
            }
        }
    }
}
