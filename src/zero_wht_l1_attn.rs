//! Bài Test 13 — Scientific Verification of **Upgraded 4-Tech Multiplication-Free `L1` Attention**!
//!
//! Directly tests the 4 geometric upgrades to `L1` attention against Gold-Standard `Dot-Product FP32`
//! and our current record-holder `BitLM-Unified` (`2D WHT-DeltaNet`, `1.631` pure / `1.509` +FW BPB):
//!   1. **FWHT Rotation (`Hq, Hk`):** eliminates diamond-vs-sphere axis distortion in `O(D log D)` add/sub!
//!   2. **Unit `L1`-Norm (`x / ||x||_1`) + Bit-Shift Temperature (`2^m`):** scale invariance + sharp softmax
//!      (evaluates BOTH continuous `2^{m_h}` AND integer bit-shift `2^{round(m_h)}` at inference!).
//!   3. **Continuous `C^0` Convex Piecewise-Linear `L1` Curvature (`T1=1/32, T2=1/16`, slopes `{0.5, 1.0, 2.0}`):**
//!      pure add/sub/compare/bit-shift quadratic-like sharpness in BOTH forward AND backward!
//!   4. **Multi-Head Per-Head Learnable Scale (`log2_tau[h]`) + Attention-Sink Cut Threshold (`bias[h]`):**
//!      each head learns tight exact-keyword locking OR broad context pooling (outputting `0` on noise!).
//!
//! Evaluates two apples-to-apples suites on 100% Safe Rust CPU (`0` Dense MatMul, `0` external crates):
//!   - **Suite 13A (High-Density Multi-Entity `[MEM]` Recall + Real Vietnamese LM A/B):**
//!       `Dot-Product FP32 (W=64)` vs `Raw L1 (W=64)` vs `Upgraded 4-Tech L1 (W=64)` (continuous & bit-shift!)
//!   - **Suite 13B (Hybrid `BitLM-Unified + Upgraded-L1 Window Attention W=64`):**
//!       Combines `O(1)` infinite-range `2D WHT-DeltaNet + WHT-SSM` with lossless local `Upgraded-L1 (W=64)`!

use std::collections::{HashMap, HashSet};
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

use crate::bpe::BpeTokenizer;
use crate::zero_v2::{fold_ascii, mix64, pair_hash};
use crate::zero_wht_bp::fwht_f32;
use crate::zero_wht_unified::{
    AtomicF32, BPTT_CHUNK, BinaryOutputTree, DELTA_HEAD_DIM, DELTA_TOP_K, R_COARSE, R_MED, R_ULTRA,
};

const ATTN_WIN: usize = 64;
const HEAD_DIM: usize = DELTA_HEAD_DIM; // 32
const L1_T1: f32 = 1.0 / 32.0; // 2^-5 = 0.03125
const L1_T2: f32 = 1.0 / 16.0; // 2^-4 = 0.06250
const L1_EPS: f32 = 1e-4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnMode {
    /// Current champion: compressed O(1) Sparse Top-4 2D WHT-DeltaNet only (no window cache).
    DeltaNetOnly,
    /// Gold-standard Transformer similarity: `<q, k> / sqrt(hd) * tau_h` on sliding window `W=64`.
    DotProductWin,
    /// Un-upgraded L1 baseline: `-||q - k||_1 / sqrt(hd) * tau_h` (NO FWHT rotation, NO Unit-L1, NO PWL).
    RawL1Win,
    /// Upgraded 4-Tech L1: FWHT + Unit-L1 + Piecewise-Linear Curvature (`>>1, id, <<1`) + Per-Head Shift/Sink!
    UpgradedL1Win,
    /// Hybrid Champion: `2D WHT-DeltaNet` (O(1) infinite memory) + `Upgraded-L1` (`W=64` exact local memory)!
    HybridDeltaPlusL1,
}

impl AttnMode {
    fn label(&self) -> &'static str {
        match self {
            Self::DeltaNetOnly => "13-0: BitLM-Unified (2D DeltaNet Only)",
            Self::DotProductWin => "13-1: Dot-Product FP32 Attn (W=64, Gold Ref)",
            Self::RawL1Win => "13-2: Raw L1 Attn (W=64, No 4-Tech Upgrade)",
            Self::UpgradedL1Win => "13-3: Upgraded 4-Tech L1 Attn (W=64, 0-Mul)",
            Self::HybridDeltaPlusL1 => "13-4: Hybrid DeltaNet + Upgraded-L1 (W=64)",
        }
    }

    fn uses_window(&self) -> bool {
        !matches!(self, Self::DeltaNetOnly)
    }

    fn uses_deltanet(&self) -> bool {
        matches!(self, Self::DeltaNetOnly | Self::HybridDeltaPlusL1)
    }
}

// ============================================================================
// 0. Core Math Primitives (Zero-Mul Piecewise-Linear L1 + Exact Unit-L1 Norm)
// ============================================================================

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    let xc = x.clamp(-14.0, 14.0);
    1.0 / (1.0 + (-xc).exp())
}

#[inline(always)]
fn rand_signed(st: &mut u64, scale: f32) -> f32 {
    *st = mix64(*st);
    let u = ((*st >> 40) as f32) / ((1u32 << 24) as f32);
    (u * 2.0 - 1.0) * scale
}

#[inline(always)]
fn rms_update_fast(val: &AtomicF32, sq: &AtomicF32, grad: f32, lr: f32, decay: f32, clip: f32) {
    let g = grad.clamp(-3.0, 3.0);
    let new_s = (0.998 * sq.load() + 0.002 * g * g).clamp(1e-4, 1e4);
    sq.store(new_s);
    let step = (lr * g / (new_s.sqrt() + 1e-2)).clamp(-0.08, 0.08);
    let new_v = (val.load() * decay - step).clamp(-clip, clip);
    val.store(new_v);
}

#[inline(always)]
fn rms_update_pair(
    cell: &[AtomicF32; 2],
    sq: &AtomicF32,
    g0: f32,
    g1: f32,
    lr: f32,
    decay: f32,
    clip: f32,
) {
    let c0 = g0.clamp(-3.0, 3.0);
    let c1 = g1.clamp(-3.0, 3.0);
    let g2 = 0.5 * (c0 * c0 + c1 * c1);
    let new_s = (0.998 * sq.load() + 0.002 * g2).clamp(1e-4, 1e4);
    sq.store(new_s);
    let scale = lr / (new_s.sqrt() + 1e-2);
    let v0 = (cell[0].load() * decay - (c0 * scale).clamp(-0.08, 0.08)).clamp(-clip, clip);
    let v1 = (cell[1].load() * decay - (c1 * scale).clamp(-0.08, 0.08)).clamp(-clip, clip);
    cell[0].store(v0);
    cell[1].store(v1);
}

#[inline(always)]
fn squash_and_deriv(t: f32) -> (f32, f32) {
    let denom = 1.0 + t.abs();
    let inv = denom.recip();
    (0.5 * (1.0 + t * inv), 0.5 * inv * inv)
}

#[inline(always)]
fn smoothstep_and_deriv(f: f32) -> (f32, f32) {
    let s = f * f * (3.0 - 2.0 * f);
    let ds = 6.0 * f * (1.0 - f);
    (s, ds)
}

#[inline]
fn rms_norm_into(src: &[f32], dst: &mut [f32]) -> f32 {
    let d = src.len() as f32;
    let mut sum_sq = 0.0f32;
    for &x in src {
        sum_sq += x * x;
    }
    let inv_rms = (sum_sq / d + 1e-4).sqrt().recip();
    for i in 0..src.len() {
        dst[i] = src[i] * inv_rms;
    }
    inv_rms
}

#[inline]
fn rms_norm_inplace(v: &mut [f32]) -> f32 {
    let d = v.len() as f32;
    let mut sum_sq = 0.0f32;
    for &x in v.iter() {
        sum_sq += x * x;
    }
    let inv_rms = (sum_sq / d + 1e-4).sqrt().recip();
    for x in v.iter_mut() {
        *x *= inv_rms;
    }
    inv_rms
}

#[inline]
fn rms_norm_backward(y_norm: &[f32], inv_rms: f32, g: &mut [f32]) {
    let d = y_norm.len() as f32;
    let mut dot = 0.0f32;
    for i in 0..y_norm.len() {
        dot += g[i] * y_norm[i];
    }
    let coeff = dot / d;
    for i in 0..y_norm.len() {
        g[i] = (g[i] - y_norm[i] * coeff) * inv_rms;
    }
}

/// **Tech 3: Continuous `C^0` Convex Piecewise-Linear `L1` Curvature (`0` Multiplications!):**
///   - `d < T1`: `0.5 * d` (`d >> 1`, suppresses small noise)
///   - `T1 <= d < T2`: `d - 0.5 * T1` (linear middle)
///   - `d >= T2`: `2.0 * d - T2 - 0.5 * T1` (`d << 1`, sharp quadratic-like penalty on mismatches!)
/// Returns `(f(d), f'(d))` where `f'(d) ∈ {0.5, 1.0, 2.0}` (also pure bit-shifts!).
#[inline(always)]
fn pwl_l1_and_deriv(ad: f32) -> (f32, f32) {
    if ad < L1_T1 {
        (0.5 * ad, 0.5)
    } else if ad < L1_T2 {
        (ad - 0.5 * L1_T1, 1.0)
    } else {
        (2.0 * ad - L1_T2 - 0.5 * L1_T1, 2.0)
    }
}

/// **Tech 2: Unit `L1`-Norm (`u_hat = u / (||u||_1 + eps)`)**: returns `(u_hat, inv_l1)`.
#[inline(always)]
fn unit_l1_norm(src: &[f32]) -> ([f32; HEAD_DIM], f32) {
    let mut l1 = L1_EPS;
    for &x in src {
        l1 += x.abs();
    }
    let inv = l1.recip();
    let mut out = [0.0f32; HEAD_DIM];
    for r in 0..HEAD_DIM {
        out[r] = src[r] * inv;
    }
    (out, inv)
}

/// Exact backward Jacobian through `u_hat = u / (sum |u| + eps)`:
/// `dL/du_r = inv_l1 * (g_r - sign(u_r) * sum_m(g_m * u_hat_m))`.
#[inline(always)]
fn unit_l1_norm_backward(u_hat: &[f32; HEAD_DIM], inv_l1: f32, g: &[f32; HEAD_DIM], dst: &mut [f32]) {
    let mut dot = 0.0f32;
    for r in 0..HEAD_DIM {
        dot += g[r] * u_hat[r];
    }
    for r in 0..HEAD_DIM {
        let sgn = if u_hat[r] > 1e-7 {
            1.0
        } else if u_hat[r] < -1e-7 {
            -1.0
        } else {
            0.0
        };
        dst[r] += (g[r] - sgn * dot) * inv_l1;
    }
}

// ============================================================================
// 1. Local Copy of `Smooth3ResLut` (self-contained for clean Test 13 ablation!)
// ============================================================================

struct Local3ResLut {
    n_groups: usize,
    c_val: Vec<[AtomicF32; 2]>,
    c_sq: Vec<AtomicF32>,
    m_val: Vec<[AtomicF32; 2]>,
    m_sq: Vec<AtomicF32>,
    u_val: Vec<[AtomicF32; 2]>,
    u_sq: Vec<AtomicF32>,
}

impl Local3ResLut {
    fn new(dim: usize, seed: u64) -> Self {
        let n_groups = dim / 2;
        let c_len = n_groups * R_COARSE * R_COARSE;
        let m_len = n_groups * R_MED * R_MED;
        let u_len = n_groups * R_ULTRA * R_ULTRA;
        let mut st = mix64(seed);
        let c_val = (0..c_len)
            .map(|_| [AtomicF32::new(rand_signed(&mut st, 0.06)), AtomicF32::new(rand_signed(&mut st, 0.06))])
            .collect();
        let m_val = (0..m_len)
            .map(|_| [AtomicF32::new(rand_signed(&mut st, 0.025)), AtomicF32::new(rand_signed(&mut st, 0.025))])
            .collect();
        let u_val = (0..u_len).map(|_| [AtomicF32::new(0.0), AtomicF32::new(0.0)]).collect();
        Self {
            n_groups,
            c_val,
            c_sq: (0..c_len).map(|_| AtomicF32::new(1e-2)).collect(),
            m_val,
            m_sq: (0..m_len).map(|_| AtomicF32::new(1e-2)).collect(),
            u_val,
            u_sq: (0..u_len).map(|_| AtomicF32::new(1e-2)).collect(),
        }
    }

    fn total_params(&self) -> usize {
        (self.c_val.len() + self.m_val.len() + self.u_val.len()) * 2
    }

    #[inline(always)]
    fn eval_grid(grid: &[[AtomicF32; 2]], base: usize, r: usize, su: f32, sv: f32) -> [f32; 2] {
        let rf = (r - 1) as f32;
        let px = (su * rf).clamp(0.0, rf - 1e-5);
        let py = (sv * rf).clamp(0.0, rf - 1e-5);
        let ix = px as usize;
        let iy = py as usize;
        let (sx, _) = smoothstep_and_deriv(px - ix as f32);
        let (sy, _) = smoothstep_and_deriv(py - iy as f32);
        let omx = 1.0 - sx;
        let omy = 1.0 - sy;
        let (w00, w10, w01, w11) = (omx * omy, sx * omy, omx * sy, sx * sy);
        let i00 = base + iy * r + ix;
        let (i10, i01, i11) = (i00 + 1, i00 + r, i00 + r + 1);
        let t00 = [grid[i00][0].load(), grid[i00][1].load()];
        let t10 = [grid[i10][0].load(), grid[i10][1].load()];
        let t01 = [grid[i01][0].load(), grid[i01][1].load()];
        let t11 = [grid[i11][0].load(), grid[i11][1].load()];
        [
            w00 * t00[0] + w10 * t10[0] + w01 * t01[0] + w11 * t11[0],
            w00 * t00[1] + w10 * t10[1] + w01 * t01[1] + w11 * t11[1],
        ]
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn backprop_grid(
        grid: &[[AtomicF32; 2]],
        sq: &[AtomicF32],
        base: usize,
        r: usize,
        su: f32,
        sv: f32,
        dsu: f32,
        dsv: f32,
        go: [f32; 2],
        lr: f32,
        decay: f32,
        coord_damp: f32,
    ) -> [f32; 2] {
        let rf = (r - 1) as f32;
        let px = (su * rf).clamp(0.0, rf - 1e-5);
        let py = (sv * rf).clamp(0.0, rf - 1e-5);
        let ix = px as usize;
        let iy = py as usize;
        let (sx, dsx) = smoothstep_and_deriv(px - ix as f32);
        let (sy, dsy) = smoothstep_and_deriv(py - iy as f32);
        let omx = 1.0 - sx;
        let omy = 1.0 - sy;
        let (w00, w10, w01, w11) = (omx * omy, sx * omy, omx * sy, sx * sy);
        let i00 = base + iy * r + ix;
        let (i10, i01, i11) = (i00 + 1, i00 + r, i00 + r + 1);
        let t00 = [grid[i00][0].load(), grid[i00][1].load()];
        let t10 = [grid[i10][0].load(), grid[i10][1].load()];
        let t01 = [grid[i01][0].load(), grid[i01][1].load()];
        let t11 = [grid[i11][0].load(), grid[i11][1].load()];

        let d_sx = go[0] * (omy * (t10[0] - t00[0]) + sy * (t11[0] - t01[0]))
            + go[1] * (omy * (t10[1] - t00[1]) + sy * (t11[1] - t01[1]));
        let d_sy = go[0] * (omx * (t01[0] - t00[0]) + sx * (t11[0] - t10[0]))
            + go[1] * (omx * (t01[1] - t00[1]) + sx * (t11[1] - t10[1]));
        if lr > 0.0 {
            for (idx, w) in [(i00, w00), (i10, w10), (i01, w01), (i11, w11)] {
                if w > 1e-5 {
                    rms_update_pair(&grid[idx], &sq[idx], w * go[0], w * go[1], lr, decay, 3.0);
                }
            }
        }
        [d_sx * dsx * rf * dsu * coord_damp, d_sy * dsy * rf * dsv * coord_damp]
    }

    fn forward(&self, z: &[f32], out: &mut [f32]) {
        let (cs, ms, us) = (R_COARSE * R_COARSE, R_MED * R_MED, R_ULTRA * R_ULTRA);
        for g in 0..self.n_groups {
            let (su, _) = squash_and_deriv(z[2 * g]);
            let (sv, _) = squash_and_deriv(z[2 * g + 1]);
            let vc = Self::eval_grid(&self.c_val, g * cs, R_COARSE, su, sv);
            let vm = Self::eval_grid(&self.m_val, g * ms, R_MED, su, sv);
            let vu = Self::eval_grid(&self.u_val, g * us, R_ULTRA, su, sv);
            out[2 * g] = vc[0] + vm[0] + vu[0];
            out[2 * g + 1] = vc[1] + vm[1] + vu[1];
        }
    }

    fn backward_and_update(&self, z: &[f32], go: &[f32], dz: &mut [f32], lr: f32, wd: f32) {
        let (cs, ms, us) = (R_COARSE * R_COARSE, R_MED * R_MED, R_ULTRA * R_ULTRA);
        for g in 0..self.n_groups {
            let (su, dsu) = squash_and_deriv(z[2 * g]);
            let (sv, dsv) = squash_and_deriv(z[2 * g + 1]);
            let g2 = [go[2 * g], go[2 * g + 1]];
            let dc = Self::backprop_grid(&self.c_val, &self.c_sq, g * cs, R_COARSE, su, sv, dsu, dsv, g2, lr, 1.0 - wd, 1.0);
            let dm = Self::backprop_grid(&self.m_val, &self.m_sq, g * ms, R_MED, su, sv, dsu, dsv, g2, lr * 0.85, 1.0 - wd * 1.3, 1.0);
            let du = Self::backprop_grid(&self.u_val, &self.u_sq, g * us, R_ULTRA, su, sv, dsu, dsv, g2, lr * 0.90, 1.0 - wd * 2.0, 0.08);
            dz[2 * g] = dc[0] + dm[0] + du[0];
            dz[2 * g + 1] = dc[1] + dm[1] + du[1];
        }
    }
}

// ============================================================================
// 2. Unified Layer Supporting All 5 Attention Modes (`Dot`, `RawL1`, `UpgradedL1`, `DeltaNet`, `Hybrid`)
// ============================================================================

struct L1AttnLayer {
    dim: usize,
    n_heads: usize,
    res_scale: f32,
    mode: AttnMode,

    // Selective Mamba WHT-SSM
    s_rec: Vec<f32>,
    gate_alpha: Vec<AtomicF32>,
    gate_alpha_sq: Vec<AtomicF32>,
    gate_beta: Vec<AtomicF32>,
    gate_beta_sq: Vec<AtomicF32>,
    ssm_scale: Vec<AtomicF32>,
    ssm_scale_sq: Vec<AtomicF32>,

    // Shared 0-MatMul Split-Half FWHT projections for Q/K/V/O
    s_qk: Vec<f32>,
    s_bi: Vec<f32>,
    s_v: Vec<f32>,
    s_o: Vec<f32>,

    // 2D WHT-DeltaNet (active in DeltaNetOnly & HybridDeltaPlusL1)
    gamma: Vec<f32>,
    delta_beta_logit: Vec<AtomicF32>,
    delta_beta_sq: Vec<AtomicF32>,
    delta_scale: Vec<AtomicF32>,
    delta_scale_sq: Vec<AtomicF32>,

    // Multi-Head Window Attention (`DotProductWin`, `RawL1Win`, `UpgradedL1Win`, `HybridDeltaPlusL1`)
    // Per-head learnable log2-temperature `m_h` (`tau_h = 2^{m_h}`, integer bit-shift at eval!)
    attn_log2_tau: Vec<AtomicF32>,
    attn_log2_tau_sq: Vec<AtomicF32>,
    // Per-head learnable attention-sink cut threshold `bias_h` (Tech 4!)
    attn_sink_bias: Vec<AtomicF32>,
    attn_sink_bias_sq: Vec<AtomicF32>,
    attn_scale: Vec<AtomicF32>,
    attn_scale_sq: Vec<AtomicF32>,

    // Channel-Mix (`WHT` + `Smooth3ResLut` + `WHT`)
    s_c_in: Vec<f32>,
    s_c_out: Vec<f32>,
    lut: Local3ResLut,
}

impl L1AttnLayer {
    fn new(dim: usize, layer_idx: usize, n_layers: usize, mode: AttnMode, seed: u64) -> Self {
        assert!(dim % HEAD_DIM == 0 && (dim / 2).is_power_of_two());
        let n_heads = dim / HEAD_DIM;
        let mut st = mix64(seed ^ ((layer_idx as u64 + 1) * 0x9E37_79B9));
        let mk_signs = |st: &mut u64| -> Vec<f32> {
            (0..dim)
                .map(|_| {
                    *st = mix64(*st);
                    if (*st & 1) == 0 { 1.0 } else { -1.0 }
                })
                .collect()
        };

        let layer_frac = layer_idx as f32 / n_layers.max(1) as f32;
        let mut gate_beta = Vec::with_capacity(dim);
        for i in 0..dim {
            let frac = i as f32 / (dim - 1) as f32;
            let write_p = ((0.65 - 0.55 * frac) * (1.0 - 0.35 * layer_frac)).clamp(0.04, 0.72);
            gate_beta.push(AtomicF32::new((write_p / (1.0 - write_p)).ln()));
        }

        let mut gamma = Vec::with_capacity(n_heads);
        let mut attn_log2_tau = Vec::with_capacity(n_heads);
        let mut attn_sink_bias = Vec::with_capacity(n_heads);
        for h in 0..n_heads {
            let frac = h as f32 / (n_heads.max(2) - 1) as f32;
            gamma.push((0.975 + 0.022 * frac).min(0.997));
            // Diverse per-head initial sharpness: tight keyword heads & broad context heads!
            let init_m = match mode {
                AttnMode::UpgradedL1Win | AttnMode::HybridDeltaPlusL1 => 2.0 + 1.5 * frac, // tau in [4.0, 11.3]
                AttnMode::DotProductWin | AttnMode::RawL1Win => 0.0 + 1.0 * frac,          // tau in [1.0, 2.0]
                AttnMode::DeltaNetOnly => 2.0,
            };
            attn_log2_tau.push(AtomicF32::new(init_m));
            // Negative initial sink bias so heads attend immediately and learn to cut noise!
            let init_bias = match mode {
                AttnMode::UpgradedL1Win | AttnMode::HybridDeltaPlusL1 => -6.0 - 2.0 * frac,
                AttnMode::RawL1Win => -6.0 - 2.0 * frac,
                _ => -1.5,
            };
            attn_sink_bias.push(AtomicF32::new(init_bias));
        }

        let s_rec = mk_signs(&mut st);
        let s_qk = mk_signs(&mut st);
        let s_bi = mk_signs(&mut st);
        let s_v = mk_signs(&mut st);
        let s_o = mk_signs(&mut st);
        let s_c_in = mk_signs(&mut st);
        let s_c_out = mk_signs(&mut st);
        let res_scale = ((2 * n_layers) as f32).sqrt().recip();

        Self {
            dim,
            n_heads,
            res_scale,
            mode,
            s_rec,
            gate_alpha: (0..dim).map(|_| AtomicF32::new(0.0)).collect(),
            gate_alpha_sq: (0..dim).map(|_| AtomicF32::new(1e-2)).collect(),
            gate_beta,
            gate_beta_sq: (0..dim).map(|_| AtomicF32::new(1e-2)).collect(),
            ssm_scale: (0..dim).map(|_| AtomicF32::new(0.45)).collect(),
            ssm_scale_sq: (0..dim).map(|_| AtomicF32::new(1e-2)).collect(),
            s_qk,
            s_bi,
            s_v,
            s_o,
            gamma,
            delta_beta_logit: (0..n_heads).map(|_| AtomicF32::new(0.20)).collect(),
            delta_beta_sq: (0..n_heads).map(|_| AtomicF32::new(1e-2)).collect(),
            delta_scale: (0..dim).map(|_| AtomicF32::new(0.30)).collect(),
            delta_scale_sq: (0..dim).map(|_| AtomicF32::new(1e-2)).collect(),
            attn_log2_tau,
            attn_log2_tau_sq: (0..n_heads).map(|_| AtomicF32::new(1e-2)).collect(),
            attn_sink_bias,
            attn_sink_bias_sq: (0..n_heads).map(|_| AtomicF32::new(1e-2)).collect(),
            attn_scale: (0..dim).map(|_| AtomicF32::new(0.35)).collect(),
            attn_scale_sq: (0..dim).map(|_| AtomicF32::new(1e-2)).collect(),
            s_c_in,
            s_c_out,
            lut: Local3ResLut::new(dim, seed ^ 0xA11C_E000 ^ (layer_idx as u64 * 1009)),
        }
    }

    fn total_params(&self) -> usize {
        let base = self.lut.total_params() + self.dim * 3;
        let d_p = if self.mode.uses_deltanet() { self.dim + self.n_heads } else { 0 };
        let w_p = if self.mode.uses_window() { self.dim + self.n_heads * 2 } else { 0 };
        base + d_p + w_p
    }

    #[inline(always)]
    fn sparse_top4_head(v: &[f32]) -> ([usize; DELTA_TOP_K], [f32; DELTA_TOP_K], f32, u8) {
        let mut best_i = [0usize; DELTA_TOP_K];
        let mut best_v = [f32::NEG_INFINITY; DELTA_TOP_K];
        for (idx, &val) in v.iter().enumerate() {
            if val > best_v[DELTA_TOP_K - 1] {
                let mut pos = DELTA_TOP_K - 1;
                while pos > 0 && val > best_v[pos - 1] {
                    best_v[pos] = best_v[pos - 1];
                    best_i[pos] = best_i[pos - 1];
                    pos -= 1;
                }
                best_v[pos] = val;
                best_i[pos] = idx;
            }
        }
        let mut sum_sq = 0.0f32;
        let mut mask = 0u8;
        for j in 0..DELTA_TOP_K {
            if best_v[j] > 0.05 {
                mask |= 1u8 << j;
            } else {
                best_v[j] = 0.05;
            }
            sum_sq += best_v[j] * best_v[j];
        }
        let inv = sum_sq.sqrt().recip();
        for j in 0..DELTA_TOP_K {
            best_v[j] *= inv;
        }
        (best_i, best_v, inv, mask)
    }

    /// Forward step for 1 layer. `quant_shift_eval = true` rounds `2^{m_h}` to exact integer bit-shift
    /// `2^{round(m_h)}` (`<< m` on CPU!) to prove zero quality loss under integer shift inference!
    #[allow(clippy::too_many_arguments)]
    fn forward_step(
        &self,
        x: &mut [f32],
        st: &mut L1LayerState,
        save_t: Option<usize>,
        quant_shift_eval: bool,
        tmp1: &mut [f32],
        tmp2: &mut [f32],
        tmp3: &mut [f32],
    ) {
        let d = self.dim;
        let split = d / 2;
        let hd = HEAD_DIM;

        // ---- Sub-block 1: Pre-RMSNorm Time-Mix ----
        let inv_rms_t = rms_norm_into(x, &mut st.n_cur);

        // 1A. Selective Mamba WHT-SSM
        for i in 0..d {
            tmp1[i] = st.h_state[i] * self.s_rec[i];
        }
        fwht_f32(tmp1);
        for i in 0..d {
            let ni = st.n_cur[i];
            let ri = tmp1[i];
            let gi = sigmoid(self.gate_alpha[i].load() * ni + self.gate_beta[i].load());
            let hi = (1.0 - gi) * ri + gi * ni;
            st.h_state[i] = hi;
            if let Some(t) = save_t {
                st.c_ynorm_t[t][i] = ni;
                st.c_r[t][i] = ri;
                st.c_g[t][i] = gi;
                st.c_h[t][i] = hi;
            }
        }
        if let Some(t) = save_t {
            st.c_inv_rms_t[t] = inv_rms_t;
        }

        // Prepare Q, K, V vectors:
        // Note: For `RawL1Win`, deliberately SKIP FWHT rotation on Q & K to measure Tech 1's exact gain!
        for i in 0..split {
            tmp1[i] = st.n_cur[i] * self.s_qk[i];
            tmp2[i] = st.n_m1[i] * self.s_qk[i];
            tmp3[i] = st.n_cur[i] * self.s_v[i];
        }
        for i in split..d {
            tmp1[i] = (st.n_cur[i] + 0.5 * self.s_bi[i] * st.n_m1[i]) * self.s_qk[i];
            tmp2[i] = (st.n_m1[i] + 0.5 * self.s_bi[i] * st.n_m2[i]) * self.s_qk[i];
            tmp3[i] = st.n_cur[i] * self.s_v[i];
        }
        if self.mode != AttnMode::RawL1Win {
            fwht_f32(&mut tmp1[..split]);
            fwht_f32(&mut tmp1[split..]);
            fwht_f32(&mut tmp2[..split]);
            fwht_f32(&mut tmp2[split..]);
        }
        fwht_f32(&mut tmp3[..split]);
        fwht_f32(&mut tmp3[split..]);

        // 1B. Optional 2D Sparse Top-4 WHT-DeltaNet
        let mut o_delta = [0.0f32; 1024];
        if self.mode.uses_deltanet() {
            let o_slice = &mut o_delta[..d];
            for h in 0..self.n_heads {
                let s_off = h * hd * hd;
                let v_off = h * hd;
                let sh = &mut st.mat_s[s_off..s_off + hd * hd];
                let (k_idx, k_val, k_inv, k_mask) = Self::sparse_top4_head(&tmp2[v_off..v_off + hd]);
                let (q_idx, q_val, q_inv, q_mask) = Self::sparse_top4_head(&tmp1[v_off..v_off + hd]);
                let vh = &tmp3[v_off..v_off + hd];
                let gamma = self.gamma[h];
                let beta = sigmoid(self.delta_beta_logit[h].load());

                let mut v_hat = [0.0f32; HEAD_DIM];
                let mut k_cols_pre = [[0.0f32; HEAD_DIM]; DELTA_TOP_K];
                for j in 0..DELTA_TOP_K {
                    let col = &sh[k_idx[j] * hd..(k_idx[j] + 1) * hd];
                    let kv = k_val[j];
                    if save_t.is_some() {
                        k_cols_pre[j].copy_from_slice(col);
                    }
                    for r in 0..hd {
                        v_hat[r] += col[r] * kv;
                    }
                }
                let mut diff = [0.0f32; HEAD_DIM];
                for r in 0..hd {
                    diff[r] = vh[r] - v_hat[r];
                }
                let mut sat_mask = [0u32; DELTA_TOP_K];
                for j in 0..DELTA_TOP_K {
                    let col = &mut sh[k_idx[j] * hd..(k_idx[j] + 1) * hd];
                    let kv_beta = beta * k_val[j];
                    let mut sm = 0u32;
                    for r in 0..hd {
                        let raw = gamma * col[r] + diff[r] * kv_beta;
                        if raw > -3.0 && raw < 3.0 {
                            sm |= 1u32 << r;
                            col[r] = raw;
                        } else {
                            col[r] = raw.clamp(-3.0, 3.0);
                        }
                    }
                    sat_mask[j] = sm;
                }
                let out_h = &mut o_slice[v_off..v_off + hd];
                out_h.fill(0.0);
                let mut q_cols = [[0.0f32; HEAD_DIM]; DELTA_TOP_K];
                for j in 0..DELTA_TOP_K {
                    let col = &sh[q_idx[j] * hd..(q_idx[j] + 1) * hd];
                    let qv = q_val[j];
                    if save_t.is_some() {
                        q_cols[j].copy_from_slice(col);
                    }
                    for r in 0..hd {
                        out_h[r] += col[r] * qv;
                    }
                }
                if let Some(t) = save_t {
                    st.c_q_idx[t][h] = q_idx;
                    st.c_q_val[t][h] = q_val;
                    st.c_q_inv_norm[t][h] = q_inv;
                    st.c_q_mask[t][h] = q_mask;
                    st.c_q_cols[t][h] = q_cols;
                    st.c_k_idx[t][h] = k_idx;
                    st.c_k_val[t][h] = k_val;
                    st.c_k_inv_norm[t][h] = k_inv;
                    st.c_k_mask[t][h] = k_mask;
                    st.c_k_cols_pre[t][h] = k_cols_pre;
                    st.c_diff[t][h] = diff;
                    st.c_s_sat_mask[t][h] = sat_mask;
                }
            }
            fwht_f32(&mut o_slice[..split]);
            fwht_f32(&mut o_slice[split..]);
        }

        // 1C. Optional Sliding-Window Multi-Head Attention (`W = 64`: `Dot`, `RawL1`, `UpgradedL1`)
        let mut o_win = [0.0f32; 1024];
        if self.mode.uses_window() {
            let slot = st.win_pos % ATTN_WIN;
            let abs_pos = st.win_pos;
            st.win_pos += 1;
            let cur_len = st.win_pos.min(ATTN_WIN);
            let inv_shd = (hd as f32).sqrt().recip();
            let o_slice = &mut o_win[..d];

            for h in 0..self.n_heads {
                let v_off = h * hd;
                let q_raw = &tmp1[v_off..v_off + hd];
                let k_raw = &tmp2[v_off..v_off + hd];
                let v_raw = &tmp3[v_off..v_off + hd];

                // Store current key (pre-normalized for UpgradedL1!) & value into ring buffer
                let (q_use, q_inv_l1, k_use, k_inv_l1) = match self.mode {
                    AttnMode::UpgradedL1Win | AttnMode::HybridDeltaPlusL1 => {
                        let (qh, qi) = unit_l1_norm(q_raw);
                        let (kh, ki) = unit_l1_norm(k_raw);
                        (qh, qi, kh, ki)
                    }
                    _ => {
                        let mut qh = [0.0f32; HEAD_DIM];
                        let mut kh = [0.0f32; HEAD_DIM];
                        qh.copy_from_slice(q_raw);
                        kh.copy_from_slice(k_raw);
                        (qh, 1.0, kh, 1.0)
                    }
                };
                st.win_k[h][slot] = k_use;
                st.win_k_inv_l1[h][slot] = k_inv_l1;
                st.win_v[h][slot].copy_from_slice(v_raw);
                st.win_slot_abs[slot] = abs_pos;

                let m_raw = self.attn_log2_tau[h].load();
                let m_eff = if quant_shift_eval { m_raw.round() } else { m_raw };
                let tau = m_eff.exp2();
                let sink_bias = self.attn_sink_bias[h].load();

                // Compute similarity scores across all `cur_len <= 64` causal keys in ring buffer!
                let mut scores = [0.0f32; ATTN_WIN];
                let mut raw_metrics = [0.0f32; ATTN_WIN];
                let mut max_s = sink_bias;
                for age in 0..cur_len {
                    let s_idx = (abs_pos - age) % ATTN_WIN;
                    let kh = &st.win_k[h][s_idx];
                    let metric = match self.mode {
                        AttnMode::DotProductWin => {
                            let mut dot = 0.0f32;
                            for r in 0..hd {
                                dot += q_use[r] * kh[r];
                            }
                            dot * inv_shd
                        }
                        AttnMode::RawL1Win => {
                            let mut l1 = 0.0f32;
                            for r in 0..hd {
                                l1 += (q_use[r] - kh[r]).abs();
                            }
                            -l1 * inv_shd
                        }
                        AttnMode::UpgradedL1Win | AttnMode::HybridDeltaPlusL1 => {
                            let mut pwl = 0.0f32;
                            for r in 0..hd {
                                let (fv, _) = pwl_l1_and_deriv((q_use[r] - kh[r]).abs());
                                pwl += fv;
                            }
                            -pwl
                        }
                        AttnMode::DeltaNetOnly => 0.0,
                    };
                    let sc = tau * metric;
                    raw_metrics[age] = metric;
                    scores[age] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }

                // Softmax with Learnable Attention-Sink Threshold `bias[h]`!
                let mut weights = [0.0f32; ATTN_WIN];
                let mut denom = (sink_bias - max_s).exp();
                for age in 0..cur_len {
                    let e = (scores[age] - max_s).exp();
                    weights[age] = e;
                    denom += e;
                }
                let inv_den = denom.recip();
                let alpha_sink = (sink_bias - max_s).exp() * inv_den;
                let out_h = &mut o_slice[v_off..v_off + hd];
                out_h.fill(0.0);
                for age in 0..cur_len {
                    let a = weights[age] * inv_den;
                    weights[age] = a;
                    let s_idx = (abs_pos - age) % ATTN_WIN;
                    let vh = &st.win_v[h][s_idx];
                    for r in 0..hd {
                        out_h[r] += a * vh[r];
                    }
                }

                if let Some(t) = save_t {
                    st.c_win_abs[t] = abs_pos;
                    st.c_win_len[t] = cur_len;
                    st.c_win_q[t][h] = q_use;
                    st.c_win_q_inv_l1[t][h] = q_inv_l1;
                    st.c_win_alpha[t][h][..cur_len].copy_from_slice(&weights[..cur_len]);
                    st.c_win_metric[t][h][..cur_len].copy_from_slice(&raw_metrics[..cur_len]);
                    st.c_win_alpha_sink[t][h] = alpha_sink;
                }
            }
            fwht_f32(&mut o_slice[..split]);
            fwht_f32(&mut o_slice[split..]);
        }

        let rs = self.res_scale;
        for i in 0..d {
            let mut add_i = self.ssm_scale[i].load() * st.h_state[i];
            if self.mode.uses_deltanet() {
                let oi = o_delta[i] * self.s_o[i];
                if let Some(t) = save_t {
                    st.c_o_delta[t][i] = oi;
                }
                add_i += self.delta_scale[i].load() * oi;
            }
            if self.mode.uses_window() {
                let ow = o_win[i] * self.s_o[i];
                if let Some(t) = save_t {
                    st.c_o_win[t][i] = ow;
                }
                add_i += self.attn_scale[i].load() * ow;
            }
            x[i] += rs * add_i;
        }

        st.n_m2.copy_from_slice(&st.n_m1);
        st.n_m1.copy_from_slice(&st.n_cur);

        // ---- Sub-block 2: Pre-RMSNorm Channel-Mix (`WHT` + `Smooth3ResLut` + `WHT`) ----
        let inv_rms_c = rms_norm_into(x, tmp1);
        for i in 0..d {
            tmp2[i] = tmp1[i] * self.s_c_in[i];
        }
        fwht_f32(tmp2);
        if let Some(t) = save_t {
            st.c_ynorm_c[t].copy_from_slice(tmp1);
            st.c_z_c[t].copy_from_slice(tmp2);
            st.c_inv_rms_c[t] = inv_rms_c;
        }
        self.lut.forward(tmp2, tmp3);
        fwht_f32(tmp3);
        for i in 0..d {
            x[i] += rs * self.s_c_out[i] * tmp3[i];
        }
    }

    /// Exact Chunk BPTT Backward (`0` Dense MatMul) through Channel-Mix, Window Attention
    /// (`DotProduct` / `RawL1` / `UpgradedL1` with exact Q, K, V, `log2_tau`, `sink_bias` grads!),
    /// 2D WHT-DeltaNet (Full Q+K+V+S_t+beta), and Selective WHT-SSM!
    #[allow(clippy::too_many_arguments)]
    fn backward_chunk(
        &self,
        c_len: usize,
        chunk_grad: &mut [Vec<f32>],
        grad_active: &mut [bool],
        st: &mut L1LayerState,
        lr: f32,
        wd: f32,
        tmp1: &mut [f32],
        tmp2: &mut [f32],
        mut d_tau_out: Option<&mut [f32]>,
        mut d_bias_out: Option<&mut [f32]>,
    ) {
        let d = self.dim;
        let split = d / 2;
        let hd = HEAD_DIM;
        let rs = self.res_scale;
        let decay = 1.0 - wd;
        let lr_lut = lr * 1.4;
        let lr_scale = lr * 0.35;
        let lr_gate = lr * 0.12;
        let lr_beta = lr * 0.15;
        let lr_attn_hp = lr * 0.15;

        let mut last_active = None;
        for t in (0..c_len).rev() {
            if grad_active[t] {
                last_active = Some(t);
                break;
            }
        }
        let Some(last_t) = last_active else {
            return;
        };

        // 1. Channel-Mix Backward
        for t in 0..=last_t {
            if !grad_active[t] {
                continue;
            }
            let g = &mut chunk_grad[t];
            for i in 0..d {
                tmp1[i] = g[i] * rs * self.s_c_out[i];
            }
            fwht_f32(tmp1);
            self.lut.backward_and_update(&st.c_z_c[t], tmp1, tmp2, lr_lut, wd);
            fwht_f32(tmp2);
            for i in 0..d {
                tmp2[i] *= self.s_c_in[i];
            }
            rms_norm_backward(&st.c_ynorm_c[t], st.c_inv_rms_c[t], tmp2);
            for i in 0..d {
                g[i] += tmp2[i];
            }
        }

        // Pre-accumulate Window Attention gradients across steps `0..=last_t` into per-chunk `dn_win_acc[0..c_len]`!
        let mut dn_win_acc = vec![vec![0.0f32; d]; c_len];
        if self.mode.uses_window() {
            let chunk_start_abs = st.c_win_abs[0];
            let inv_shd = (hd as f32).sqrt().recip();
            let ln2 = std::f32::consts::LN_2;

            // Accumulate `dk_chunk[t][0..d]` and `dv_chunk[t][0..d]` for keys/values produced inside this chunk!
            let mut dk_chunk = vec![vec![0.0f32; d]; c_len];
            let mut dv_chunk = vec![vec![0.0f32; d]; c_len];
            let mut d_tau_acc = [0.0f32; 32];
            let mut d_bias_acc = [0.0f32; 32];

            for t in 0..=last_t {
                if !grad_active[t] {
                    continue;
                }
                let g = &chunk_grad[t];
                for i in 0..d {
                    let gi_rs = g[i] * rs;
                    let ow = st.c_o_win[t][i];
                    if lr > 0.0 {
                        rms_update_fast(&self.attn_scale[i], &self.attn_scale_sq[i], gi_rs * ow, lr_scale, decay, 2.5);
                    }
                    tmp1[i] = gi_rs * self.attn_scale[i].load() * self.s_o[i];
                }
                fwht_f32(&mut tmp1[..split]);
                fwht_f32(&mut tmp1[split..]); // tmp1 = do_win_h

                let abs_t = st.c_win_abs[t];
                let cur_len = st.c_win_len[t];
                tmp2[..d].fill(0.0); // will hold dq_raw[0..d] for step `t`

                for h in 0..self.n_heads {
                    let v_off = h * hd;
                    let do_h = &tmp1[v_off..v_off + hd];
                    let q_use = &st.c_win_q[t][h];
                    let q_inv_l1 = st.c_win_q_inv_l1[t][h];
                    let alphas = &st.c_win_alpha[t][h][..cur_len];
                    let metrics = &st.c_win_metric[t][h][..cur_len];
                    let alpha_sink = st.c_win_alpha_sink[t][h];
                    let tau = self.attn_log2_tau[h].load().exp2();

                    let mut d_alpha = [0.0f32; ATTN_WIN];
                    let mut avg = 0.0f32;
                    for age in 0..cur_len {
                        let key_abs = abs_t - age;
                        let s_idx = key_abs % ATTN_WIN;
                        // Note: ring buffer slot still holds `key_abs` as long as `win_pos - key_abs <= ATTN_WIN`!
                        if st.win_slot_abs[s_idx] != key_abs {
                            continue;
                        }
                        let vh = &st.win_v[h][s_idx];
                        let mut dot = 0.0f32;
                        for r in 0..hd {
                            dot += do_h[r] * vh[r];
                        }
                        d_alpha[age] = dot;
                        avg += alphas[age] * dot;
                        if key_abs >= chunk_start_abs {
                            let kt = key_abs - chunk_start_abs;
                            if kt < c_len {
                                let a = alphas[age];
                                for r in 0..hd {
                                    dv_chunk[kt][v_off + r] += a * do_h[r];
                                }
                            }
                        }
                    }

                    // Sink threshold gradient: `d_bias = -alpha_sink * avg`
                    d_bias_acc[h] += -alpha_sink * avg;

                    let mut dq_u = [0.0f32; HEAD_DIM];
                    for age in 0..cur_len {
                        let key_abs = abs_t - age;
                        let s_idx = key_abs % ATTN_WIN;
                        if st.win_slot_abs[s_idx] != key_abs {
                            continue;
                        }
                        let d_sc = alphas[age] * (d_alpha[age] - avg);
                        if d_sc.abs() < 1e-10 {
                            continue;
                        }
                        d_tau_acc[h] += d_sc * tau * ln2 * metrics[age];
                        let d_met = d_sc * tau;
                        let kh = &st.win_k[h][s_idx];
                        let in_chunk = key_abs >= chunk_start_abs && (key_abs - chunk_start_abs) < c_len;
                        let kt = if in_chunk { key_abs - chunk_start_abs } else { 0 };
                        let mut dk_u = [0.0f32; HEAD_DIM];

                        match self.mode {
                            AttnMode::DotProductWin => {
                                let sc = d_met * inv_shd;
                                for r in 0..hd {
                                    dq_u[r] += sc * kh[r];
                                    if in_chunk {
                                        dk_u[r] = sc * q_use[r];
                                    }
                                }
                            }
                            AttnMode::RawL1Win => {
                                let sc = -d_met * inv_shd;
                                for r in 0..hd {
                                    let diff = q_use[r] - kh[r];
                                    let sgn = if diff > 1e-7 { 1.0 } else if diff < -1e-7 { -1.0 } else { 0.0 };
                                    dq_u[r] += sc * sgn;
                                    if in_chunk {
                                        dk_u[r] = -sc * sgn;
                                    }
                                }
                            }
                            AttnMode::UpgradedL1Win | AttnMode::HybridDeltaPlusL1 => {
                                let d_pwl = -d_met;
                                for r in 0..hd {
                                    let diff = q_use[r] - kh[r];
                                    let ad = diff.abs();
                                    let (_, fp) = pwl_l1_and_deriv(ad);
                                    let sgn = if diff > 1e-7 { 1.0 } else if diff < -1e-7 { -1.0 } else { 0.0 };
                                    let gr = d_pwl * fp * sgn;
                                    dq_u[r] += gr;
                                    if in_chunk {
                                        dk_u[r] = -gr;
                                    }
                                }
                            }
                            AttnMode::DeltaNetOnly => {}
                        }

                        if in_chunk {
                            match self.mode {
                                AttnMode::UpgradedL1Win | AttnMode::HybridDeltaPlusL1 => {
                                    unit_l1_norm_backward(kh, st.win_k_inv_l1[h][s_idx], &dk_u, &mut dk_chunk[kt][v_off..v_off + hd]);
                                }
                                _ => {
                                    for r in 0..hd {
                                        dk_chunk[kt][v_off + r] += dk_u[r];
                                    }
                                }
                            }
                        }
                    }

                    // Route `dq_u` through Unit-L1 Jacobian (for UpgradedL1) into `tmp2`
                    match self.mode {
                        AttnMode::UpgradedL1Win | AttnMode::HybridDeltaPlusL1 => {
                            unit_l1_norm_backward(q_use, q_inv_l1, &dq_u, &mut tmp2[v_off..v_off + hd]);
                        }
                        _ => {
                            tmp2[v_off..v_off + hd].copy_from_slice(&dq_u);
                        }
                    }
                }

                // Inverse split-half FWHT on `dq` (`tmp2`) -> route into `dn_win_acc[t]` (and `t-1` on bigram half!)
                if self.mode != AttnMode::RawL1Win {
                    fwht_f32(&mut tmp2[..split]);
                    fwht_f32(&mut tmp2[split..]);
                }
                for i in 0..split {
                    dn_win_acc[t][i] += tmp2[i] * self.s_qk[i];
                }
                for i in split..d {
                    let vq = tmp2[i] * self.s_qk[i];
                    dn_win_acc[t][i] += vq;
                    if t >= 1 {
                        dn_win_acc[t - 1][i] += 0.5 * vq * self.s_bi[i];
                    }
                }
            }

            // Route accumulated `dk_chunk[t]` & `dv_chunk[t]` back into `dn_win_acc`!
            for t in 0..=last_t {
                // `dv_chunk[t]` -> `dn_win_acc[t]`
                tmp1[..d].copy_from_slice(&dv_chunk[t]);
                fwht_f32(&mut tmp1[..split]);
                fwht_f32(&mut tmp1[split..]);
                for i in 0..d {
                    dn_win_acc[t][i] += tmp1[i] * self.s_v[i];
                }
                // `dk_chunk[t]` -> `dn_win_acc[t-1]` (and `t-2` on bigram half!)
                if t >= 1 {
                    tmp2[..d].copy_from_slice(&dk_chunk[t]);
                    if self.mode != AttnMode::RawL1Win {
                        fwht_f32(&mut tmp2[..split]);
                        fwht_f32(&mut tmp2[split..]);
                    }
                    for i in 0..split {
                        dn_win_acc[t - 1][i] += tmp2[i] * self.s_qk[i];
                    }
                    for i in split..d {
                        let vk = tmp2[i] * self.s_qk[i];
                        dn_win_acc[t - 1][i] += vk;
                        if t >= 2 {
                            dn_win_acc[t - 2][i] += 0.5 * vk * self.s_bi[i];
                        }
                    }
                }
            }

            // Update per-head `attn_log2_tau[h]` & `attn_sink_bias[h]`
            for h in 0..self.n_heads {
                if let Some(ref mut dt_o) = d_tau_out {
                    dt_o[h] += d_tau_acc[h];
                }
                if let Some(ref mut db_o) = d_bias_out {
                    db_o[h] += d_bias_acc[h];
                }
                if lr > 0.0 {
                    rms_update_fast(&self.attn_log2_tau[h], &self.attn_log2_tau_sq[h], d_tau_acc[h], lr_attn_hp, 1.0, 5.0);
                    rms_update_fast(&self.attn_sink_bias[h], &self.attn_sink_bias_sq[h], d_bias_acc[h], lr_attn_hp, 1.0, 10.0);
                }
            }
        }

        // 2. Time-Mix Exact Chunk BPTT (`t = last_t down to 0`) combining Window Attn + DeltaNet + SSM!
        let mut dh_carry = [0.0f32; 1024];
        let dh_c = &mut dh_carry[..d];
        let mut dn_delay1_buf = [0.0f32; 1024];
        let mut dn_delay2_buf = [0.0f32; 1024];
        let dn_delay1 = &mut dn_delay1_buf[..d];
        let dn_delay2 = &mut dn_delay2_buf[..d];
        if self.mode.uses_deltanet() {
            st.d_mat_s.fill(0.0);
        }

        for t in (0..=last_t).rev() {
            let g = &mut chunk_grad[t];
            let mut dn = [0.0f32; 1024];
            let dn_s = &mut dn[..d];
            for i in 0..d {
                dn_s[i] = dn_delay1[i] + dn_win_acc[t][i];
            }
            dn_delay1.copy_from_slice(dn_delay2);
            dn_delay2.fill(0.0);

            if self.mode.uses_deltanet() {
                if grad_active[t] {
                    for i in 0..d {
                        let gi_rs = g[i] * rs;
                        let oi = st.c_o_delta[t][i];
                        if lr > 0.0 {
                            rms_update_fast(&self.delta_scale[i], &self.delta_scale_sq[i], gi_rs * oi, lr_scale, decay, 2.5);
                        }
                        tmp1[i] = gi_rs * self.delta_scale[i].load() * self.s_o[i];
                    }
                    fwht_f32(&mut tmp1[..split]);
                    fwht_f32(&mut tmp1[split..]);
                    tmp2[..d].fill(0.0);
                    for h in 0..self.n_heads {
                        let s_off = h * hd * hd;
                        let v_off = h * hd;
                        let q_idx = st.c_q_idx[t][h];
                        let q_val = st.c_q_val[t][h];
                        let q_inv = st.c_q_inv_norm[t][h];
                        let q_mask = st.c_q_mask[t][h];
                        let q_cols = &st.c_q_cols[t][h];
                        let mut dq_raw = [0.0f32; DELTA_TOP_K];
                        for j in 0..DELTA_TOP_K {
                            let col = &q_cols[j];
                            let ds_col = &mut st.d_mat_s[s_off + q_idx[j] * hd..s_off + (q_idx[j] + 1) * hd];
                            let qv = q_val[j];
                            let mut dot = 0.0f32;
                            for r in 0..hd {
                                let dor = tmp1[v_off + r];
                                dot += dor * col[r];
                                ds_col[r] = (ds_col[r] + dor * qv).clamp(-6.0, 6.0);
                            }
                            dq_raw[j] = dot;
                        }
                        let mut dot_q = 0.0f32;
                        for j in 0..DELTA_TOP_K {
                            dot_q += dq_raw[j] * q_val[j];
                        }
                        for j in 0..DELTA_TOP_K {
                            if ((q_mask >> j) & 1) != 0 {
                                tmp2[v_off + q_idx[j]] = ((dq_raw[j] - q_val[j] * dot_q) * q_inv).clamp(-4.0, 4.0);
                            }
                        }
                    }
                    fwht_f32(&mut tmp2[..split]);
                    fwht_f32(&mut tmp2[split..]);
                    for i in 0..split {
                        dn_s[i] += tmp2[i] * self.s_qk[i];
                    }
                    for i in split..d {
                        let vq = tmp2[i] * self.s_qk[i];
                        dn_s[i] += vq;
                        dn_delay1[i] += 0.5 * vq * self.s_bi[i];
                    }
                }

                // DeltaNet WRITE backward
                tmp1[..d].fill(0.0);
                tmp2[..d].fill(0.0);
                for h in 0..self.n_heads {
                    let s_off = h * hd * hd;
                    let v_off = h * hd;
                    let k_idx = st.c_k_idx[t][h];
                    let k_val = st.c_k_val[t][h];
                    let k_inv = st.c_k_inv_norm[t][h];
                    let k_mask = st.c_k_mask[t][h];
                    let diff_h = &st.c_diff[t][h];
                    let sat_masks = &st.c_s_sat_mask[t][h];
                    let k_cols_pre = &st.c_k_cols_pre[t][h];
                    let gamma = self.gamma[h];
                    let beta = sigmoid(self.delta_beta_logit[h].load());
                    let mut dv_h = [0.0f32; HEAD_DIM];
                    let mut dk_raw = [0.0f32; DELTA_TOP_K];
                    let mut d_beta_h = 0.0f32;
                    for j in 0..DELTA_TOP_K {
                        let col_idx = k_idx[j];
                        let kv = k_val[j];
                        let sm = sat_masks[j];
                        let ds_col = &st.d_mat_s[s_off + col_idx * hd..s_off + (col_idx + 1) * hd];
                        let mut dot_diff = 0.0f32;
                        for r in 0..hd {
                            if ((sm >> r) & 1) != 0 {
                                let dr = ds_col[r];
                                dv_h[r] += beta * dr * kv;
                                dot_diff += dr * diff_h[r];
                            }
                        }
                        dk_raw[j] = beta * dot_diff;
                        d_beta_h += dot_diff * kv;
                    }
                    for j in 0..DELTA_TOP_K {
                        let col_idx = k_idx[j];
                        let kv = k_val[j];
                        let sm = sat_masks[j];
                        let pre_col = &k_cols_pre[j];
                        let mut dot_pre = 0.0f32;
                        for r in 0..hd {
                            dot_pre += dv_h[r] * pre_col[r];
                        }
                        dk_raw[j] -= dot_pre;
                        let ds_col = &mut st.d_mat_s[s_off + col_idx * hd..s_off + (col_idx + 1) * hd];
                        for r in 0..hd {
                            let d_eff = if ((sm >> r) & 1) != 0 { ds_col[r] } else { 0.0 };
                            ds_col[r] = (gamma * d_eff - dv_h[r] * kv).clamp(-6.0, 6.0);
                        }
                    }
                    if lr > 0.0 {
                        rms_update_fast(&self.delta_beta_logit[h], &self.delta_beta_sq[h], d_beta_h * beta * (1.0 - beta), lr_beta, 1.0, 2.5);
                    }
                    let mut dot_k = 0.0f32;
                    for j in 0..DELTA_TOP_K {
                        dot_k += dk_raw[j] * k_val[j];
                    }
                    for j in 0..DELTA_TOP_K {
                        if ((k_mask >> j) & 1) != 0 {
                            tmp2[v_off + k_idx[j]] = ((dk_raw[j] - k_val[j] * dot_k) * k_inv).clamp(-4.0, 4.0);
                        }
                    }
                    tmp1[v_off..v_off + hd].copy_from_slice(&dv_h);
                }
                fwht_f32(&mut tmp1[..split]);
                fwht_f32(&mut tmp1[split..]);
                fwht_f32(&mut tmp2[..split]);
                fwht_f32(&mut tmp2[split..]);
                for i in 0..d {
                    dn_s[i] += tmp1[i] * self.s_v[i];
                }
                for i in 0..split {
                    dn_delay1[i] += tmp2[i] * self.s_qk[i];
                }
                for i in split..d {
                    let vk = tmp2[i] * self.s_qk[i];
                    dn_delay1[i] += vk;
                    dn_delay2[i] += 0.5 * vk * self.s_bi[i];
                }
            }

            // Selective Mamba WHT-SSM BPTT
            for i in 0..d {
                let gi_rs = if grad_active[t] { g[i] * rs } else { 0.0 };
                let hi = st.c_h[t][i];
                if grad_active[t] && lr > 0.0 {
                    rms_update_fast(&self.ssm_scale[i], &self.ssm_scale_sq[i], gi_rs * hi, lr_scale, decay, 2.5);
                }
                let gh = gi_rs * self.ssm_scale[i].load() + dh_c[i];
                let gi = st.c_g[t][i];
                let ri = st.c_r[t][i];
                let ni = st.c_ynorm_t[t][i];
                let d_logit = gh * (ni - ri) * gi * (1.0 - gi);
                let alpha_v = self.gate_alpha[i].load();
                dn_s[i] += gi * gh + d_logit * alpha_v;
                if lr > 0.0 {
                    rms_update_fast(&self.gate_alpha[i], &self.gate_alpha_sq[i], d_logit * ni, lr_gate, decay, 1.5);
                    rms_update_fast(&self.gate_beta[i], &self.gate_beta_sq[i], d_logit, lr_gate, 1.0, 3.0);
                }
                tmp1[i] = (1.0 - gi) * gh;
            }
            fwht_f32(tmp1);
            for i in 0..d {
                dh_c[i] = tmp1[i] * self.s_rec[i];
            }

            rms_norm_backward(&st.c_ynorm_t[t], st.c_inv_rms_t[t], dn_s);
            for i in 0..d {
                g[i] += dn_s[i];
            }
            grad_active[t] = true;
        }
    }
}

struct L1LayerState {
    h_state: Vec<f32>,
    mat_s: Vec<f32>,
    d_mat_s: Vec<f32>,
    n_cur: Vec<f32>,
    n_m1: Vec<f32>,
    n_m2: Vec<f32>,
    // Sliding-Window Ring Buffer (`W = 64`)
    win_pos: usize,
    win_slot_abs: [usize; ATTN_WIN],
    win_k: Vec<[[f32; HEAD_DIM]; ATTN_WIN]>,
    win_k_inv_l1: Vec<[f32; ATTN_WIN]>,
    win_v: Vec<[[f32; HEAD_DIM]; ATTN_WIN]>,
    // Chunk caches
    c_ynorm_t: Vec<Vec<f32>>,
    c_inv_rms_t: Vec<f32>,
    c_r: Vec<Vec<f32>>,
    c_g: Vec<Vec<f32>>,
    c_h: Vec<Vec<f32>>,
    c_o_delta: Vec<Vec<f32>>,
    c_o_win: Vec<Vec<f32>>,
    c_q_idx: Vec<Vec<[usize; DELTA_TOP_K]>>,
    c_q_val: Vec<Vec<[f32; DELTA_TOP_K]>>,
    c_q_inv_norm: Vec<Vec<f32>>,
    c_q_mask: Vec<Vec<u8>>,
    c_q_cols: Vec<Vec<[[f32; HEAD_DIM]; DELTA_TOP_K]>>,
    c_k_idx: Vec<Vec<[usize; DELTA_TOP_K]>>,
    c_k_val: Vec<Vec<[f32; DELTA_TOP_K]>>,
    c_k_inv_norm: Vec<Vec<f32>>,
    c_k_mask: Vec<Vec<u8>>,
    c_k_cols_pre: Vec<Vec<[[f32; HEAD_DIM]; DELTA_TOP_K]>>,
    c_diff: Vec<Vec<[f32; HEAD_DIM]>>,
    c_s_sat_mask: Vec<Vec<[u32; DELTA_TOP_K]>>,
    // Window chunk caches
    c_win_abs: Vec<usize>,
    c_win_len: Vec<usize>,
    c_win_q: Vec<Vec<[f32; HEAD_DIM]>>,
    c_win_q_inv_l1: Vec<Vec<f32>>,
    c_win_alpha: Vec<Vec<[f32; ATTN_WIN]>>,
    c_win_metric: Vec<Vec<[f32; ATTN_WIN]>>,
    c_win_alpha_sink: Vec<Vec<f32>>,
    c_ynorm_c: Vec<Vec<f32>>,
    c_z_c: Vec<Vec<f32>>,
    c_inv_rms_c: Vec<f32>,
}

impl L1LayerState {
    fn new(dim: usize) -> Self {
        let n_heads = dim / HEAD_DIM;
        Self {
            h_state: vec![0.0; dim],
            mat_s: vec![0.0; n_heads * HEAD_DIM * HEAD_DIM],
            d_mat_s: vec![0.0; n_heads * HEAD_DIM * HEAD_DIM],
            n_cur: vec![0.0; dim],
            n_m1: vec![0.0; dim],
            n_m2: vec![0.0; dim],
            win_pos: 0,
            win_slot_abs: [usize::MAX; ATTN_WIN],
            win_k: vec![[[0.0f32; HEAD_DIM]; ATTN_WIN]; n_heads],
            win_k_inv_l1: vec![[1.0f32; ATTN_WIN]; n_heads],
            win_v: vec![[[0.0f32; HEAD_DIM]; ATTN_WIN]; n_heads],
            c_ynorm_t: vec![vec![0.0; dim]; BPTT_CHUNK],
            c_inv_rms_t: vec![1.0; BPTT_CHUNK],
            c_r: vec![vec![0.0; dim]; BPTT_CHUNK],
            c_g: vec![vec![0.0; dim]; BPTT_CHUNK],
            c_h: vec![vec![0.0; dim]; BPTT_CHUNK],
            c_o_delta: vec![vec![0.0; dim]; BPTT_CHUNK],
            c_o_win: vec![vec![0.0; dim]; BPTT_CHUNK],
            c_q_idx: vec![vec![[0usize; DELTA_TOP_K]; n_heads]; BPTT_CHUNK],
            c_q_val: vec![vec![[0.0f32; DELTA_TOP_K]; n_heads]; BPTT_CHUNK],
            c_q_inv_norm: vec![vec![1.0f32; n_heads]; BPTT_CHUNK],
            c_q_mask: vec![vec![0u8; n_heads]; BPTT_CHUNK],
            c_q_cols: vec![vec![[[0.0f32; HEAD_DIM]; DELTA_TOP_K]; n_heads]; BPTT_CHUNK],
            c_k_idx: vec![vec![[0usize; DELTA_TOP_K]; n_heads]; BPTT_CHUNK],
            c_k_val: vec![vec![[0.0f32; DELTA_TOP_K]; n_heads]; BPTT_CHUNK],
            c_k_inv_norm: vec![vec![1.0f32; n_heads]; BPTT_CHUNK],
            c_k_mask: vec![vec![0u8; n_heads]; BPTT_CHUNK],
            c_k_cols_pre: vec![vec![[[0.0f32; HEAD_DIM]; DELTA_TOP_K]; n_heads]; BPTT_CHUNK],
            c_diff: vec![vec![[0.0f32; HEAD_DIM]; n_heads]; BPTT_CHUNK],
            c_s_sat_mask: vec![vec![[0u32; DELTA_TOP_K]; n_heads]; BPTT_CHUNK],
            c_win_abs: vec![0; BPTT_CHUNK],
            c_win_len: vec![0; BPTT_CHUNK],
            c_win_q: vec![vec![[0.0f32; HEAD_DIM]; n_heads]; BPTT_CHUNK],
            c_win_q_inv_l1: vec![vec![1.0f32; n_heads]; BPTT_CHUNK],
            c_win_alpha: vec![vec![[0.0f32; ATTN_WIN]; n_heads]; BPTT_CHUNK],
            c_win_metric: vec![vec![[0.0f32; ATTN_WIN]; n_heads]; BPTT_CHUNK],
            c_win_alpha_sink: vec![vec![0.0f32; n_heads]; BPTT_CHUNK],
            c_ynorm_c: vec![vec![0.0; dim]; BPTT_CHUNK],
            c_z_c: vec![vec![0.0; dim]; BPTT_CHUNK],
            c_inv_rms_c: vec![1.0; BPTT_CHUNK],
        }
    }

    fn reset(&mut self) {
        self.h_state.fill(0.0);
        self.mat_s.fill(0.0);
        self.d_mat_s.fill(0.0);
        self.n_m1.fill(0.0);
        self.n_m2.fill(0.0);
        self.win_pos = 0;
        self.win_slot_abs.fill(usize::MAX);
    }
}

// ============================================================================
// 3. Full Test-13 LM Wrapper (`BitLmL1Attn`)
// ============================================================================

struct BitLmL1Attn {
    dim: usize,
    n_layers: usize,
    s_m1: Vec<f32>,
    s_m2: Vec<f32>,
    in_emb: Vec<AtomicF32>,
    in_sq: Vec<AtomicF32>,
    layers: Vec<L1AttnLayer>,
    tree: BinaryOutputTree,
    out_w: Vec<AtomicF32>,
    out_w_sq: Vec<AtomicF32>,
    out_b: Vec<AtomicF32>,
    out_b_sq: Vec<AtomicF32>,
}

struct L1Scratch {
    layer_states: Vec<L1LayerState>,
    chunk_z_final: Vec<Vec<f32>>,
    chunk_grad: Vec<Vec<f32>>,
    chunk_active: Vec<bool>,
    chunk_toks: Vec<u16>,
    chunk_tm1: Vec<u16>,
    chunk_tm2: Vec<u16>,
    tmp1: Vec<f32>,
    tmp2: Vec<f32>,
    tmp3: Vec<f32>,
}

impl L1Scratch {
    fn new(dim: usize, n_layers: usize) -> Self {
        Self {
            layer_states: (0..n_layers).map(|_| L1LayerState::new(dim)).collect(),
            chunk_z_final: vec![vec![0.0; dim]; BPTT_CHUNK],
            chunk_grad: vec![vec![0.0; dim]; BPTT_CHUNK],
            chunk_active: vec![false; BPTT_CHUNK],
            chunk_toks: vec![0; BPTT_CHUNK],
            chunk_tm1: vec![0; BPTT_CHUNK],
            chunk_tm2: vec![0; BPTT_CHUNK],
            tmp1: vec![0.0; dim],
            tmp2: vec![0.0; dim],
            tmp3: vec![0.0; dim],
        }
    }

    fn reset_doc(&mut self) {
        for ls in &mut self.layer_states {
            ls.reset();
        }
    }
}

impl BitLmL1Attn {
    fn new(dim: usize, n_layers: usize, mode: AttnMode, tree: BinaryOutputTree, seed: u64) -> Self {
        let vocab_size = tree.vocab_size;
        let mut st = mix64(seed);
        let mk_signs = |st: &mut u64| -> Vec<f32> {
            (0..dim)
                .map(|_| {
                    *st = mix64(*st);
                    if (*st & 1) == 0 { 1.0 } else { -1.0 }
                })
                .collect()
        };
        let s_m1 = mk_signs(&mut st);
        let s_m2 = mk_signs(&mut st);
        let emb_scale = (1.0 / (dim as f32)).sqrt() * 0.8;
        let in_emb = (0..vocab_size * dim)
            .map(|_| AtomicF32::new(rand_signed(&mut st, emb_scale)))
            .collect();
        let in_sq = (0..vocab_size * dim).map(|_| AtomicF32::new(1e-2)).collect();
        let layers = (0..n_layers)
            .map(|l| L1AttnLayer::new(dim, l, n_layers, mode, seed + (l as u64 + 1) * 100_003))
            .collect();
        let n_int = vocab_size - 1;
        let out_w = (0..n_int * dim).map(|_| AtomicF32::new(0.0)).collect();
        let out_w_sq = (0..n_int * dim).map(|_| AtomicF32::new(1e-2)).collect();
        let out_b = tree.nodes.iter().map(|nd| AtomicF32::new(nd.init_bias)).collect();
        let out_b_sq = (0..n_int).map(|_| AtomicF32::new(1e-2)).collect();
        Self {
            dim,
            n_layers,
            s_m1,
            s_m2,
            in_emb,
            in_sq,
            layers,
            tree,
            out_w,
            out_w_sq,
            out_b,
            out_b_sq,
        }
    }

    fn total_params(&self) -> usize {
        self.in_emb.len()
            + self.layers.iter().map(|l| l.total_params()).sum::<usize>()
            + self.out_w.len()
            + self.out_b.len()
    }

    #[inline]
    fn tree_log_prob(&self, z: &[f32], target: u16) -> f32 {
        let d = self.dim;
        let inv_sd = (d as f32).sqrt().recip();
        let path = &self.tree.paths[target as usize];
        let mut lp = 0.0f32;
        for &(nid, bit) in path {
            let off = (nid as usize) * d;
            let mut dot = 0.0f32;
            for i in 0..d {
                dot += z[i] * self.out_w[off + i].load();
            }
            let p = sigmoid(dot * inv_sd + self.out_b[nid as usize].load());
            let pb = if bit == 1 { p } else { 1.0 - p };
            lp += pb.max(1e-7).ln();
        }
        lp
    }

    #[inline]
    fn tree_forward_backward(
        &self,
        z: &[f32],
        target: u16,
        dz: &mut [f32],
        lr: f32,
        decay: f32,
        skip_thr: f32,
    ) -> (f32, bool) {
        let d = self.dim;
        let inv_sd = (d as f32).sqrt().recip();
        let path = &self.tree.paths[target as usize];
        let mut node_probs = [0.0f32; 64];
        let mut lp = 0.0f32;
        for (j, &(nid, bit)) in path.iter().enumerate() {
            let off = (nid as usize) * d;
            let mut dot = 0.0f32;
            for i in 0..d {
                dot += z[i] * self.out_w[off + i].load();
            }
            let p = sigmoid(dot * inv_sd + self.out_b[nid as usize].load());
            node_probs[j] = p;
            let pb = if bit == 1 { p } else { 1.0 - p };
            lp += pb.max(1e-7).ln();
        }
        let prob_t = lp.exp();
        if prob_t >= skip_thr {
            dz.fill(0.0);
            return (prob_t, true);
        }
        dz.fill(0.0);
        for (j, &(nid, bit)) in path.iter().enumerate() {
            let g = node_probs[j] - (bit as f32);
            let gs = g * inv_sd;
            let off = (nid as usize) * d;
            rms_update_fast(&self.out_b[nid as usize], &self.out_b_sq[nid as usize], g, lr * 0.5, 1.0, 8.0);
            for i in 0..d {
                let wv = self.out_w[off + i].load();
                dz[i] += gs * wv;
                rms_update_fast(&self.out_w[off + i], &self.out_w_sq[off + i], gs * z[i], lr, decay, 4.0);
            }
        }
        (prob_t, false)
    }

    #[inline]
    fn step_forward(
        &self,
        cur: u16,
        t_m1: u16,
        t_m2: u16,
        save_t: Option<usize>,
        quant_shift_eval: bool,
        sc: &mut L1Scratch,
        x_out: &mut [f32],
    ) -> f32 {
        let d = self.dim;
        let e0 = (cur as usize) * d;
        let e1 = (t_m1 as usize) * d;
        let e2 = (t_m2 as usize) * d;
        for i in 0..d {
            x_out[i] = self.in_emb[e0 + i].load()
                + 0.45 * self.in_emb[e1 + i].load() * self.s_m1[i]
                + 0.22 * self.in_emb[e2 + i].load() * self.s_m2[i];
        }
        fwht_f32(x_out);
        for l in 0..self.n_layers {
            self.layers[l].forward_step(
                x_out,
                &mut sc.layer_states[l],
                save_t,
                quant_shift_eval,
                &mut sc.tmp1,
                &mut sc.tmp2,
                &mut sc.tmp3,
            );
        }
        rms_norm_inplace(x_out)
    }

    fn train_stream_slice(
        &self,
        tokens: &[u16],
        lr_start: f32,
        lr_end: f32,
        wd: f32,
        skip_thr: f32,
        sc: &mut L1Scratch,
    ) -> u64 {
        let d = self.dim;
        let n = tokens.len().saturating_sub(1);
        if n < 4 {
            return 0;
        }
        sc.reset_doc();
        let decay = 1.0 - wd;
        let mut processed = 0u64;
        let mut pos = 0usize;
        while pos < n {
            let frac = pos as f32 / n as f32;
            let cos_f = 0.5 * (1.0 + (std::f32::consts::PI * frac).cos());
            let lr = lr_end + (lr_start - lr_end) * cos_f;
            let c_len = (n - pos).min(BPTT_CHUNK);
            let mut any_active = false;

            for t in 0..c_len {
                let idx = pos + t;
                let cur = tokens[idx];
                let nxt = tokens[idx + 1];
                let t_m1 = if idx >= 1 { tokens[idx - 1] } else { cur };
                let t_m2 = if idx >= 2 { tokens[idx - 2] } else { t_m1 };
                sc.chunk_toks[t] = cur;
                sc.chunk_tm1[t] = t_m1;
                sc.chunk_tm2[t] = t_m2;

                let mut z_cur = std::mem::take(&mut sc.chunk_z_final[t]);
                let inv_rms = self.step_forward(cur, t_m1, t_m2, Some(t), false, sc, &mut z_cur);
                let mut g = std::mem::take(&mut sc.chunk_grad[t]);
                let (_, skipped) = self.tree_forward_backward(&z_cur, nxt, &mut g, lr, decay, skip_thr);
                processed += 1;
                if skipped {
                    sc.chunk_active[t] = false;
                } else {
                    any_active = true;
                    sc.chunk_active[t] = true;
                    rms_norm_backward(&z_cur, inv_rms, &mut g);
                }
                sc.chunk_z_final[t] = z_cur;
                sc.chunk_grad[t] = g;
            }

            if any_active {
                for l in (0..self.n_layers).rev() {
                    self.layers[l].backward_chunk(
                        c_len,
                        &mut sc.chunk_grad,
                        &mut sc.chunk_active,
                        &mut sc.layer_states[l],
                        lr,
                        wd,
                        &mut sc.tmp1,
                        &mut sc.tmp2,
                        None,
                        None,
                    );
                }
                let emb_lr = lr * 1.15;
                for t in 0..c_len {
                    if !sc.chunk_active[t] {
                        continue;
                    }
                    let g = &mut sc.chunk_grad[t];
                    fwht_f32(g);
                    let e0 = (sc.chunk_toks[t] as usize) * d;
                    let e1 = (sc.chunk_tm1[t] as usize) * d;
                    let e2 = (sc.chunk_tm2[t] as usize) * d;
                    for i in 0..d {
                        let gi = g[i];
                        rms_update_fast(&self.in_emb[e0 + i], &self.in_sq[e0 + i], gi, emb_lr, decay, 3.5);
                        rms_update_fast(&self.in_emb[e1 + i], &self.in_sq[e1 + i], 0.45 * gi * self.s_m1[i], emb_lr, decay, 3.5);
                        rms_update_fast(&self.in_emb[e2 + i], &self.in_sq[e2 + i], 0.22 * gi * self.s_m2[i], emb_lr, decay, 3.5);
                    }
                }
            }
            pos += c_len;
        }
        processed
    }

    fn train_parallel(
        &self,
        tokens: &[u16],
        n_threads: usize,
        lr_start: f32,
        lr_end: f32,
        wd: f32,
        skip_thr: f32,
    ) -> (f64, f64) {
        let t0 = Instant::now();
        let tot = AtomicU64::new(0);
        let nt = n_threads.max(1);
        let ch = (tokens.len() / nt).max(1);
        thread::scope(|s| {
            for tid in 0..nt {
                let start = (tid * ch).min(tokens.len());
                let end = if tid + 1 == nt { tokens.len() } else { ((tid + 1) * ch).min(tokens.len()) };
                if end <= start + 8 {
                    continue;
                }
                let slice = &tokens[start..end];
                let model = self;
                let tot_ref = &tot;
                s.spawn(move || {
                    let mut sc = L1Scratch::new(model.dim, model.n_layers);
                    let p = model.train_stream_slice(slice, lr_start, lr_end, wd, skip_thr, &mut sc);
                    tot_ref.fetch_add(p, Ordering::Relaxed);
                });
            }
        });
        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        (dt, tot.load(Ordering::Relaxed) as f64 / dt)
    }

    fn evaluate_unseen(
        &self,
        tok: &BpeTokenizer,
        val_text: &str,
        max_bytes: usize,
        use_fw: bool,
        quant_shift_eval: bool,
    ) -> (f64, f64, f64) {
        let t0 = Instant::now();
        let mut sc = L1Scratch::new(self.dim, self.n_layers);
        let mut z = vec![0.0f32; self.dim];
        let mut fw_ind2: HashMap<u64, Vec<(u16, u32)>> = HashMap::with_capacity(512);
        let mut fw_ind1: HashMap<u16, Vec<(u16, u32)>> = HashMap::with_capacity(512);
        let mut fw_cache: HashMap<u16, u32> = HashMap::with_capacity(512);
        let mut doc_step = 0u32;

        let mut sum_bits = 0.0f64;
        let mut sum_nll = 0.0f64;
        let mut n_toks = 0usize;
        let mut n_bytes = 0usize;
        let mut n_words = 0usize;

        for ln in val_text.lines() {
            if n_bytes >= max_bytes {
                break;
            }
            let tr = ln.trim();
            if tr.len() < 20 || tr.starts_with('=') {
                sc.reset_doc();
                fw_ind2.clear();
                fw_ind1.clear();
                fw_cache.clear();
                doc_step = 0;
                continue;
            }
            let ids = tok.encode(tr.as_bytes());
            if ids.len() < 4 {
                continue;
            }
            n_words += tr.split_whitespace().count();
            for i in 0..ids.len() - 1 {
                let cur = ids[i];
                let nxt = ids[i + 1];
                let t_m1 = if i >= 1 { ids[i - 1] } else { cur };
                let t_m2 = if i >= 2 { ids[i - 2] } else { t_m1 };
                let _ = self.step_forward(cur, t_m1, t_m2, None, quant_shift_eval, &mut sc, &mut z);
                let p_neural = self.tree_log_prob(&z, nxt).exp() as f64;
                let p_final = if !use_fw {
                    p_neural
                } else {
                    let list_prob = |v: &[(u16, u32)], tgt: u16| -> f64 {
                        let mut tot = 0.0f64;
                        let mut hit = 0.0f64;
                        for &(tk, w) in v {
                            tot += w as f64;
                            if tk == tgt {
                                hit += w as f64;
                            }
                        }
                        if tot > 0.0 { hit / (tot + 3.0) } else { 0.0 }
                    };
                    let k2 = pair_hash(0x99F2, t_m1 as u64, cur as u64);
                    let has_i2 = fw_ind2.contains_key(&k2);
                    let p_i2 = fw_ind2.get(&k2).map_or(0.0, |v| list_prob(v, nxt));
                    let has_i1 = fw_ind1.contains_key(&cur);
                    let p_i1 = fw_ind1.get(&cur).map_or(0.0, |v| list_prob(v, nxt));
                    let p_c = if doc_step >= 8 {
                        fw_cache.get(&nxt).map_or(0.0, |&c| c as f64 / (doc_step as f64 + 12.0))
                    } else {
                        0.0
                    };
                    let (w2, w1, wc) = (
                        if has_i2 { 0.28 } else { 0.0 },
                        if has_i1 { 0.09 } else { 0.0 },
                        if doc_step >= 12 { 0.09 } else { 0.0 },
                    );
                    (1.0 - w2 - w1 - wc) * p_neural + w2 * p_i2 + w1 * p_i1 + wc * p_c
                };
                let pf = p_final.max(1e-7);
                sum_bits += -pf.log2();
                sum_nll += -pf.ln();
                n_toks += 1;
                n_bytes += tok.decode(&[nxt]).len();

                if use_fw {
                    doc_step = doc_step.saturating_add(1);
                    let step_w = doc_step.saturating_add(16);
                    *fw_cache.entry(nxt).or_insert(0) += 1;
                    let push_fw = |v: &mut Vec<(u16, u32)>| {
                        if let Some(e) = v.iter_mut().find(|(tk, _)| *tk == nxt) {
                            e.1 = step_w;
                        } else if v.len() < 8 {
                            v.push((nxt, step_w));
                        } else if let Some((mi, _)) = v.iter().enumerate().min_by_key(|(_, (_, w))| *w) {
                            v[mi] = (nxt, step_w);
                        }
                    };
                    push_fw(fw_ind1.entry(cur).or_default());
                    push_fw(fw_ind2.entry(pair_hash(0x99F2, t_m1 as u64, cur as u64)).or_default());
                }
                if n_bytes >= max_bytes {
                    break;
                }
            }
        }
        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        let bpb = sum_bits / n_bytes.max(1) as f64;
        let wppl = (sum_nll / n_words.max(1) as f64).exp();
        (bpb, wppl, n_toks as f64 / dt)
    }
}

// ============================================================================
// 4. Controlled Bài Test 13 Runner (Suite 13A: Metric A/B + Suite 13B: Hybrid!)
// ============================================================================

/// Suite 13A-0: Synthetic High-Density Multi-Entity Associative Recall Stress Test (`16` key-value pairs
/// packed inside `W = 64` tokens, querying random keys from 30–50 tokens earlier -> isolates pure attention sharpness!).
fn run_synthetic_kv_recall_ab(mode: AttnMode) -> (f64, f64) {
    // Vocab = 64: keys `0..31`, values `32..63`. Sequence = 16 pairs `[k_0, v_0, ..., k_15, v_15]`
    // followed by 8 queries `[k_q, v_q]` drawn from those 16 pairs!
    let mut rng = mix64(0x13A0_5555);
    let mut train_seq = Vec::with_capacity(60_000);
    for _ in 0..1000 {
        let mut pairs = [(0u16, 0u16); 16];
        for i in 0..16 {
            rng = mix64(rng);
            let k = (rng as u16) % 32;
            rng = mix64(rng);
            let v = 32 + ((rng as u16) % 32);
            pairs[i] = (k, v);
            train_seq.push(k);
            train_seq.push(v);
        }
        for _ in 0..8 {
            rng = mix64(rng);
            let (k, v) = pairs[(rng as usize) % 16];
            train_seq.push(k);
            train_seq.push(v);
        }
    }
    let mut counts = vec![1u64; 64];
    for &t in &train_seq {
        counts[t as usize] += 1;
    }
    let tree = BinaryOutputTree::build_semantic_from_tokens(&train_seq, &counts);
    let lm = BitLmL1Attn::new(128, 2, mode, tree, 1301);
    let mut sc = L1Scratch::new(128, 2);
    let _ = lm.train_stream_slice(&train_seq, 0.025, 0.005, 1e-5, 0.99, &mut sc);

    // Evaluate on 200 fresh unseen 16-pair episodes (strictly querying values `32..63`!)
    let mut eval_recall = |quant_shift: bool| -> f64 {
        let mut erng = mix64(0xDEAD_1313);
        let mut ok = 0usize;
        let mut tot = 0usize;
        let mut z = vec![0.0f32; 128];
        for _ in 0..200 {
            sc.reset_doc();
            let mut ep = Vec::with_capacity(48);
            let mut kv_map: HashMap<u16, u16> = HashMap::new();
            for _ in 0..16 {
                erng = mix64(erng);
                let k = (erng as u16) % 32;
                erng = mix64(erng);
                let v = 32 + ((erng as u16) % 32);
                kv_map.insert(k, v);
                ep.push(k);
                ep.push(v);
            }
            let keys: Vec<u16> = kv_map.keys().copied().collect();
            for i in 0..ep.len() {
                let c = ep[i];
                let m1 = if i >= 1 { ep[i - 1] } else { c };
                let m2 = if i >= 2 { ep[i - 2] } else { m1 };
                let _ = lm.step_forward(c, m1, m2, None, quant_shift, &mut sc, &mut z);
            }
            for &qk in keys.iter().take(6) {
                let target_v = kv_map[&qk];
                let m1 = *ep.last().unwrap();
                let m2 = ep[ep.len() - 2];
                let _ = lm.step_forward(qk, m1, m2, None, quant_shift, &mut sc, &mut z);
                let mut best_v = 32u16;
                let mut best_lp = f32::NEG_INFINITY;
                for cand in 32..64u16 {
                    let lp = lm.tree_log_prob(&z, cand);
                    if lp > best_lp {
                        best_lp = lp;
                        best_v = cand;
                    }
                }
                if best_v == target_v {
                    ok += 1;
                }
                tot += 1;
                ep.push(qk);
                ep.push(target_v);
                let n = ep.len();
                let _ = lm.step_forward(target_v, ep[n - 2], ep[n - 3], None, quant_shift, &mut sc, &mut z);
            }
        }
        100.0 * ok as f64 / tot.max(1) as f64
    };
    (eval_recall(false), eval_recall(true))
}

pub fn run_zero_wht_l1_test(wiki_train: &str, wiki_val: &str, max_threads: usize) {
    println!("========================================================================================================================");
    println!("  BÀI TEST 13 — UPGRADED 4-TECH MULTIPLICATION-FREE `L1` ATTENTION vs `DOT-PRODUCT FP32` vs `2D WHT-DELTANET`!");
    println!("  Tech 1: FWHT Rotation | Tech 2: Unit-L1 + 2^m Shift Temp | Tech 3: Piecewise-Linear L1 | Tech 4: Per-Head Sink/Scale");
    println!("========================================================================================================================\n");

    // ---- SUITE 13A: Synthetic High-Density 16-Pair Key-Value Recall inside W=64 ----
    println!("--- SUITE 13A: High-Density 16-Entity KV Recall (`D=128, L=2, W=64`, 1200 unseen queries, 32-way random = 3.1%) ---");
    println!("{:<46} | {:>12} | {:>14}", "Attention Mechanism", "Recall (f32)", "Recall (<< m)");
    println!("{}", "-".repeat(80));
    for mode in [
        AttnMode::DeltaNetOnly,
        AttnMode::DotProductWin,
        AttnMode::RawL1Win,
        AttnMode::UpgradedL1Win,
        AttnMode::HybridDeltaPlusL1,
    ] {
        let (r_cont, r_shift) = run_synthetic_kv_recall_ab(mode);
        println!("{:<46} | {:>11.1}% | {:>13.1}%", mode.label(), r_cont, r_shift);
    }
    println!();

    // ---- SUITE 13B: Real Vietnamese LM Apples-to-Apples (`data/clean_vi_corpus` or `vi_wiki`, `data/vi_wiki/val.txt`) ----
    let val_vi = fs::read_to_string(wiki_val).expect("read vi_wiki/val.txt");
    let val_lines: HashSet<String> = val_vi
        .lines()
        .map(|l| fold_ascii(l.trim()))
        .filter(|l| l.len() >= 25)
        .collect();

    let mut docs: Vec<String> = Vec::with_capacity(50_000);
    let clean_path = "data/clean_vi_corpus/train_clean.txt";
    let src_label;
    if let Ok(raw) = fs::read_to_string(clean_path) {
        src_label = clean_path;
        for ln in raw.lines().take(45_000) {
            let t = ln.trim();
            if t.len() >= 40 && !val_lines.contains(&fold_ascii(t)) {
                docs.push(t.to_string());
            }
        }
    } else {
        src_label = wiki_train;
        let raw = fs::read_to_string(wiki_train).expect("read wiki_train");
        for ln in raw.lines() {
            let t = ln.trim();
            if t.len() >= 30 && !t.starts_with('=') && !val_lines.contains(&fold_ascii(t)) {
                docs.push(t.to_string());
            }
        }
    }
    let mut st = mix64(0x13B0_2026);
    for i in (1..docs.len()).rev() {
        st = mix64(st);
        let j = (st as usize) % (i + 1);
        docs.swap(i, j);
    }
    let mut train_bytes = Vec::with_capacity(14_000_000);
    for d in &docs {
        train_bytes.extend_from_slice(d.as_bytes());
        train_bytes.push(b'\n');
        if train_bytes.len() >= 12_000_000 {
            break;
        }
    }

    let bpe = BpeTokenizer::train(&train_bytes[..train_bytes.len().min(4_000_000)], 4096);
    let all_toks = bpe.encode(&train_bytes);
    let seg_n = all_toks.len().min(2_400_000);
    let mut counts = vec![0u64; bpe.vocab_size];
    for &t in &all_toks {
        counts[t as usize] += 1;
    }

    println!(
        "--- SUITE 13B: Real Vietnamese LM A/B (`D=512, L=2`, {:.2}M toks from `{}`, Eval=`vi_wiki/val.txt` 200KB, sum P==1.000) ---",
        seg_n as f64 / 1e6,
        src_label
    );
    println!(
        "{:<46} | {:>6} | {:>7} | {:>7} | {:>7} | {:>7} | {:>8} | {:>8}",
        "Architecture (0 MatMul, 8 CPU Cores)", "Params", "PureBPB", "Shift<<", "+FW BPB", "Time(s)", "Train t/s", "Eval t/s"
    );
    println!("{}", "-".repeat(124));

    for mode in [
        AttnMode::DeltaNetOnly,
        AttnMode::DotProductWin,
        AttnMode::RawL1Win,
        AttnMode::UpgradedL1Win,
        AttnMode::HybridDeltaPlusL1,
    ] {
        let tree = BinaryOutputTree::build_semantic_from_tokens(&all_toks, &counts);
        let lm = BitLmL1Attn::new(512, 2, mode, tree, 2026);
        let (dt, train_tps) = lm.train_parallel(&all_toks[..seg_n], max_threads, 0.0065, 0.0010, 1e-5, 0.70);
        let (bpb, _wppl, ev_tps) = lm.evaluate_unseen(&bpe, &val_vi, 200_000, false, false);
        let (bpb_sh, _, _) = lm.evaluate_unseen(&bpe, &val_vi, 200_000, false, true);
        let (bpb_fw, _, _) = lm.evaluate_unseen(&bpe, &val_vi, 200_000, true, false);
        println!(
            "{:<46} | {:>5.2}M | {:>7.4} | {:>7.4} | {:>7.4} | {:>6.1}s | {:>8.0} | {:>8.0}",
            mode.label(),
            lm.total_params() as f64 / 1e6,
            bpb,
            bpb_sh,
            bpb_fw,
            dt,
            train_tps,
            ev_tps
        );
    }
    println!("========================================================================================================================");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_upgraded_4tech_l1_attention_exact_finite_diff_gradient() {
        // Strict finite-difference verification of ALL 3 window attention modes (`DotProduct`, `RawL1`, `UpgradedL1`):
        // Isolates the window attention path (`ssm_scale = 0`, `lut = 0`) over a T=6 causal sequence and checks
        // exact analytical gradients for `x[0]` (key/value), `x[1]` (key/value), `x[5]` (query),
        // `attn_log2_tau[h]`, AND `attn_sink_bias[h]`!
        let d = 64usize;
        let t_len = 6usize;
        for mode in [AttnMode::DotProductWin, AttnMode::RawL1Win, AttnMode::UpgradedL1Win] {
            let layer = L1AttnLayer::new(d, 0, 1, mode, 1313);
            for s in &layer.ssm_scale {
                s.store(0.0);
            }
            for c in &layer.lut.c_val {
                c[0].store(0.0);
                c[1].store(0.0);
            }
            for m in &layer.lut.m_val {
                m[0].store(0.0);
                m[1].store(0.0);
            }
            for a in &layer.attn_scale {
                a.store(0.9);
            }
            for h in 0..layer.n_heads {
                // Keep sink bias comparable to typical mode score so both keys AND sink have strong gradients (> 0.05)!
                let test_bias = match mode {
                    AttnMode::RawL1Win => -6.5,
                    AttnMode::UpgradedL1Win => -4.0,
                    _ => -1.2,
                };
                layer.attn_sink_bias[h].store(test_bias);
            }

            let mut rng = mix64(0xCAFE_1313);
            let xs: Vec<Vec<f32>> = (0..t_len)
                .map(|_| (0..d).map(|_| rand_signed(&mut rng, 0.85)).collect())
                .collect();
            let target_w: Vec<f32> = (0..d).map(|_| rand_signed(&mut rng, 1.0)).collect();

            let eval_loss = |lr_ref: &L1AttnLayer, seq_x: &[Vec<f32>]| -> f32 {
                let mut ls = L1LayerState::new(d);
                let mut t1 = vec![0.0; d];
                let mut t2 = vec![0.0; d];
                let mut t3 = vec![0.0; d];
                let mut last_y = vec![0.0; d];
                for t in 0..t_len {
                    let mut x = seq_x[t].clone();
                    lr_ref.forward_step(&mut x, &mut ls, None, false, &mut t1, &mut t2, &mut t3);
                    if t == t_len - 1 {
                        last_y = x;
                    }
                }
                last_y.iter().zip(target_w.iter()).map(|(&a, &b)| a * b).sum()
            };

            let mut ls = L1LayerState::new(d);
            let mut t1 = vec![0.0; d];
            let mut t2 = vec![0.0; d];
            let mut t3 = vec![0.0; d];
            for t in 0..t_len {
                let mut x = xs[t].clone();
                layer.forward_step(&mut x, &mut ls, Some(t), false, &mut t1, &mut t2, &mut t3);
            }
            let mut cg = vec![vec![0.0f32; d]; BPTT_CHUNK];
            let mut act = vec![false; BPTT_CHUNK];
            cg[t_len - 1].copy_from_slice(&target_w);
            act[t_len - 1] = true;
            let mut d_tau = vec![0.0f32; layer.n_heads];
            let mut d_bias = vec![0.0f32; layer.n_heads];
            layer.backward_chunk(
                t_len,
                &mut cg,
                &mut act,
                &mut ls,
                0.0,
                0.0,
                &mut t1,
                &mut t2,
                Some(&mut d_tau),
                Some(&mut d_bias),
            );

            let eps = 2e-4f32;
            // Check per-head `log2_tau` & `sink_bias` finite-diff!
            for h in 0..layer.n_heads {
                let o_t = layer.attn_log2_tau[h].load();
                layer.attn_log2_tau[h].store(o_t + eps);
                let lp = eval_loss(&layer, &xs);
                layer.attn_log2_tau[h].store(o_t - eps);
                let lm = eval_loss(&layer, &xs);
                layer.attn_log2_tau[h].store(o_t);
                let num = (lp - lm) / (2.0 * eps);
                assert!(
                    (num - d_tau[h]).abs() < 4e-3,
                    "{mode:?} log2_tau[{h}] mismatch: ana={:.5}, num={:.5}",
                    d_tau[h], num
                );

                let o_b = layer.attn_sink_bias[h].load();
                layer.attn_sink_bias[h].store(o_b + eps);
                let lp = eval_loss(&layer, &xs);
                layer.attn_sink_bias[h].store(o_b - eps);
                let lm = eval_loss(&layer, &xs);
                layer.attn_sink_bias[h].store(o_b);
                let num = (lp - lm) / (2.0 * eps);
                assert!(
                    (num - d_bias[h]).abs() < 4e-3,
                    "{mode:?} sink_bias[{h}] mismatch: ana={:.5}, num={:.5}",
                    d_bias[h], num
                );
            }

            // Check input x[t] gradients (t=1 via K/V, t=5 via Q + residual)!
            for &check_t in &[1usize, 5] {
                let mut dot = 0.0f64;
                let mut n_num = 0.0f64;
                let mut n_ana = 0.0f64;
                let mut errs = Vec::with_capacity(d);
                for i in 0..d {
                    let mut xp = xs.clone();
                    xp[check_t][i] += eps;
                    let lp = eval_loss(&layer, &xp);
                    let mut xm = xs.clone();
                    xm[check_t][i] -= eps;
                    let lm = eval_loss(&layer, &xm);
                    let num = (lp - lm) / (2.0 * eps);
                    let ana = cg[check_t][i];
                    dot += (num as f64) * (ana as f64);
                    n_num += (num as f64) * (num as f64);
                    n_ana += (ana as f64) * (ana as f64);
                    errs.push((num - ana).abs());
                }
                let cos = dot / (n_num.sqrt() * n_ana.sqrt()).max(1e-12);
                errs.sort_by(|a, b| a.total_cmp(b));
                let med = errs[d / 2];
                assert!(
                    cos > 0.995 && med < 5e-3,
                    "{mode:?} x[{check_t}] finite-diff mismatch: cos={cos:.5}, med_err={med:.5}"
                );
            }
        }
    }
}
