//! BitLM-Unified v3 — **0-MatMul Multi-Head Butterfly-WHT `L1` Copy-Pointer Reader** (`UnifiedCopyReader`)
//!
//! Attaches directly on top of any pretrained `BitLM-Unified` backbone (e.g. our 100M-token `D=512, L=4, W_L1=64`
//! checkpoint, `Val Pure = 1.5057`) with **0 Dense MatMul** and only **~19K extra parameters (~75 KB)**:
//!   1. **2-Layer Butterfly-WHT `L1` Cross-Context Reader (`W_ptr = 160`):**
//!      - `Q = FWHT(d2 ⊙ FWHT(d1 ⊙ x))`, `K = FWHT(d2 ⊙ FWHT(d1_cur ⊙ x_t + d1_prev ⊙ x_{t-1}))`,
//!        `V = FWHT(d2 ⊙ FWHT(d1 ⊙ x))`, `O = d2 ⊙ FWHT(d1 ⊙ FWHT(attn_out))`
//!      - 2 layers enable 2-hop composition: Layer 0 links answer entities to their cues (`"bởi kỹ sư"` → `"Trần"`)
//!        and links `"Đáp:"` to the question (`"bởi ai?"`); Layer 1 + Pointer matches them across the full 160-token `[MEM]`!
//!   2. **Multi-Head 0-MatMul Upgraded-L1 Copy-Pointer Head (`H = D/32 = 16`, `age = 1..W_ptr`, NO `age=0` self-loop!):**
//!      - `K_ptr(j)` uses Dual-Tap `(r[j], r[j-1])`: once token `"12"` is generated, `Q_ptr("12")` locks onto
//!        `K_ptr(j)` whose predecessor `r[j-1]` is `"12"` → naturally advances to `"watt"` instead of repeating `"12"`!
//!   3. **Learned Copy & Stop Gates (`g_copy`, `g_stop`):**
//!      $$P_{\text{final}}(w) = (1 - g_{\text{stop}})\Big[(1 - g_{\text{copy}}) P_{\text{SemTree}}(w) + g_{\text{copy}} P_{\text{L1-ptr}}(w)\Big] + g_{\text{stop}}\,\mathbb{1}[w = \text{'\n'}]$$
//!      - Preserves 100% of the 100M pretrained Vietnamese fluency (`g_copy ≈ 0, g_stop ≈ 0` on prose),
//!        while unlocking sharp zero-shot extraction of unseen `[MEM]` entities & spans!

use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;
use std::thread;
use std::time::Instant;

use crate::zero_v2::mix64;
use crate::zero_wht_bp::fwht_f32;
use crate::zero_wht_unified::{UnifiedCheckpoint, UnifiedScratch};

pub const DEFAULT_PTR_WIN: usize = 160;
pub const READER_LAYERS: usize = 2;
const HEAD_DIM: usize = 32;
const L1_T1: f32 = 1.0 / 32.0;
const L1_T2: f32 = 1.0 / 16.0;
const L1_EPS: f32 = 1e-4;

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
// 1. 0-MatMul Butterfly-WHT Primitives (`Butterfly1` & Dual-Tap `ButterflyKey`)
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
                // Pointer head: strongly favors 1-step-ahead Induction (`prev -> copy next`) + Semantic (`cur`)!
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
    pub log2_tau: Vec<f32>,  // [n_heads]
    pub sink_bias: Vec<f32>, // [n_heads]
    pub rel_bias: Vec<f32>,  // [n_heads * ptr_win]
    pub attn_scale: Vec<f32>, // [dim]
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
}

impl ReaderAttnLayer {
    fn new(dim: usize, ptr_win: usize, seed: u64) -> Self {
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
        }
    }

    fn param_count(&self) -> usize {
        10 * self.dim + self.n_heads * (2 + self.ptr_win)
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
        }
    }

    fn forward_seq(&self, x_seq: &mut [Vec<f32>], res_scale: f32) -> ReaderLayerCache {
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

        let mut attn_out = vec![0.0; d];
        for t in 0..t_len {
            let cur_len = (t + 1).min(win);
            attn_out.fill(0.0);
            for h in 0..nh {
                let s = h * HEAD_DIM;
                let tau = self.log2_tau[h].exp2();
                let sink = self.sink_bias[h];
                let al_off = h * win;
                let mut max_sc = sink;
                for age in 0..cur_len {
                    let k_pos = t - age;
                    let mut pwl = 0.0f32;
                    for r in 0..HEAD_DIM {
                        pwl += pwl_l1((q_u[t][s + r] - k_u[k_pos][s + r]).abs()).0;
                    }
                    let met = -pwl;
                    metric[t][al_off + age] = met;
                    let sc = tau * met + self.rel_bias[al_off + age];
                    alpha[t][al_off + age] = sc;
                    if sc > max_sc { max_sc = sc; }
                }
                let e_sink = (sink - max_sc).exp();
                let mut denom = e_sink;
                for age in 0..cur_len {
                    let e = (alpha[t][al_off + age] - max_sc).exp();
                    alpha[t][al_off + age] = e;
                    denom += e;
                }
                let inv_den = 1.0 / denom;
                alpha_sink[t][h] = e_sink * inv_den;
                for age in 0..cur_len {
                    let a = alpha[t][al_off + age] * inv_den;
                    alpha[t][al_off + age] = a;
                    let k_pos = t - age;
                    for r in 0..HEAD_DIM {
                        attn_out[s + r] += a * v_buf[k_pos][s + r];
                    }
                }
            }
            self.o.forward_rev(&attn_out, &mut o_h1[t], &mut o_proj[t]);
            for i in 0..d {
                x_seq[t][i] += res_scale * self.attn_scale[i] * o_proj[t][i];
            }
        }

        ReaderLayerCache {
            ynorm, inv_rms, q_h1, k_h1, v_h1, o_h1, q_u, k_u, q_inv, k_inv, v_buf, o_proj, alpha, metric, alpha_sink,
        }
    }

    fn backward_seq(&self, cache: &ReaderLayerCache, g_seq: &mut [Vec<f32>], gr: &mut ReaderAttnLayerG, res_scale: f32) {
        let t_len = g_seq.len();
        let d = self.dim;
        let nh = self.n_heads;
        let win = self.ptr_win;
        let ln2 = std::f32::consts::LN_2;
        let zero = vec![0.0f32; d];

        let mut tmp1 = vec![0.0; d];
        let mut tmp2 = vec![0.0; d];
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
                if g_seq[t][i] != 0.0 { any_g = true; }
                let gs = g_seq[t][i] * res_scale;
                gr.attn_scale[i] += gs * cache.o_proj[t][i];
                do_proj[i] = gs * self.attn_scale[i];
            }
            if !any_g {
                continue;
            }
            d_attn.fill(0.0);
            self.o.backward_rev(&cache.o_h1[t], &do_proj, &mut gr.o, &mut d_attn, &mut tmp1, &mut tmp2);

            let cur_len = (t + 1).min(win);
            for h in 0..nh {
                let s = h * HEAD_DIM;
                let tau = self.log2_tau[h].exp2();
                let al_off = h * win;
                let mut avg = 0.0f32;
                for age in 0..cur_len {
                    let k_pos = t - age;
                    let a = cache.alpha[t][al_off + age];
                    let mut dot = 0.0f32;
                    for r in 0..HEAD_DIM { dot += d_attn[s + r] * cache.v_buf[k_pos][s + r]; }
                    d_alpha[age] = dot;
                    avg += a * dot;
                    for r in 0..HEAD_DIM { dv_buf[k_pos][s + r] += a * d_attn[s + r]; }
                }
                gr.sink_bias[h] += -cache.alpha_sink[t][h] * avg;

                let mut dq_u = [0.0f32; HEAD_DIM];
                for age in 0..cur_len {
                    let k_pos = t - age;
                    let d_sc = cache.alpha[t][al_off + age] * (d_alpha[age] - avg);
                    if d_sc.abs() < 1e-12 { continue; }
                    gr.log2_tau[h] += d_sc * tau * ln2 * cache.metric[t][al_off + age];
                    gr.rel_bias[al_off + age] += d_sc;
                    let d_pwl = -d_sc * tau;
                    let mut dk_u = [0.0f32; HEAD_DIM];
                    for r in 0..HEAD_DIM {
                        let diff = cache.q_u[t][s + r] - cache.k_u[k_pos][s + r];
                        let (_, fp) = pwl_l1(diff.abs());
                        let sgn = if diff > 1e-7 { 1.0 } else if diff < -1e-7 { -1.0 } else { 0.0 };
                        let gd = d_pwl * fp * sgn;
                        dq_u[r] += gd;
                        dk_u[r] = -gd;
                    }
                    unit_l1_backward(&cache.k_u[k_pos][s..s + HEAD_DIM], cache.k_inv[k_pos][h], &dk_u, &mut dk_raw[k_pos][s..s + HEAD_DIM]);
                }
                unit_l1_backward(&cache.q_u[t][s..s + HEAD_DIM], cache.q_inv[t][h], &dq_u, &mut dq_raw[t][s..s + HEAD_DIM]);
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
        write_f32_vec(w, &self.attn_scale)
    }

    fn read_from<R: Read>(r: &mut R, dim: usize, ptr_win: usize) -> io::Result<Self> {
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
        })
    }
}

/// Complete 0-MatMul `UnifiedCopyReader` attached to `BitLmUnified` v3!
#[derive(Clone)]
pub struct UnifiedCopyReader {
    pub dim: usize,
    pub n_heads: usize,
    pub ptr_win: usize,
    pub nl_tok: u16,
    pub layers: Vec<ReaderAttnLayer>,
    // Multi-Head 0-MatMul L1 Copy-Pointer Head (`H = dim / 32`, `age = 1..ptr_win`, NO `age=0` self-loop!)
    pub ptr_q: Butterfly1W,
    pub ptr_k: ButterflyKeyW,
    pub ptr_log2_tau: Vec<f32>, // [n_heads]
    pub ptr_rel_bias: Vec<f32>, // [ptr_win] (indexed by `age`, `age=0` unused)
    // Copy & Stop Gates (`0 MatMul`, just 2 dot products of length `D`!)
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
    pub alpha: Vec<Vec<f32>>,  // [T][ptr_win], `alpha[t][age]` for `age = 1..cur_len`
    pub g_copy: Vec<f32>,      // [T]
    pub g_stop: Vec<f32>,      // [T]
    // Private caches for backward
    layer_caches: Vec<ReaderLayerCache>,
    r_final: Vec<Vec<f32>>,
    r_inv_rms: Vec<f32>,
    pq_h1: Vec<Vec<f32>>,
    pk_h1: Vec<Vec<f32>>,
    pq_u: Vec<Vec<f32>>,
    pk_u: Vec<Vec<f32>>,
    pq_inv: Vec<Vec<f32>>,
    pk_inv: Vec<Vec<f32>>,
    p_metric: Vec<Vec<f32>>, // [T][n_heads * ptr_win]
}

impl UnifiedCopyReader {
    pub fn new(dim: usize, ptr_win: usize, nl_tok: u16, seed: u64) -> Self {
        let mut st = mix64(seed ^ 0xC091_A77E);
        let n_heads = dim / HEAD_DIM;
        let layers = (0..READER_LAYERS)
            .map(|l| ReaderAttnLayer::new(dim, ptr_win, seed ^ ((l as u64 + 11) * 0x9E37_79B9)))
            .collect();
        Self {
            dim,
            n_heads,
            ptr_win,
            nl_tok,
            layers,
            ptr_q: Butterfly1W::new(dim, &mut st),
            ptr_k: ButterflyKeyW::new(dim, &mut st, true),
            ptr_log2_tau: vec![0.5; n_heads], // summed across `H=16` heads -> effective total tau ~ 16 * 1.4 ~ 22!
            ptr_rel_bias: vec![0.0; ptr_win],
            w_copy: (0..dim).map(|_| rand_signed(&mut st, 0.05)).collect(),
            b_copy: -1.5, // starts conservative (`g_copy ≈ 0.18`) so prose is unaffected!
            w_stop: (0..dim).map(|_| rand_signed(&mut st, 0.05)).collect(),
            b_stop: -3.5, // starts conservative (`g_stop ≈ 0.03`)!
        }
    }

    pub fn param_count(&self) -> usize {
        let lp: usize = self.layers.iter().map(|l| l.param_count()).sum();
        lp + 7 * self.dim + self.n_heads + self.ptr_win + 2
    }

    fn zero_grad(&self) -> UnifiedCopyReaderG {
        UnifiedCopyReaderG {
            layers: self.layers.iter().map(|l| l.zero_grad()).collect(),
            ptr_q: self.ptr_q.zero_grad(),
            ptr_k: self.ptr_k.zero_grad(),
            ptr_log2_tau: vec![0.0; self.n_heads],
            ptr_rel_bias: vec![0.0; self.ptr_win],
            w_copy: vec![0.0; self.dim],
            b_copy: 0.0,
            w_stop: vec![0.0; self.dim],
            b_stop: 0.0,
        }
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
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
        w.write_all(&self.b_stop.to_le_bytes())
    }

    pub fn read_from<R: Read>(r: &mut R, dim: usize) -> io::Result<Self> {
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
            layers.push(ReaderAttnLayer::read_from(r, dim, ptr_win)?);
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
        Ok(Self {
            dim,
            n_heads,
            ptr_win,
            nl_tok,
            layers,
            ptr_q,
            ptr_k,
            ptr_log2_tau,
            ptr_rel_bias,
            w_copy,
            b_copy,
            w_stop,
            b_stop,
        })
    }

    pub fn forward_seq(&self, z_base: &[Vec<f32>]) -> ReaderSeqForward {
        let t_len = z_base.len();
        let d = self.dim;
        let nh = self.n_heads;
        let win = self.ptr_win;
        let rs = 1.0 / (self.layers.len().max(1) as f32).sqrt();
        let inv_sd = 1.0 / (d as f32).sqrt();
        let zero = vec![0.0f32; d];

        let mut x_seq: Vec<Vec<f32>> = z_base.to_vec();
        let mut layer_caches = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            layer_caches.push(l.forward_seq(&mut x_seq, rs));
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

        let taus: Vec<f32> = self.ptr_log2_tau.iter().map(|&lt| lt.exp2()).collect();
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

            // Strictly `age = 1 .. cur_len` (`k_pos = t - age < t`) -> ZERO `age=0` self-repeat loops!
            let cur_len = (t + 1).min(win);
            if cur_len <= 1 {
                continue;
            }
            let mut max_sc = f32::NEG_INFINITY;
            for age in 1..cur_len {
                let k_pos = t - age;
                let mut sc = self.ptr_rel_bias[age];
                for h in 0..nh {
                    let s = h * HEAD_DIM;
                    let mut pwl = 0.0f32;
                    for r in 0..HEAD_DIM {
                        pwl += pwl_l1((pq_u[t][s + r] - pk_u[k_pos][s + r]).abs()).0;
                    }
                    let met = -pwl;
                    p_metric[t][h * win + age] = met;
                    sc += taus[h] * met;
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
            alpha, g_copy, g_stop, layer_caches, r_final, r_inv_rms, pq_h1, pk_h1, pq_u, pk_u, pq_inv, pk_inv, p_metric,
        }
    }

    /// Computes exact mixed cross-entropy loss & accumulates gradients into `gr`!
    fn loss_and_backward(
        &self,
        tokens: &[u16],
        p_tree_targets: &[f32],
        loss_weights: &[f32],
        fwd: &ReaderSeqForward,
        gr: Option<&mut UnifiedCopyReaderG>,
    ) -> (f64, usize, usize) {
        let t_len = tokens.len() - 1;
        let d = self.dim;
        let nh = self.n_heads;
        let win = self.ptr_win;
        let inv_sd = 1.0 / (d as f32).sqrt();
        let ln2 = std::f32::consts::LN_2;

        let mut total_loss = 0.0f64;
        let mut hit = 0usize;
        let mut scored = 0usize;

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
            total_loss += -(p_mix.ln() as f64) * lw as f64;
            scored += 1;

            // Approximate top-1 hit indicator for monitoring
            if target == self.nl_tok && gs >= 0.5 {
                hit += 1;
            } else if target != self.nl_tok && gs < 0.5 {
                if (gc >= 0.45 && best_ptr_tok == target) || (gc < 0.45 && p_base >= 0.5) {
                    hit += 1;
                }
            }

            if gr.is_some() {
                let d_pmix = -lw / p_mix;
                d_g_stop[t] = d_pmix * (is_nl - p_inner);
                let d_inner = d_pmix * (1.0 - gs);
                d_g_copy[t] = d_inner * (p_copy - p_base);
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

        if let Some(gr) = gr {
            let zero = vec![0.0; d];
            let taus: Vec<f32> = self.ptr_log2_tau.iter().map(|&lt| lt.exp2()).collect();
            let mut gz = vec![vec![0.0; d]; t_len];
            let mut dpq_raw = vec![vec![0.0; d]; t_len];
            let mut dpk_raw = vec![vec![0.0; d]; t_len];

            for t in 0..t_len {
                // Gate gradients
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
                for h in 0..nh {
                    let s = h * HEAD_DIM;
                    let tau = taus[h];
                    let mut dq_u = [0.0f32; HEAD_DIM];
                    for age in 1..cur_len {
                        let d_sc = fwd.alpha[t][age] * (d_alpha_all[t][age] - avg);
                        if d_sc.abs() < 1e-12 { continue; }
                        if h == 0 {
                            gr.ptr_rel_bias[age] += d_sc;
                        }
                        gr.ptr_log2_tau[h] += d_sc * tau * ln2 * fwd.p_metric[t][h * win + age];
                        let d_pwl = -d_sc * tau;
                        let k_pos = t - age;
                        let mut dk_u = [0.0f32; HEAD_DIM];
                        for r in 0..HEAD_DIM {
                            let diff = fwd.pq_u[t][s + r] - fwd.pk_u[k_pos][s + r];
                            let (_, fp) = pwl_l1(diff.abs());
                            let sgn = if diff > 1e-7 { 1.0 } else if diff < -1e-7 { -1.0 } else { 0.0 };
                            let gd = d_pwl * fp * sgn;
                            dq_u[r] += gd;
                            dk_u[r] = -gd;
                        }
                        unit_l1_backward(&fwd.pk_u[k_pos][s..s + HEAD_DIM], fwd.pk_inv[k_pos][h], &dk_u, &mut dpk_raw[k_pos][s..s + HEAD_DIM]);
                    }
                    unit_l1_backward(&fwd.pq_u[t][s..s + HEAD_DIM], fwd.pq_inv[t][h], &dq_u, &mut dpq_raw[t][s..s + HEAD_DIM]);
                }
            }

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

            for t in 0..t_len {
                rms_norm_backward(&fwd.r_final[t], fwd.r_inv_rms[t], &mut gz[t]);
            }
            let rs = 1.0 / (self.layers.len().max(1) as f32).sqrt();
            for l in (0..self.layers.len()).rev() {
                self.layers[l].backward_seq(&fwd.layer_caches[l], &mut gz, &mut gr.layers[l], rs);
            }
        }

        (total_loss, hit, scored)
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
        }
        adamw_update(&mut self.ptr_q.d1, &gr.ptr_q.d1, &mut st.m.ptr_q.d1, &mut st.v.ptr_q.d1, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.ptr_q.d2, &gr.ptr_q.d2, &mut st.m.ptr_q.d2, &mut st.v.ptr_q.d2, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.ptr_k.d1_cur, &gr.ptr_k.d1_cur, &mut st.m.ptr_k.d1_cur, &mut st.v.ptr_k.d1_cur, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.ptr_k.d1_prev, &gr.ptr_k.d1_prev, &mut st.m.ptr_k.d1_prev, &mut st.v.ptr_k.d1_prev, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.ptr_k.d2, &gr.ptr_k.d2, &mut st.m.ptr_k.d2, &mut st.v.ptr_k.d2, lr, wd, bc1, bc2, 4.0);
        adamw_update(&mut self.ptr_log2_tau, &gr.ptr_log2_tau, &mut st.m.ptr_log2_tau, &mut st.v.ptr_log2_tau, lr * 0.6, 0.0, bc1, bc2, 5.0);
        adamw_update(&mut self.ptr_rel_bias, &gr.ptr_rel_bias, &mut st.m.ptr_rel_bias, &mut st.v.ptr_rel_bias, lr * 0.6, 0.0, bc1, bc2, 8.0);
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

    /// Fast inference helper for `unified-chat`: given recent window `(z_hist, tok_hist)` (`<= ptr_win`),
    /// returns `(g_copy, g_stop, Vec<(tok_id, ptr_prob)>)` for the LAST position!
    pub fn predict_last_step(&self, z_hist: &[Vec<f32>], tok_hist: &[u16]) -> (f32, f32, Vec<(u16, f32)>) {
        if z_hist.is_empty() {
            return (0.0, 0.0, Vec::new());
        }
        let fwd = self.forward_seq(z_hist);
        let last = z_hist.len() - 1;
        let gc = fwd.g_copy[last];
        let gs = fwd.g_stop[last];
        let cur_len = z_hist.len().min(self.ptr_win);
        let mut cands: Vec<(u16, f32)> = Vec::with_capacity(cur_len);
        for age in 1..cur_len {
            let tk = tok_hist[last - age];
            let a = fwd.alpha[last][age];
            if a < 1e-5 { continue; }
            if let Some(slot) = cands.iter_mut().find(|(id, _)| *id == tk) {
                slot.1 += a;
            } else {
                cands.push((tk, a));
            }
        }
        (gc, gs, cands)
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
    }
    add(&mut dst.ptr_q.d1, &src.ptr_q.d1); add(&mut dst.ptr_q.d2, &src.ptr_q.d2);
    add(&mut dst.ptr_k.d1_cur, &src.ptr_k.d1_cur); add(&mut dst.ptr_k.d1_prev, &src.ptr_k.d1_prev); add(&mut dst.ptr_k.d2, &src.ptr_k.d2);
    add(&mut dst.ptr_log2_tau, &src.ptr_log2_tau);
    add(&mut dst.ptr_rel_bias, &src.ptr_rel_bias);
    add(&mut dst.w_copy, &src.w_copy); dst.b_copy += src.b_copy;
    add(&mut dst.w_stop, &src.w_stop); dst.b_stop += src.b_stop;
}

// ============================================================================
// 3. `bitlm unified-sft` — Clean `[MEM]` Extractive QA + Induction SFT on 100M Model!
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

struct CachedSftSeq {
    tokens: Vec<u16>,
    loss_weights: Vec<f32>,
    p_tree_targets: Vec<f32>,
    z_base_i8: Vec<Vec<i8>>, // 4× smaller RAM via symmetric int8 (`scale` per step) -> zero OOM even on 10K seqs!
    z_scales: Vec<f32>,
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
    println!("  BitLM-Unified v3 — 0-MatMul Multi-Head Butterfly-WHT `L1` Copy-Pointer SFT (Preserves 100M Pretrain!)");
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

    // 1. Load clean UIT-ViQuAD2.0 train + UNSEEN validation sets!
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
        for line in raw.lines() {
            if let (Some(c), Some(q), Some(a)) = (
                extract_json_str(line, "context"),
                extract_json_str(line, "question"),
                extract_json_str(line, "answer"),
            ) {
                if !a.is_empty() && a.chars().count() <= 80 && q.chars().count() >= 8 {
                    let mem = clip_mem_window(&c, &a, 280);
                    out.push((mem, q, a));
                    if out.len() >= limit { break; }
                }
            }
        }
        out
    };

    let vq_train = parse_vq(&tr_raw, cfg.max_train);
    let vq_val = parse_vq(&va_raw, 200);

    // Encode exact `unified-chat` format: `[MEM] {m} [/MEM]\nHỏi: {q}\nĐáp:` -> ` {a}\n`
    let mut raw_seqs: Vec<(Vec<u16>, Vec<f32>)> = Vec::with_capacity(vq_train.len() + 1200);
    for (m, q, a) in &vq_train {
        let p_str = format!("[MEM] {m} [/MEM]\nHỏi: {q}\nĐáp:");
        let a_str = format!(" {a}\n");
        let p_ids = ckpt.tokenizer.encode(p_str.as_bytes());
        let a_ids = ckpt.tokenizer.encode(a_str.as_bytes());
        if p_ids.len() + a_ids.len() > ptr_win || a_ids.len() < 2 {
            continue;
        }
        let mut full = p_ids.clone();
        full.extend_from_slice(&a_ids);
        let mut lw = vec![0.0f32; full.len() - 1];
        for j in 0..a_ids.len() {
            lw[p_ids.len() - 1 + j] = 1.0;
        }
        raw_seqs.push((full, lw));
    }
    let n_vq_enc = raw_seqs.len();

    // Add 15% self-supervised Phrase-Induction Copy + 15% Clean Vietnamese LM Replay (preserves 1.50 Val BPB!)
    let mut n_ind = 0usize;
    let mut n_rep = 0usize;
    if let Some(ref rep_p) = cfg.replay_corpus {
        if let Ok(raw) = fs::read_to_string(rep_p) {
            let max_rep = (n_vq_enc / 6).max(200);
            let max_ind = (n_vq_enc / 6).max(200);
            for (li, line) in raw.lines().enumerate() {
                let tr = line.trim();
                if tr.len() < 70 || tr.len() > 260 { continue; }
                let ids = ckpt.tokenizer.encode(tr.as_bytes());
                if ids.len() >= 24 && ids.len() <= ptr_win - 2 && n_rep < max_rep && li % 2 == 0 {
                    let mut lw = vec![0.0f32; ids.len() - 1];
                    // Train replay gently on prose so `g_copy` learns when NOT to copy & `g_stop` stays 0 mid-sentence!
                    for t in 8..ids.len() - 1 {
                        lw[t] = 0.15;
                    }
                    raw_seqs.push((ids, lw));
                    n_rep += 1;
                } else if ids.len() >= 22 && ids.len() + 14 <= ptr_win && n_ind < max_ind {
                    // Self-supervised exact phrase induction: `<sentence>. <5-tok prefix>` -> `<next 6 tokens>`!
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
                            lw[ans_start - 1 + j] = 0.6;
                        }
                        raw_seqs.push((full, lw));
                        n_ind += 1;
                    }
                }
                if n_rep >= max_rep && n_ind >= max_ind { break; }
            }
        }
    }

    let mut val_items: Vec<(String, String, String, Vec<u16>, Vec<f32>, usize)> = Vec::new();
    for (m, q, a) in &vq_val {
        let p_str = format!("[MEM] {m} [/MEM]\nHỏi: {q}\nĐáp:");
        let a_str = format!(" {a}\n");
        let p_ids = ckpt.tokenizer.encode(p_str.as_bytes());
        let a_ids = ckpt.tokenizer.encode(a_str.as_bytes());
        if p_ids.len() + a_ids.len() > ptr_win || a_ids.len() < 2 { continue; }
        let mut full = p_ids.clone();
        full.extend_from_slice(&a_ids);
        let mut lw = vec![0.0f32; full.len() - 1];
        for j in 0..a_ids.len() { lw[p_ids.len() - 1 + j] = 1.0; }
        val_items.push((m.clone(), q.clone(), a.clone(), full, lw, p_ids.len()));
    }

    println!(
        "Dataset ready (W_ptr={}): {} UIT-ViQuAD2.0 `[MEM]` + {} Induction + {} VI-Prose Replay = {} train | {} UNSEEN val",
        ptr_win, n_vq_enc, n_ind, n_rep, raw_seqs.len(), val_items.len()
    );

    // 2. Parallel 8-core extraction of frozen 100M backbone states `z_base[0..T]` + `P_SemTree(target)`!
    let t_ext = Instant::now();
    let n_thr = cfg.threads.max(1);
    let model_ref = &ckpt.model;
    let extract_batch = |items: &[(Vec<u16>, Vec<f32>)]| -> Vec<CachedSftSeq> {
        let chunk_sz = (items.len() + n_thr - 1) / n_thr;
        let parts: Vec<Vec<CachedSftSeq>> = thread::scope(|s| {
            let mut handles = Vec::new();
            for ch in items.chunks(chunk_sz.max(1)) {
                handles.push(s.spawn(move || {
                    let mut sc = UnifiedScratch::new_with_l1(model_ref.dim, model_ref.n_layers, model_ref.l1_window);
                    let mut out = Vec::with_capacity(ch.len());
                    for (toks, lw) in ch {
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
    let val_pairs: Vec<(Vec<u16>, Vec<f32>)> = val_items.iter().map(|x| (x.3.clone(), x.4.clone())).collect();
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

    // 3. Initialize (or resume) `UnifiedCopyReader` (`~19K` params, `0 Dense MatMul!`)
    let mut reader = ckpt
        .model
        .reader
        .clone()
        .unwrap_or_else(|| UnifiedCopyReader::new(dim, ptr_win, nl_tok, ckpt.model.seed));
    let mut adam = ReaderAdamState {
        m: reader.zero_grad(),
        v: reader.zero_grad(),
        step: 0,
    };
    println!(
        "Training UnifiedCopyReader (2x Butterfly-L1 Reader + 16-Head L1 Copy-Pointer | {} params = {:.1} KB | 0 MatMul!)\n",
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

            // Parallel mini-batch gradient accumulation across all CPU cores!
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
                            let fwd = r_ref.forward_seq(&z);
                            let (l, _, n) = r_ref.loss_and_backward(&seq.tokens, &seq.p_tree_targets, &seq.loss_weights, &fwd, Some(&mut lg));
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

        // Evaluate UNSEEN UIT-ViQuAD2.0 Answer Loss & Hit%
        let mut vl_sum = 0.0f64;
        let mut vh_sum = 0usize;
        let mut vn_sum = 0usize;
        let mut gc_sum = 0.0f64;
        for seq in &cached_val {
            let z = seq.dequantize_z();
            let fwd = reader.forward_seq(&z);
            let (l, h, n) = reader.loss_and_backward(&seq.tokens, &seq.p_tree_targets, &seq.loss_weights, &fwd, None);
            vl_sum += l;
            vh_sum += h;
            vn_sum += n;
            for (t, &lw) in seq.loss_weights.iter().enumerate() {
                if lw > 0.0 { gc_sum += fwd.g_copy[t] as f64; }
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
            "[SFT Epoch {:>2}/{}] train_loss={:.4} | UNSEEN ViQuAD val_ans_loss={:.4} | ans_hit={:>5.1}% | avg_g_copy={:.2} | {:.1}s{}",
            ep,
            cfg.epochs,
            tr_loss / tr_scored.max(1) as f64,
            avg_vl,
            100.0 * vh_sum as f64 / vn_sum.max(1) as f64,
            gc_sum / vn_sum.max(1) as f64,
            t_ep.elapsed().as_secs_f64(),
            star
        );
    }

    // 4. Attach best reader to 100M checkpoint, save `.unified` v3, and run FULL END-TO-END VERIFICATION!
    ckpt.model.reader = Some(best_reader);
    match ckpt.save_atomic(Path::new(&cfg.save_path), ckpt.meta.include_optim) {
        Ok(sz) => println!(
            "\nSaved v3 checkpoint {} ({:.2} MB, includes 100M backbone + 0-MatMul Copy-Pointer!)",
            cfg.save_path,
            sz as f64 / (1024.0 * 1024.0)
        ),
        Err(e) => eprintln!("Error saving {}: {e}", cfg.save_path),
    }

    // 5. End-to-End Unseen `UIT-ViQuAD2.0` Generation EM & Token-F1 (100% CPU, 0 MatMul!)
    let mut f1_sum = 0.0f64;
    let mut em_hits = 0usize;
    let eval_n = val_items.len().min(80);
    for (m, q, truth, _, _, _) in val_items.iter().take(eval_n) {
        let prompt = format!("[MEM] {m} [/MEM]\nHỏi: {q}\nĐáp:");
        let (pred, _) = ckpt.model.generate_text(&ckpt.tokenizer, &prompt, 24, 0.01, false, 42);
        let pred_cl = pred.trim();
        let f1 = token_f1(pred_cl, truth);
        f1_sum += f1;
        if pred_cl.to_lowercase() == truth.to_lowercase() {
            em_hits += 1;
        }
    }
    println!(
        "\n=== END-TO-END UNSEEN UIT-ViQuAD2.0 GENERATION ({eval_n} unseen questions, 100% CPU, 0 MatMul!) ==="
    );
    println!(
        "  Exact Match (EM) = {:.1}% | Token-F1 = {:.1}%",
        100.0 * em_hits as f64 / eval_n.max(1) as f64,
        100.0 * f1_sum / eval_n.max(1) as f64
    );

    // 6. Live Generation on Our 3 Fictional UNSEEN `[MEM]` Questions + Phrase Copy!
    println!("\n=== LIVE GENERATION ON 3 FICTIONAL UNSEEN `[MEM]` QUESTIONS + PHRASE COPY (100% CPU, 0 MatMul!) ===");
    let live_tests = [
        (
            "[MEM] Tập đoàn công nghệ Hoàng Hôn Xanh được thành lập vào năm 2029 tại thành phố Đà Nẵng bởi kỹ sư Trần Minh Khôi. [/MEM]\nHỏi: Tập đoàn Hoàng Hôn Xanh được thành lập bởi ai?\nĐáp:",
            "Trần Minh Khôi",
        ),
        (
            "[MEM] Tập đoàn công nghệ Hoàng Hôn Xanh được thành lập vào năm 2029 tại thành phố Đà Nẵng bởi kỹ sư Trần Minh Khôi. [/MEM]\nHỏi: Tập đoàn Hoàng Hôn Xanh được thành lập ở đâu?\nĐáp:",
            "thành phố Đà Nẵng",
        ),
        (
            "[MEM] Sản phẩm chủ lực của tập đoàn là bộ xử lý lượng tử mang tên QuangTử-9 có công suất tiêu thụ chỉ 12 watt. [/MEM]\nHỏi: Bộ xử lý QuangTử-9 có công suất tiêu thụ bao nhiêu?\nĐáp:",
            "12 watt",
        ),
        (
            "[MEM] Dự án tàu cao tốc Bắc Nam chạy với vận tốc tối đa 350 km/giờ. Trưởng ban kỹ thuật dự án là tiến sĩ Lê Thảo Vy. [/MEM]\nHỏi: Trưởng ban kỹ thuật dự án tàu cao tốc Bắc Nam là ai?\nĐáp:",
            "tiến sĩ Lê Thảo Vy",
        ),
        (
            "Phạm Văn Đồng có tên gọi là Lâm Bá Kiệt. Phạm Văn Đồng có tên gọi là",
            "Lâm Bá Kiệt",
        ),
    ];
    for (idx, (prompt, exp)) in live_tests.iter().enumerate() {
        let (ans, tps) = ckpt.model.generate_text(&ckpt.tokenizer, prompt, 24, 0.01, false, 42);
        println!("  [T{}] Expected: {:<22} | Got [{:>4.0} tok/s]: {}", idx + 1, exp, tps, ans.trim());
    }

    // 7. Verify ZERO forgetting on `data/vi_wiki/val.txt`!
    if let Some(ref vlm) = cfg.val_lm_path {
        if let Ok(vt) = fs::read_to_string(vlm) {
            let (bpb, ppl, t1, t5, tps) = ckpt.model.evaluate_unseen(&ckpt.tokenizer, &vt, 200_000, false);
            println!(
                "\n=== ZERO-FORGETTING CHECK ON UNSEEN `{vlm}` ===\n  Val Pure BPB={bpb:.4} | Word PPL={ppl:.1} | T1={t1:.1}% | T5={t5:.1}% | {tps:.0} tok/s CPU"
            );
        }
    }
    println!("\nTotal SFT + Eval elapsed: {:.1}s", t_all.elapsed().as_secs_f64());
}

// ============================================================================
// 4. Unit Test: Central Finite-Difference Verification (`cos > 0.995`!)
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
        let tokens: Vec<u16> = vec![1, 4, 7, 2, 9, 1, 4, 7, 2, 0];
        let lw: Vec<f32> = vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let p_tree: Vec<f32> = vec![0.1; tokens.len() - 1];

        let mut st = mix64(7777);
        let z_base: Vec<Vec<f32>> = (0..tokens.len() - 1)
            .map(|_| (0..dim).map(|_| rand_signed(&mut st, 0.8)).collect())
            .collect();

        let mut reader = UnifiedCopyReader::new(dim, ptr_win, nl_tok, 12345);
        reader.b_copy = 0.2;
        reader.b_stop = -0.8;
        let fwd = reader.forward_seq(&z_base);
        let mut gr = reader.zero_grad();
        let _ = reader.loss_and_backward(&tokens, &p_tree, &lw, &fwd, Some(&mut gr));

        let eps = 2e-3f32;
        let mut check_vec = |name: &str, ana: &[f32], getter: &dyn Fn(&mut UnifiedCopyReader, usize) -> &mut f32| {
            let n = ana.len().min(12);
            let mut num = Vec::with_capacity(n);
            for i in 0..n {
                let orig = *getter(&mut reader, i);
                *getter(&mut reader, i) = orig + eps;
                let fp = reader.forward_seq(&z_base);
                let (lp, _, _) = reader.loss_and_backward(&tokens, &p_tree, &lw, &fp, None);
                *getter(&mut reader, i) = orig - eps;
                let fm = reader.forward_seq(&z_base);
                let (lm, _, _) = reader.loss_and_backward(&tokens, &p_tree, &lw, &fm, None);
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
        check_vec("layers[0].o.d2", &gr.layers[0].o.d2, &|r, i| &mut r.layers[0].o.d2[i]);
        check_vec("ptr_q.d1", &gr.ptr_q.d1, &|r, i| &mut r.ptr_q.d1[i]);
        check_vec("ptr_k.d1_prev", &gr.ptr_k.d1_prev, &|r, i| &mut r.ptr_k.d1_prev[i]);
        check_vec("w_copy", &gr.w_copy, &|r, i| &mut r.w_copy[i]);
        check_vec("w_stop", &gr.w_stop, &|r, i| &mut r.w_stop[i]);
    }
}
