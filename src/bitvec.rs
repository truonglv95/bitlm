//! Pillar 1: Multiplication-Free Ternary Bit-Plane Algebra.
//!
//! Ternary weights W in {-1, 0, +1} (1.58-bit) are stored as two disjoint bit-planes
//! (`pos` and `neg`) packed into 64-bit words and aligned to 64-byte CPU cache lines.
//!
//! Dot products execute purely via hardware `AND` + `POPCNT` instructions — zero
//! multiplications anywhere in the forward or plastic update paths.

use crate::rng::XorShift64;

/// 64-byte cache-line aligned block of 8 `u64` words (512 bits).
/// Every 512-bit bit-plane occupies exactly one CPU cache line.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct CacheLineWords {
    pub words: [u64; 8],
}

/// A cache-line-aligned ternary vector of `num_words * 64` bits (`pos` & `neg` planes).
/// Invariant: `pos[i] & neg[i] == 0` for all `i`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TernaryVec {
    pub num_words: usize,
    pos_blocks: Vec<CacheLineWords>,
    neg_blocks: Vec<CacheLineWords>,
}

impl TernaryVec {
    pub fn zeros(d_bits: usize) -> Self {
        assert!(d_bits > 0 && d_bits % 64 == 0, "d_bits must be a positive multiple of 64");
        let num_words = d_bits / 64;
        let num_blocks = num_words.div_ceil(8);
        Self {
            num_words,
            pos_blocks: vec![CacheLineWords::default(); num_blocks],
            neg_blocks: vec![CacheLineWords::default(); num_blocks],
        }
    }

    pub fn random_balanced(d_bits: usize, rng: &mut XorShift64) -> Self {
        let mut v = Self::zeros(d_bits);
        let nw = v.num_words;
        for w in 0..nw {
            let (p, n) = rng.next_ternary_word();
            v.set_word(w, p, n);
        }
        v
    }

    pub fn random_dense(d_bits: usize, rng: &mut XorShift64) -> Self {
        let mut v = Self::zeros(d_bits);
        let nw = v.num_words;
        for w in 0..nw {
            let (p, n) = rng.next_dense_ternary_word();
            v.set_word(w, p, n);
        }
        v
    }

    #[inline(always)]
    pub fn d_bits(&self) -> usize {
        self.num_words * 64
    }

    #[inline(always)]
    pub fn pos_words(&self) -> &[u64] {
        // SAFETY: CacheLineWords is #[repr(C, align(64))] containing [u64; 8].
        // Slicing the first `num_words` u64 elements is always within bounds.
        let ptr = self.pos_blocks.as_ptr() as *const u64;
        unsafe { std::slice::from_raw_parts(ptr, self.num_words) }
    }

    #[inline(always)]
    pub fn neg_words(&self) -> &[u64] {
        let ptr = self.neg_blocks.as_ptr() as *const u64;
        unsafe { std::slice::from_raw_parts(ptr, self.num_words) }
    }

    #[inline(always)]
    pub fn pos_words_mut(&mut self) -> &mut [u64] {
        let ptr = self.pos_blocks.as_mut_ptr() as *mut u64;
        unsafe { std::slice::from_raw_parts_mut(ptr, self.num_words) }
    }

    #[inline(always)]
    pub fn neg_words_mut(&mut self) -> &mut [u64] {
        let ptr = self.neg_blocks.as_mut_ptr() as *mut u64;
        unsafe { std::slice::from_raw_parts_mut(ptr, self.num_words) }
    }

    #[inline(always)]
    pub fn set_word(&mut self, w: usize, pos: u64, neg: u64) {
        debug_assert_eq!(pos & neg, 0, "pos and neg bit-planes must be disjoint");
        self.pos_blocks[w / 8].words[w % 8] = pos;
        self.neg_blocks[w / 8].words[w % 8] = neg;
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        for b in &mut self.pos_blocks {
            b.words = [0; 8];
        }
        for b in &mut self.neg_blocks {
            b.words = [0; 8];
        }
    }

    /// Returns memory footprint in bytes (excluding Vec header).
    pub fn memory_bytes(&self) -> usize {
        (self.pos_blocks.len() + self.neg_blocks.len()) * std::mem::size_of::<CacheLineWords>()
    }

    /// Quantizes a signed integer activation vector into ternary {-1, 0, +1}
    /// using an adaptive, multiplication-free threshold:
    /// `tau = mean(|x|) >> threshold_shift`.
    ///
    /// Guarantees balanced sparsity regardless of activation magnitude.
    pub fn quantize_from_i32(&mut self, vals: &[i32], threshold_shift: u32) {
        debug_assert_eq!(vals.len(), self.d_bits());
        let mut abs_sum: u64 = 0;
        for &v in vals {
            abs_sum += v.unsigned_abs() as u64;
        }
        // d_bits is a power of 2 or multiple of 64; approximate mean via shift if power of 2
        let mean_abs = (abs_sum / (vals.len() as u64)) as i32;
        let tau = (mean_abs >> threshold_shift).max(1);

        let nw = self.num_words;
        for w in 0..nw {
            let base = w * 64;
            let mut p: u64 = 0;
            let mut n: u64 = 0;
            let slice = &vals[base..base + 64];
            for (bit, &v) in slice.iter().enumerate() {
                if v >= tau {
                    p |= 1u64 << bit;
                } else if v <= -tau {
                    n |= 1u64 << bit;
                }
            }
            self.set_word(w, p, n);
        }
    }

    /// Multiplication-free ternary dot product using pure `AND` + `POPCNT`.
    #[inline(always)]
    pub fn dot(&self, other: &TernaryVec) -> i32 {
        ternary_dot_slices(
            self.pos_words(),
            self.neg_words(),
            other.pos_words(),
            other.neg_words(),
        )
    }

    /// Adds `self` (ternary {-1, 0, +1}) into an integer buffer, scaled by `1 << shift`
    /// (zero multiplications).
    #[inline]
    pub fn add_to_i32(&self, dst: &mut [i32], shift: u32) {
        debug_assert_eq!(dst.len(), self.d_bits());
        let delta = 1i32 << shift;
        let pos = self.pos_words();
        let neg = self.neg_words();
        for w in 0..self.num_words {
            let base = w * 64;
            let mut pm = pos[w];
            while pm != 0 {
                let bit = pm.trailing_zeros() as usize;
                dst[base + bit] += delta;
                pm &= pm - 1;
            }
            let mut nm = neg[w];
            while nm != 0 {
                let bit = nm.trailing_zeros() as usize;
                dst[base + bit] -= delta;
                nm &= nm - 1;
            }
        }
    }

    /// Multiplication-free Hyperdimensional Computing (HDC) binding with cyclic bit-rotation:
    /// `out = a ⊙ rot_left(b, rot_bits)` in `{-1, 0, +1}`.
    ///
    /// Computed strictly with bitwise `AND`, `OR`, and `rotate_left` (zero multiplications).
    /// Produces an orthogonal conjunctive feature for ordered byte n-grams (`"th" != "ht"`).
    #[inline]
    pub fn bind_rotated_into(&self, other: &TernaryVec, rot_bits: u32, out: &mut TernaryVec) {
        debug_assert_eq!(self.num_words, other.num_words);
        debug_assert_eq!(self.num_words, out.num_words);
        let nw = self.num_words;
        let ap = self.pos_words();
        let an = self.neg_words();
        let bp = other.pos_words();
        let bn = other.neg_words();
        let word_shift = ((rot_bits / 64) as usize) % nw;
        let bit_shift = rot_bits % 64;

        for w in 0..nw {
            let bw = (w + word_shift) % nw;
            let b_pos = bp[bw].rotate_left(bit_shift);
            let b_neg = bn[bw].rotate_left(bit_shift);
            let p = (ap[w] & b_pos) | (an[w] & b_neg);
            let n = (ap[w] & b_neg) | (an[w] & b_pos);
            out.set_word(w, p, n);
        }
    }
}

/// Core multiplication-free ternary dot product on raw bit-plane slices.
///
/// Computes: `popcnt(wp & ap) + popcnt(wn & an) - popcnt(wp & an) - popcnt(wn & ap)`.
#[inline(always)]
pub fn ternary_dot_slices(wp: &[u64], wn: &[u64], ap: &[u64], an: &[u64]) -> i32 {
    debug_assert_eq!(wp.len(), wn.len());
    debug_assert_eq!(wp.len(), ap.len());
    debug_assert_eq!(wp.len(), an.len());

    #[cfg(target_arch = "aarch64")]
    {
        if wp.len() >= 8 && wp.len() % 8 == 0 {
            // SAFETY: On aarch64 (Apple Silicon / ARM64), NEON is mandatory.
            return unsafe { ternary_dot_neon_8x(wp, wn, ap, an) };
        }
    }

    ternary_dot_scalar(wp, wn, ap, an)
}

#[inline(always)]
pub fn ternary_dot_scalar(wp: &[u64], wn: &[u64], ap: &[u64], an: &[u64]) -> i32 {
    let mut pos_acc: u32 = 0;
    let mut neg_acc: u32 = 0;
    for i in 0..wp.len() {
        let wpi = wp[i];
        let wni = wn[i];
        let api = ap[i];
        let ani = an[i];
        pos_acc += (wpi & api).count_ones() + (wni & ani).count_ones();
        neg_acc += (wpi & ani).count_ones() + (wni & api).count_ones();
    }
    (pos_acc as i32) - (neg_acc as i32)
}

/// Single-word (64-bit) ternary dot product — used for `expert_dim = 64` down-projections!
#[inline(always)]
pub fn ternary_dot_u64(wp: u64, wn: u64, ap: u64, an: u64) -> i32 {
    let pos = (wp & ap).count_ones() + (wn & an).count_ones();
    let neg = (wp & an).count_ones() + (wn & ap).count_ones();
    (pos as i32) - (neg as i32)
}

/// Explicit ARM64 NEON 128-bit `vcntq_u8` kernel processing 8 `u64` words (1 cache line = 512 bits)
/// per iteration. Bit-exact with `ternary_dot_scalar`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn ternary_dot_neon_8x(wp: &[u64], wn: &[u64], ap: &[u64], an: &[u64]) -> i32 {
    use std::arch::aarch64::*;

    let mut pos_total: u32 = 0;
    let mut neg_total: u32 = 0;
    let mut i = 0;
    let len = wp.len();

    while i < len {
        unsafe {
            let mut pos_v = vdupq_n_u8(0);
            let mut neg_v = vdupq_n_u8(0);

            // Unroll 4 x 128-bit = 512 bits (max byte popcnt sum per lane = 4 * 2 * 8 = 64 <= 255)
            for k in 0..4 {
                let off = i + k * 2;
                let vwp = vld1q_u8(wp.as_ptr().add(off) as *const u8);
                let vwn = vld1q_u8(wn.as_ptr().add(off) as *const u8);
                let vap = vld1q_u8(ap.as_ptr().add(off) as *const u8);
                let van = vld1q_u8(an.as_ptr().add(off) as *const u8);

                let pp = vcntq_u8(vandq_u8(vwp, vap));
                let nn = vcntq_u8(vandq_u8(vwn, van));
                let pn = vcntq_u8(vandq_u8(vwp, van));
                let np = vcntq_u8(vandq_u8(vwn, vap));

                pos_v = vaddq_u8(pos_v, vaddq_u8(pp, nn));
                neg_v = vaddq_u8(neg_v, vaddq_u8(pn, np));
            }

            pos_total += vaddlvq_u8(pos_v) as u32;
            neg_total += vaddlvq_u8(neg_v) as u32;
        }
        i += 8;
    }

    (pos_total as i32) - (neg_total as i32)
}

/// Applies a local integer plasticity update to a single ternary weight bit and its `i8` accumulator.
///
/// Uses hysteresis: after flipping state (`-1 <-> 0 <-> +1`), the accumulator resets to 0
/// so a weight requires sustained opposite evidence before flipping back.
#[inline(always)]
pub fn update_ternary_bit(
    pos_word: &mut u64,
    neg_word: &mut u64,
    bit: usize,
    acc: &mut i8,
    delta: i8,
    flip_threshold: i8,
) {
    let next = (*acc as i16) + (delta as i16);
    let mask = 1u64 << bit;

    if next >= flip_threshold as i16 {
        if (*neg_word & mask) != 0 {
            // -1 -> 0
            *neg_word &= !mask;
            *acc = 0;
        } else if (*pos_word & mask) == 0 {
            // 0 -> +1
            *pos_word |= mask;
            *acc = 0;
        } else {
            // Already +1: saturate cleanly
            *acc = flip_threshold;
        }
    } else if next <= -(flip_threshold as i16) {
        if (*pos_word & mask) != 0 {
            // +1 -> 0
            *pos_word &= !mask;
            *acc = 0;
        } else if (*neg_word & mask) == 0 {
            // 0 -> -1
            *neg_word |= mask;
            *acc = 0;
        } else {
            // Already -1: saturate cleanly
            *acc = -flip_threshold;
        }
    } else {
        *acc = next as i8;
    }
}

/// Updates an entire row of ternary weights against a ternary input activation vector
/// given a signed scalar error/reward `grad_step` (positive = increase dot product).
///
/// Only touches non-zero bits of `input` (exploiting input sparsity via `trailing_zeros`).
#[inline]
pub fn update_ternary_row_sparse(
    w_pos: &mut [u64],
    w_neg: &mut [u64],
    acc_row: &mut [i8],
    in_pos: &[u64],
    in_neg: &[u64],
    grad_step: i8,
    flip_threshold: i8,
) {
    if grad_step == 0 {
        return;
    }
    let neg_step = grad_step.saturating_neg();
    let nw = w_pos.len();
    for w in 0..nw {
        let base = w * 64;
        let wp = &mut w_pos[w];
        let wn = &mut w_neg[w];

        let mut pm = in_pos[w];
        while pm != 0 {
            let bit = pm.trailing_zeros() as usize;
            update_ternary_bit(wp, wn, bit, &mut acc_row[base + bit], grad_step, flip_threshold);
            pm &= pm - 1;
        }

        let mut nm = in_neg[w];
        while nm != 0 {
            let bit = nm.trailing_zeros() as usize;
            update_ternary_bit(wp, wn, bit, &mut acc_row[base + bit], neg_step, flip_threshold);
            nm &= nm - 1;
        }
    }
}

/// Updates a single 64-bit ternary row (used for `expert_dim = 64` down-projection rows).
#[inline]
pub fn update_ternary_u64_sparse(
    w_pos: &mut u64,
    w_neg: &mut u64,
    acc_row: &mut [i8; 64],
    in_pos: u64,
    in_neg: u64,
    grad_step: i8,
    flip_threshold: i8,
) {
    if grad_step == 0 {
        return;
    }
    let neg_step = grad_step.saturating_neg();

    let mut pm = in_pos;
    while pm != 0 {
        let bit = pm.trailing_zeros() as usize;
        update_ternary_bit(w_pos, w_neg, bit, &mut acc_row[bit], grad_step, flip_threshold);
        pm &= pm - 1;
    }

    let mut nm = in_neg;
    while nm != 0 {
        let bit = nm.trailing_zeros() as usize;
        update_ternary_bit(w_pos, w_neg, bit, &mut acc_row[bit], neg_step, flip_threshold);
        nm &= nm - 1;
    }
}

/// A dense matrix of `rows x d_bits` ternary weights with contiguous cache-friendly bit-planes
/// and optional `i8` plasticity accumulators for training.
#[derive(Clone, Debug)]
pub struct TernaryMatrix {
    pub rows: usize,
    pub num_words: usize,
    pub pos: Vec<u64>,
    pub neg: Vec<u64>,
    pub acc: Vec<i8>,
}

impl TernaryMatrix {
    pub fn zeros(rows: usize, d_bits: usize, with_acc: bool) -> Self {
        assert!(d_bits > 0 && d_bits % 64 == 0);
        let num_words = d_bits / 64;
        Self {
            rows,
            num_words,
            pos: vec![0u64; rows * num_words],
            neg: vec![0u64; rows * num_words],
            acc: if with_acc {
                vec![0i8; rows * d_bits]
            } else {
                Vec::new()
            },
        }
    }

    pub fn random_balanced(rows: usize, d_bits: usize, with_acc: bool, rng: &mut XorShift64) -> Self {
        let mut m = Self::zeros(rows, d_bits, with_acc);
        for i in 0..m.pos.len() {
            let (p, n) = rng.next_ternary_word();
            m.pos[i] = p;
            m.neg[i] = n;
        }
        m
    }

    #[inline(always)]
    pub fn d_bits(&self) -> usize {
        self.num_words * 64
    }

    #[inline(always)]
    pub fn row_dot(&self, row: usize, input: &TernaryVec) -> i32 {
        let off = row * self.num_words;
        let end = off + self.num_words;
        ternary_dot_slices(
            &self.pos[off..end],
            &self.neg[off..end],
            input.pos_words(),
            input.neg_words(),
        )
    }

    #[inline(always)]
    pub fn update_row(&mut self, row: usize, input: &TernaryVec, grad_step: i8, flip_threshold: i8) {
        if grad_step == 0 || self.acc.is_empty() {
            return;
        }
        let w_off = row * self.num_words;
        let w_end = w_off + self.num_words;
        let a_off = row * self.d_bits();
        let a_end = a_off + self.d_bits();
        update_ternary_row_sparse(
            &mut self.pos[w_off..w_end],
            &mut self.neg[w_off..w_end],
            &mut self.acc[a_off..a_end],
            input.pos_words(),
            input.neg_words(),
            grad_step,
            flip_threshold,
        );
    }

    pub fn weight_bytes(&self) -> usize {
        (self.pos.len() + self.neg.len()) * 8
    }

    pub fn acc_bytes(&self) -> usize {
        self.acc.len()
    }

    pub fn param_count(&self) -> usize {
        self.rows * self.d_bits()
    }
}
