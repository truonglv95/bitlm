//! Pillar 2 (Exact `bitlm.md` Formulation): O(1) Multi-Head Bitwise Matrix State.
//!
//! Replaces O(N^2) Attention & KV-cache with a multiplication-free discrete linear
//! dynamical system using a 2D associative state matrix per head:
//!
//!   `S_t = (gamma ⊙ S_{t-1}) + (k_t ⊗ v_t)`
//!   `y_t = S_t · q_t`
//!
//! Hardware & algorithmic properties:
//! - `q_t, k_t, v_t in {-1, 0, +1}^D` are ternary vectors produced by lightweight
//!   head-local ternary projections (`AND` + `POPCNT`, zero multiplications).
//! - Because `k_t, v_t, q_t` are ternary and `gamma = 1 - 2^{-shift}`, BOTH the outer
//!   product `k_t ⊗ v_t` AND the query `S_t · q_t` execute strictly with integer
//!   add/sub and bit-shifts — **zero multiplications**.
//! - Each head stores a compact `16 x 16` matrix of `i16` values (512 bytes/head;
//!   for `D=512`, 32 heads = 16 KB/layer — 100% resident in L1D cache!).
//! - Heads span 8 multi-timescale decay bands (`shift in {1, 1, 2, 2, 3, 4, 5, 6}`).

use crate::bitvec::{TernaryVec, ternary_dot_u64, update_ternary_u64_sparse};
use crate::rng::XorShift64;

/// Dimension of each associative head (`16 x 16` matrix = 256 `i16` cells = 512 bytes).
/// Aligns cleanly with two 128-bit SIMD vectors (`int16x8_t`) per row.
pub const HEAD_DIM: usize = 16;

/// Fixed-point value unit stored on outer-product writes (`+64 / -64`).
/// Large enough to decay smoothly even at `shift = 6` (`1 - 1/64`) without underflowing,
/// while staying safely within `i16` range (`max steady-state ≈ 64 * 64 = 4096 << 32767`).
const VAL_UNIT: i16 = 64;

/// 8 multi-timescale decay shifts across heads (half-lives from ~1 byte to ~45 bytes).
pub const TIMESCALE_SHIFTS: [u32; 8] = [1, 1, 2, 2, 3, 4, 5, 6];

/// Symmetric, branchless, multiplication-free exponential decay via bit-shift on `i16`:
/// `sign(v) * (|v| - (|v| >> shift))`.
#[inline(always)]
pub fn decay_shift_i16(v: i16, shift: u32) -> i16 {
    let sign = v >> 15; // 0 if >= 0, -1 if < 0
    let mag = (v ^ sign).wrapping_sub(sign);
    let dec = mag >> shift;
    let new_mag = mag - dec;
    (new_mag ^ sign).wrapping_sub(sign)
}

/// Symmetric shift decay on `i32` (retained for utility/tests).
#[inline(always)]
pub fn decay_shift(v: i32, shift: u32) -> i32 {
    let sign = v >> 31;
    let mag = (v ^ sign).wrapping_sub(sign);
    let dec = mag >> shift;
    let new_mag = mag - dec;
    (new_mag ^ sign).wrapping_sub(sign)
}

/// Lightweight head-local ternary projection (`D_BITS` rows, each reading 1 `u64` = 64-bit
/// window of the layer's ternary input `a_in` -> single-instruction `AND` + `POPCNT`).
#[derive(Clone, Debug)]
pub struct HeadTernaryProj {
    pub pos: Vec<u64>,
    pub neg: Vec<u64>,
    pub acc: Vec<[i8; 64]>,
}

impl HeadTernaryProj {
    pub fn random_balanced(d_bits: usize, trainable: bool, rng: &mut XorShift64) -> Self {
        let mut pos = vec![0u64; d_bits];
        let mut neg = vec![0u64; d_bits];
        for j in 0..d_bits {
            let (p, n) = rng.next_ternary_word();
            pos[j] = p;
            neg[j] = n;
        }
        let acc = if trainable {
            vec![[0i8; 64]; d_bits]
        } else {
            Vec::new()
        };
        Self { pos, neg, acc }
    }

    /// Projects `input` into a ternary vector `(out_pos, out_neg)` per head (16 bits per head).
    /// Each output channel `j` reads word `((j / 64) + word_offset) % num_words` of `input`.
    #[inline]
    pub fn project_heads(
        &self,
        input: &TernaryVec,
        word_offset: usize,
        head_pos: &mut [u16],
        head_neg: &mut [u16],
    ) {
        let num_heads = head_pos.len();
        let nw = input.num_words;
        let in_pos = input.pos_words();
        let in_neg = input.neg_words();

        for h in 0..num_heads {
            let base = h * HEAD_DIM;
            let w_idx = ((h / 4) + word_offset) % nw;
            let ap = in_pos[w_idx];
            let an = in_neg[w_idx];

            let mut dots = [0i32; HEAD_DIM];
            let mut abs_sum: u32 = 0;
            for r in 0..HEAD_DIM {
                let d = ternary_dot_u64(self.pos[base + r], self.neg[base + r], ap, an);
                dots[r] = d;
                abs_sum += d.unsigned_abs();
            }
            // Adaptive threshold: mean(|dot|) >> 1 (div by 16 = >> 4)
            let tau = ((abs_sum >> 5) as i32).max(1);
            let mut p_mask: u16 = 0;
            let mut n_mask: u16 = 0;
            for r in 0..HEAD_DIM {
                if dots[r] >= tau {
                    p_mask |= 1u16 << r;
                } else if dots[r] <= -tau {
                    n_mask |= 1u16 << r;
                }
            }
            head_pos[h] = p_mask;
            head_neg[h] = n_mask;
        }
    }

    /// Applies local `i8` plasticity update to rows where `delta[j]` exceeds `thresh`.
    #[inline]
    pub fn update_from_delta(
        &mut self,
        input: &TernaryVec,
        word_offset: usize,
        delta: &[i32],
        thresh: i32,
        flip_threshold: i8,
    ) {
        if self.acc.is_empty() {
            return;
        }
        let nw = input.num_words;
        let in_pos = input.pos_words();
        let in_neg = input.neg_words();
        let d_bits = self.pos.len();

        for j in 0..d_bits {
            let dj = delta[j];
            if dj.abs() >= thresh {
                let step = (dj >> 5).clamp(-4, 4) as i8;
                if step != 0 {
                    let h = j / HEAD_DIM;
                    let w_idx = ((h / 4) + word_offset) % nw;
                    update_ternary_u64_sparse(
                        &mut self.pos[j],
                        &mut self.neg[j],
                        &mut self.acc[j],
                        in_pos[w_idx],
                        in_neg[w_idx],
                        step,
                        flip_threshold,
                    );
                }
            }
        }
    }

    pub fn weight_bytes(&self) -> usize {
        (self.pos.len() + self.neg.len()) * 8
    }

    pub fn acc_bytes(&self) -> usize {
        self.acc.len() * 64
    }

    pub fn param_count(&self) -> usize {
        self.pos.len() * 64
    }
}

/// Multi-Head O(1) Bitwise Associative Matrix State (`S_t = gamma ⊙ S_{t-1} + k_t ⊗ v_t`, `y_t = S_t · q_t`).
#[derive(Clone, Debug)]
pub struct MatrixRecurrenceState {
    pub d_bits: usize,
    pub num_heads: usize,
    /// Persistent O(1) associative matrices: `num_heads * 16 * 16` `i16` entries (16 KB for D=512).
    pub s_mat: Vec<i16>,
    /// Per-head timescale decay shifts.
    shifts: Vec<u32>,
    /// Learnable multiplication-free ternary Q, K, V projections.
    pub w_q: HeadTernaryProj,
    pub w_k: HeadTernaryProj,
    pub w_v: HeadTernaryProj,
    /// Scratch buffers for last step's ternary `(q, k, v)` (reused, zero heap allocs).
    pub last_q_pos: Vec<u16>,
    pub last_q_neg: Vec<u16>,
    pub last_k_pos: Vec<u16>,
    pub last_k_neg: Vec<u16>,
    pub last_v_pos: Vec<u16>,
    pub last_v_neg: Vec<u16>,
}

impl MatrixRecurrenceState {
    pub fn new(d_bits: usize, layer_idx: usize, trainable: bool, rng: &mut XorShift64) -> Self {
        assert!(d_bits >= 64 && d_bits % HEAD_DIM == 0);
        let num_heads = d_bits / HEAD_DIM;
        let mut shifts = vec![0u32; num_heads];
        for h in 0..num_heads {
            let base = TIMESCALE_SHIFTS[h % 8];
            let bonus = if layer_idx >= 2 && (h % 8) >= 5 { 1 } else { 0 };
            shifts[h] = (base + bonus).min(6);
        }

        let w_q = HeadTernaryProj::random_balanced(d_bits, trainable, rng);
        let w_k = HeadTernaryProj::random_balanced(d_bits, trainable, rng);
        let w_v = HeadTernaryProj::random_balanced(d_bits, trainable, rng);

        Self {
            d_bits,
            num_heads,
            s_mat: vec![0i16; num_heads * HEAD_DIM * HEAD_DIM],
            shifts,
            w_q,
            w_k,
            w_v,
            last_q_pos: vec![0u16; num_heads],
            last_q_neg: vec![0u16; num_heads],
            last_k_pos: vec![0u16; num_heads],
            last_k_neg: vec![0u16; num_heads],
            last_v_pos: vec![0u16; num_heads],
            last_v_neg: vec![0u16; num_heads],
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.s_mat.fill(0);
    }

    /// Advances all `H` associative matrices by one step with zero multiplications:
    /// 1. Project ternary `a_in` -> ternary `(q_t, k_t, v_t)` via `AND`+`POPCNT`
    /// 2. `S_t = decay_shift(S_{t-1}, shift_h) + (k_t ⊗ v_t)`
    /// 3. `y_t = (S_t · q_t) >> norm_shift`
    #[inline]
    pub fn step(&mut self, a_in: &TernaryVec, y_out: &mut [i32]) {
        debug_assert_eq!(y_out.len(), self.d_bits);

        // 1. Cross-window ternary projections for Q, K, V
        self.w_q.project_heads(a_in, 0, &mut self.last_q_pos, &mut self.last_q_neg);
        self.w_k.project_heads(a_in, 1, &mut self.last_k_pos, &mut self.last_k_neg);
        self.w_v.project_heads(a_in, 2, &mut self.last_v_pos, &mut self.last_v_neg);

        // 2 & 3. Update S_t = (gamma ⊙ S_{t-1}) + (k_t ⊗ v_t), then read y_t = S_t · q_t
        for h in 0..self.num_heads {
            let shift = self.shifts[h];
            let qp = self.last_q_pos[h];
            let qn = self.last_q_neg[h];
            let kp = self.last_k_pos[h];
            let kn = self.last_k_neg[h];
            let vp = self.last_v_pos[h];
            let vn = self.last_v_neg[h];

            // Expand 16-bit ternary v_t into [i16; 16] in {-VAL_UNIT, 0, +VAL_UNIT}
            let mut v_row = [0i16; HEAD_DIM];
            for c in 0..HEAD_DIM {
                let bit = 1u16 << c;
                if (vp & bit) != 0 {
                    v_row[c] = VAL_UNIT;
                } else if (vn & bit) != 0 {
                    v_row[c] = -VAL_UNIT;
                }
            }

            let mat_base = h * (HEAD_DIM * HEAD_DIM);
            let mut y_acc = [0i32; HEAD_DIM];

            for r in 0..HEAD_DIM {
                let row_off = mat_base + r * HEAD_DIM;
                let row = &mut self.s_mat[row_off..row_off + HEAD_DIM];
                let r_bit = 1u16 << r;

                let k_is_pos = (kp & r_bit) != 0;
                let k_is_neg = (kn & r_bit) != 0;

                // Decay + sparse outer-product write (zero multiplications, NEON-vectorizable!)
                // Since VAL_UNIT=64 and shift<=6, steady-state magnitude <= 4096 << i16::MAX (32767),
                // so wrapping/plain add cannot overflow and compiles cleanly to 2x int16x8_t NEON ops.
                if k_is_pos {
                    for c in 0..HEAD_DIM {
                        let d = decay_shift_i16(row[c], shift);
                        row[c] = d.wrapping_add(v_row[c]);
                    }
                } else if k_is_neg {
                    for c in 0..HEAD_DIM {
                        let d = decay_shift_i16(row[c], shift);
                        row[c] = d.wrapping_sub(v_row[c]);
                    }
                } else {
                    for c in 0..HEAD_DIM {
                        row[c] = decay_shift_i16(row[c], shift);
                    }
                }

                // Associative query read: y_t += q_t[r] * S_t[r, :]
                if (qp & r_bit) != 0 {
                    for c in 0..HEAD_DIM {
                        y_acc[c] += row[c] as i32;
                    }
                } else if (qn & r_bit) != 0 {
                    for c in 0..HEAD_DIM {
                        y_acc[c] -= row[c] as i32;
                    }
                }
            }

            // Unit-gain normalization via pure right shift:
            // Steady-state cell magnitude ~ VAL_UNIT * 2^shift, summed over ~8 active query rows
            let norm_shift = shift + 4;
            let out_base = h * HEAD_DIM;
            for c in 0..HEAD_DIM {
                y_out[out_base + c] = y_acc[c] >> norm_shift;
            }
        }
    }

    /// Computes compact 64-bit semantic key/query hashes `(k_hash, q_hash)` from the
    /// latest ternary `(k_t, q_t)` vectors for O(1) Dual-Memory Scratchpad & LSH routing.
    #[inline]
    pub fn latest_kq_hashes(&self) -> (u64, u64) {
        let mut kh: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut qh: u64 = 0x9E37_79B9_7F4A_7C15;
        // Mix first 8 heads (covering all 8 timescale bands) using pure shift-XOR
        let limit = self.num_heads.min(8);
        for h in 0..limit {
            let k_pack = ((self.last_k_pos[h] as u64) << 16) | (self.last_k_neg[h] as u64);
            let q_pack = ((self.last_q_pos[h] as u64) << 16) | (self.last_q_neg[h] as u64);
            kh ^= k_pack.rotate_left((h * 7) as u32);
            kh ^= kh << 13;
            kh ^= kh >> 7;
            qh ^= q_pack.rotate_left((h * 7) as u32);
            qh ^= qh << 13;
            qh ^= qh >> 7;
        }
        (kh, qh)
    }

    /// Updates `W_v` and `W_q` locally from layer feedback `delta`.
    #[inline]
    pub fn update_projections(
        &mut self,
        a_in: &TernaryVec,
        delta: &[i32],
        thresh: i32,
        flip_threshold: i8,
    ) {
        self.w_v.update_from_delta(a_in, 2, delta, thresh, flip_threshold);
        self.w_q.update_from_delta(a_in, 0, delta, thresh, flip_threshold);
    }

    pub fn param_count(&self) -> usize {
        self.w_q.param_count() + self.w_k.param_count() + self.w_v.param_count()
    }

    pub fn weight_bytes(&self) -> usize {
        self.w_q.weight_bytes() + self.w_k.weight_bytes() + self.w_v.weight_bytes()
    }

    pub fn acc_bytes(&self) -> usize {
        self.w_q.acc_bytes() + self.w_k.acc_bytes() + self.w_v.acc_bytes()
    }

    pub fn state_bytes(&self) -> usize {
        self.s_mat.len() * 2 + self.shifts.len() * 4
    }
}
