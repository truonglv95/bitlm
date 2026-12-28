//! Pillar 2 (BitLM v4): Multiplication-Free Gated Delta-Rule 2D Matrix State.
//!
//! Upgrades the additive outer-product recurrence to the exact **Delta-Rule** associative
//! memory update (erasing stale associations before writing new ones — zero multiplications!):
//!
//!   `S'   = gamma ⊙ S_{t-1}`                               (symmetric bit-shift decay)
//!   `p_k  = (S' · k_t) >> delta_shift`                     (read current value bound to k_t)
//!   `dv   = clamp(v_t - p_k, -128, 128)`                   (delta correction!)
//!   `S_t  = S' + (k_t ⊗ dv)`                               (zero-multiply outer product)
//!   `y_t  = (S_t · q_t) >> norm_shift`                     (associative query readout)
//!
//! Cleanly separates **shared learned weights** (`MatrixStateWeights`: `W_q, W_k, W_v`)
//! from **per-thread transient state** (`MatrixThreadState`: `s_mat` ~16 KB/layer) so
//! 8–64 CPU cores can train/evaluate against ONE single shared model copy in RAM!

use crate::bitvec::{TernaryVec, ternary_dot_u64, update_ternary_u64_sparse};
use crate::rng::XorShift64;

pub const HEAD_DIM: usize = 16;
const VAL_UNIT: i16 = 64;
const DELTA_CLAMP: i16 = 128;

/// 8 multi-timescale decay shifts across heads (half-lives from ~1 byte to ~45 bytes).
pub const TIMESCALE_SHIFTS: [u32; 8] = [1, 1, 2, 2, 3, 4, 5, 6];

#[inline(always)]
pub fn decay_shift_i16(v: i16, shift: u32) -> i16 {
    let sign = v >> 15;
    let mag = (v ^ sign).wrapping_sub(sign);
    let dec = mag >> shift;
    let new_mag = mag - dec;
    (new_mag ^ sign).wrapping_sub(sign)
}

#[inline(always)]
pub fn decay_shift(v: i32, shift: u32) -> i32 {
    let sign = v >> 31;
    let mag = (v ^ sign).wrapping_sub(sign);
    let dec = mag >> shift;
    let new_mag = mag - dec;
    (new_mag ^ sign).wrapping_sub(sign)
}

/// Lightweight head-local ternary projection (`D_BITS` rows x 64 bits = 1 `u64` per row).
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

/// Shared learned weights & timescale configuration for one layer's Delta-Rule Matrix State.
#[derive(Clone, Debug)]
pub struct MatrixStateWeights {
    pub d_bits: usize,
    pub num_heads: usize,
    pub shifts: Vec<u32>,
    pub w_q: HeadTernaryProj,
    pub w_k: HeadTernaryProj,
    pub w_v: HeadTernaryProj,
}

impl MatrixStateWeights {
    pub fn new(d_bits: usize, layer_idx: usize, trainable: bool, rng: &mut XorShift64) -> Self {
        assert!(d_bits >= 64 && d_bits % HEAD_DIM == 0);
        let num_heads = d_bits / HEAD_DIM;
        let mut shifts = vec![0u32; num_heads];
        for h in 0..num_heads {
            let base = TIMESCALE_SHIFTS[h % 8];
            let bonus = if layer_idx >= 2 && (h % 8) >= 5 { 1 } else { 0 };
            shifts[h] = (base + bonus).min(6);
        }

        Self {
            d_bits,
            num_heads,
            shifts,
            w_q: HeadTernaryProj::random_balanced(d_bits, trainable, rng),
            w_k: HeadTernaryProj::random_balanced(d_bits, trainable, rng),
            w_v: HeadTernaryProj::random_balanced(d_bits, trainable, rng),
        }
    }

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
}

/// Per-thread transient O(1) 2D associative state matrix (`16 KB` for `D = 512`, `32 KB` for `D = 1024`).
#[derive(Clone, Debug)]
pub struct MatrixThreadState {
    pub num_heads: usize,
    pub s_mat: Vec<i16>,
    pub last_q_pos: Vec<u16>,
    pub last_q_neg: Vec<u16>,
    pub last_k_pos: Vec<u16>,
    pub last_k_neg: Vec<u16>,
    pub last_v_pos: Vec<u16>,
    pub last_v_neg: Vec<u16>,
}

impl MatrixThreadState {
    pub fn new(d_bits: usize) -> Self {
        let num_heads = d_bits / HEAD_DIM;
        Self {
            num_heads,
            s_mat: vec![0i16; num_heads * HEAD_DIM * HEAD_DIM],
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

    /// Advances all `H` associative matrices using the multiplication-free **Gated Delta Rule**:
    /// 1. Project `a_in` -> ternary `(q_t, k_t, v_t)`
    /// 2. Decay `S' = gamma ⊙ S_{t-1}` AND simultaneously read `pred_k = S' · k_t`
    /// 3. Compute delta correction `dv = clamp(v_t - (pred_k >> (shift + 3)), -128, 128)`
    /// 4. Write `S_t = S' + (k_t ⊗ dv)` AND simultaneously read `y_t = S_t · q_t`
    #[inline]
    pub fn step_delta(&mut self, weights: &MatrixStateWeights, a_in: &TernaryVec, y_out: &mut [i32]) {
        debug_assert_eq!(y_out.len(), weights.d_bits);

        weights.w_q.project_heads(a_in, 0, &mut self.last_q_pos, &mut self.last_q_neg);
        weights.w_k.project_heads(a_in, 1, &mut self.last_k_pos, &mut self.last_k_neg);
        weights.w_v.project_heads(a_in, 2, &mut self.last_v_pos, &mut self.last_v_neg);

        for h in 0..self.num_heads {
            let shift = weights.shifts[h];
            let qp = self.last_q_pos[h];
            let qn = self.last_q_neg[h];
            let kp = self.last_k_pos[h];
            let kn = self.last_k_neg[h];
            let vp = self.last_v_pos[h];
            let vn = self.last_v_neg[h];

            let mat_base = h * (HEAD_DIM * HEAD_DIM);

            // Pass 1: Decay all rows + read current associative prediction `pred_k = S' · k_t`
            let mut pred_k = [0i32; HEAD_DIM];
            for r in 0..HEAD_DIM {
                let row_off = mat_base + r * HEAD_DIM;
                let row = &mut self.s_mat[row_off..row_off + HEAD_DIM];
                for c in 0..HEAD_DIM {
                    row[c] = decay_shift_i16(row[c], shift);
                }
                let r_bit = 1u16 << r;
                if (kp & r_bit) != 0 {
                    for c in 0..HEAD_DIM {
                        pred_k[c] += row[c] as i32;
                    }
                } else if (kn & r_bit) != 0 {
                    for c in 0..HEAD_DIM {
                        pred_k[c] -= row[c] as i32;
                    }
                }
            }

            // Compute Delta-Rule error vector `dv = v_t - (pred_k >> (shift + 3))` (zero multiply!)
            let erase_shift = shift + 3;
            let mut dv = [0i16; HEAD_DIM];
            for c in 0..HEAD_DIM {
                let bit = 1u16 << c;
                let target_v: i32 = if (vp & bit) != 0 {
                    VAL_UNIT as i32
                } else if (vn & bit) != 0 {
                    -(VAL_UNIT as i32)
                } else {
                    0
                };
                let old_v = pred_k[c] >> erase_shift;
                dv[c] = (target_v - old_v).clamp(-(DELTA_CLAMP as i32), DELTA_CLAMP as i32) as i16;
            }

            // Pass 2: Outer-product delta write `S_t = S' + (k_t ⊗ dv)` + query readout `y_t = S_t · q_t`
            let mut y_acc = [0i32; HEAD_DIM];
            for r in 0..HEAD_DIM {
                let r_bit = 1u16 << r;
                let k_pos = (kp & r_bit) != 0;
                let k_neg = (kn & r_bit) != 0;
                let q_pos = (qp & r_bit) != 0;
                let q_neg = (qn & r_bit) != 0;

                if !(k_pos || k_neg || q_pos || q_neg) {
                    continue;
                }

                let row_off = mat_base + r * HEAD_DIM;
                let row = &mut self.s_mat[row_off..row_off + HEAD_DIM];

                if k_pos {
                    for c in 0..HEAD_DIM {
                        row[c] = row[c].wrapping_add(dv[c]);
                    }
                } else if k_neg {
                    for c in 0..HEAD_DIM {
                        row[c] = row[c].wrapping_sub(dv[c]);
                    }
                }

                if q_pos {
                    for c in 0..HEAD_DIM {
                        y_acc[c] += row[c] as i32;
                    }
                } else if q_neg {
                    for c in 0..HEAD_DIM {
                        y_acc[c] -= row[c] as i32;
                    }
                }
            }

            let norm_shift = shift + 4;
            let out_base = h * HEAD_DIM;
            for c in 0..HEAD_DIM {
                y_out[out_base + c] = y_acc[c] >> norm_shift;
            }
        }
    }

    #[inline]
    pub fn latest_kq_hashes(&self) -> (u64, u64) {
        let mut kh: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut qh: u64 = 0x9E37_79B9_7F4A_7C15;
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

    pub fn memory_bytes(&self) -> usize {
        self.s_mat.len() * 2 + self.num_heads * 12
    }
}
