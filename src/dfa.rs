//! Mechanism 1: Zero-RAM On-the-Fly Direct Feedback Alignment (DFA).
//!
//! Instead of Backpropagation (which requires storing activations and transposing weight
//! matrices across layers), DFA projects the sparse output error directly to every layer
//! and active expert via fixed random ternary matrices `B in {-1, 0, +1}` generated
//! on-the-fly directly inside CPU registers using `XorShift64`.
//!
//! Memory overhead for ALL DFA feedback matrices across the entire network: **0 bytes**.

use crate::bitvec::TernaryMatrix;
use crate::rng::XorShift64;

/// A single sparse active output error entry `(byte_class, reward_grad)` where
/// `reward_grad = round((I[c == y] - p_c) * 127) in [-127, 127]`.
#[derive(Clone, Copy, Debug)]
pub struct SparseError {
    pub class_id: u8,
    pub grad: i16,
}

/// Residual-Aligned Direct Feedback projection (Zero-Backprop, Zero-Multiply, Zero extra RAM):
///
/// In a residual architecture where every layer adds directly into the shared residual stream
/// `x` read by `out_head`, aligning direct feedback with `out_head`'s ternary bit-planes
/// ensures every hidden expert's `w_down` constructively lowers output cross-entropy rather
/// than fighting the residual stream.
///
/// Blends `out_head` ternary feedback with a lightweight on-the-fly `XorShift64` DFA term
/// when `out_head` is still sparse (early training), using pure bit-scans and adds.
#[inline]
pub fn project_residual_dfa(
    layer: usize,
    out_head: &TernaryMatrix,
    errors: &[SparseError],
    delta_out: &mut [i32],
) {
    delta_out.fill(0);
    let nw = out_head.num_words;

    for &err in errors {
        let g = err.grad as i32;
        if g == 0 {
            continue;
        }
        let off = (err.class_id as usize) * nw;
        let wp = &out_head.pos[off..off + nw];
        let wn = &out_head.neg[off..off + nw];

        // Pure bit-scan accumulation (zero multiplications, zero extra memory)
        for w in 0..nw {
            let base = w * 64;
            let mut pm = wp[w];
            while pm != 0 {
                let bit = pm.trailing_zeros() as usize;
                delta_out[base + bit] += g;
                pm &= pm - 1;
            }
            let mut nm = wn[w];
            while nm != 0 {
                let bit = nm.trailing_zeros() as usize;
                delta_out[base + bit] -= g;
                nm &= nm - 1;
            }
        }
    }

    // Small symmetry-breaking on-the-fly XorShift64 DFA nudge (>> 3) so early zero weights
    // in `out_head` still bootstrap diverse features across layers.
    let dim = delta_out.len();
    for &err in errors {
        let g = (err.grad as i32) >> 3;
        if g == 0 {
            continue;
        }
        let mut rng = XorShift64::from_dfa_key(layer, 0, err.class_id as usize);
        let mut idx = 0;
        while idx < dim {
            let mut bits = rng.next_u64();
            let chunk_end = (idx + 32).min(dim);
            while idx < chunk_end {
                let code = bits & 0b11;
                if code == 0b01 {
                    delta_out[idx] += g;
                } else if code == 0b10 {
                    delta_out[idx] -= g;
                }
                bits >>= 2;
                idx += 1;
            }
        }
    }
}

/// Projects sparse output error `errors` directly onto a hidden vector `delta_out`
/// of length `dim` using an on-the-fly ternary matrix `B(layer, salt, class_id)`
/// generated strictly in registers via `XorShift64` (0 bytes RAM, zero multiplications).
#[inline]
pub fn project_dfa_on_the_fly(
    layer: usize,
    salt: usize,
    errors: &[SparseError],
    delta_out: &mut [i32],
) {
    delta_out.fill(0);
    let dim = delta_out.len();

    for &err in errors {
        let g = err.grad as i32;
        if g == 0 {
            continue;
        }
        let mut rng = XorShift64::from_dfa_key(layer, salt, err.class_id as usize);
        let mut idx = 0;

        // Each 64-bit random word generates 32 ternary entries in {-1, 0, +1}
        // (2 bits per entry: 01 -> +1, 10 -> -1, 00/11 -> 0 => 25% +1, 25% -1, 50% 0)
        while idx < dim {
            let mut bits = rng.next_u64();
            let chunk_end = (idx + 32).min(dim);
            while idx < chunk_end {
                let code = bits & 0b11;
                if code == 0b01 {
                    delta_out[idx] += g;
                } else if code == 0b10 {
                    delta_out[idx] -= g;
                }
                bits >>= 2;
                idx += 1;
            }
        }
    }
}

/// Projects sparse output error directly onto a 64-unit expert hidden vector (2 `u64` words
/// per active error class — ~5 nanoseconds, 0 bytes RAM).
#[inline]
pub fn project_dfa_64(
    layer: usize,
    expert_id: usize,
    errors: &[SparseError],
    delta_out: &mut [i32; 64],
) {
    *delta_out = [0i32; 64];

    for &err in errors {
        let g = err.grad as i32;
        if g == 0 {
            continue;
        }
        let mut rng = XorShift64::from_dfa_key(layer, 0x1000 + expert_id, err.class_id as usize);
        for half in 0..2 {
            let mut bits = rng.next_u64();
            let base = half * 32;
            for k in 0..32 {
                let code = bits & 0b11;
                if code == 0b01 {
                    delta_out[base + k] += g;
                } else if code == 0b10 {
                    delta_out[base + k] -= g;
                }
                bits >>= 2;
            }
        }
    }
}
