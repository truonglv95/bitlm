//! Mechanism 1: Zero-RAM On-the-Fly Direct Feedback Alignment (DFA).
//!
//! Projects sparse output error directly to every layer and active expert via
//! sharded `out_head` bit-planes + on-the-fly `XorShift64` register matrices (0 bytes RAM).

use std::sync::RwLock;

use crate::bitvec::TernaryMatrix;
use crate::rng::XorShift64;

#[derive(Clone, Copy, Debug)]
pub struct SparseError {
    pub class_id: u8,
    pub grad: i16,
}

/// Residual-Aligned Direct Feedback projection reading lock-free/concurrently from sharded `out_head`.
/// Pure bit-scans + adds (zero multiplications, zero extra RAM).
#[inline]
pub fn project_residual_dfa_sharded(
    layer: usize,
    out_shards: &[RwLock<TernaryMatrix>],
    errors: &[SparseError],
    delta_out: &mut [i32],
) {
    delta_out.fill(0);

    for &err in errors {
        let g = err.grad as i32;
        if g == 0 {
            continue;
        }
        let cid = err.class_id as usize;
        let shard_idx = cid >> 5; // 8 shards of 32 classes
        let local_row = cid & 31;
        let guard = out_shards[shard_idx].read().unwrap();
        let nw = guard.num_words;
        let off = local_row * nw;
        let wp = &guard.pos[off..off + nw];
        let wn = &guard.neg[off..off + nw];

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

    // Small symmetry-breaking on-the-fly XorShift64 DFA nudge (>> 3, 0 bytes RAM)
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

/// Projects sparse output error directly onto a 64-unit expert hidden vector (0 bytes RAM).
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
