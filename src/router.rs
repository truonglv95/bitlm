//! Pillar 3 + Mechanism 3 (BitLM v4): Lock-Free Atomic 64-bit Frozen LSH + Homeostatic Bias.
//!
//! Uses `AtomicI32` and `AtomicU64` (`Ordering::Relaxed`) for homeostatic load balancing
//! and usage counters so 8–64 CPU cores route concurrently through ONE shared router with
//! **zero mutexes and zero synchronization overhead**.

use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

use crate::bitvec::TernaryVec;
use crate::rng::XorShift64;

#[derive(Debug)]
pub struct LshRouter {
    pub num_experts: usize,
    pub top_k: usize,
    probe_a: [u16; 64],
    probe_b: [u16; 64],
    /// Frozen 64-bit LSH address for each expert (immutable).
    pub addresses: Vec<u64>,
    /// Lock-free fixed-point EMA of expert selection rate (scale = 1 << 16).
    pub usage_ema: Vec<AtomicI32>,
    /// Lock-free homeostatic load-balancing bias (applied as `bias >> 8`).
    pub homeo_bias: Vec<AtomicI32>,
    /// Lock-free cumulative selection counts for routing entropy diagnostics.
    pub select_counts: Vec<AtomicU64>,
    pub total_routes: AtomicU64,
}

impl LshRouter {
    pub fn new(d_bits: usize, num_experts: usize, top_k: usize, seed: u64) -> Self {
        assert!(num_experts > 0 && top_k > 0 && top_k <= num_experts);
        let mut rng = XorShift64::new(seed);

        let mut probe_a = [0u16; 64];
        let mut probe_b = [0u16; 64];
        for i in 0..64 {
            probe_a[i] = (rng.next_u64() as usize % d_bits) as u16;
            probe_b[i] = (rng.next_u64() as usize % d_bits) as u16;
        }

        let mut addresses = Vec::with_capacity(num_experts);
        for _ in 0..num_experts {
            addresses.push(rng.next_u64());
        }

        let target_ema = ((top_k as i64 * 65536) / (num_experts as i64)) as i32;

        Self {
            num_experts,
            top_k,
            probe_a,
            probe_b,
            addresses,
            usage_ema: (0..num_experts).map(|_| AtomicI32::new(target_ema)).collect(),
            homeo_bias: (0..num_experts).map(|_| AtomicI32::new(0)).collect(),
            select_counts: (0..num_experts).map(|_| AtomicU64::new(0)).collect(),
            total_routes: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn compute_lsh(&self, input: &TernaryVec, state_hash: u64) -> u64 {
        let pos = input.pos_words();
        let neg = input.neg_words();
        let mut code: u64 = 0;

        for bit in 0..64 {
            let ia = self.probe_a[bit] as usize;
            let ib = self.probe_b[bit] as usize;

            let pa = (pos[ia >> 6] >> (ia & 63)) & 1;
            let na = (neg[ia >> 6] >> (ia & 63)) & 1;
            let pb = (pos[ib >> 6] >> (ib & 63)) & 1;
            let nb = (neg[ib >> 6] >> (ib & 63)) & 1;

            let s = (pa as i32 + pb as i32) - (na as i32 + nb as i32);
            let state_bit = (state_hash >> bit) & 1;
            if s > 0 || (s == 0 && state_bit != 0) {
                code |= 1u64 << bit;
            }
        }
        code
    }

    /// Lock-free concurrent routing via `&self`.
    pub fn route(
        &self,
        input: &TernaryVec,
        state_hash: u64,
        use_homeostasis: bool,
        update_stats: bool,
        selected_out: &mut Vec<usize>,
    ) -> u64 {
        selected_out.clear();
        let code = self.compute_lsh(input, state_hash);

        let mut best: [(i32, usize); 16] = [(i32::MIN, 0); 16];
        let k = self.top_k.min(16);

        for e in 0..self.num_experts {
            let hamming_sim = 64 - (code ^ self.addresses[e]).count_ones() as i32;
            let score = if use_homeostasis {
                hamming_sim + (self.homeo_bias[e].load(Ordering::Relaxed) >> 8)
            } else {
                hamming_sim
            };

            if score > best[k - 1].0 {
                let mut pos = k - 1;
                while pos > 0 && score > best[pos - 1].0 {
                    best[pos] = best[pos - 1];
                    pos -= 1;
                }
                best[pos] = (score, e);
            }
        }

        for &(_, idx) in &best[..k] {
            selected_out.push(idx);
        }

        if update_stats {
            let step_n = self.total_routes.fetch_add(1, Ordering::Relaxed);
            for &idx in selected_out.iter() {
                self.select_counts[idx].fetch_add(1, Ordering::Relaxed);
            }

            // Update homeostatic EMA & bias smoothly (lightweight relaxed atomics;
            // decay sweep runs every 4 routes to keep multi-core cache traffic minimal)
            for &idx in selected_out.iter() {
                let cur = self.usage_ema[idx].load(Ordering::Relaxed);
                self.usage_ema[idx].store(cur.saturating_add(128), Ordering::Relaxed);
            }
            if (step_n & 3) == 0 {
                let target_ema = ((self.top_k as i64 * 65536) / (self.num_experts as i64)) as i32;
                for e in 0..self.num_experts {
                    let cur = self.usage_ema[e].load(Ordering::Relaxed);
                    let decayed = cur - (cur >> 7); // 4x decay every 4 steps
                    self.usage_ema[e].store(decayed, Ordering::Relaxed);
                    if use_homeostasis {
                        let err = target_ema - decayed;
                        let step = err >> 5;
                        let hb = self.homeo_bias[e].load(Ordering::Relaxed);
                        self.homeo_bias[e]
                            .store((hb + step).clamp(-16_384, 16_384), Ordering::Relaxed);
                    }
                }
            }
        }

        code
    }

    pub fn reset_stats(&self) {
        for c in &self.select_counts {
            c.store(0, Ordering::Relaxed);
        }
        self.total_routes.store(0, Ordering::Relaxed);
    }

    pub fn normalized_entropy(&self) -> f64 {
        let counts: Vec<u64> = self
            .select_counts
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .collect();
        let total: u64 = counts.iter().sum();
        if total == 0 || self.num_experts <= 1 {
            return 1.0;
        }
        let total_f = total as f64;
        let mut h = 0.0f64;
        for c in counts {
            if c > 0 {
                let p = (c as f64) / total_f;
                h -= p * p.log2();
            }
        }
        h / (self.num_experts as f64).log2()
    }

    pub fn active_experts_count(&self) -> usize {
        self.select_counts
            .iter()
            .filter(|c| c.load(Ordering::Relaxed) > 0)
            .count()
    }

    pub fn memory_bytes(&self) -> usize {
        self.addresses.len() * 8
            + self.usage_ema.len() * 4
            + self.homeo_bias.len() * 4
            + self.select_counts.len() * 8
            + 256
    }
}
