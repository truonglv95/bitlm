//! Pillar 3 + Mechanism 3 (Exact `bitlm.md` Formulation):
//! Hash-Routed Extreme Sparsity (`< 1%` – `2%` active) with Frozen 64-bit LSH & Homeostatic Bias.
//!
//!   `I_t = Hash(x_t, S_{t-1})`
//!   `Score(m) = HashSim(h_t, addr_m) - beta * (c_m - c_bar)`
//!
//! Each expert has a frozen 64-bit LSH address (`u64`, only 8 bytes).
//! Computing `HashSim` across 128–256 experts uses a single `XOR` + `POPCNT` per expert
//! (< 200 ns total!), enabling extreme sparsity (`1/128 = 0.78%` or `2/128 = 1.56%`)
//! while keeping active weights squarely inside L1/L2 CPU cache.

use crate::bitvec::TernaryVec;
use crate::rng::XorShift64;

#[derive(Clone, Debug)]
pub struct LshRouter {
    pub num_experts: usize,
    pub top_k: usize,
    /// 64 frozen random bit-probe indices into `D_BITS` to build the 64-bit SimHash `h_t` in O(1).
    probe_a: [u16; 64],
    probe_b: [u16; 64],
    /// Frozen 64-bit LSH address for each expert (never mutated during training).
    pub addresses: Vec<u64>,
    /// Fixed-point EMA of expert selection rate (scale = 1 << 16).
    pub usage_ema: Vec<i32>,
    /// Homeostatic load-balancing bias (fixed-point, applied as `bias >> 8`).
    pub homeo_bias: Vec<i32>,
    /// Cumulative selection counts (for entropy / collapse diagnostics).
    pub select_counts: Vec<u64>,
    pub total_routes: u64,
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
            usage_ema: vec![target_ema; num_experts],
            homeo_bias: vec![0i32; num_experts],
            select_counts: vec![0u64; num_experts],
            total_routes: 0,
        }
    }

    /// Computes a frozen 64-bit LSH fingerprint of `(input, state_hash)` with zero multiplications.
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

            // Signed sum of two sparse hyperplane probes in [-2, +2]
            let s = (pa as i32 + pb as i32) - (na as i32 + nb as i32);
            // Tie-break using state_hash bit so routing conditions on (x_t, S_{t-1})!
            let state_bit = (state_hash >> bit) & 1;
            if s > 0 || (s == 0 && state_bit != 0) {
                code |= 1u64 << bit;
            }
        }
        code
    }

    /// Routes `(input, state_hash)` to the `top_k` highest-scoring experts using
    /// single-instruction `64 - popcnt(code ^ addr)` + homeostatic load balancing.
    /// Returns the 64-bit LSH fingerprint `code` for optional reuse by the Scratchpad.
    pub fn route(
        &mut self,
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
            // Exact XNOR-POPCNT Hamming similarity in [0..=64]
            let hamming_sim = 64 - (code ^ self.addresses[e]).count_ones() as i32;
            let score = if use_homeostasis {
                hamming_sim + (self.homeo_bias[e] >> 8)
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
            self.total_routes += 1;
            let target_ema = ((self.top_k as i64 * 65536) / (self.num_experts as i64)) as i32;

            for e in 0..self.num_experts {
                self.usage_ema[e] -= self.usage_ema[e] >> 9;
            }
            for &idx in selected_out.iter() {
                self.usage_ema[idx] += 128; // 65536 >> 9
                self.select_counts[idx] += 1;
            }

            if use_homeostasis {
                for e in 0..self.num_experts {
                    let err = target_ema - self.usage_ema[e];
                    let step = err >> 6;
                    self.homeo_bias[e] = (self.homeo_bias[e] + step).clamp(-16_384, 16_384);
                }
            }
        }

        code
    }

    pub fn reset_stats(&mut self) {
        self.select_counts.fill(0);
        self.total_routes = 0;
    }

    /// Normalized Shannon entropy of expert utilization in `[0.0, 1.0]`.
    pub fn normalized_entropy(&self) -> f64 {
        let total: u64 = self.select_counts.iter().sum();
        if total == 0 || self.num_experts <= 1 {
            return 1.0;
        }
        let total_f = total as f64;
        let mut h = 0.0f64;
        for &c in &self.select_counts {
            if c > 0 {
                let p = (c as f64) / total_f;
                h -= p * p.log2();
            }
        }
        h / (self.num_experts as f64).log2()
    }

    pub fn active_experts_count(&self) -> usize {
        self.select_counts.iter().filter(|&&c| c > 0).count()
    }

    pub fn memory_bytes(&self) -> usize {
        self.addresses.len() * 8
            + self.usage_ema.len() * 4
            + self.homeo_bias.len() * 4
            + self.select_counts.len() * 8
            + 256
    }
}
