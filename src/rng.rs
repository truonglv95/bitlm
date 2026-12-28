//! Fast, deterministic `XorShift64` PRNG.
//!
//! Used for weight initialization, sampling, and zero-RAM on-the-fly
//! Direct Feedback Alignment (DFA) projection generation directly in CPU registers.

#[derive(Clone, Copy, Debug)]
pub struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    #[inline(always)]
    pub const fn new(seed: u64) -> Self {
        // Avoid the absorbing 0 state using splitmix64-style mixing.
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let s = z ^ (z >> 31);
        Self {
            state: if s == 0 { 0xCAFE_BABE_DEAD_BEEF } else { s },
        }
    }

    /// Lightweight register-only seed constructor (multiplication-free) for on-the-fly DFA.
    #[inline(always)]
    pub const fn from_dfa_key(layer: usize, salt: usize, class_id: usize) -> Self {
        let mut s = 0xD1B5_4A32_D192_ED03u64
            ^ ((layer as u64).wrapping_add(1) << 48)
            ^ ((salt as u64).wrapping_add(1) << 16)
            ^ (class_id as u64);
        // Pure shift-xor avalanche (zero multiplications)
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        Self {
            state: if s == 0 { 0x9E37_79B9_7F4A_7C15 } else { s },
        }
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Generates a random balanced ternary word pair `(pos, neg)` with
    /// ~25% +1, ~25% -1, ~50% 0 (guaranteed disjoint: `pos & neg == 0`).
    #[inline(always)]
    pub fn next_ternary_word(&mut self) -> (u64, u64) {
        let a = self.next_u64();
        let b = self.next_u64();
        let pos = a & !b;
        let neg = !a & b;
        (pos, neg)
    }

    /// Generates a denser ternary word pair (~37.5% +1, ~37.5% -1, ~25% 0)
    /// useful for LSH signatures and byte embeddings.
    #[inline(always)]
    pub fn next_dense_ternary_word(&mut self) -> (u64, u64) {
        let a = self.next_u64();
        let b = self.next_u64();
        let c = self.next_u64();
        let active = a | b; // 75% active
        let pos = active & c;
        let neg = active & !c;
        (pos, neg)
    }

    #[inline(always)]
    pub fn next_f32(&mut self) -> f32 {
        // 24 bits of precision in [0, 1)
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}
