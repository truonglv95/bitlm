//! Sparse-to-Logit Readout Bank (BitLM v5.1 — Hybrid Wide 60-Slot + Compact 12-Slot Edition).
//!
//! Solves the BPE-4K long-tail distribution bottleneck while preserving strict 64-byte
//! CPU cache-line alignment and zero-multiply integer arithmetic:
//!
//! - **Wide Tables (60 `(u16, i16)` slots = exact 256 bytes = 4 cache lines):**
//!   - Table 0: Exact direct-mapped 1-token bigram table (`vocab_size` buckets, 0 collisions!)
//!   - Table 1: 4-way set-associative 2-token context
//!   - Table 2: 4-way set-associative 3-token context
//!   - Table 7: 4-way set-associative Neural Delta-Rule Matrix State `S_t` + Layer LSH context
//! - **Compact Tables (12 `(u16, i16)` slots = exact 64 bytes = 1 cache line):**
//!   - Tables 3, 4, 5: 4-token, 5-token, 6-token sharp phrase contexts
//!   - Table 6: Long-range skip-token `(t-1, t-3, t-5)` grammatical context
//! - **6-Tier AdaGrad Shift Annealing** (`hits`: `16 -> 128 -> 1K -> 8K -> 64K`) + **Signed-Weight
//!   Slot Recycling** (negative/unused slots are recycled first so valid long-tail words always fit).

use std::io::{self, Read, Write};
use std::sync::Mutex;

pub const COMPACT_SLOTS: usize = 12;
pub const WIDE_SLOTS: usize = 60;

/// Compact bucket: exactly 64 bytes = 1 CPU Cache Line!
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct CompactBucket {
    pub tag: u32,                      // 4 bytes
    pub hits: u32,                     // 4 bytes
    pub tokens: [u16; COMPACT_SLOTS],  // 24 bytes
    pub weights: [i16; COMPACT_SLOTS], // 24 bytes
    pub used: u16,                     // 2 bytes
    pub _pad: [u8; 6],                 // 6 bytes -> TOTAL = 64 bytes
}

impl Default for CompactBucket {
    fn default() -> Self {
        Self {
            tag: 0,
            hits: 0,
            tokens: [0; COMPACT_SLOTS],
            weights: [0; COMPACT_SLOTS],
            used: 0,
            _pad: [0; 6],
        }
    }
}

/// Wide bucket: exactly 256 bytes = 4 CPU Cache Lines (holds 60 candidate BPE tokens)!
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct WideBucket {
    pub tag: u32,                   // 4 bytes
    pub hits: u32,                  // 4 bytes
    pub tokens: [u16; WIDE_SLOTS],  // 120 bytes
    pub weights: [i16; WIDE_SLOTS], // 120 bytes
    pub used: u16,                  // 2 bytes
    pub _pad: [u8; 6],              // 6 bytes -> TOTAL = 256 bytes
}

impl Default for WideBucket {
    fn default() -> Self {
        Self {
            tag: 0,
            hits: 0,
            tokens: [0; WIDE_SLOTS],
            weights: [0; WIDE_SLOTS],
            used: 0,
            _pad: [0; 6],
        }
    }
}

const _: () = assert!(std::mem::size_of::<CompactBucket>() == 64);
const _: () = assert!(std::mem::size_of::<WideBucket>() == 256);

const RING_LEN: usize = 32;
const RING_MASK: usize = RING_LEN - 1;
const NUM_STRIPES: usize = 64;
const HEAVY_HITTER_PROTECT: u32 = 32;
const WEIGHT_CLAMP: i32 = 2560;

pub const NUM_READOUT_TABLES: usize = 8;

/// Base bucket counts at `readout_scale_exp = 0`:
/// - Wide tables (0, 1, 2, 7): 0 is direct-mapped `vocab_size`, others are 4-way sets
/// - Compact tables (3, 4, 5, 6): 4-way sets
pub const DEFAULT_TABLE_SIZES: [usize; NUM_READOUT_TABLES] = [
    4_096,  // Table 0 (Wide 60, direct-mapped to vocab_size.next_power_of_two())
    16_384, // Table 1 (Wide 60, 2-token)
    16_384, // Table 2 (Wide 60, 3-token)
    32_768, // Table 3 (Compact 12, 4-token)
    32_768, // Table 4 (Compact 12, 5-token)
    32_768, // Table 5 (Compact 12, 6-token)
    16_384, // Table 6 (Compact 12, skip-token)
    8_192,  // Table 7 (Wide 60, neural S_t + LSH)
];

const IS_WIDE_TABLE: [bool; NUM_READOUT_TABLES] = [
    true,  // 0: 1-token
    true,  // 1: 2-token
    true,  // 2: 3-token
    false, // 3: 4-token
    false, // 4: 5-token
    false, // 5: 6-token
    false, // 6: skip-token
    true,  // 7: neural S_t + LSH
];

/// Calibrated logit scales per table (prevents multi-table overconfidence while rewarding deep matches).
const TABLE_SCALES: [f32; NUM_READOUT_TABLES] = [
    1.0 / 320.0, // 1-token
    1.0 / 280.0, // 2-token
    1.0 / 256.0, // 3-token
    1.0 / 240.0, // 4-token
    1.0 / 224.0, // 5-token
    1.0 / 208.0, // 6-token
    1.0 / 260.0, // skip-token
    1.0 / 256.0, // neural S_t + LSH
];

#[inline(always)]
fn adagrad_step_scale(hits: u32) -> f32 {
    let shift: u32 = if hits < 16 {
        0 // 128
    } else if hits < 128 {
        1 // 64
    } else if hits < 1024 {
        2 // 32
    } else if hits < 8192 {
        3 // 16
    } else if hits < 65_536 {
        4 // 8
    } else {
        5 // 4
    };
    (128 >> shift) as f32
}

/// Shared inline update logic for both `CompactBucket` (12 slots) and `WideBucket` (60 slots).
#[inline(always)]
fn update_slots<const N: usize>(
    hits: &mut u32,
    used: &mut u16,
    tokens: &mut [u16; N],
    weights: &mut [i16; N],
    fused_probs: &[f32],
    target_token: u16,
    pos_err: f32,
) {
    *hits = hits.saturating_add(1);
    let base_step = adagrad_step_scale(*hits);
    let pos_delta = ((pos_err * base_step).round() as i32).max(1);

    let u = (*used as usize).min(N);
    let mut found_target = false;
    // Signed-weight recycling: evict the lowest signed weight (negative/stale slots first!)
    let mut weakest_idx = 0usize;
    let mut weakest_w = i32::MAX;

    for s in 0..u {
        let tok = tokens[s];
        let cur_w = weights[s] as i32;
        // Pure exact cross-entropy MLE update (no blind per-visit decay!):
        // Rare valid continuations with small `pb` are preserved instead of being
        // exponentially eroded by high-frequency visits to the same bucket.
        let new_w = if tok == target_token {
            found_target = true;
            (cur_w + pos_delta).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP)
        } else {
            let pb = fused_probs[tok as usize];
            let neg_delta = (pb * base_step).round() as i32;
            (cur_w - neg_delta).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP)
        };
        weights[s] = new_w as i16;
        if new_w < weakest_w {
            weakest_w = new_w;
            weakest_idx = s;
        }
    }

    if !found_target {
        if u < N {
            tokens[u] = target_token;
            weights[u] = pos_delta.min(WEIGHT_CLAMP) as i16;
            *used = (u + 1) as u16;
        } else if weakest_w <= 0 || weakest_w < pos_delta * 2 {
            tokens[weakest_idx] = target_token;
            weights[weakest_idx] = pos_delta.min(WEIGHT_CLAMP) as i16;
        }
    }
}

/// Per-thread rolling token context (< 256 bytes/thread, completely lock-free).
#[derive(Clone, Debug)]
pub struct ReadoutThreadState {
    ring: [u16; RING_LEN],
    ring_pos: usize,
    tokens_seen: usize,
    last_hashes: [u64; NUM_READOUT_TABLES],
    last_valid: [bool; NUM_READOUT_TABLES],
    last_token: u16,
}

impl Default for ReadoutThreadState {
    fn default() -> Self {
        Self::new()
    }
}

impl ReadoutThreadState {
    pub fn new() -> Self {
        Self {
            ring: [0u16; RING_LEN],
            ring_pos: 0,
            tokens_seen: 0,
            last_hashes: [0u64; NUM_READOUT_TABLES],
            last_valid: [false; NUM_READOUT_TABLES],
            last_token: 0,
        }
    }

    pub fn reset(&mut self) {
        self.ring = [0u16; RING_LEN];
        self.ring_pos = 0;
        self.tokens_seen = 0;
        self.last_valid = [false; NUM_READOUT_TABLES];
        self.last_token = 0;
    }

    #[inline(always)]
    fn mix64(mut h: u64, x: u64) -> u64 {
        h ^= x;
        h ^= h << 13;
        h ^= h >> 7;
        h ^= h << 17;
        h
    }

    #[inline(always)]
    fn token_at(&self, back: usize) -> u64 {
        let idx = self.ring_pos.wrapping_sub(1 + back) & RING_MASK;
        self.ring[idx] as u64
    }

    #[inline(always)]
    fn hash_last_n(&self, n: usize, salt: u64) -> u64 {
        let mut h = 0xCBF2_9CE4_8422_2325u64 ^ salt;
        for i in 0..n {
            h = Self::mix64(h, self.token_at(i).wrapping_add(1));
        }
        h
    }

    #[inline]
    fn push_and_hash(&mut self, input_token: u16, neural_state_hash: u64) {
        self.last_token = input_token;
        self.ring[self.ring_pos] = input_token;
        self.ring_pos = (self.ring_pos + 1) & RING_MASK;
        self.tokens_seen = self.tokens_seen.saturating_add(1);

        self.last_valid = [false; NUM_READOUT_TABLES];

        // Tables 0..5: 1, 2, 3, 4, 5, 6-token exact contexts
        const LENS: [usize; 6] = [1, 2, 3, 4, 5, 6];
        for (k, &len) in LENS.iter().enumerate() {
            if self.tokens_seen >= len {
                self.last_valid[k] = true;
                self.last_hashes[k] = self.hash_last_n(len, (k as u64 + 1) << 40);
            }
        }

        // Table 6: Long-range skip-token context `(t-1, t-3, t-5, t-6)`
        if self.tokens_seen >= 6 {
            let mut h = 0x6000_CBF2_9CE4_8422u64;
            h = Self::mix64(h, self.token_at(0).wrapping_add(1));
            h = Self::mix64(h, self.token_at(2).wrapping_add(1));
            h = Self::mix64(h, self.token_at(4).wrapping_add(1));
            h = Self::mix64(h, self.token_at(5).wrapping_add(1));
            self.last_valid[6] = true;
            self.last_hashes[6] = h;
        }

        // Table 7: Delta-Rule Matrix State `S_t` + Layer LSH (coarse 10-bit) + last 2 tokens
        if self.tokens_seen >= 2 {
            let coarse_neural = neural_state_hash & 0x03FF;
            let mut h = self.hash_last_n(2, 0x7000_0000_0000_0000);
            h = Self::mix64(h, coarse_neural);
            self.last_valid[7] = true;
            self.last_hashes[7] = h;
        }
    }
}

#[derive(Debug)]
struct StripedWideTable {
    total_buckets: usize,
    direct_mapped: bool,
    stripe_mask: usize,
    sets_per_stripe: usize,
    stripes: Vec<Mutex<Vec<WideBucket>>>,
}

impl StripedWideTable {
    fn new(total_buckets: usize, direct_mapped: bool) -> Self {
        assert!(total_buckets >= 256 && total_buckets.is_power_of_two());
        let num_sets = total_buckets / 4;
        let num_stripes = NUM_STRIPES.min(num_sets);
        let sets_per_stripe = num_sets / num_stripes;
        let buckets_per_stripe = sets_per_stripe * 4;

        let mut stripes = Vec::with_capacity(num_stripes);
        for _ in 0..num_stripes {
            stripes.push(Mutex::new(vec![WideBucket::default(); buckets_per_stripe]));
        }

        Self {
            total_buckets,
            direct_mapped,
            stripe_mask: num_stripes - 1,
            sets_per_stripe,
            stripes,
        }
    }

    #[inline(always)]
    fn locate_4way(&self, hash: u64) -> (usize, usize, u32) {
        let raw_tag = (hash >> 32) as u32;
        let tag = if raw_tag == 0 { 1 } else { raw_tag };
        let set_global = (hash as usize) & ((self.total_buckets >> 2) - 1);
        let stripe_id = set_global & self.stripe_mask;
        let local_set = (set_global >> self.stripe_mask.count_ones()) & (self.sets_per_stripe - 1);
        (stripe_id, local_set * 4, tag)
    }

    #[inline(always)]
    fn locate_direct(&self, token_id: usize) -> (usize, usize, u32) {
        let idx = token_id & (self.total_buckets - 1);
        let set_global = idx >> 2;
        let stripe_id = set_global & self.stripe_mask;
        let local_set = (set_global >> self.stripe_mask.count_ones()) & (self.sets_per_stripe - 1);
        (stripe_id, local_set * 4 + (idx & 3), (token_id as u32) + 1)
    }

    #[inline]
    fn probe_add(&self, token_id: usize, hash: u64, scale: f32, logits: &mut [f32]) {
        let vlen = logits.len();
        if self.direct_mapped {
            let (stripe_id, local_idx, tag) = self.locate_direct(token_id);
            let guard = self.stripes[stripe_id].lock().unwrap();
            let bucket = &guard[local_idx];
            if bucket.tag == tag {
                let used = (bucket.used as usize).min(WIDE_SLOTS);
                for s in 0..used {
                    let tid = bucket.tokens[s] as usize;
                    if tid < vlen {
                        logits[tid] += (bucket.weights[s] as f32) * scale;
                    }
                }
            }
            return;
        }

        let (stripe_id, set_base, tag) = self.locate_4way(hash);
        let guard = self.stripes[stripe_id].lock().unwrap();
        for bucket in &guard[set_base..set_base + 4] {
            if bucket.tag == tag {
                let used = (bucket.used as usize).min(WIDE_SLOTS);
                for s in 0..used {
                    let tid = bucket.tokens[s] as usize;
                    if tid < vlen {
                        logits[tid] += (bucket.weights[s] as f32) * scale;
                    }
                }
                return;
            }
        }
    }

    #[inline]
    fn update_bucket(
        &self,
        token_id: usize,
        hash: u64,
        fused_probs: &[f32],
        target_token: u16,
        pos_err: f32,
    ) {
        if self.direct_mapped {
            let (stripe_id, local_idx, tag) = self.locate_direct(token_id);
            let mut guard = self.stripes[stripe_id].lock().unwrap();
            let bucket = &mut guard[local_idx];
            if bucket.tag != tag {
                *bucket = WideBucket::default();
                bucket.tag = tag;
            }
            update_slots(
                &mut bucket.hits,
                &mut bucket.used,
                &mut bucket.tokens,
                &mut bucket.weights,
                fused_probs,
                target_token,
                pos_err,
            );
            return;
        }

        let (stripe_id, set_base, tag) = self.locate_4way(hash);
        let mut guard = self.stripes[stripe_id].lock().unwrap();

        let mut hit_pos: Option<usize> = None;
        let mut victim_pos = set_base;
        let mut victim_hits = u32::MAX;

        for w in 0..4 {
            let idx = set_base + w;
            let bk = &guard[idx];
            if bk.tag == tag {
                hit_pos = Some(idx);
                break;
            }
            if bk.tag == 0 {
                victim_pos = idx;
                victim_hits = 0;
            } else if bk.hits < victim_hits {
                victim_hits = bk.hits;
                victim_pos = idx;
            }
        }

        let bucket = if let Some(hp) = hit_pos {
            &mut guard[hp]
        } else {
            if victim_hits >= HEAVY_HITTER_PROTECT && pos_err < 0.85 {
                return;
            }
            if victim_hits > 6 && pos_err < 0.50 {
                return;
            }
            &mut guard[victim_pos]
        };

        if bucket.tag != tag {
            *bucket = WideBucket::default();
            bucket.tag = tag;
        }

        update_slots(
            &mut bucket.hits,
            &mut bucket.used,
            &mut bucket.tokens,
            &mut bucket.weights,
            fused_probs,
            target_token,
            pos_err,
        );
    }
}

#[derive(Debug)]
struct StripedCompactTable {
    total_buckets: usize,
    stripe_mask: usize,
    sets_per_stripe: usize,
    stripes: Vec<Mutex<Vec<CompactBucket>>>,
}

impl StripedCompactTable {
    fn new(total_buckets: usize) -> Self {
        assert!(total_buckets >= 256 && total_buckets.is_power_of_two());
        let num_sets = total_buckets / 4;
        let num_stripes = NUM_STRIPES.min(num_sets);
        let sets_per_stripe = num_sets / num_stripes;
        let buckets_per_stripe = sets_per_stripe * 4;

        let mut stripes = Vec::with_capacity(num_stripes);
        for _ in 0..num_stripes {
            stripes.push(Mutex::new(vec![CompactBucket::default(); buckets_per_stripe]));
        }

        Self {
            total_buckets,
            stripe_mask: num_stripes - 1,
            sets_per_stripe,
            stripes,
        }
    }

    #[inline(always)]
    fn locate(&self, hash: u64) -> (usize, usize, u32) {
        let raw_tag = (hash >> 32) as u32;
        let tag = if raw_tag == 0 { 1 } else { raw_tag };
        let set_global = (hash as usize) & ((self.total_buckets >> 2) - 1);
        let stripe_id = set_global & self.stripe_mask;
        let local_set = (set_global >> self.stripe_mask.count_ones()) & (self.sets_per_stripe - 1);
        (stripe_id, local_set * 4, tag)
    }

    #[inline]
    fn probe_add(&self, hash: u64, scale: f32, logits: &mut [f32]) {
        let (stripe_id, set_base, tag) = self.locate(hash);
        let guard = self.stripes[stripe_id].lock().unwrap();
        let vlen = logits.len();
        for bucket in &guard[set_base..set_base + 4] {
            if bucket.tag == tag {
                let used = (bucket.used as usize).min(COMPACT_SLOTS);
                for s in 0..used {
                    let tid = bucket.tokens[s] as usize;
                    if tid < vlen {
                        logits[tid] += (bucket.weights[s] as f32) * scale;
                    }
                }
                return;
            }
        }
    }

    #[inline]
    fn update_bucket(&self, hash: u64, fused_probs: &[f32], target_token: u16, pos_err: f32) {
        let (stripe_id, set_base, tag) = self.locate(hash);
        let mut guard = self.stripes[stripe_id].lock().unwrap();

        let mut hit_pos: Option<usize> = None;
        let mut victim_pos = set_base;
        let mut victim_hits = u32::MAX;

        for w in 0..4 {
            let idx = set_base + w;
            let bk = &guard[idx];
            if bk.tag == tag {
                hit_pos = Some(idx);
                break;
            }
            if bk.tag == 0 {
                victim_pos = idx;
                victim_hits = 0;
            } else if bk.hits < victim_hits {
                victim_hits = bk.hits;
                victim_pos = idx;
            }
        }

        let bucket = if let Some(hp) = hit_pos {
            &mut guard[hp]
        } else {
            if victim_hits >= HEAVY_HITTER_PROTECT && pos_err < 0.85 {
                return;
            }
            if victim_hits > 6 && pos_err < 0.50 {
                return;
            }
            &mut guard[victim_pos]
        };

        if bucket.tag != tag {
            *bucket = CompactBucket::default();
            bucket.tag = tag;
        }

        update_slots(
            &mut bucket.hits,
            &mut bucket.used,
            &mut bucket.tokens,
            &mut bucket.weights,
            fused_probs,
            target_token,
            pos_err,
        );
    }
}

#[derive(Debug)]
enum ReadoutTable {
    Wide(StripedWideTable),
    Compact(StripedCompactTable),
}

#[derive(Debug)]
pub struct SparseLogitBank {
    tables: Vec<ReadoutTable>,
}

impl SparseLogitBank {
    pub fn new(scale_exp: i8, vocab_size: usize) -> Self {
        let mut tables = Vec::with_capacity(NUM_READOUT_TABLES);
        let v_pow2 = vocab_size.next_power_of_two().max(256);

        for t in 0..NUM_READOUT_TABLES {
            if t == 0 {
                // Table 0: Exact direct-mapped 1-token Wide table (0 hash collisions!)
                tables.push(ReadoutTable::Wide(StripedWideTable::new(v_pow2, true)));
                continue;
            }

            let base_sz = DEFAULT_TABLE_SIZES[t];
            let actual = if scale_exp >= 0 {
                base_sz << (scale_exp.min(5) as u32)
            } else {
                (base_sz >> ((-scale_exp) as u32)).max(256)
            };

            if IS_WIDE_TABLE[t] {
                tables.push(ReadoutTable::Wide(StripedWideTable::new(actual, false)));
            } else {
                tables.push(ReadoutTable::Compact(StripedCompactTable::new(actual)));
            }
        }

        Self { tables }
    }

    #[inline]
    pub fn forward_add(
        &self,
        thread_state: &mut ReadoutThreadState,
        input_token: u16,
        neural_state_hash: u64,
        logits: &mut [f32],
    ) {
        thread_state.push_and_hash(input_token, neural_state_hash);
        let tid = input_token as usize;
        for t in 0..NUM_READOUT_TABLES {
            if !thread_state.last_valid[t] {
                continue;
            }
            let scale = TABLE_SCALES[t];
            match &self.tables[t] {
                ReadoutTable::Wide(wt) => wt.probe_add(tid, thread_state.last_hashes[t], scale, logits),
                ReadoutTable::Compact(ct) => ct.probe_add(thread_state.last_hashes[t], scale, logits),
            }
        }
    }

    #[inline]
    pub fn update_local(
        &self,
        thread_state: &ReadoutThreadState,
        fused_probs: &[f32],
        target_token: u16,
    ) {
        let p_t = fused_probs[target_token as usize];
        if p_t > 0.97 {
            return;
        }
        let pos_err = 1.0 - p_t;
        let tid = thread_state.last_token as usize;

        for t in 0..NUM_READOUT_TABLES {
            if !thread_state.last_valid[t] {
                continue;
            }
            match &self.tables[t] {
                ReadoutTable::Wide(wt) => {
                    wt.update_bucket(tid, thread_state.last_hashes[t], fused_probs, target_token, pos_err)
                }
                ReadoutTable::Compact(ct) => {
                    ct.update_bucket(thread_state.last_hashes[t], fused_probs, target_token, pos_err)
                }
            }
        }
    }

    pub fn param_count(&self) -> usize {
        self.tables
            .iter()
            .map(|t| match t {
                ReadoutTable::Wide(wt) => wt.total_buckets * WIDE_SLOTS,
                ReadoutTable::Compact(ct) => ct.total_buckets * COMPACT_SLOTS,
            })
            .sum()
    }

    pub fn memory_bytes(&self) -> usize {
        self.tables
            .iter()
            .map(|t| match t {
                ReadoutTable::Wide(wt) => wt.total_buckets * std::mem::size_of::<WideBucket>(),
                ReadoutTable::Compact(ct) => ct.total_buckets * std::mem::size_of::<CompactBucket>(),
            })
            .sum()
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(&(self.tables.len() as u32).to_le_bytes())?;
        for table in &self.tables {
            match table {
                ReadoutTable::Wide(wt) => {
                    let kind: u32 = if wt.direct_mapped { 2 } else { 1 };
                    w.write_all(&kind.to_le_bytes())?;
                    w.write_all(&(wt.total_buckets as u32).to_le_bytes())?;
                    for stripe in &wt.stripes {
                        let guard = stripe.lock().unwrap();
                        for b in guard.iter() {
                            w.write_all(&b.tag.to_le_bytes())?;
                            w.write_all(&b.hits.to_le_bytes())?;
                            for &tk in &b.tokens {
                                w.write_all(&tk.to_le_bytes())?;
                            }
                            for &wgt in &b.weights {
                                w.write_all(&wgt.to_le_bytes())?;
                            }
                            w.write_all(&b.used.to_le_bytes())?;
                        }
                    }
                }
                ReadoutTable::Compact(ct) => {
                    w.write_all(&0u32.to_le_bytes())?;
                    w.write_all(&(ct.total_buckets as u32).to_le_bytes())?;
                    for stripe in &ct.stripes {
                        let guard = stripe.lock().unwrap();
                        for b in guard.iter() {
                            w.write_all(&b.tag.to_le_bytes())?;
                            w.write_all(&b.hits.to_le_bytes())?;
                            for &tk in &b.tokens {
                                w.write_all(&tk.to_le_bytes())?;
                            }
                            for &wgt in &b.weights {
                                w.write_all(&wgt.to_le_bytes())?;
                            }
                            w.write_all(&b.used.to_le_bytes())?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub fn read_from<R: Read>(r: &mut R) -> io::Result<Self> {
        let mut u32_buf = [0u8; 4];
        let mut u16_buf = [0u8; 2];
        r.read_exact(&mut u32_buf)?;
        let num_tables = u32::from_le_bytes(u32_buf) as usize;
        if num_tables != NUM_READOUT_TABLES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Expected {NUM_READOUT_TABLES} readout tables, got {num_tables}"),
            ));
        }

        let mut tables = Vec::with_capacity(num_tables);
        for _ in 0..num_tables {
            r.read_exact(&mut u32_buf)?;
            let kind = u32::from_le_bytes(u32_buf);
            r.read_exact(&mut u32_buf)?;
            let total_buckets = u32::from_le_bytes(u32_buf) as usize;

            if kind == 1 || kind == 2 {
                let wt = StripedWideTable::new(total_buckets, kind == 2);
                for stripe in &wt.stripes {
                    let mut guard = stripe.lock().unwrap();
                    for b in guard.iter_mut() {
                        r.read_exact(&mut u32_buf)?;
                        b.tag = u32::from_le_bytes(u32_buf);
                        r.read_exact(&mut u32_buf)?;
                        b.hits = u32::from_le_bytes(u32_buf);
                        for tk in &mut b.tokens {
                            r.read_exact(&mut u16_buf)?;
                            *tk = u16::from_le_bytes(u16_buf);
                        }
                        for wgt in &mut b.weights {
                            r.read_exact(&mut u16_buf)?;
                            *wgt = i16::from_le_bytes(u16_buf);
                        }
                        r.read_exact(&mut u16_buf)?;
                        b.used = u16::from_le_bytes(u16_buf);
                    }
                }
                tables.push(ReadoutTable::Wide(wt));
            } else {
                let ct = StripedCompactTable::new(total_buckets);
                for stripe in &ct.stripes {
                    let mut guard = stripe.lock().unwrap();
                    for b in guard.iter_mut() {
                        r.read_exact(&mut u32_buf)?;
                        b.tag = u32::from_le_bytes(u32_buf);
                        r.read_exact(&mut u32_buf)?;
                        b.hits = u32::from_le_bytes(u32_buf);
                        for tk in &mut b.tokens {
                            r.read_exact(&mut u16_buf)?;
                            *tk = u16::from_le_bytes(u16_buf);
                        }
                        for wgt in &mut b.weights {
                            r.read_exact(&mut u16_buf)?;
                            *wgt = i16::from_le_bytes(u16_buf);
                        }
                        r.read_exact(&mut u16_buf)?;
                        b.used = u16::from_le_bytes(u16_buf);
                    }
                }
                tables.push(ReadoutTable::Compact(ct));
            }
        }

        Ok(Self { tables })
    }
}
