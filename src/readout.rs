//! Sparse-to-Logit Readout Bank (BitLM v4 — 4-Way Set-Associative, Heavy-Hitter Protected,
//! Single-Copy Multi-Core Shared Memory).
//!
//! Scaling upgrades over v3:
//! 1. **4-Way Set-Associative Cache-Line Probing**: Every hash set occupies 4 contiguous
//!    64-byte cache lines (`idx & !3 .. +4`), slashing hash collisions on 100M+ byte streams.
//! 2. **Heavy-Hitter Protection**: Established high-frequency patterns (`hits >= 32`) are
//!    protected from eviction by rare noise, preventing catastrophic forgetting over billion-token runs.
//! 3. **Signed Capacity Scaling (`readout_scale_exp: i8`)**: Scale smoothly from compact (`-4`)
//!    to `9.27 MB` (`0`), `18.5 MB` (`+1`), `37.1 MB` (`+2`), `74.1 MB` (`+3`), or larger!
//! 4. **Zero-Clone Striped Concurrency**: Separates per-thread rolling state (`ReadoutThreadState`,
//!    < 200 bytes) from the single shared weight bank (`64` `Mutex` stripes per table => < 0.2%
//!    overhead, 100% Safe Rust, 0 model clones across 8–64 CPU cores).

use std::io::{self, Read, Write};
use std::sync::Mutex;

/// Exactly 64 bytes = 1 CPU Cache Line!
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct SparseLogitBucket {
    pub tag: u32,
    pub hits: u32,
    pub bytes: [u8; 16],
    pub weights: [i16; 16],
    pub used: u16,
    pub _pad: [u8; 6],
}

impl Default for SparseLogitBucket {
    fn default() -> Self {
        Self {
            tag: 0,
            hits: 0,
            bytes: [0; 16],
            weights: [0; 16],
            used: 0,
            _pad: [0; 6],
        }
    }
}

const _: () = assert!(std::mem::size_of::<SparseLogitBucket>() == 64);

const RING_LEN: usize = 32;
const RING_MASK: usize = RING_LEN - 1;
const NUM_STRIPES: usize = 64;
const HEAVY_HITTER_PROTECT: u32 = 32;
const WEIGHT_CLAMP: i32 = 2048;

pub const NUM_READOUT_TABLES: usize = 8;

/// Base bucket counts (`readout_scale_exp = 0` => 151,808 buckets = 9.27 MB).
pub const DEFAULT_TABLE_SIZES: [usize; NUM_READOUT_TABLES] = [
    256,
    4_096,
    16_384,
    32_768,
    32_768,
    32_768,
    16_384,
    16_384,
];

const TABLE_SCALES: [f32; NUM_READOUT_TABLES] = [
    1.0 / 384.0,
    1.0 / 320.0,
    1.0 / 256.0,
    1.0 / 224.0,
    1.0 / 192.0,
    1.0 / 176.0,
    1.0 / 256.0,
    1.0 / 256.0,
];

/// Per-thread rolling byte/word context (< 200 bytes/thread, completely lock-free).
#[derive(Clone, Debug)]
pub struct ReadoutThreadState {
    ring: [u8; RING_LEN],
    ring_pos: usize,
    bytes_seen: usize,
    word_initials: [u8; 4],
    prev_was_sep: bool,
    last_hashes: [u64; NUM_READOUT_TABLES],
    last_valid: [bool; NUM_READOUT_TABLES],
    last_byte: u8,
}

impl Default for ReadoutThreadState {
    fn default() -> Self {
        Self::new()
    }
}

impl ReadoutThreadState {
    pub fn new() -> Self {
        Self {
            ring: [0u8; RING_LEN],
            ring_pos: 0,
            bytes_seen: 0,
            word_initials: [0u8; 4],
            prev_was_sep: true,
            last_hashes: [0u64; NUM_READOUT_TABLES],
            last_valid: [false; NUM_READOUT_TABLES],
            last_byte: 0,
        }
    }

    pub fn reset(&mut self) {
        self.ring = [0u8; RING_LEN];
        self.ring_pos = 0;
        self.bytes_seen = 0;
        self.word_initials = [0u8; 4];
        self.prev_was_sep = true;
        self.last_valid = [false; NUM_READOUT_TABLES];
        self.last_byte = 0;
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
    fn hash_last_n(&self, n: usize, salt: u64) -> u64 {
        let mut h = 0xCBF2_9CE4_8422_2325u64 ^ salt;
        for i in 0..n {
            let idx = (self.ring_pos.wrapping_sub(1 + i)) & RING_MASK;
            h = Self::mix64(h, self.ring[idx] as u64);
        }
        h
    }

    #[inline]
    fn push_and_hash(&mut self, input_byte: u8, neural_state_hash: u64) {
        self.last_byte = input_byte;
        self.ring[self.ring_pos] = input_byte;
        self.ring_pos = (self.ring_pos + 1) & RING_MASK;
        self.bytes_seen = self.bytes_seen.saturating_add(1);

        let is_sep = matches!(
            input_byte,
            b' ' | b'\n' | b'\r' | b'\t' | b'.' | b',' | b'!' | b'?' | b'"' | b':'
        );
        if !is_sep && self.prev_was_sep {
            self.word_initials[3] = self.word_initials[2];
            self.word_initials[2] = self.word_initials[1];
            self.word_initials[1] = self.word_initials[0];
            self.word_initials[0] = input_byte;
        }
        self.prev_was_sep = is_sep;

        self.last_valid = [false; NUM_READOUT_TABLES];

        // Table 0: exact 1-byte
        self.last_valid[0] = true;
        self.last_hashes[0] = (input_byte as u64) | ((input_byte as u64 + 1) << 32);

        // Tables 1..5: 2, 3, 4, 6, 8-byte exact contexts
        const LENS: [usize; 5] = [2, 3, 4, 6, 8];
        for (k, &len) in LENS.iter().enumerate() {
            if self.bytes_seen >= len {
                self.last_valid[k + 1] = true;
                self.last_hashes[k + 1] = self.hash_last_n(len, (k as u64 + 1) << 40);
            }
        }

        // Table 6: skip-word grammatical context
        if self.bytes_seen >= 4 {
            let mut h = self.hash_last_n(2, 0x6000_0000_0000_0000);
            h = Self::mix64(h, self.word_initials[0] as u64);
            h = Self::mix64(h, self.word_initials[1] as u64);
            h = Self::mix64(h, self.word_initials[2] as u64);
            self.last_valid[6] = true;
            self.last_hashes[6] = h;
        }

        // Table 7: Neural Matrix State `S_t` + Layer LSH + recent 2 bytes
        if self.bytes_seen >= 2 {
            let coarse_neural = neural_state_hash & 0x0FFF;
            let mut h = self.hash_last_n(2, 0x7000_0000_0000_0000);
            h = Self::mix64(h, coarse_neural);
            self.last_valid[7] = true;
            self.last_hashes[7] = h;
        }
    }
}

/// Striped table keeping each 4-way associative set strictly within a single stripe mutex.
#[derive(Debug)]
struct StripedTable {
    total_buckets: usize,
    stripe_mask: usize,
    sets_per_stripe: usize,
    stripes: Vec<Mutex<Vec<SparseLogitBucket>>>,
}

impl StripedTable {
    fn new(total_buckets: usize) -> Self {
        assert!(total_buckets >= 256 && total_buckets.is_power_of_two());
        let num_sets = total_buckets / 4; // 4-way associative sets
        let num_stripes = NUM_STRIPES.min(num_sets);
        let sets_per_stripe = num_sets / num_stripes;
        let buckets_per_stripe = sets_per_stripe * 4;

        let mut stripes = Vec::with_capacity(num_stripes);
        for _ in 0..num_stripes {
            stripes.push(Mutex::new(vec![SparseLogitBucket::default(); buckets_per_stripe]));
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

    /// Probes 4-way set for `tag` and adds sparse logits directly into `logits[0..256]`.
    #[inline]
    fn probe_add(&self, exact_byte: Option<usize>, hash: u64, scale: f32, logits: &mut [f32; 256]) {
        if let Some(b) = exact_byte {
            // Table 0: 256 exact direct-mapped entries
            let stripe_id = (b >> 2) & self.stripe_mask;
            let local_idx = ((b >> 2) >> self.stripe_mask.count_ones()) * 4 + (b & 3);
            let tag = (b as u32) + 1;
            let guard = self.stripes[stripe_id].lock().unwrap();
            let bucket = &guard[local_idx];
            if bucket.tag == tag {
                let used = (bucket.used as usize).min(16);
                for s in 0..used {
                    logits[bucket.bytes[s] as usize] += (bucket.weights[s] as f32) * scale;
                }
            }
            return;
        }

        let (stripe_id, set_base, tag) = self.locate(hash);
        let guard = self.stripes[stripe_id].lock().unwrap();
        let set = &guard[set_base..set_base + 4];
        for bucket in set {
            if bucket.tag == tag {
                let used = (bucket.used as usize).min(16);
                for s in 0..used {
                    logits[bucket.bytes[s] as usize] += (bucket.weights[s] as f32) * scale;
                }
                return;
            }
        }
    }

    /// Updates a 4-way set with Heavy-Hitter protection and per-bucket shift annealing.
    #[inline]
    fn update_bucket(
        &self,
        exact_byte: Option<usize>,
        hash: u64,
        fused_probs: &[f32; 256],
        target_byte: u8,
        pos_err: f32,
    ) {
        let (stripe_id, chosen_idx, tag, is_exact) = if let Some(b) = exact_byte {
            let sid = (b >> 2) & self.stripe_mask;
            let lidx = ((b >> 2) >> self.stripe_mask.count_ones()) * 4 + (b & 3);
            (sid, lidx, (b as u32) + 1, true)
        } else {
            let (sid, set_base, tg) = self.locate(hash);
            (sid, set_base, tg, false)
        };

        let mut guard = self.stripes[stripe_id].lock().unwrap();
        let bucket = if is_exact {
            &mut guard[chosen_idx]
        } else {
            // Search all 4 ways for existing `tag`; track empty or lowest-hits victim
            let mut hit_pos: Option<usize> = None;
            let mut victim_pos = chosen_idx;
            let mut victim_hits = u32::MAX;

            for w in 0..4 {
                let idx = chosen_idx + w;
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

            if let Some(hp) = hit_pos {
                &mut guard[hp]
            } else {
                // Heavy-Hitter Protection: never evict an established frequent bucket for weak error!
                if victim_hits >= HEAVY_HITTER_PROTECT && pos_err < 0.85 {
                    return;
                }
                if victim_hits > 6 && pos_err < 0.50 {
                    return;
                }
                &mut guard[victim_pos]
            }
        };

        if bucket.tag != tag {
            *bucket = SparseLogitBucket::default();
            bucket.tag = tag;
        }

        bucket.hits = bucket.hits.saturating_add(1);

        // Per-bucket multiplication-free annealing via bit-shift on visit count
        let lr_shift: u32 = if bucket.hits < 16 {
            0
        } else if bucket.hits < 128 {
            1
        } else if bucket.hits < 1024 {
            2
        } else {
            3
        };

        let base_step = (96 >> lr_shift) as f32;
        let pos_delta = ((pos_err * base_step).round() as i32).max(1);

        let used = (bucket.used as usize).min(16);
        let mut found_target = false;
        let mut weakest_idx = 0usize;
        let mut weakest_abs = i32::MAX;

        for s in 0..used {
            let b = bucket.bytes[s];
            let cur_w = bucket.weights[s] as i32;
            let new_w = if b == target_byte {
                found_target = true;
                (cur_w + pos_delta).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP)
            } else {
                let pb = fused_probs[b as usize];
                let neg_delta = (pb * base_step).round() as i32;
                let decayed = cur_w - (cur_w >> 10);
                (decayed - neg_delta).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP)
            };
            bucket.weights[s] = new_w as i16;
            let aw = new_w.abs();
            if aw < weakest_abs {
                weakest_abs = aw;
                weakest_idx = s;
            }
        }

        if !found_target {
            if used < 16 {
                bucket.bytes[used] = target_byte;
                bucket.weights[used] = pos_delta.min(WEIGHT_CLAMP) as i16;
                bucket.used = (used + 1) as u16;
            } else if weakest_abs < pos_delta * 2 {
                bucket.bytes[weakest_idx] = target_byte;
                bucket.weights[weakest_idx] = pos_delta.min(WEIGHT_CLAMP) as i16;
            }
        }
    }
}

/// Shared, thread-safe, 4-way set-associative Sparse-to-Logit Readout Bank.
#[derive(Debug)]
pub struct SparseLogitBank {
    tables: Vec<StripedTable>,
}

impl SparseLogitBank {
    /// Scales bucket capacity by `2^(scale_exp)` (`0` => 9.27 MB, `+1` => 18.5 MB,
    /// `+2` => 37.1 MB, `+3` => 74.1 MB, `-4` => compact unit test).
    pub fn new(scale_exp: i8) -> Self {
        let mut tables = Vec::with_capacity(NUM_READOUT_TABLES);
        for (i, &base_sz) in DEFAULT_TABLE_SIZES.iter().enumerate() {
            let actual = if i == 0 {
                256
            } else if scale_exp >= 0 {
                base_sz << (scale_exp.min(5) as u32)
            } else {
                (base_sz >> ((-scale_exp) as u32)).max(256)
            };
            tables.push(StripedTable::new(actual));
        }
        Self { tables }
    }

    #[inline]
    pub fn forward_add(
        &self,
        thread_state: &mut ReadoutThreadState,
        input_byte: u8,
        neural_state_hash: u64,
        logits: &mut [f32; 256],
    ) {
        thread_state.push_and_hash(input_byte, neural_state_hash);
        for t in 0..NUM_READOUT_TABLES {
            if !thread_state.last_valid[t] {
                continue;
            }
            let exact = if t == 0 { Some(input_byte as usize) } else { None };
            self.tables[t].probe_add(exact, thread_state.last_hashes[t], TABLE_SCALES[t], logits);
        }
    }

    #[inline]
    pub fn update_local(
        &self,
        thread_state: &ReadoutThreadState,
        fused_probs: &[f32; 256],
        target_byte: u8,
    ) {
        let p_t = fused_probs[target_byte as usize];
        if p_t > 0.97 {
            return;
        }
        let pos_err = 1.0 - p_t;

        for t in 0..NUM_READOUT_TABLES {
            if !thread_state.last_valid[t] {
                continue;
            }
            let exact = if t == 0 {
                Some(thread_state.last_byte as usize)
            } else {
                None
            };
            self.tables[t].update_bucket(
                exact,
                thread_state.last_hashes[t],
                fused_probs,
                target_byte,
                pos_err,
            );
        }
    }

    pub fn total_buckets(&self) -> usize {
        self.tables.iter().map(|t| t.total_buckets).sum()
    }

    pub fn param_count(&self) -> usize {
        self.total_buckets() * 16
    }

    pub fn memory_bytes(&self) -> usize {
        self.total_buckets() * std::mem::size_of::<SparseLogitBucket>()
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(&(self.tables.len() as u32).to_le_bytes())?;
        for table in &self.tables {
            w.write_all(&(table.total_buckets as u32).to_le_bytes())?;
            for stripe in &table.stripes {
                let guard = stripe.lock().unwrap();
                for b in guard.iter() {
                    w.write_all(&b.tag.to_le_bytes())?;
                    w.write_all(&b.hits.to_le_bytes())?;
                    w.write_all(&b.bytes)?;
                    for &wt in &b.weights {
                        w.write_all(&wt.to_le_bytes())?;
                    }
                    w.write_all(&b.used.to_le_bytes())?;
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
            let total_buckets = u32::from_le_bytes(u32_buf) as usize;
            let table = StripedTable::new(total_buckets);
            for stripe in &table.stripes {
                let mut guard = stripe.lock().unwrap();
                for b in guard.iter_mut() {
                    r.read_exact(&mut u32_buf)?;
                    b.tag = u32::from_le_bytes(u32_buf);
                    r.read_exact(&mut u32_buf)?;
                    b.hits = u32::from_le_bytes(u32_buf);
                    r.read_exact(&mut b.bytes)?;
                    for wt in &mut b.weights {
                        r.read_exact(&mut u16_buf)?;
                        *wt = i16::from_le_bytes(u16_buf);
                    }
                    r.read_exact(&mut u16_buf)?;
                    b.used = u16::from_le_bytes(u16_buf);
                }
            }
            tables.push(table);
        }

        Ok(Self { tables })
    }
}
