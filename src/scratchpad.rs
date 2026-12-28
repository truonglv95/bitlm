//! Mechanism 2 (Exact `bitlm.md` Formulation): Dual Memory — Surprise-Gated Hash Scratchpad.
//!
//! Complements the O(1) Matrix State `S_t` with a fixed-size hash table that latches
//! high-surprise events (`||e_t|| > tau`) in O(1) time and fixed O(1) memory:
//!
//! - Tables 0..2: Exact multi-gram rolling byte-context hashes (3, 5, 8 bytes) for
//!   verbatim recall of IDs, UUIDs, numbers, and proper nouns.
//! - Table 3: Neural semantic LSH hash table (`Scratchpad[Hash(k_t)] <- v_t`, queried
//!   via `Hash(q_t)`) linking neural state representations directly to surprising next bytes.

/// Single slot in the fixed-size scratchpad table (8 bytes per slot).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Slot {
    /// Secondary verification tag (upper hash bits) to reject collisions.
    tag: u32,
    /// Memorized next byte.
    pred_byte: u8,
    /// Saturating confidence counter (`0` = empty/evicted).
    confidence: u8,
    /// Last step (mod 65536) when this slot was written/confirmed.
    last_seen: u16,
}

const CONTEXT_RING_LEN: usize = 16;
const CONTEXT_MASK: usize = CONTEXT_RING_LEN - 1;

/// Exact byte-gram context lengths probed by tables 0..2.
const GRAM_LENS: [usize; 3] = [3, 5, 8];
/// Logit bonus scale per exact gram table.
const GRAM_BONUS_SCALE: [f32; 3] = [0.55, 1.35, 2.20];
/// Logit bonus scale for the neural LSH `(q_t, k_t)` table (table 3).
const SEMANTIC_BONUS_SCALE: f32 = 0.65;

#[derive(Clone, Debug)]
pub struct SurpriseScratchpad {
    slots_per_table: usize,
    slot_mask: usize,
    /// 3 exact byte n-gram tables + 1 neural LSH semantic table.
    tables: [Vec<Slot>; 4],
    /// Rolling ring buffer of the last 16 input bytes.
    ring: [u8; CONTEXT_RING_LEN],
    ring_pos: usize,
    bytes_seen: usize,
    step_counter: u16,
    /// Minimum main-model surprise (in bits, `-log2(p_main)`) required to write a new entry.
    pub surprise_threshold_bits: f32,
    pub total_writes: u64,
    pub total_hits: u64,
}

impl SurpriseScratchpad {
    /// Creates a fixed-size dual-path scratchpad (`slots_per_table` must be a power of 2).
    /// Total RAM = `4 * slots_per_table * 8` bytes (128 KB for 4096 slots).
    pub fn new(slots_per_table: usize, surprise_threshold_bits: f32) -> Self {
        assert!(
            slots_per_table > 0 && slots_per_table.is_power_of_two(),
            "slots_per_table must be a power of 2"
        );
        Self {
            slots_per_table,
            slot_mask: slots_per_table - 1,
            tables: [
                vec![Slot::default(); slots_per_table],
                vec![Slot::default(); slots_per_table],
                vec![Slot::default(); slots_per_table],
                vec![Slot::default(); slots_per_table],
            ],
            ring: [0u8; CONTEXT_RING_LEN],
            ring_pos: 0,
            bytes_seen: 0,
            step_counter: 0,
            surprise_threshold_bits,
            total_writes: 0,
            total_hits: 0,
        }
    }

    pub fn reset(&mut self) {
        for t in &mut self.tables {
            t.fill(Slot::default());
        }
        self.ring = [0u8; CONTEXT_RING_LEN];
        self.ring_pos = 0;
        self.bytes_seen = 0;
        self.step_counter = 0;
    }

    pub fn reset_stats(&mut self) {
        self.total_writes = 0;
        self.total_hits = 0;
    }

    #[inline(always)]
    pub fn push_input(&mut self, byte: u8) {
        self.ring[self.ring_pos] = byte;
        self.ring_pos = (self.ring_pos + 1) & CONTEXT_MASK;
        self.bytes_seen = self.bytes_seen.saturating_add(1);
        self.step_counter = self.step_counter.wrapping_add(1);
    }

    #[inline(always)]
    fn hash_context(&self, gram_len: usize) -> u64 {
        let mut h: u64 = 0xCBF2_9CE4_8422_2325 ^ (gram_len as u64);
        for i in 0..gram_len {
            let idx = (self.ring_pos.wrapping_sub(1 + i)) & CONTEXT_MASK;
            let b = self.ring[idx] as u64;
            h ^= b;
            h ^= h << 13;
            h ^= h >> 7;
            h ^= h << 17;
        }
        h
    }

    #[inline(always)]
    fn mix_semantic_hash(mut h: u64, cur_byte: u8) -> u64 {
        h ^= (cur_byte as u64).wrapping_add(1) << 24;
        h ^= h << 13;
        h ^= h >> 7;
        h ^= h << 17;
        h
    }

    #[inline(always)]
    fn probe_slot(
        &self,
        table_idx: usize,
        hash: u64,
        bonus_scale: f32,
        logits: &mut [f32; 256],
    ) -> bool {
        let slot_idx = (hash as usize) & self.slot_mask;
        let tag = (hash >> 32) as u32;
        let slot = self.tables[table_idx][slot_idx];

        if slot.confidence > 0 && slot.tag == tag {
            let age = self.step_counter.wrapping_sub(slot.last_seen);
            let freshness = if age < 512 {
                1.0
            } else if age < 4096 {
                0.6
            } else {
                0.25
            };
            let conf_factor = 0.25 + (slot.confidence.min(8) as f32) * 0.16;
            logits[slot.pred_byte as usize] += bonus_scale * conf_factor * freshness;
            true
        } else {
            false
        }
    }

    #[inline(always)]
    fn update_slot(
        &mut self,
        table_idx: usize,
        hash: u64,
        target_byte: u8,
        main_surprise_bits: f32,
        is_surprising: bool,
    ) -> bool {
        let slot_idx = (hash as usize) & self.slot_mask;
        let tag = (hash >> 32) as u32;
        let slot = &mut self.tables[table_idx][slot_idx];

        if slot.confidence > 0 && slot.tag == tag {
            if slot.pred_byte == target_byte {
                slot.confidence = slot.confidence.saturating_add(1).min(8);
                slot.last_seen = self.step_counter;
                false
            } else if is_surprising {
                if slot.confidence <= 2 {
                    slot.pred_byte = target_byte;
                    slot.confidence = 2;
                    slot.last_seen = self.step_counter;
                    true
                } else {
                    slot.confidence -= 2;
                    false
                }
            } else {
                slot.confidence = slot.confidence.saturating_sub(1);
                false
            }
        } else if is_surprising {
            let age = self.step_counter.wrapping_sub(slot.last_seen);
            if slot.confidence == 0
                || age > 256
                || main_surprise_bits >= self.surprise_threshold_bits + 1.5
            {
                slot.tag = tag;
                slot.pred_byte = target_byte;
                slot.confidence = 2;
                slot.last_seen = self.step_counter;
                true
            } else {
                false
            }
        } else {
            false
        }
    }

    /// Probes both exact multi-gram byte tables AND the neural semantic `(q_t)` LSH table.
    #[inline]
    pub fn apply_to_logits(&mut self, semantic_query_hash: u64, logits: &mut [f32; 256]) {
        let mut hit_any = false;
        for (t_idx, &gram_len) in GRAM_LENS.iter().enumerate() {
            if self.bytes_seen < gram_len {
                continue;
            }
            let h = self.hash_context(gram_len);
            if self.probe_slot(t_idx, h, GRAM_BONUS_SCALE[t_idx], logits) {
                hit_any = true;
            }
        }

        if self.bytes_seen >= 2 {
            let cur_b = self.ring[self.ring_pos.wrapping_sub(1) & CONTEXT_MASK];
            let sh = Self::mix_semantic_hash(semantic_query_hash, cur_b);
            if self.probe_slot(3, sh, SEMANTIC_BONUS_SCALE, logits) {
                hit_any = true;
            }
        }

        if hit_any {
            self.total_hits += 1;
        }
    }

    /// Updates exact byte-gram tables and the semantic `(k_t)` table when surprise exceeds threshold.
    #[inline]
    pub fn observe_target(
        &mut self,
        semantic_key_hash: u64,
        target_byte: u8,
        main_surprise_bits: f32,
    ) {
        let is_surprising = main_surprise_bits >= self.surprise_threshold_bits;
        let mut wrote_any = false;

        for (t_idx, &gram_len) in GRAM_LENS.iter().enumerate() {
            if self.bytes_seen < gram_len {
                continue;
            }
            let h = self.hash_context(gram_len);
            if self.update_slot(t_idx, h, target_byte, main_surprise_bits, is_surprising) {
                wrote_any = true;
            }
        }

        if self.bytes_seen >= 2 {
            let cur_b = self.ring[self.ring_pos.wrapping_sub(1) & CONTEXT_MASK];
            let sh = Self::mix_semantic_hash(semantic_key_hash, cur_b);
            if self.update_slot(3, sh, target_byte, main_surprise_bits, is_surprising) {
                wrote_any = true;
            }
        }

        if wrote_any {
            self.total_writes += 1;
        }
    }

    pub fn memory_bytes(&self) -> usize {
        4 * self.slots_per_table * std::mem::size_of::<Slot>()
    }
}
