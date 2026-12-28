//! Mechanism 2 (BitLM v5): Surprise-Gated Dual Memory Scratchpad — Unified `u16` Token Edition.
//!
//! Works identically for Byte-Level (`256`) and BPE (`4096+`) vocabularies:
//! - Tables 0..2: Exact multi-token rolling context hashes (2, 3, 5 tokens — spanning 8–22 bytes in BPE!)
//! - Table 3: Neural semantic LSH `(q_t, k_t)` table linking Delta-Rule Matrix State to high-surprise tokens.

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Slot {
    tag: u32,
    pred_token: u16,
    last_seen: u16,
    confidence: u8,
    _pad: [u8; 3],
}

const CONTEXT_RING_LEN: usize = 16;
const CONTEXT_MASK: usize = CONTEXT_RING_LEN - 1;

const GRAM_LENS: [usize; 3] = [2, 3, 5];
const GRAM_BONUS_SCALE: [f32; 3] = [0.60, 1.35, 2.20];
const SEMANTIC_BONUS_SCALE: f32 = 0.65;

#[derive(Clone, Debug)]
pub struct SurpriseScratchpad {
    slots_per_table: usize,
    slot_mask: usize,
    tables: [Vec<Slot>; 4],
    ring: [u16; CONTEXT_RING_LEN],
    ring_pos: usize,
    tokens_seen: usize,
    step_counter: u16,
    pub surprise_threshold_bits: f32,
    pub total_writes: u64,
    pub total_hits: u64,
}

impl SurpriseScratchpad {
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
            ring: [0u16; CONTEXT_RING_LEN],
            ring_pos: 0,
            tokens_seen: 0,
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
        self.ring = [0u16; CONTEXT_RING_LEN];
        self.ring_pos = 0;
        self.tokens_seen = 0;
        self.step_counter = 0;
    }

    pub fn reset_stats(&mut self) {
        self.total_writes = 0;
        self.total_hits = 0;
    }

    #[inline(always)]
    pub fn push_input(&mut self, token: u16) {
        self.ring[self.ring_pos] = token;
        self.ring_pos = (self.ring_pos + 1) & CONTEXT_MASK;
        self.tokens_seen = self.tokens_seen.saturating_add(1);
        self.step_counter = self.step_counter.wrapping_add(1);
    }

    #[inline(always)]
    fn hash_context(&self, gram_len: usize) -> u64 {
        let mut h: u64 = 0xCBF2_9CE4_8422_2325 ^ (gram_len as u64);
        for i in 0..gram_len {
            let idx = (self.ring_pos.wrapping_sub(1 + i)) & CONTEXT_MASK;
            let tk = (self.ring[idx] as u64).wrapping_add(1);
            h ^= tk;
            h ^= h << 13;
            h ^= h >> 7;
            h ^= h << 17;
        }
        h
    }

    #[inline(always)]
    fn mix_semantic_hash(mut h: u64, cur_tok: u16) -> u64 {
        h ^= (cur_tok as u64).wrapping_add(1) << 24;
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
        logits: &mut [f32],
    ) -> bool {
        let slot_idx = (hash as usize) & self.slot_mask;
        let tag = (hash >> 32) as u32;
        let slot = self.tables[table_idx][slot_idx];

        if slot.confidence > 0 && slot.tag == tag {
            let tid = slot.pred_token as usize;
            if tid < logits.len() {
                let age = self.step_counter.wrapping_sub(slot.last_seen);
                let freshness = if age < 512 {
                    1.0
                } else if age < 4096 {
                    0.6
                } else {
                    0.25
                };
                let conf_factor = 0.25 + (slot.confidence.min(8) as f32) * 0.16;
                logits[tid] += bonus_scale * conf_factor * freshness;
                return true;
            }
        }
        false
    }

    #[inline(always)]
    fn update_slot(
        &mut self,
        table_idx: usize,
        hash: u64,
        target_token: u16,
        main_surprise_bits: f32,
        is_surprising: bool,
    ) -> bool {
        let slot_idx = (hash as usize) & self.slot_mask;
        let tag = (hash >> 32) as u32;
        let slot = &mut self.tables[table_idx][slot_idx];

        if slot.confidence > 0 && slot.tag == tag {
            if slot.pred_token == target_token {
                slot.confidence = slot.confidence.saturating_add(1).min(8);
                slot.last_seen = self.step_counter;
                false
            } else if is_surprising {
                if slot.confidence <= 2 {
                    slot.pred_token = target_token;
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
                slot.pred_token = target_token;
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

    #[inline]
    pub fn apply_to_logits(&mut self, semantic_query_hash: u64, logits: &mut [f32]) {
        let mut hit_any = false;
        for (t_idx, &gram_len) in GRAM_LENS.iter().enumerate() {
            if self.tokens_seen < gram_len {
                continue;
            }
            let h = self.hash_context(gram_len);
            if self.probe_slot(t_idx, h, GRAM_BONUS_SCALE[t_idx], logits) {
                hit_any = true;
            }
        }

        if self.tokens_seen >= 2 {
            let cur_t = self.ring[self.ring_pos.wrapping_sub(1) & CONTEXT_MASK];
            let sh = Self::mix_semantic_hash(semantic_query_hash, cur_t);
            if self.probe_slot(3, sh, SEMANTIC_BONUS_SCALE, logits) {
                hit_any = true;
            }
        }

        if hit_any {
            self.total_hits += 1;
        }
    }

    #[inline]
    pub fn observe_target(
        &mut self,
        semantic_key_hash: u64,
        target_token: u16,
        main_surprise_bits: f32,
    ) {
        let is_surprising = main_surprise_bits >= self.surprise_threshold_bits;
        let mut wrote_any = false;

        for (t_idx, &gram_len) in GRAM_LENS.iter().enumerate() {
            if self.tokens_seen < gram_len {
                continue;
            }
            let h = self.hash_context(gram_len);
            if self.update_slot(t_idx, h, target_token, main_surprise_bits, is_surprising) {
                wrote_any = true;
            }
        }

        if self.tokens_seen >= 2 {
            let cur_t = self.ring[self.ring_pos.wrapping_sub(1) & CONTEXT_MASK];
            let sh = Self::mix_semantic_hash(semantic_key_hash, cur_t);
            if self.update_slot(3, sh, target_token, main_surprise_bits, is_surprising) {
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
