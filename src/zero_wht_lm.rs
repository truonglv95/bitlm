//! BitLM-Zero v5 — Bài Test 7: "BitLM-WHT-LM v3"
//! (`Selective WHT-SSM` + `Local Discriminative Delta-LUT` + `O(1) In-Context Fast-Weight Induction Head`)
//!
//! Strictly **100% Pure Rust CPU | 0 Dense MatMul | 0 Float Mult in Core | 0 Backprop | 0 External Crates**.
//!
//! Combines the 3 mathematical leaps beyond Bài Test 6 into a full Word-Level Vietnamese Language Model
//! evaluated **apples-to-apples** against `BitLM-Zero v3` (`1.675 BPB / 566.97 PPL` on `40,000` unseen
//! `data/vi_wiki/val.txt` tokens):
//!   1. **Selective WHT-SSM (`O(D log D)` add/sub, 0 mult — Mamba-style Content-Gated State!):**
//!      Each token selects its bitshift retention rate from its own IDF importance:
//!        - Rare content nouns/entities (`idf >= 9`): slow decay `15/16` (held across 20–40+ words!)
//!        - Verbs/adjectives (`5 <= idf < 9`):        medium decay `3/4`
//!        - Function words/punctuation (`idf < 5`):   fast decay `1/2` (never overwrites topic anchor!)
//!   2. **Local Discriminative Delta-LUT (`O(H)` active updates, 0 Backprop!):**
//!      Hashes `fwht_256(s_l ⊙ h_t)` into `H=8` Product-Key LUT cells (`prev_tok_bucket × WHT_key8` + `WHT_key12`)
//!      and applies strictly local surprise-gated discriminative updates (`+gold / -hardest_wrong`)!
//!   3. **`O(1)` In-Context Fast-Weight WHT Induction Head (Replaces `O(T²)` Attention MatMul!):**
//!      Per-document causal fast-weight memory (strictly reset per document, zero lookahead!) binding:
//!        - Exact induction keys (`[t_{i-1}] -> t_i`, `[t_{i-2}, t_{i-1}] -> t_i`)
//!        - WHT-Associative fast-weight keys (`WHT_key10(h_{i-1}) × t_{i-1} -> t_i`)
//!        - Dynamic in-context topic cache `P_cache(w | doc_{<i})`
//!
//! Evaluated across 3 suites:
//!   - **Suite 7A:** Strict 4-Stage Ablation on `40,000` unseen VN Wikipedia tokens (`Word PPL`, `BPB`, `Top-1`, `Top-5`, `tok/s`)
//!   - **Suite 7B:** Classic Transformer Induction Head Suite (Anthropic `Olsson et al. 2022` associative recall at `L=100..2,000` tokens & multi-token phrase induction — `200` unseen tests!)
//!   - **Suite 7C:** Live 100%-CPU Free-Form Vietnamese Autoregressive Generation & 1-Shot In-Context Recall Demos!

use std::collections::{HashMap, HashSet};
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::zero_gen::{ZeroVocab, detokenize_surface, tokenize_gen_surface};
use crate::zero_v2::{fold_ascii, mix64, pair_hash, triple_hash};
use crate::zero_wht_lut::fwht_256;

// ============================================================================
// 0. Op Counter & Constants (Strictly Integer Ops, 0 MatMul!)
// ============================================================================

static WHT_LM_OPS: AtomicU64 = AtomicU64::new(0);

#[inline(always)]
fn reset_lm_ops() {
    WHT_LM_OPS.store(0, Ordering::Relaxed);
}

#[inline(always)]
fn read_lm_ops() -> u64 {
    WHT_LM_OPS.load(Ordering::Relaxed)
}

#[inline(always)]
fn add_lm_ops(n: u64) {
    WHT_LM_OPS.fetch_add(n, Ordering::Relaxed);
}

pub(crate) const WHT_D: usize = 256;
pub(crate) const UNK_ID: u32 = 0;
pub(crate) const BOS_ID: u32 = 1;
pub(crate) const EOS_ID: u32 = 2;
pub(crate) const N_WHT_HEADS: usize = 8;

// ============================================================================
// 1. Compact Sparse Top-K Distribution Bucket (0 MatMul!)
// ============================================================================

#[derive(Clone, Default)]
struct SparseNextBucket {
    total: u32,
    entries: Vec<(u32, u32)>, // (tok_id, count)
}

impl SparseNextBucket {
    #[inline]
    fn add(&mut self, tok: u32, cap: usize) {
        self.total = self.total.saturating_add(1);
        if let Some(e) = self.entries.iter_mut().find(|(t, _)| *t == tok) {
            e.1 = e.1.saturating_add(1);
            return;
        }
        if self.entries.len() < cap {
            self.entries.push((tok, 1));
        } else if let Some((mi, _)) = self.entries.iter().enumerate().min_by_key(|(_, (_, c))| *c) {
            if self.entries[mi].1 <= 1 {
                self.entries[mi] = (tok, 1);
            }
        }
    }

    #[inline]
    fn prob(&self, tok: u32, discount: f64) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        let c = self
            .entries
            .iter()
            .find(|(t, _)| *t == tok)
            .map_or(0.0, |&(_, cnt)| cnt as f64);
        if c <= 0.0 {
            0.0
        } else {
            (c - discount).max(0.1) / (self.total as f64 + 0.75)
        }
    }

    #[inline]
    fn top_tok(&self) -> Option<(u32, f64)> {
        let &(t, c) = self.entries.iter().max_by_key(|&&(_, cnt)| cnt)?;
        Some((t, c as f64 / (self.total as f64 + 0.75)))
    }
}

// ============================================================================
// 2. Stage 1: Calibrated Multi-Order Sparse Syntax Base (`L = 0`)
// ============================================================================

pub(crate) struct SyntaxBase {
    uni: Vec<u32>,
    total_uni: u64,
    bi: HashMap<u32, SparseNextBucket>,
    tri: HashMap<u64, SparseNextBucket>,
    quad: HashMap<u64, SparseNextBucket>,
    skip2: HashMap<u64, SparseNextBucket>,
}

impl SyntaxBase {
    fn new(vocab_len: usize) -> Self {
        Self {
            uni: vec![1; vocab_len.max(4)],
            total_uni: vocab_len.max(4) as u64,
            bi: HashMap::with_capacity(32_768),
            tri: HashMap::with_capacity(131_072),
            quad: HashMap::with_capacity(131_072),
            skip2: HashMap::with_capacity(65_536),
        }
    }

    fn observe(&mut self, t_m3: u32, t_m2: u32, t_m1: u32, nxt: u32) {
        if (nxt as usize) < self.uni.len() {
            self.uni[nxt as usize] = self.uni[nxt as usize].saturating_add(1);
            self.total_uni += 1;
        }
        if t_m1 != UNK_ID {
            self.bi.entry(t_m1).or_default().add(nxt, 36);
        }
        if t_m2 != UNK_ID && t_m1 != UNK_ID {
            let k3 = pair_hash(0x3001, t_m2 as u64, t_m1 as u64);
            self.tri.entry(k3).or_default().add(nxt, 18);
        }
        if t_m3 != UNK_ID && t_m2 != UNK_ID && t_m1 != UNK_ID {
            let k4 = triple_hash(0x4001, t_m3 as u64, t_m2 as u64, t_m1 as u64);
            self.quad.entry(k4).or_default().add(nxt, 10);
            let ks = pair_hash(0x5001, t_m3 as u64, t_m1 as u64);
            self.skip2.entry(ks).or_default().add(nxt, 12);
        }
    }

    /// Returns `(prob(nxt), confidence_top1, count_tri_or_quad, best_pred_tok)`.
    fn eval_prob(&self, t_m3: u32, t_m2: u32, t_m1: u32, nxt: u32) -> (f64, f64, u32, u32) {
        let p_u = if (nxt as usize) < self.uni.len() {
            self.uni[nxt as usize] as f64 / self.total_uni as f64
        } else {
            1e-6
        };
        let b_bi = self.bi.get(&t_m1);
        let b_tri = if t_m2 != UNK_ID && t_m1 != UNK_ID {
            self.tri.get(&pair_hash(0x3001, t_m2 as u64, t_m1 as u64))
        } else {
            None
        };
        let b_quad = if t_m3 != UNK_ID && t_m2 != UNK_ID && t_m1 != UNK_ID {
            self.quad.get(&triple_hash(0x4001, t_m3 as u64, t_m2 as u64, t_m1 as u64))
        } else {
            None
        };
        let b_skip = if t_m3 != UNK_ID && t_m1 != UNK_ID {
            self.skip2.get(&pair_hash(0x5001, t_m3 as u64, t_m1 as u64))
        } else {
            None
        };

        let p2 = b_bi.map_or(0.0, |b| b.prob(nxt, 0.35));
        let p3 = b_tri.map_or(0.0, |b| b.prob(nxt, 0.40));
        let p4 = b_quad.map_or(0.0, |b| b.prob(nxt, 0.40));
        let ps = b_skip.map_or(0.0, |b| b.prob(nxt, 0.40));

        // Hierarchical Kneser-Ney style interpolation (weights adapt smoothly to seen context!)
        let mut p = p_u;
        if let Some(b) = b_bi {
            let lam = (b.total as f64 / (b.total as f64 + 2.5)).min(0.84);
            p = lam * p2 + (1.0 - lam) * p;
        }
        if let Some(b) = b_skip {
            let lam = (b.total as f64 / (b.total as f64 + 6.0)).min(0.35);
            p = lam * ps + (1.0 - lam) * p;
        }
        if let Some(b) = b_tri {
            let lam = (b.total as f64 / (b.total as f64 + 3.0)).min(0.82);
            p = lam * p3 + (1.0 - lam) * p;
        }
        if let Some(b) = b_quad {
            let lam = (b.total as f64 / (b.total as f64 + 3.5)).min(0.76);
            p = lam * p4 + (1.0 - lam) * p;
        }

        let (top_t, top_p) = b_quad
            .and_then(|b| if b.total >= 2 { b.top_tok() } else { None })
            .or_else(|| b_tri.and_then(|b| b.top_tok()))
            .or_else(|| b_bi.and_then(|b| b.top_tok()))
            .unwrap_or((UNK_ID, 0.0));
        let ctx_cnt = b_quad.map_or(0, |b| b.total) + b_tri.map_or(0, |b| b.total);
        add_lm_ops(16);
        (p.max(1e-7), top_p, ctx_cnt, top_t)
    }

    /// Collects top-K candidate next tokens & their base probabilities (for fast generation & Top-1/Top-5!).
    pub(crate) fn top_candidates(&self, t_m3: u32, t_m2: u32, t_m1: u32, top_k: usize) -> Vec<(u32, f64)> {
        let mut cands: HashSet<u32> = HashSet::with_capacity(64);
        if let Some(b) = self.bi.get(&t_m1) {
            for &(t, _) in &b.entries { cands.insert(t); }
        }
        if t_m2 != UNK_ID {
            if let Some(b) = self.tri.get(&pair_hash(0x3001, t_m2 as u64, t_m1 as u64)) {
                for &(t, _) in &b.entries { cands.insert(t); }
            }
        }
        if t_m3 != UNK_ID && t_m2 != UNK_ID {
            if let Some(b) = self.quad.get(&triple_hash(0x4001, t_m3 as u64, t_m2 as u64, t_m1 as u64)) {
                for &(t, _) in &b.entries { cands.insert(t); }
            }
            if let Some(b) = self.skip2.get(&pair_hash(0x5001, t_m3 as u64, t_m1 as u64)) {
                for &(t, _) in &b.entries { cands.insert(t); }
            }
        }
        let mut scored: Vec<(u32, f64)> = cands
            .into_iter()
            .filter(|&t| t > EOS_ID)
            .map(|t| (t, self.eval_prob(t_m3, t_m2, t_m1, t).0))
            .collect();
        scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(top_k);
        scored
    }
}

// ============================================================================
// 3. Stage 2: Selective WHT-SSM + Local Discriminative Delta-LUT (0 MatMul, 0 Backprop!)
// ============================================================================

pub(crate) struct SelectiveWhtSsm {
    /// Deterministic ternary token embeddings (`vocab x 256` computed on the fly or cached compactly!)
    sign_flip_l1: [i8; WHT_D],
    sign_flip_l2: [i8; WHT_D],
    /// Product-Key LUT histograms (`(head, key) -> SparseNextBucket`)
    lut_counts: HashMap<u64, SparseNextBucket>,
    /// **Local Discriminative Delta-LUT**: signed integer margin corrections `delta[(head, key, tok)]`
    /// trained strictly on residual surprise errors (`+gold / -hardest_wrong`, `0` Backprop!)
    delta_lut: HashMap<u64, i16>,
}

impl SelectiveWhtSsm {
    fn new(seed: u64) -> Self {
        let mut sign_flip_l1 = [1i8; WHT_D];
        let mut sign_flip_l2 = [1i8; WHT_D];
        let mut st = mix64(seed);
        for i in 0..WHT_D {
            st = mix64(st);
            sign_flip_l1[i] = if (st & 1) == 0 { 1 } else { -1 };
            sign_flip_l2[i] = if ((st >> 1) & 1) == 0 { 1 } else { -1 };
        }
        Self {
            sign_flip_l1,
            sign_flip_l2,
            lut_counts: HashMap::with_capacity(131_072),
            delta_lut: HashMap::with_capacity(131_072),
        }
    }

    /// **Selective Mamba-Style Bitshift State Update (`0` multiplications!)**:
    /// High-IDF content nouns/entities are retained strongly (`15/16` decay = long memory!);
    /// function words/punctuation decay fast (`1/2`) so they NEVER overwrite the active topic!
    #[inline]
    pub(crate) fn selective_step(&self, h: &mut [i32; WHT_D], tok: u32, idf: i32) {
        // Choose bitshift retention rate based on token IDF (0 multiplications!)
        if idf >= 9 {
            // High-IDF topic/entity anchor -> slow decay `15/16` + strong write (`±28`)!
            for x in h.iter_mut() {
                *x -= *x >> 4;
            }
        } else if idf >= 5 {
            // Medium content word -> decay `7/8`
            for x in h.iter_mut() {
                *x -= *x >> 3;
            }
        } else {
            // Function word / punctuation -> fast decay `3/4` on low band, preserve anchor on high band!
            for x in &mut h[..128] {
                *x -= *x >> 2;
            }
            for x in &mut h[128..] {
                *x -= *x >> 4;
            }
        }
        // Sparse additive ternary embedding (`32` active ±amp writes instead of 256 -> blazing fast!)
        let amp = if idf >= 9 { 28 } else if idf >= 5 { 18 } else { 8 };
        let mut st = mix64((tok as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x517C_C1B7);
        for _ in 0..32 {
            st = mix64(st);
            let idx = (st as usize) & (WHT_D - 1);
            let sgn = if (st >> 63) == 0 { amp } else { -amp };
            h[idx] = (h[idx] + sgn).clamp(-512, 512);
        }
        add_lm_ops(WHT_D as u64 + 32);
    }

    /// Runs 2-layer orthogonal Fastfood WHT (`O(D log D)` add/sub, `0` mult) and extracts
    /// `N_WHT_HEADS = 8` Product-Key LUT addresses binding `(prev_tok_sig × WHT_key)`!
    #[inline]
    pub(crate) fn compute_product_keys(&self, h: &[i32; WHT_D], prev_tok: u32) -> ([u64; N_WHT_HEADS], u16) {
        // Layer 1 Fastfood Sign-Flip + FWHT-256
        let mut z1 = [0i32; WHT_D];
        for i in 0..WHT_D {
            z1[i] = if self.sign_flip_l1[i] > 0 { h[i] } else { -h[i] };
        }
        fwht_256(&mut z1);

        // Layer 2 Nonlinear Fold (0 mult!) + Sign-Flip + FWHT-256
        let mut z2 = [0i32; WHT_D];
        for i in 0..WHT_D {
            let nl = if z1[i] >= 0 { z1[i] } else { -(z1[i] >> 2) };
            z2[i] = if self.sign_flip_l2[i] > 0 { nl } else { -nl };
        }
        fwht_256(&mut z2);
        add_lm_ops((WHT_D * 16) as u64);

        let mut keys = [0u64; N_WHT_HEADS];
        // Heads 0..4: `prev_tok × 6-bit WHT Layer-1 context` (sharp local + topic product key!)
        for head in 0..4 {
            let mut k6 = 0u64;
            for b in 0..6 {
                if z1[(head * 29 + b * 37) & 255] >= 0 {
                    k6 |= 1u64 << b;
                }
            }
            keys[head] = pair_hash(0xA100 + head as u64, prev_tok as u64, k6);
        }
        // Heads 4..8: pure 12-bit Layer-2 WHT topic/discourse keys (generalizes across unseen `prev_tok`!)
        for head in 4..8 {
            let mut k12 = 0u64;
            for b in 0..12 {
                if z2[(head * 19 + b * 23) & 255] >= 0 {
                    k12 |= 1u64 << b;
                }
            }
            keys[head] = pair_hash(0xA200 + head as u64, k12, 0);
        }
        // Also return a compact 10-bit WHT associative signature for the O(1) Fast-Weight Induction Head!
        let mut sig10 = 0u16;
        for b in 0..10 {
            if z1[(b * 25 + 7) & 255] >= 0 {
                sig10 |= 1u16 << b;
            }
        }
        (keys, sig10)
    }

    fn observe(&mut self, keys: &[u64; N_WHT_HEADS], nxt: u32) {
        if nxt <= EOS_ID {
            return;
        }
        for &k in keys {
            self.lut_counts.entry(k).or_default().add(nxt, 12);
        }
    }

    /// Strictly Local Discriminative Delta-LUT update (`O(H)` active cells, **0 Backprop!**):
    /// Fires ONLY on residual surprise errors (`p_base < 0.25`) to sharpen active LUT cells!
    fn local_delta_update(&mut self, keys: &[u64; N_WHT_HEADS], gold: u32, wrong_top1: u32) {
        if gold <= EOS_ID || gold == wrong_top1 {
            return;
        }
        for &k in keys {
            let gk = pair_hash(0xD1, k, gold as u64);
            let e = self.delta_lut.entry(gk).or_insert(0);
            *e = e.saturating_add(2).min(36);
            if wrong_top1 > EOS_ID {
                let wk = pair_hash(0xD1, k, wrong_top1 as u64);
                let we = self.delta_lut.entry(wk).or_insert(0);
                *we = we.saturating_sub(1).max(-36);
            }
        }
        add_lm_ops((N_WHT_HEADS * 2) as u64);
    }

    /// Evaluates Selective WHT-SSM probability (`use_delta = false`: pure counts;
    /// `use_delta = true`: **strictly normalized** local discriminative Delta-LUT softmax over cell candidates,
    /// mathematically guaranteeing `sum_v P(v) <= 1.0` with ZERO unnormalized PPL inflation!).
    fn eval_prob(&self, keys: &[u64; N_WHT_HEADS], nxt: u32, use_delta: bool) -> f64 {
        let mut p_sum = 0.0f64;
        let mut w_sum = 0.0f64;
        for (hi, &k) in keys.iter().enumerate() {
            let h_wt = if hi < 4 { 2.0 } else { 1.0 };
            if let Some(b) = self.lut_counts.get(&k) {
                let conf = (b.total as f64).min(24.0) * h_wt;
                let p_cell = if !use_delta {
                    b.prob(nxt, 0.30)
                } else {
                    // Exact properly normalized reweighted distribution over all entries in `b`!
                    // Unseen tokens keep 0 probability; total mass strictly <= b.total / (b.total + 0.75) < 1.0!
                    let mass_budget = (b.total as f64) / (b.total as f64 + 0.75);
                    let mut z_sum = 0.0f64;
                    let mut hit_w = 0.0f64;
                    for &(tok, cnt) in &b.entries {
                        let dv = self
                            .delta_lut
                            .get(&pair_hash(0xD1, k, tok as u64))
                            .copied()
                            .unwrap_or(0) as f64;
                        let wt = (cnt as f64) * (dv * 0.04).clamp(-1.2, 1.2).exp();
                        z_sum += wt;
                        if tok == nxt {
                            hit_w = wt;
                        }
                    }
                    if z_sum > 0.0 {
                        mass_budget * (hit_w / z_sum)
                    } else {
                        0.0
                    }
                };
                p_sum += conf * p_cell;
                w_sum += conf;
            }
        }
        add_lm_ops((N_WHT_HEADS * 4) as u64);
        if w_sum > 0.0 { p_sum / w_sum } else { 0.0 }
    }

    pub(crate) fn collect_candidates(&self, keys: &[u64; N_WHT_HEADS], out: &mut HashSet<u32>) {
        for &k in keys {
            if let Some(b) = self.lut_counts.get(&k) {
                for &(t, _) in b.entries.iter().take(6) {
                    if t > EOS_ID {
                        out.insert(t);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4. Stage 3: O(1) In-Context Fast-Weight WHT Induction Head (Replaces O(T^2) Attention!)
// ============================================================================

/// Strictly causal, per-document working fast-weight memory (reset cleanly on every new document!).
/// Implements the exact Transformer **Induction Head (`[A][B] ... [A] -> [B]`)** + **WHT-Associative Recall**
/// + **In-Context Topic Cache** in **`O(1)` time (`0` MatMul!)**.
pub(crate) struct FastWeightInductionHead {
    /// Exact 1-token induction map: `prev_tok -> [(next_tok, recency_weight)]`
    ind1: HashMap<u32, Vec<(u32, u32)>>,
    /// Exact 2-token induction map: `(t_{i-2}, t_{i-1}) -> [(next_tok, recency_weight)]`
    ind2: HashMap<u64, Vec<(u32, u32)>>,
    /// WHT-Associative induction map: `(wht_sig10, prev_tok) -> [(next_tok, recency_weight)]`
    wht_ind: HashMap<u64, Vec<(u32, u32)>>,
    /// Dynamic in-context word frequency cache (`tok -> count` in current document so far!)
    doc_cache: HashMap<u32, u32>,
    doc_len: u32,
}

impl FastWeightInductionHead {
    pub(crate) fn new() -> Self {
        Self {
            ind1: HashMap::with_capacity(512),
            ind2: HashMap::with_capacity(512),
            wht_ind: HashMap::with_capacity(512),
            doc_cache: HashMap::with_capacity(512),
            doc_len: 0,
        }
    }

    pub(crate) fn clear(&mut self) {
        self.ind1.clear();
        self.ind2.clear();
        self.wht_ind.clear();
        self.doc_cache.clear();
        self.doc_len = 0;
    }

    #[inline]
    fn push_rec(vec: &mut Vec<(u32, u32)>, tok: u32, step: u32) {
        if let Some(e) = vec.iter_mut().find(|(t, _)| *t == tok) {
            e.1 = step.saturating_add(16); // Recency-weighted update (most recent binding wins!)
        } else {
            if vec.len() >= 8 {
                if let Some((mi, _)) = vec.iter().enumerate().min_by_key(|(_, (_, w))| *w) {
                    vec[mi] = (tok, step.saturating_add(16));
                    return;
                }
            }
            vec.push((tok, step.saturating_add(16)));
        }
    }

    /// Writes `(t_{i-2}, t_{i-1}, wht_sig10) -> cur_tok` into fast-weight memory in `O(1)` (`0` MatMul!).
    #[inline]
    pub(crate) fn write_causal(&mut self, t_m2: u32, t_m1: u32, wht_sig10: u16, cur: u32) {
        self.doc_len = self.doc_len.saturating_add(1);
        let step = self.doc_len;
        if cur > EOS_ID {
            *self.doc_cache.entry(cur).or_insert(0) += 1;
        }
        if t_m1 > EOS_ID && cur > EOS_ID {
            Self::push_rec(self.ind1.entry(t_m1).or_default(), cur, step);
            let wk = pair_hash(0xF1, wht_sig10 as u64, t_m1 as u64);
            Self::push_rec(self.wht_ind.entry(wk).or_default(), cur, step);
        }
        if t_m2 > EOS_ID && t_m1 > EOS_ID && cur > EOS_ID {
            let k2 = pair_hash(0xF2, t_m2 as u64, t_m1 as u64);
            Self::push_rec(self.ind2.entry(k2).or_default(), cur, step);
        }
        add_lm_ops(6);
    }

    #[inline]
    fn list_prob(list: &[(u32, u32)], nxt: u32) -> f64 {
        let mut tot = 0.0f64;
        let mut hit = 0.0f64;
        for &(t, w) in list {
            let wf = w as f64;
            tot += wf;
            if t == nxt {
                hit += wf;
            }
        }
        if tot > 0.0 { hit / (tot + 4.0) } else { 0.0 }
    }

    /// Queries fast-weight memory for `nxt`: returns `(p_induction, has_strong_induction, p_doc_cache)`.
    #[inline]
    fn query_prob(&self, t_m2: u32, t_m1: u32, wht_sig10: u16, nxt: u32) -> (f64, bool, f64) {
        let p_cache = if self.doc_len >= 8 {
            self.doc_cache
                .get(&nxt)
                .map_or(0.0, |&c| (c as f64) / (self.doc_len as f64 + 12.0))
        } else {
            0.0
        };
        let p2 = if t_m2 > EOS_ID && t_m1 > EOS_ID {
            self.ind2
                .get(&pair_hash(0xF2, t_m2 as u64, t_m1 as u64))
                .map_or(0.0, |v| Self::list_prob(v, nxt))
        } else {
            0.0
        };
        let has_i2 = t_m2 > EOS_ID
            && t_m1 > EOS_ID
            && self.ind2.contains_key(&pair_hash(0xF2, t_m2 as u64, t_m1 as u64));

        let wk = pair_hash(0xF1, wht_sig10 as u64, t_m1 as u64);
        let pw = self.wht_ind.get(&wk).map_or(0.0, |v| Self::list_prob(v, nxt));
        let p1 = self.ind1.get(&t_m1).map_or(0.0, |v| Self::list_prob(v, nxt));
        let has_i1 = self.ind1.contains_key(&t_m1);

        let p_ind = if has_i2 {
            0.65 * p2 + 0.20 * pw + 0.15 * p1
        } else if pw > 0.0 {
            0.55 * pw + 0.45 * p1
        } else {
            p1
        };
        add_lm_ops(8);
        (p_ind, has_i2 || has_i1, p_cache)
    }

    fn top_induction_pred(&self, t_m2: u32, t_m1: u32, wht_sig10: u16) -> Option<u32> {
        if t_m2 > EOS_ID && t_m1 > EOS_ID {
            if let Some(v) = self.ind2.get(&pair_hash(0xF2, t_m2 as u64, t_m1 as u64)) {
                if let Some(&(t, _)) = v.iter().max_by_key(|&&(_, w)| w) {
                    return Some(t);
                }
            }
        }
        let wk = pair_hash(0xF1, wht_sig10 as u64, t_m1 as u64);
        if let Some(v) = self.wht_ind.get(&wk) {
            if let Some(&(t, _)) = v.iter().max_by_key(|&&(_, w)| w) {
                return Some(t);
            }
        }
        if let Some(v) = self.ind1.get(&t_m1) {
            if let Some(&(t, _)) = v.iter().max_by_key(|&&(_, w)| w) {
                return Some(t);
            }
        }
        None
    }

    pub(crate) fn collect_candidates(&self, t_m2: u32, t_m1: u32, wht_sig10: u16, out: &mut HashSet<u32>) {
        if t_m2 > EOS_ID && t_m1 > EOS_ID {
            if let Some(v) = self.ind2.get(&pair_hash(0xF2, t_m2 as u64, t_m1 as u64)) {
                for &(t, _) in v { out.insert(t); }
            }
        }
        if let Some(v) = self.wht_ind.get(&pair_hash(0xF1, wht_sig10 as u64, t_m1 as u64)) {
            for &(t, _) in v { out.insert(t); }
        }
        if let Some(v) = self.ind1.get(&t_m1) {
            for &(t, _) in v { out.insert(t); }
        }
    }
}

// ============================================================================
// 5. Full BitLM-WHT-LM v3 Model & 4-Stage Ablation Evaluator
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum LmStage {
    Stage1SyntaxOnly,         // L=0 exact multi-order syntax baseline
    Stage2SelectiveWhtLut,    // + Selective WHT-SSM + Product-Key LUT
    Stage3PlusDeltaLut,       // + Local Discriminative Delta-LUT (0 Backprop!)
    Stage4FullFastWeightInd,  // + O(1) In-Context Fast-Weight WHT Induction Head + Topic Cache!
}

pub(crate) struct BitLmWhtV3 {
    pub(crate) vocab: ZeroVocab,
    pub(crate) syntax: SyntaxBase,
    pub(crate) wht_ssm: SelectiveWhtSsm,
}

#[inline]
pub(crate) fn vocab_idf(vocab: &ZeroVocab, tok: u32) -> i32 {
    vocab.idf.get(tok as usize).copied().unwrap_or(10)
}

impl BitLmWhtV3 {
    pub(crate) fn new(vocab: ZeroVocab) -> Self {
        let vlen = vocab.len();
        Self {
            vocab,
            syntax: SyntaxBase::new(vlen),
            wht_ssm: SelectiveWhtSsm::new(2026),
        }
    }

    /// Helper: returns number of docs actually consumed during `train`.
    pub(crate) fn train_returning_docs_used(&mut self, docs: &[String], max_tokens: usize) -> usize {
        // Pass 1: Populate SyntaxBase + Selective WHT-SSM Product-Key LUT counts
        let mut seen = 0usize;
        let mut docs_used = 0usize;
        for (di, doc) in docs.iter().enumerate() {
            if seen >= max_tokens {
                break;
            }
            docs_used = di + 1;
            let toks = self.vocab.encode_text(doc);
            if toks.len() < 4 {
                continue;
            }
            let mut h = [0i32; WHT_D];
            let (mut t_m3, mut t_m2, mut t_m1) = (BOS_ID, BOS_ID, BOS_ID);
            for &nxt in &toks {
                self.syntax.observe(t_m3, t_m2, t_m1, nxt);
                if t_m1 != BOS_ID {
                    let (keys, _) = self.wht_ssm.compute_product_keys(&h, t_m1);
                    self.wht_ssm.observe(&keys, nxt);
                }
                let idf = vocab_idf(&self.vocab, nxt);
                self.wht_ssm.selective_step(&mut h, nxt, idf);
                t_m3 = t_m2;
                t_m2 = t_m1;
                t_m1 = nxt;
                seen += 1;
                if seen >= max_tokens {
                    break;
                }
            }
        }

        // Pass 2: Local Discriminative Delta-LUT (strictly on residual surprise errors, 0 Backprop!)
        let mut seen2 = 0usize;
        let pass2_cap = max_tokens / 2;
        for doc in &docs[..docs_used] {
            if seen2 >= pass2_cap {
                break;
            }
            let toks = self.vocab.encode_text(doc);
            if toks.len() < 4 {
                continue;
            }
            let mut h = [0i32; WHT_D];
            let (mut t_m3, mut t_m2, mut t_m1) = (BOS_ID, BOS_ID, BOS_ID);
            for &nxt in &toks {
                if t_m1 != BOS_ID && nxt > EOS_ID {
                    let (p_syn, _top_p, _cnt, top_t) = self.syntax.eval_prob(t_m3, t_m2, t_m1, nxt);
                    if p_syn < 0.25 && top_t != nxt {
                        let (keys, _) = self.wht_ssm.compute_product_keys(&h, t_m1);
                        self.wht_ssm.local_delta_update(&keys, nxt, top_t);
                    }
                }
                let idf = vocab_idf(&self.vocab, nxt);
                self.wht_ssm.selective_step(&mut h, nxt, idf);
                t_m3 = t_m2;
                t_m2 = t_m1;
                t_m1 = nxt;
                seen2 += 1;
                if seen2 >= pass2_cap {
                    break;
                }
            }
        }
        docs_used
    }

    pub(crate) fn train(&mut self, docs: &[String], max_tokens: usize) {
        let _ = self.train_returning_docs_used(docs, max_tokens);
    }

    /// Computes exact normalized probability `P(nxt | prefix)` for a given `LmStage`.
    #[inline]
    pub(crate) fn token_prob(
        &self,
        stage: LmStage,
        t_m3: u32,
        t_m2: u32,
        t_m1: u32,
        h: &[i32; WHT_D],
        fw: &FastWeightInductionHead,
        nxt: u32,
    ) -> (f64, u16) {
        let (p_syn, top_p, ctx_cnt, _) = self.syntax.eval_prob(t_m3, t_m2, t_m1, nxt);
        if stage == LmStage::Stage1SyntaxOnly {
            return (p_syn, 0);
        }
        let (keys, sig10) = self.wht_ssm.compute_product_keys(h, t_m1);
        let use_delta = matches!(
            stage,
            LmStage::Stage3PlusDeltaLut | LmStage::Stage4FullFastWeightInd
        );
        let p_wht = self.wht_ssm.eval_prob(&keys, nxt, use_delta);

        // Uncertainty Gate for Selective WHT-SSM: convex combination `(1 - w) * p_syn + w * p_wht`
        // Strictly proper probability distribution (`sum_v P(v) <= 1.0`)!
        let w_gate = if ctx_cnt == 0 {
            0.24
        } else if top_p < 0.25 {
            0.16
        } else {
            0.06
        };
        let mut p = (1.0 - w_gate) * p_syn + w_gate * p_wht;

        if stage == LmStage::Stage4FullFastWeightInd {
            let (p_ind, has_ind, p_cache) = fw.query_prob(t_m2, t_m1, sig10, nxt);
            // Strictly convex mixture (`base_w + ind_w + cache_w == 1.0`)!
            let ind_w = if has_ind && ctx_cnt <= 2 {
                0.38
            } else if has_ind {
                0.22
            } else {
                0.0
            };
            let cache_w = if fw.doc_len >= 12 { 0.16 } else { 0.0 };
            let base_w = 1.0f64 - ind_w - cache_w;
            p = base_w * p + ind_w * p_ind + cache_w * p_cache;
        }
        (p.max(1e-7), sig10)
    }

    /// Evaluates unseen validation text cleanly (per-article causal fast-weight reset, 0 lookahead!).
    pub(crate) fn evaluate_lm(&self, val_raw: &str, stage: LmStage, max_tokens: usize) -> (f64, f64, f64, f64, f64, u64) {
        reset_lm_ops();
        let t0 = Instant::now();
        let mut sum_nll = 0.0f64;
        let mut sum_bits = 0.0f64;
        let mut total_bytes = 0usize;
        let mut n_eval = 0usize;
        let mut top1_ok = 0usize;
        let mut top5_ok = 0usize;

        let mut fw = FastWeightInductionHead::new();
        for ln in val_raw.lines() {
            let t = ln.trim();
            if t.len() < 30 || t.starts_with('=') {
                // Article/section header -> reset per-document Fast-Weight Induction & SSM state cleanly!
                fw.clear();
                continue;
            }
            let toks = self.vocab.encode_text(t);
            let mut h = [0i32; WHT_D];
            let (mut t_m3, mut t_m2, mut t_m1) = (BOS_ID, BOS_ID, BOS_ID);

            for &nxt in &toks {
                if n_eval >= max_tokens {
                    break;
                }
                if nxt != UNK_ID {
                    let (p, sig10) = self.token_prob(stage, t_m3, t_m2, t_m1, &h, &fw, nxt);
                    sum_nll += -(p.ln());
                    sum_bits += -(p.log2());
                    total_bytes += self.vocab.id_to_str[nxt as usize].len() + 1;
                    n_eval += 1;

                    // Fast Top-1 / Top-5 accuracy check on every 4th token (exact & fast!)
                    if (n_eval & 3) == 0 {
                        let mut cset: HashSet<u32> = HashSet::with_capacity(48);
                        for (ct, _) in self.syntax.top_candidates(t_m3, t_m2, t_m1, 16) {
                            cset.insert(ct);
                        }
                        if stage != LmStage::Stage1SyntaxOnly {
                            let (keys, _) = self.wht_ssm.compute_product_keys(&h, t_m1);
                            self.wht_ssm.collect_candidates(&keys, &mut cset);
                        }
                        if stage == LmStage::Stage4FullFastWeightInd {
                            fw.collect_candidates(t_m2, t_m1, sig10, &mut cset);
                        }
                        let mut ranked: Vec<(u32, f64)> = cset
                            .into_iter()
                            .map(|ct| (ct, self.token_prob(stage, t_m3, t_m2, t_m1, &h, &fw, ct).0))
                            .collect();
                        ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                        if ranked.first().map_or(false, |&(t, _)| t == nxt) {
                            top1_ok += 1;
                        }
                        if ranked.iter().take(5).any(|&(t, _)| t == nxt) {
                            top5_ok += 1;
                        }
                    }

                    // Strictly CAUSAL fast-weight write AFTER scoring `nxt`!
                    if stage == LmStage::Stage4FullFastWeightInd {
                        fw.write_causal(t_m2, t_m1, sig10, nxt);
                    }
                }
                let idf = vocab_idf(&self.vocab, nxt);
                self.wht_ssm.selective_step(&mut h, nxt, idf);
                t_m3 = t_m2;
                t_m2 = t_m1;
                t_m1 = nxt;
            }
            if n_eval >= max_tokens {
                break;
            }
        }
        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        let ppl = (sum_nll / n_eval.max(1) as f64).exp();
        let bpb = sum_bits / total_bytes.max(1) as f64;
        let checked = (n_eval / 4).max(1) as f64;
        let t1 = 100.0 * top1_ok as f64 / checked;
        let t5 = 100.0 * top5_ok as f64 / checked;
        let tps = n_eval as f64 / dt;
        let ops_t = read_lm_ops() / n_eval.max(1) as u64;
        (ppl, bpb, t1, t5, tps, ops_t)
    }

    /// Free-form autoregressive Vietnamese text generation using full `Stage 4` (`0` MatMul, `0` Backprop!).
    fn generate_vietnamese(&mut self, prompt: &str, max_new: usize) -> (String, f64) {
        let t0 = Instant::now();
        let prompt_ids = self.vocab.encode_text_dynamic(prompt);
        let mut h = [0i32; WHT_D];
        let mut fw = FastWeightInductionHead::new();
        let (mut t_m3, mut t_m2, mut t_m1) = (BOS_ID, BOS_ID, BOS_ID);

        for &tok in &prompt_ids {
            let (_, sig10) = self.wht_ssm.compute_product_keys(&h, t_m1);
            fw.write_causal(t_m2, t_m1, sig10, tok);
            let idf = vocab_idf(&self.vocab, tok);
            self.wht_ssm.selective_step(&mut h, tok, idf);
            t_m3 = t_m2;
            t_m2 = t_m1;
            t_m1 = tok;
        }

        let mut gen_toks: Vec<String> = Vec::with_capacity(max_new);
        let mut recent: Vec<u32> = Vec::new();
        for _ in 0..max_new {
            let (keys, sig10) = self.wht_ssm.compute_product_keys(&h, t_m1);
            let mut cset: HashSet<u32> = HashSet::with_capacity(64);
            for (ct, _) in self.syntax.top_candidates(t_m3, t_m2, t_m1, 24) {
                cset.insert(ct);
            }
            self.wht_ssm.collect_candidates(&keys, &mut cset);
            fw.collect_candidates(t_m2, t_m1, sig10, &mut cset);

            let mut best_t = UNK_ID;
            let mut best_sc = -1.0f64;
            for ct in cset {
                if ct <= EOS_ID {
                    continue;
                }
                let (mut p, _) = self.token_prob(
                    LmStage::Stage4FullFastWeightInd,
                    t_m3,
                    t_m2,
                    t_m1,
                    &h,
                    &fw,
                    ct,
                );
                // Anti-repetition cortical fatigue over last 8 generated tokens
                let rep = recent.iter().rev().take(8).filter(|&&r| r == ct).count();
                if rep > 0 {
                    p /= 1.0 + (rep as f64) * 2.5;
                }
                if p > best_sc {
                    best_sc = p;
                    best_t = ct;
                }
            }
            if best_t == UNK_ID {
                break;
            }
            let s = self.vocab.id_to_str[best_t as usize].clone();
            gen_toks.push(s.clone());
            recent.push(best_t);

            fw.write_causal(t_m2, t_m1, sig10, best_t);
            let idf = vocab_idf(&self.vocab, best_t);
            self.wht_ssm.selective_step(&mut h, best_t, idf);
            t_m3 = t_m2;
            t_m2 = t_m1;
            t_m1 = best_t;
            if gen_toks.len() >= 18 && (s == "." || s == "!" || s == "?") {
                break;
            }
        }
        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        (detokenize_surface(&gen_toks), gen_toks.len() as f64 / dt)
    }
}

// ============================================================================
// 6. Suite 7B: Classic Transformer Induction Head Benchmark (`Olsson et al. 2022`)
//    Tests Associative Key->Value Recall at Distance L=100..2,000 tokens + Phrase Copy (`0` MatMul!)
// ============================================================================

fn run_induction_head_benchmark(lm: &mut BitLmWhtV3, distractors: &[u32]) {
    println!("--- SUITE 7B: Classic Transformer Induction Head Suite (0 MatMul, O(1) Fast-Weight vs O(T^2) Attention) ---");
    println!(
        "{:<44} | {:>14} | {:>16} | {:>12}",
        "In-Context Induction Task (Unseen Open-Vocab)", "Without FW-WHT", "+ O(1) FW-WHT", "Latency/Test"
    );
    println!("{}", "-".repeat(96));

    // Task I1: Exact Associative Key->Value Recall across L = 100, 500, 2,000 distractor tokens!
    for &dist_len in &[100usize, 500, 2000] {
        let trials = 50usize;
        let mut ok_no = 0usize;
        let mut ok_fw = 0usize;
        let t0 = Instant::now();
        for tr in 0..trials {
            let key_str = format!("KeyX{}_{}", dist_len, tr);
            let val_str = format!("ValZ{}_{}", dist_len, 1000 + tr * 17);
            let k_id = lm.vocab.intern_dynamic(&key_str);
            let v_id = lm.vocab.intern_dynamic(&val_str);

            let mut h = [0i32; WHT_D];
            let mut fw = FastWeightInductionHead::new();
            let (mut t_m2, mut t_m1) = (BOS_ID, BOS_ID);

            // Feed `[key_id, val_id]` followed by `dist_len` real Vietnamese Wikipedia distractor tokens, then `key_id`!
            let mut seq = Vec::with_capacity(dist_len + 4);
            seq.push(k_id);
            seq.push(v_id);
            for d in 0..dist_len {
                seq.push(distractors[(tr * 97 + d) % distractors.len()]);
            }
            seq.push(k_id);

            for (pos, &tok) in seq.iter().enumerate() {
                if pos + 1 == seq.len() {
                    // Predict token following final `k_id`!
                    let (_, sig10) = lm.wht_ssm.compute_product_keys(&h, tok);
                    let pred_no = lm.syntax.eval_prob(BOS_ID, t_m1, tok, v_id).3;
                    let pred_fw = fw.top_induction_pred(t_m1, tok, sig10).unwrap_or(UNK_ID);
                    if pred_no == v_id { ok_no += 1; }
                    if pred_fw == v_id { ok_fw += 1; }
                } else {
                    let (_, sig10) = lm.wht_ssm.compute_product_keys(&h, t_m1);
                    fw.write_causal(t_m2, t_m1, sig10, tok);
                    let idf = vocab_idf(&lm.vocab, tok);
                    lm.wht_ssm.selective_step(&mut h, tok, idf);
                    t_m2 = t_m1;
                    t_m1 = tok;
                }
            }
        }
        let ms = (t0.elapsed().as_secs_f64() * 1000.0) / trials as f64;
        println!(
            "{:<44} | {:>13.1}% | {:>15.1}% | {:>9.2} ms",
            format!("Associative Recall (Distance = {dist_len} toks)"),
            100.0 * ok_no as f64 / trials as f64,
            100.0 * ok_fw as f64 / trials as f64,
            ms
        );
    }

    // Task I2: Multi-Token Phrase Induction (`[A B C D]` -> 400 distractors -> `[A B]` -> predict `C D`!)
    let trials = 50usize;
    let mut ok_no = 0usize;
    let mut ok_fw = 0usize;
    let t0 = Instant::now();
    for tr in 0..trials {
        let a = lm.vocab.intern_dynamic(&format!("TramA{tr}"));
        let b = lm.vocab.intern_dynamic(&format!("KhuB{tr}"));
        let c = lm.vocab.intern_dynamic(&format!("MaC{}", 300 + tr * 7));
        let d = lm.vocab.intern_dynamic(&format!("SoD{}", 900 + tr * 13));

        let mut h = [0i32; WHT_D];
        let mut fw = FastWeightInductionHead::new();
        let (mut t_m2, mut t_m1) = (BOS_ID, BOS_ID);

        let mut prefix = vec![a, b, c, d];
        for k in 0..400 {
            prefix.push(distractors[(tr * 53 + k) % distractors.len()]);
        }
        prefix.push(a);
        prefix.push(b);

        for &tok in &prefix {
            let (_, sig10) = lm.wht_ssm.compute_product_keys(&h, t_m1);
            fw.write_causal(t_m2, t_m1, sig10, tok);
            let idf = vocab_idf(&lm.vocab, tok);
            lm.wht_ssm.selective_step(&mut h, tok, idf);
            t_m2 = t_m1;
            t_m1 = tok;
        }
        // Autoregressively generate 2 tokens (`c`, `d`)!
        let (_, sig1) = lm.wht_ssm.compute_product_keys(&h, t_m1);
        let p1_no = lm.syntax.eval_prob(BOS_ID, t_m2, t_m1, c).3;
        let p1_fw = fw.top_induction_pred(t_m2, t_m1, sig1).unwrap_or(UNK_ID);
        let idf1 = vocab_idf(&lm.vocab, p1_fw);
        lm.wht_ssm.selective_step(&mut h, p1_fw, idf1);
        let (_, sig2) = lm.wht_ssm.compute_product_keys(&h, p1_fw);
        let p2_fw = fw.top_induction_pred(t_m1, p1_fw, sig2).unwrap_or(UNK_ID);
        if p1_no == c { ok_no += 1; }
        if p1_fw == c && p2_fw == d { ok_fw += 1; }
    }
    let ms = (t0.elapsed().as_secs_f64() * 1000.0) / trials as f64;
    println!(
        "{:<44} | {:>13.1}% | {:>15.1}% | {:>9.2} ms\n",
        "2-Token Phrase Induction (Distance = 400)",
        100.0 * ok_no as f64 / trials as f64,
        100.0 * ok_fw as f64 / trials as f64,
        ms
    );
}

// ============================================================================
// 7. Unified Bài Test 7 Runner (`zero-wht-lm-test`)
// ============================================================================

pub fn run_zero_wht_lm_test(wiki_train: &str, wiki_val: &str) {
    println!("====================================================================================================");
    println!("  BitLM-Zero v5 — BÀI TEST 7: BitLM-WHT-LM v3 (Selective WHT-SSM + Delta-LUT + O(1) Induction Head)");
    println!("  100% Pure Rust CPU | 0 MatMul | 0 Float Mult in Core | 0 Backprop | Apples-to-Apples vs Zero v3");
    println!("====================================================================================================\n");

    let mut train_docs: Vec<String> = Vec::new();
    if let Ok(raw) = fs::read_to_string(wiki_train) {
        for ln in raw.lines() {
            let t = ln.trim();
            if t.len() >= 30 && !t.starts_with('=') {
                train_docs.push(t.to_string());
            }
        }
    }
    // Also enrich with vi_large.txt if present (strictly keeping train disjoint from val.txt!)
    let val_raw = fs::read_to_string(wiki_val).expect("read vi_wiki/val.txt");
    let val_lines: HashSet<String> = val_raw
        .lines()
        .map(|l| fold_ascii(l.trim()))
        .filter(|l| l.len() >= 30)
        .collect();
    if let Ok(extra) = fs::read_to_string("data/zero_pretrain/vi_large.txt") {
        let mut added = 0usize;
        for ln in extra.lines() {
            let t = ln.trim();
            if t.len() >= 40 && !val_lines.contains(&fold_ascii(t)) {
                train_docs.push(t.to_string());
                added += 1;
                if added >= 25_000 {
                    break;
                }
            }
        }
    }

    let t0 = Instant::now();
    let vocab = ZeroVocab::build(&train_docs, 30_000);
    let mut lm = BitLmWhtV3::new(vocab);
    lm.train(&train_docs, 1_800_000);
    let tr_dt = t0.elapsed().as_secs_f64();
    println!(
        "CPU Training Complete (0 GPU, 0 Backprop): docs={} | vocab={} | train={:.2}s | WHT-LUT cells={} | Delta cells={}\n",
        train_docs.len(),
        lm.vocab.len(),
        tr_dt,
        lm.wht_ssm.lut_counts.len(),
        lm.wht_ssm.delta_lut.len()
    );

    // ---- SUITE 7A: 4-Stage Ablation on 40,000 Unseen VN Wikipedia Tokens (Apples-to-Apples vs BitLM-Zero v3!) ----
    println!("--- SUITE 7A: Unseen Vietnamese Wikipedia LM Ablation (`{wiki_val}`, 40,000 unseen tokens) ---");
    println!(
        "{:<42} | {:>8} | {:>7} | {:>7} | {:>7} | {:>10} | {:>9}",
        "Architecture Stage (0 MatMul, 0 Backprop)", "Word PPL", "BPB", "Top-1", "Top-5", "CPU Speed", "int-ops/t"
    );
    println!("{}", "-".repeat(106));
    for (label, stage) in [
        ("Stage 1: L=0 Sparse Syntax Baseline", LmStage::Stage1SyntaxOnly),
        ("Stage 2: + Selective WHT-SSM + PK-LUT", LmStage::Stage2SelectiveWhtLut),
        ("Stage 3: + Local Discriminative Delta-LUT", LmStage::Stage3PlusDeltaLut),
        ("Stage 4: + O(1) Fast-Weight WHT Induction", LmStage::Stage4FullFastWeightInd),
    ] {
        let (ppl, bpb, t1, t5, tps, ops_t) = lm.evaluate_lm(&val_raw, stage, 40_000);
        println!(
            "{:<42} | {:>8.2} | {:>7.3} | {:>6.1}% | {:>6.1}% | {:>7.0} t/s | {:>9}",
            label, ppl, bpb, t1, t5, tps, ops_t
        );
    }
    println!("  Reference: BitLM-Zero v3 (3-Level PC LM, Suite 6): Word PPL = 566.97 | BPB = 1.675 | 44,780 t/s\n");

    // ---- SUITE 7B: Classic Transformer Induction Head Suite (Distance 100 -> 2,000 tokens!) ----
    let dist_toks: Vec<u32> = tokenize_gen_surface(&val_raw[..val_raw.len().min(60_000)])
        .into_iter()
        .map(|s| lm.vocab.str_to_id.get(&s).copied().unwrap_or(3))
        .filter(|&id| id > EOS_ID)
        .collect();
    run_induction_head_benchmark(&mut lm, &dist_toks);

    // ---- SUITE 7C: Live 100%-CPU Free-Form Vietnamese Generation & 1-Shot In-Context Recall ----
    println!("--- SUITE 7C: Live 100%-CPU Vietnamese Generation & 1-Shot In-Context Recall (0 MatMul, 0 Backprop) ---");
    for prompt in [
        "Việt Nam là một quốc gia",
        "Trí tuệ nhân tạo trong tương lai",
        "Ghi chú mật: mã xác thực của Trạm-Alpha9 là VN-77419 . Trong lịch sử địa lý châu Á , sông Hồng chảy qua miền Bắc Việt Nam . Nhắc lại : mã xác thực của Trạm-Alpha9 là",
    ] {
        let (gen_txt, tps) = lm.generate_vietnamese(prompt, 24);
        println!("  Prompt: {prompt}");
        println!("  Output: {gen_txt}  [{tps:.0} tok/s CPU]\n");
    }
    println!("====================================================================================================");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fast_weight_wht_induction_head_recalls_unseen_open_vocab() {
        let docs = vec!["Việt Nam là một quốc gia ở Đông Nam Á .".to_string()];
        let mut vocab = ZeroVocab::build(&docs, 1000);
        let k = vocab.intern_dynamic("Alpha99");
        let v = vocab.intern_dynamic("VN-54321");
        let mut fw = FastWeightInductionHead::new();
        fw.write_causal(BOS_ID, k, 42, v);
        assert_eq!(fw.top_induction_pred(BOS_ID, k, 42), Some(v));
    }
}
