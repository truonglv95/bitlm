//! BitLM-Zero v5 — Bài Test 1: "THE DEPTH SCALING GAUNTLET"
//!
//! Strictly **100% Pure Rust CPU | 0 Dense MatMul | 0 Backpropagation | 0 External Crates**.
//!
//! Scientifically compares **4 distinct 0-Backprop, 0-MatMul deep sparse local learning rules**
//! across depths `L = 1, 2, 4, 8` sparse dendritic `$k$-WTA` cortical layers (`D=256, k=24`,
//! `9.4%` active sparsity, bounded fanout `F=24` = `<= 576` int-ops/layer — `>110x` fewer ops
//! than dense `256x256` MatMul, zero floating-point MatMul!) against an honest `L = 0` linear
//! sparse baseline:
//!   1. **Sparse DFA**    (3-Factor Direct Feedback Alignment — postsynaptic-gated random feedback)
//!   2. **Sparse FF**     (Contrastive Forward-Forward — strictly layer-local sparse Goodness)
//!   3. **Multi-Tick PC** (Biological Predictive Coding Settling — `R=3` equilibrium difference nudging)
//!   4. **Sparse LTP**    (Local Difference Target Propagation — locally trained denoising sparse inverse `G_l`)
//!
//! Evaluated across 4 progressive suites designed to expose fake depth gains:
//!   - **Suite A1:** Non-linear Latent XOR + 3 Distractor Slots (`L=0` provably `50.0%`, needs `L >= 1`)
//!   - **Suite A2:** 2-Level Hierarchical Compositional 4-Way XOR-Tree + Distractors (`L=0` AND 2-way features provably `50.0%`, tests deep hierarchy `L >= 2`)
//!   - **Suite B:**  Real Human-Translated Vietnamese NLI (`XNLI-vi`: `6,000` train / `1,500` held-out test, 3-class)
//!   - **Suite C:**  Real Vietnamese Reading Comprehension (`UIT-ViQuAD 2.0`: `2,500` train / `500` unseen VN Wiki val)
//!     testing the winning deep local rule(s) at `L = 0, 1, 2, 4, 8` layers!

use std::collections::{HashMap, HashSet};
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::zero_brain::CorticalBrain;
use crate::zero_v2::{
    SparseMarginLearner, ViquadItem, fnv1a64, fold_ascii, load_viquad, mix64, pair_hash,
    split_sentences, tokenize_words, triple_hash,
};

// ============================================================================
// 0. Op Counter & Sparse Dendritic k-WTA Cortical Layer (0 MatMul!)
// ============================================================================

static DEPTH_INT_OPS: AtomicU64 = AtomicU64::new(0);

#[inline(always)]
fn reset_dops() {
    DEPTH_INT_OPS.store(0, Ordering::Relaxed);
}

#[inline(always)]
fn read_dops() -> u64 {
    DEPTH_INT_OPS.load(Ordering::Relaxed)
}

#[inline(always)]
fn add_dops(n: u64) {
    DEPTH_INT_OPS.fetch_add(n, Ordering::Relaxed);
}

const CORT_D: usize = 256;
const CORT_K: usize = 24;
const MAX_FANOUT: usize = 24;

/// Deterministic sparse SDR (`k` sorted unique bits in `0..dim`) from seed.
fn det_sdr(dim: usize, k: usize, seed: u64) -> Vec<u16> {
    let mut used = HashSet::with_capacity(k * 2);
    let mut out = Vec::with_capacity(k);
    let mut st = mix64(seed ^ 0x9E37_79B9_7F4A_7C15);
    while out.len() < k {
        st = mix64(st);
        let b = (st as usize % dim) as u16;
        if used.insert(b) {
            out.push(b);
        }
    }
    out.sort_unstable();
    out
}

/// Projects arbitrary sparse `(feature_hash, val)` vector into an initial `k`-bit SDR (`0` MatMul).
/// Positive hash projection preserves every slot's distinct bit-code without sign cancellation!
fn project_feats_to_sdr(feats: &[(u64, i32)], dim: usize, k: usize) -> Vec<u16> {
    let mut votes = [0i32; CORT_D];
    let mut touched = Vec::with_capacity(128);
    let bits_per_feat = if feats.len() <= 8 { 4 } else { 3 };
    for &(fh, val) in feats {
        if val == 0 {
            continue;
        }
        let mut st = mix64(fh ^ 0x517C_C1B7_2722_0A95);
        for _ in 0..bits_per_feat {
            st = mix64(st);
            let idx = st as usize % dim;
            if votes[idx] == 0 {
                touched.push(idx as u16);
            }
            votes[idx] += val.abs() * 4;
        }
        add_dops(bits_per_feat as u64);
    }
    select_kwta_from_votes(&votes, &touched, k, None).0
}

/// Returns `(winners_top_k, runner_ups_next_k)` sorted by neuron ID.
#[inline]
fn select_kwta_from_votes(
    votes: &[i32; CORT_D],
    touched: &[u16],
    k: usize,
    homeo: Option<&[i32; CORT_D]>,
) -> (Vec<u16>, Vec<u16>) {
    let mut cands: Vec<(u16, i32)> = if touched.len() >= k {
        touched
            .iter()
            .map(|&b| {
                let pen = homeo.map_or(0, |h| h[b as usize] >> 8);
                (b, votes[b as usize] - pen)
            })
            .collect()
    } else {
        (0..CORT_D as u16)
            .map(|b| {
                let pen = homeo.map_or(0, |h| h[b as usize] >> 8);
                (b, votes[b as usize] - pen)
            })
            .collect()
    };
    cands.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));

    let w_end = k.min(cands.len());
    let r_end = (k * 2).min(cands.len());
    let mut winners: Vec<u16> = cands[..w_end].iter().map(|&(b, _)| b).collect();
    let mut runners: Vec<u16> = cands[w_end..r_end]
        .iter()
        .filter(|&&(_, v)| v > 0)
        .map(|&(b, _)| b)
        .collect();
    winners.sort_unstable();
    runners.sort_unstable();
    (winners, runners)
}

#[inline]
fn select_kwta_full(votes: &[i32; CORT_D], k: usize) -> Vec<u16> {
    let mut cands: [(u16, i32); CORT_D] = [(0, 0); CORT_D];
    for i in 0..CORT_D {
        cands[i] = (i as u16, votes[i]);
    }
    cands.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut out: Vec<u16> = cands[..k].iter().map(|&(b, _)| b).collect();
    out.sort_unstable();
    out
}

/// One sparse dendritic cortical layer (`D=256`, bounded fanout `MAX_FANOUT=24` per active neuron).
/// Pure nonlinear coincidence detection (`NO` identity skip inside $k$-WTA competition!).
#[derive(Clone)]
struct SparseCorticalLayer {
    k: usize,
    /// Forward sparse synapses: `in_bit -> [(out_bit, weight_i16)]`
    w_fwd: Vec<Vec<(u16, i16)>>,
    /// Local generative / inverse sparse synapses: `upper_bit -> [(lower_bit, weight_i16)]`
    w_inv: Vec<Vec<(u16, i16)>>,
    /// Per-neuron firing threshold / bias (`i16`)
    bias: [i16; CORT_D],
    /// Homeostatic excitability counter (prevents dead neurons at deep layers)
    homeo: [i32; CORT_D],
}

impl SparseCorticalLayer {
    fn new(k: usize, seed: u64) -> Self {
        let mut w_fwd = vec![Vec::with_capacity(MAX_FANOUT); CORT_D];
        let mut w_inv = vec![Vec::with_capacity(MAX_FANOUT); CORT_D];
        let mut st = mix64(seed);
        // Initialize each input neuron with 16 sparse signed synapses (+8 / -6) so random
        // multi-input coincidence detectors immediately win k-WTA competition!
        for i in 0..CORT_D {
            let mut used = HashSet::with_capacity(32);
            for _ in 0..16 {
                st = mix64(st);
                let j = (st as usize % CORT_D) as u16;
                if used.insert(j) {
                    let wt = if (st >> 62) & 1 == 0 { 8i16 } else { -6i16 };
                    w_fwd[i].push((j, wt));
                    if w_inv[j as usize].len() < MAX_FANOUT {
                        w_inv[j as usize].push((i as u16, wt));
                    }
                }
            }
        }
        Self {
            k,
            w_fwd,
            w_inv,
            bias: [0; CORT_D],
            homeo: [0; CORT_D],
        }
    }

    /// Pure nonlinear sparse dendritic forward pass:
    /// `votes[j] = bias[j] + sum_{i in a_in} w_fwd[i -> j]`, then `k`-WTA!
    /// Returns `(winners, runner_ups, raw_votes, goodness)`.
    fn forward(&self, a_in: &[u16], use_homeo: bool) -> (Vec<u16>, Vec<u16>, [i32; CORT_D], i32) {
        let mut votes = [0i32; CORT_D];
        let mut touched = Vec::with_capacity(224);
        let mut seen = [false; CORT_D];
        for &b in a_in {
            for &(out_b, wt) in &self.w_fwd[b as usize] {
                let oi = out_b as usize;
                if !seen[oi] {
                    seen[oi] = true;
                    votes[oi] = self.bias[oi] as i32;
                    touched.push(out_b);
                }
                votes[oi] += wt as i32;
            }
            add_dops(self.w_fwd[b as usize].len() as u64);
        }
        let (winners, runners) = select_kwta_from_votes(
            &votes,
            &touched,
            self.k,
            if use_homeo { Some(&self.homeo) } else { None },
        );
        // Goodness = sum of squared positive pre-activations over winners (scaled down to avoid overflow)
        let goodness: i32 = winners
            .iter()
            .map(|&b| {
                let v = votes[b as usize].max(0).min(200);
                (v * v) >> 4
            })
            .sum();
        (winners, runners, votes, goodness)
    }

    /// Accumulates signed top-down / inverse projection `scale * W_inv(a_upper)` into `out_votes`.
    fn add_inv_votes(&self, a_upper: &[u16], scale: i32, out_votes: &mut [i32; CORT_D]) {
        for &u in a_upper {
            for &(low_b, wt) in &self.w_inv[u as usize] {
                out_votes[low_b as usize] += scale * (wt as i32);
            }
            add_dops(self.w_inv[u as usize].len() as u64);
        }
    }

    /// Reconstructs lower SDR via `W_inv(a_upper)`.
    fn project_inv(&self, a_upper: &[u16]) -> Vec<u16> {
        let mut votes = [0i32; CORT_D];
        self.add_inv_votes(a_upper, 1, &mut votes);
        select_kwta_full(&votes, self.k)
    }

    /// Strictly 3-factor local Hebbian synaptic update on `W_fwd`:
    /// Strengthens `a_in -> pos_targets` (`+lr`) and weakens `a_in -> neg_targets` (`-lr`).
    fn local_update_fwd(&mut self, a_in: &[u16], pos_targets: &[u16], neg_targets: &[u16], lr: i16) {
        if pos_targets.is_empty() && neg_targets.is_empty() {
            return;
        }
        for &p in pos_targets {
            self.bias[p as usize] = self.bias[p as usize].saturating_add(1).min(40);
        }
        for &n in neg_targets {
            if !pos_targets.contains(&n) {
                self.bias[n as usize] = self.bias[n as usize].saturating_sub(1).max(-40);
            }
        }
        for &i in a_in {
            let syn = &mut self.w_fwd[i as usize];
            for &p in pos_targets {
                if let Some(e) = syn.iter_mut().find(|(o, _)| *o == p) {
                    e.1 = e.1.saturating_add(lr).min(120);
                } else if syn.len() < MAX_FANOUT {
                    syn.push((p, lr));
                } else if let Some((mi, _)) = syn.iter().enumerate().min_by_key(|(_, (_, w))| w.abs()) {
                    if syn[mi].1.abs() <= lr * 2 {
                        syn[mi] = (p, lr);
                    }
                }
            }
            for &n in neg_targets {
                if pos_targets.contains(&n) {
                    continue;
                }
                if let Some(e) = syn.iter_mut().find(|(o, _)| *o == n) {
                    e.1 = e.1.saturating_sub(lr).max(-120);
                } else if syn.len() < MAX_FANOUT {
                    syn.push((n, -lr));
                }
            }
            add_dops((pos_targets.len() + neg_targets.len()) as u64);
        }
    }

    /// Strictly local Hebbian update on inverse/generative synapses `W_inv`: maps `a_upper -> target_lower`.
    fn local_update_inv(&mut self, a_upper: &[u16], target_lower: &[u16], pred_lower: &[u16], lr: i16) {
        for &u in a_upper {
            let syn = &mut self.w_inv[u as usize];
            for &t in target_lower {
                if !pred_lower.contains(&t) {
                    if let Some(e) = syn.iter_mut().find(|(o, _)| *o == t) {
                        e.1 = e.1.saturating_add(lr).min(120);
                    } else if syn.len() < MAX_FANOUT {
                        syn.push((t, lr));
                    } else if let Some((mi, _)) = syn.iter().enumerate().min_by_key(|(_, (_, w))| w.abs()) {
                        if syn[mi].1.abs() <= lr * 2 {
                            syn[mi] = (t, lr);
                        }
                    }
                }
            }
            for &p in pred_lower {
                if !target_lower.contains(&p) {
                    if let Some(e) = syn.iter_mut().find(|(o, _)| *o == p) {
                        e.1 = e.1.saturating_sub(lr).max(-120);
                    }
                }
            }
            add_dops(target_lower.len() as u64);
        }
    }
}

// ============================================================================
// 1. The 4 Deep 0-Backprop Competitors + L=0 Baseline Classifier
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LocalDeepRule {
    LinearBaseline, // L = 0 (no hidden layers!)
    SparseDfa,      // 1. 3-Factor Direct Feedback Alignment
    SparseFf,       // 2. Contrastive Forward-Forward (layer-wise Goodness)
    MultiTickPc,    // 3. Biological Multi-Tick Predictive Coding Settling
    SparseLtp,      // 4. Local Difference Target Propagation
}

impl LocalDeepRule {
    fn name(&self) -> &'static str {
        match self {
            Self::LinearBaseline => "L=0 Linear Sparse Margin",
            Self::SparseDfa => "Sparse DFA (3-Factor FA)",
            Self::SparseFf => "Sparse FF (Forward-Forward)",
            Self::MultiTickPc => "Multi-Tick PC (Settling)",
            Self::SparseLtp => "Sparse LTP (Diff TargetProp)",
        }
    }
}

/// Multi-layer sparse cortical classifier supporting all 4 local rules at any depth `L` (`0` MatMul, `0` Backprop!).
pub struct DeepSparseCortex {
    rule: LocalDeepRule,
    n_layers: usize,
    n_classes: usize,
    layers: Vec<SparseCorticalLayer>,
    /// Fixed random feedback signs `B[layer][neuron][class] in {-1, +1}` for 3-Factor Sparse DFA!
    dfa_fb: Vec<Vec<Vec<i8>>>,
    /// Local top-layer readout weights `w_top[class][neuron]` for equilibrium nudging in PC & LTP!
    w_top: Vec<[i16; CORT_D]>,
    /// Sparse label binding SDRs for Forward-Forward (`x_0 ∪ ff_label_sdrs[c]`)
    ff_label_sdrs: Vec<Vec<u16>>,
    /// Multi-class local margin readout heads over input + hierarchical active layers (skip-readout!)
    readout_heads: Vec<SparseMarginLearner>,
    /// Step counter for denoising mask in LTP
    step: u64,
}

impl DeepSparseCortex {
    pub fn new(rule: LocalDeepRule, n_layers: usize, n_classes: usize, seed: u64) -> Self {
        let layers: Vec<SparseCorticalLayer> = (0..n_layers)
            .map(|l| SparseCorticalLayer::new(CORT_K, seed + (l as u64 + 1) * 7919))
            .collect();
        let dfa_fb: Vec<Vec<Vec<i8>>> = (0..n_layers.max(1))
            .map(|l| {
                (0..CORT_D)
                    .map(|j| {
                        (0..n_classes)
                            .map(|c| {
                                let h = mix64(
                                    seed ^ ((l as u64 + 1) * 10007)
                                        ^ ((j as u64 + 1) * 31337)
                                        ^ ((c as u64 + 1) * 99991),
                                );
                                if (h & 1) == 0 { 1i8 } else { -1i8 }
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        // Initialize w_top with small deterministic signed weights so PC & LTP have non-zero initial nudges!
        let mut w_top = vec![[0i16; CORT_D]; n_classes];
        for c in 0..n_classes {
            for j in 0..CORT_D {
                let h = mix64(seed ^ 0x7090_0000 ^ ((c as u64 + 1) * 65537) ^ (j as u64));
                w_top[c][j] = if (h & 1) == 0 { 2 } else { -2 };
            }
        }
        let ff_label_sdrs: Vec<Vec<u16>> = (0..n_classes)
            .map(|c| det_sdr(CORT_D, 10, seed ^ 0xFF00_0000 ^ ((c as u64 + 1) * 31337)))
            .collect();
        let readout_heads = (0..n_classes).map(|_| SparseMarginLearner::new()).collect();
        Self {
            rule,
            n_layers,
            n_classes,
            layers,
            dfa_fb,
            w_top,
            ff_label_sdrs,
            readout_heads,
            step: 0,
        }
    }

    /// Forward pass returning `(acts[0..=L], runners[0..L], votes[0..L], goods[0..L])`.
    fn forward_stack(
        &self,
        a0: &[u16],
        use_homeo: bool,
    ) -> (Vec<Vec<u16>>, Vec<Vec<u16>>, Vec<[i32; CORT_D]>, Vec<i32>) {
        let mut acts = Vec::with_capacity(self.n_layers + 1);
        let mut runners = Vec::with_capacity(self.n_layers);
        let mut votes = Vec::with_capacity(self.n_layers);
        let mut goods = Vec::with_capacity(self.n_layers);
        acts.push(a0.to_vec());
        for l in 0..self.n_layers {
            let (next_a, next_r, v, g) = self.layers[l].forward(&acts[l], use_homeo);
            acts.push(next_a);
            runners.push(next_r);
            votes.push(v);
            goods.push(g);
        }
        (acts, runners, votes, goods)
    }

    /// Extracts sparse readout features from input + ALL deep cortical layers + top-assembly pairs!
    fn extract_readout_feats(base_feats: &[(u64, i32)], acts: &[Vec<u16>]) -> Vec<(u64, i32)> {
        let mut out = Vec::with_capacity(base_feats.len() + acts.len() * 44);
        out.extend_from_slice(base_feats);
        for (l, a) in acts.iter().enumerate().skip(1) {
            let ltag = 0xE000 + (l as u64) * 17;
            for &b in a {
                out.push((pair_hash(ltag, b as u64, 0), 2));
            }
            // Pairwise sparse cortical assembly conjunctions at EACH layer
            let lim = a.len().min(8);
            for i in 0..lim {
                for j in (i + 1)..lim {
                    out.push((pair_hash(ltag + 1, a[i] as u64, a[j] as u64), 1));
                }
            }
        }
        out
    }

    /// Injects candidate label SDR into input SDR for Forward-Forward (`0` MatMul).
    fn bind_ff_input(&self, a0: &[u16], class_id: usize) -> Vec<u16> {
        let mut merged = a0.to_vec();
        merged.extend_from_slice(&self.ff_label_sdrs[class_id]);
        merged.sort_unstable();
        merged.dedup();
        merged
    }

    /// Nudges top-layer SDR `L` locally using `w_top[gold] - w_top[wrong]` (no static class collapse!).
    fn nudge_top_layer(&self, top_votes: &[i32; CORT_D], gold: usize, wrong: usize, beta: i32) -> Vec<u16> {
        let mut nudged = *top_votes;
        for j in 0..CORT_D {
            let delta = (self.w_top[gold][j] as i32) - (self.w_top[wrong][j] as i32);
            nudged[j] += beta * delta;
        }
        add_dops(CORT_D as u64);
        select_kwta_full(&nudged, CORT_K)
    }

    /// Single training step on `(base_feats, gold_class)` using the selected 0-Backprop rule!
    pub fn train_step(&mut self, base_feats: &[(u64, i32)], gold: usize) {
        self.step += 1;
        if self.rule == LocalDeepRule::LinearBaseline || self.n_layers == 0 {
            let scores: Vec<i64> = (0..self.n_classes)
                .map(|c| self.readout_heads[c].score_live(base_feats))
                .collect();
            let wrong = (0..self.n_classes)
                .filter(|&c| c != gold)
                .max_by_key(|&c| scores[c])
                .unwrap_or(0);
            if scores[gold] - scores[wrong] < 32 {
                self.readout_heads[gold].update_binary(base_feats, 1, 64, 1);
                self.readout_heads[wrong].update_binary(base_feats, -1, 64, 1);
            }
            return;
        }

        let a0 = project_feats_to_sdr(base_feats, CORT_D, CORT_K);

        match self.rule {
            LocalDeepRule::SparseFf => {
                // True Contrastive Forward-Forward (Hinton 2022, 0-MatMul Sparse Edition!)
                // 1. Pick hardest negative class by layer-summed goodness
                let mut best_wrong = (gold + 1) % self.n_classes;
                let mut best_wrong_g = i32::MIN;
                for c in 0..self.n_classes {
                    if c == gold {
                        continue;
                    }
                    let inp_c = self.bind_ff_input(&a0, c);
                    let (_, _, _, gs) = self.forward_stack(&inp_c, false);
                    let sum_g: i32 = gs.iter().sum();
                    if sum_g > best_wrong_g {
                        best_wrong_g = sum_g;
                        best_wrong = c;
                    }
                }
                let inp_pos = self.bind_ff_input(&a0, gold);
                let inp_neg = self.bind_ff_input(&a0, best_wrong);
                let (acts_pos, _, _, g_pos) = self.forward_stack(&inp_pos, true);
                let (acts_neg, _, _, g_neg) = self.forward_stack(&inp_neg, false);

                // 2. Strictly layer-local Goodness contrast (ZERO cross-layer feedback!)
                for l in 0..self.n_layers {
                    if g_pos[l] <= g_neg[l] + 40 {
                        self.layers[l].local_update_fwd(&acts_pos[l], &acts_pos[l + 1], &[], 2);
                        self.layers[l].local_update_fwd(&acts_neg[l], &[], &acts_neg[l + 1], 2);
                        for &b in &acts_pos[l + 1] {
                            self.layers[l].homeo[b as usize] += 1;
                        }
                    }
                }
                // 3. Per-class local readout head over (base_feats + class-conditioned acts)
                let f_pos = Self::extract_readout_feats(base_feats, &acts_pos);
                let f_neg = Self::extract_readout_feats(base_feats, &acts_neg);
                let s_pos = self.readout_heads[gold].score_live(&f_pos);
                let s_neg = self.readout_heads[best_wrong].score_live(&f_neg);
                if s_pos - s_neg < 36 {
                    self.readout_heads[gold].update_binary(&f_pos, 1, 64, 1);
                    self.readout_heads[best_wrong].update_binary(&f_neg, -1, 64, 1);
                }
            }

            LocalDeepRule::SparseDfa => {
                // True 3-Factor Postsynaptic-Gated Direct Feedback Alignment!
                let (acts, runners, _, _) = self.forward_stack(&a0, true);
                let rfeats = Self::extract_readout_feats(base_feats, &acts);
                let scores: Vec<i64> = (0..self.n_classes)
                    .map(|c| self.readout_heads[c].score_live(&rfeats))
                    .collect();
                let wrong = (0..self.n_classes)
                    .filter(|&c| c != gold)
                    .max_by_key(|&c| scores[c])
                    .unwrap_or(0);

                if scores[gold] - scores[wrong] < 36 {
                    self.readout_heads[gold].update_binary(&rfeats, 1, 64, 1);
                    self.readout_heads[wrong].update_binary(&rfeats, -1, 64, 1);

                    // 3-Factor Broadcast: update ONLY active winners & near-threshold runner-ups
                    // modulated by each neuron's FIXED random feedback sign `B[l][j][gold] - B[l][j][wrong]`!
                    for l in 0..self.n_layers {
                        let mut pos_g = Vec::with_capacity(CORT_K);
                        let mut neg_g = Vec::with_capacity(CORT_K);
                        for &j in &acts[l + 1] {
                            let delta = self.dfa_fb[l][j as usize][gold] - self.dfa_fb[l][j as usize][wrong];
                            if delta > 0 {
                                pos_g.push(j);
                            } else if delta < 0 {
                                neg_g.push(j);
                            }
                            self.layers[l].homeo[j as usize] += 1;
                        }
                        // Also recruit near-threshold runner-up neurons whose feedback supports `gold`!
                        for &j in runners[l].iter().take(8) {
                            let delta = self.dfa_fb[l][j as usize][gold] - self.dfa_fb[l][j as usize][wrong];
                            if delta > 0 {
                                pos_g.push(j);
                            }
                        }
                        self.layers[l].local_update_fwd(&acts[l], &pos_g, &neg_g, 2);
                    }
                }
            }

            LocalDeepRule::MultiTickPc => {
                // True Biological Predictive Coding Settling (Equilibrium Difference Nudging!)
                let (free_acts, _, free_votes, _) = self.forward_stack(&a0, true);
                let rfeats = Self::extract_readout_feats(base_feats, &free_acts);
                let scores: Vec<i64> = (0..self.n_classes)
                    .map(|c| self.readout_heads[c].score_live(&rfeats))
                    .collect();
                let wrong = (0..self.n_classes)
                    .filter(|&c| c != gold)
                    .max_by_key(|&c| scores[c])
                    .unwrap_or(0);

                // Always keep top-down generative model `W_inv` calibrated locally on free states!
                for l in 0..self.n_layers {
                    let pred_low = self.layers[l].project_inv(&free_acts[l + 1]);
                    self.layers[l].local_update_inv(&free_acts[l + 1], &free_acts[l], &pred_low, 1);
                }

                if scores[gold] - scores[wrong] < 36 {
                    self.readout_heads[gold].update_binary(&rfeats, 1, 64, 1);
                    self.readout_heads[wrong].update_binary(&rfeats, -1, 64, 1);
                    // Update local top-layer readout weights `w_top`
                    for &j in &free_acts[self.n_layers] {
                        self.w_top[gold][j as usize] = self.w_top[gold][j as usize].saturating_add(1).min(30);
                        self.w_top[wrong][j as usize] = self.w_top[wrong][j as usize].saturating_sub(1).max(-30);
                    }

                    // Clamped Settling Phase (R = 3 relaxation ticks) with EQUILIBRIUM DIFFERENCE NUDGING!
                    let mut settled = free_acts.clone();
                    settled[self.n_layers] =
                        self.nudge_top_layer(&free_votes[self.n_layers - 1], gold, wrong, 2);

                    for _tick in 0..3 {
                        for l in (1..self.n_layers).rev() {
                            // Bottom-up prediction votes from current settled lower layer `l-1`
                            let (_, _, mut votes, _) = self.layers[l - 1].forward(&settled[l - 1], false);
                            // Top-down DIFFERENCE error nudge: `W_inv[l](settled[l+1]) - W_inv[l](free_acts[l+1])`!
                            self.layers[l].add_inv_votes(&settled[l + 1], 2, &mut votes);
                            self.layers[l].add_inv_votes(&free_acts[l + 1], -2, &mut votes);
                            settled[l] = select_kwta_full(&votes, CORT_K);
                        }
                    }

                    // Strictly local contrastive Hebbian update at EVERY layer!
                    for l in 0..self.n_layers {
                        let missing: Vec<u16> = settled[l + 1]
                            .iter()
                            .copied()
                            .filter(|b| !free_acts[l + 1].contains(b))
                            .collect();
                        let extra: Vec<u16> = free_acts[l + 1]
                            .iter()
                            .copied()
                            .filter(|b| !settled[l + 1].contains(b))
                            .collect();
                        self.layers[l].local_update_fwd(&settled[l], &missing, &extra, 2);
                        for &b in &settled[l + 1] {
                            self.layers[l].homeo[b as usize] += 1;
                        }
                    }
                }
            }

            LocalDeepRule::SparseLtp => {
                // True Local Difference Target Propagation (Lee et al. 2015, Sparse 0-MatMul!)
                let (acts, _, votes, _) = self.forward_stack(&a0, true);
                let rfeats = Self::extract_readout_feats(base_feats, &acts);
                let scores: Vec<i64> = (0..self.n_classes)
                    .map(|c| self.readout_heads[c].score_live(&rfeats))
                    .collect();
                let wrong = (0..self.n_classes)
                    .filter(|&c| c != gold)
                    .max_by_key(|&c| scores[c])
                    .unwrap_or(0);

                // Train local inverse decoder `G_l = W_inv[l]` as a DENOISING sparse autoencoder (drop 25% bits!)
                for l in 0..self.n_layers {
                    let drop_mask = mix64(self.step ^ ((l as u64 + 1) * 7919));
                    let noisy_up: Vec<u16> = acts[l + 1]
                        .iter()
                        .enumerate()
                        .filter(|&(idx, _)| ((drop_mask >> (idx & 63)) & 3) != 0)
                        .map(|(_, &b)| b)
                        .collect();
                    let recon = self.layers[l].project_inv(&noisy_up);
                    self.layers[l].local_update_inv(&noisy_up, &acts[l], &recon, 1);
                }

                if scores[gold] - scores[wrong] < 36 {
                    self.readout_heads[gold].update_binary(&rfeats, 1, 64, 1);
                    self.readout_heads[wrong].update_binary(&rfeats, -1, 64, 1);
                    for &j in &acts[self.n_layers] {
                        self.w_top[gold][j as usize] = self.w_top[gold][j as usize].saturating_add(1).min(30);
                        self.w_top[wrong][j as usize] = self.w_top[wrong][j as usize].saturating_sub(1).max(-30);
                    }

                    // Difference Target Propagation (1 top-down pass, ZERO Backprop):
                    // `t_L = nudge(a_L)`; `t_l = kWTA(votes_l + G_l(t_{l+1}) - G_l(a_{l+1}))`!
                    let mut targets: Vec<Vec<u16>> = vec![Vec::new(); self.n_layers + 1];
                    targets[self.n_layers] =
                        self.nudge_top_layer(&votes[self.n_layers - 1], gold, wrong, 2);
                    for l in (1..self.n_layers).rev() {
                        let mut tv = votes[l - 1];
                        self.layers[l].add_inv_votes(&targets[l + 1], 2, &mut tv);
                        self.layers[l].add_inv_votes(&acts[l + 1], -2, &mut tv);
                        targets[l] = select_kwta_full(&tv, CORT_K);
                    }

                    for l in 0..self.n_layers {
                        let missing: Vec<u16> = targets[l + 1]
                            .iter()
                            .copied()
                            .filter(|b| !acts[l + 1].contains(b))
                            .collect();
                        let extra: Vec<u16> = acts[l + 1]
                            .iter()
                            .copied()
                            .filter(|b| !targets[l + 1].contains(b))
                            .collect();
                        self.layers[l].local_update_fwd(&acts[l], &missing, &extra, 2);
                        for &b in &acts[l + 1] {
                            self.layers[l].homeo[b as usize] += 1;
                        }
                    }
                }
            }

            LocalDeepRule::LinearBaseline => unreachable!(),
        }
    }

    /// Predicts class ID (`0..n_classes`) strictly with `0` MatMul!
    pub fn predict(&self, base_feats: &[(u64, i32)]) -> usize {
        if self.rule == LocalDeepRule::LinearBaseline || self.n_layers == 0 {
            return (0..self.n_classes)
                .max_by_key(|&c| self.readout_heads[c].score_avg(base_feats))
                .unwrap_or(0);
        }
        let a0 = project_feats_to_sdr(base_feats, CORT_D, CORT_K);
        if self.rule == LocalDeepRule::SparseFf {
            let mut best_c = 0;
            let mut best_sc = i64::MIN;
            for c in 0..self.n_classes {
                let inp_c = self.bind_ff_input(&a0, c);
                let (acts, _, _, goods) = self.forward_stack(&inp_c, false);
                let f = Self::extract_readout_feats(base_feats, &acts);
                // Combine per-class learned readout + pure layer-summed FF goodness!
                let r_sc = self.readout_heads[c].score_avg(&f);
                let g_sc: i64 = goods.iter().map(|&g| g as i64).sum();
                let tot = r_sc + g_sc * 64;
                if tot > best_sc {
                    best_sc = tot;
                    best_c = c;
                }
            }
            return best_c;
        }
        let (acts, _, _, _) = self.forward_stack(&a0, false);
        let rfeats = Self::extract_readout_feats(base_feats, &acts);
        (0..self.n_classes)
            .max_by_key(|&c| self.readout_heads[c].score_avg(&rfeats))
            .unwrap_or(0)
    }

    /// Expands base features through the trained `L`-layer stack (for Suite C `UIT-ViQuAD`).
    pub fn expand_deep_feats(&self, base_feats: &[(u64, i32)]) -> Vec<(u64, i32)> {
        if self.n_layers == 0 {
            return base_feats.to_vec();
        }
        let a0 = project_feats_to_sdr(base_feats, CORT_D, CORT_K);
        let (acts, _, _, _) = self.forward_stack(&a0, false);
        // Scale deep features cleanly (`1`) so they enrich rather than drown base lexical features!
        let mut out = Vec::with_capacity(base_feats.len() + acts.len() * 32);
        out.extend_from_slice(base_feats);
        for (l, a) in acts.iter().enumerate().skip(1) {
            let ltag = 0xE000 + (l as u64) * 17;
            for &b in a {
                out.push((pair_hash(ltag, b as u64, 0), 1));
            }
        }
        out
    }

    /// 3-Factor / Equilibrium local deep update on `(pos_feats, neg_feats)` pair (for Suite C!).
    pub fn train_pair_step(&mut self, pos_feats: &[(u64, i32)], neg_feats: &[(u64, i32)]) {
        if self.n_layers == 0 {
            return;
        }
        self.step += 1;
        let a0_p = project_feats_to_sdr(pos_feats, CORT_D, CORT_K);
        let a0_n = project_feats_to_sdr(neg_feats, CORT_D, CORT_K);
        let (acts_p, runners_p, votes_p, _) = self.forward_stack(&a0_p, true);
        let (acts_n, _, _, _) = self.forward_stack(&a0_n, false);

        match self.rule {
            LocalDeepRule::SparseDfa => {
                for l in 0..self.n_layers {
                    let mut p_pos = Vec::new();
                    let mut p_neg = Vec::new();
                    for &j in &acts_p[l + 1] {
                        let d = self.dfa_fb[l][j as usize][0] - self.dfa_fb[l][j as usize][1];
                        if d > 0 { p_pos.push(j); } else if d < 0 { p_neg.push(j); }
                    }
                    for &j in runners_p[l].iter().take(6) {
                        if self.dfa_fb[l][j as usize][0] - self.dfa_fb[l][j as usize][1] > 0 {
                            p_pos.push(j);
                        }
                    }
                    self.layers[l].local_update_fwd(&acts_p[l], &p_pos, &p_neg, 1);

                    let mut n_pos = Vec::new();
                    let mut n_neg = Vec::new();
                    for &j in &acts_n[l + 1] {
                        let d = self.dfa_fb[l][j as usize][1] - self.dfa_fb[l][j as usize][0];
                        if d > 0 { n_pos.push(j); } else if d < 0 { n_neg.push(j); }
                    }
                    self.layers[l].local_update_fwd(&acts_n[l], &n_pos, &n_neg, 1);
                }
            }
            LocalDeepRule::SparseFf => {
                for l in 0..self.n_layers {
                    self.layers[l].local_update_fwd(&acts_p[l], &acts_p[l + 1], &[], 1);
                    self.layers[l].local_update_fwd(&acts_n[l], &[], &acts_n[l + 1], 1);
                }
            }
            LocalDeepRule::MultiTickPc => {
                for &j in &acts_p[self.n_layers] {
                    self.w_top[0][j as usize] = self.w_top[0][j as usize].saturating_add(1).min(30);
                }
                for &j in &acts_n[self.n_layers] {
                    self.w_top[1][j as usize] = self.w_top[1][j as usize].saturating_add(1).min(30);
                }
                let mut settled = acts_p.clone();
                settled[self.n_layers] = self.nudge_top_layer(&votes_p[self.n_layers - 1], 0, 1, 2);
                for _ in 0..2 {
                    for l in (1..self.n_layers).rev() {
                        let (_, _, mut v, _) = self.layers[l - 1].forward(&settled[l - 1], false);
                        self.layers[l].add_inv_votes(&settled[l + 1], 2, &mut v);
                        self.layers[l].add_inv_votes(&acts_p[l + 1], -2, &mut v);
                        settled[l] = select_kwta_full(&v, CORT_K);
                    }
                }
                for l in 0..self.n_layers {
                    let missing: Vec<u16> = settled[l + 1].iter().copied().filter(|b| !acts_p[l + 1].contains(b)).collect();
                    let extra: Vec<u16> = acts_p[l + 1].iter().copied().filter(|b| !settled[l + 1].contains(b)).collect();
                    self.layers[l].local_update_fwd(&settled[l], &missing, &extra, 1);
                    let pred_low = self.layers[l].project_inv(&acts_p[l + 1]);
                    self.layers[l].local_update_inv(&acts_p[l + 1], &acts_p[l], &pred_low, 1);
                }
            }
            LocalDeepRule::SparseLtp => {
                for &j in &acts_p[self.n_layers] {
                    self.w_top[0][j as usize] = self.w_top[0][j as usize].saturating_add(1).min(30);
                }
                for &j in &acts_n[self.n_layers] {
                    self.w_top[1][j as usize] = self.w_top[1][j as usize].saturating_add(1).min(30);
                }
                let mut targets: Vec<Vec<u16>> = vec![Vec::new(); self.n_layers + 1];
                targets[self.n_layers] = self.nudge_top_layer(&votes_p[self.n_layers - 1], 0, 1, 2);
                for l in (1..self.n_layers).rev() {
                    let mut tv = votes_p[l - 1];
                    self.layers[l].add_inv_votes(&targets[l + 1], 2, &mut tv);
                    self.layers[l].add_inv_votes(&acts_p[l + 1], -2, &mut tv);
                    targets[l] = select_kwta_full(&tv, CORT_K);
                }
                for l in 0..self.n_layers {
                    let recon = self.layers[l].project_inv(&acts_p[l + 1]);
                    self.layers[l].local_update_inv(&acts_p[l + 1], &acts_p[l], &recon, 1);
                    let missing: Vec<u16> = targets[l + 1].iter().copied().filter(|b| !acts_p[l + 1].contains(b)).collect();
                    let extra: Vec<u16> = acts_p[l + 1].iter().copied().filter(|b| !targets[l + 1].contains(b)).collect();
                    self.layers[l].local_update_fwd(&acts_p[l], &missing, &extra, 1);
                }
            }
            LocalDeepRule::LinearBaseline => {}
        }
    }
}

// ============================================================================
// 2. Suite A1 & A2: Non-Linear XOR & Hierarchical Compositional Tree (Zero Leakage!)
// ============================================================================

/// Suite A1: Non-linear Latent XOR + 3 Distractor Slots (`L=0` provably `50.0%`, needs `L >= 1`).
/// Train & test use strictly disjoint distractor worlds (`d_world % 5 != 0` vs `== 0`) -> 0 exact overlap!
fn build_latent_xor_split(n_train: usize, n_test: usize) -> (Vec<(Vec<(u64, i32)>, usize)>, Vec<(Vec<(u64, i32)>, usize)>) {
    let mut tr = Vec::with_capacity(n_train);
    let mut te = Vec::with_capacity(n_test);
    let mut st = mix64(0xA100_2026);
    while tr.len() < n_train || te.len() < n_test {
        let mut syms = [0u64; 5];
        for s in 0..5 {
            st = mix64(st);
            syms[s] = st % 4;
        }
        // Core 2-slot latent XOR: latent class = sym / 2 in {0, 1}, label = c0 ^ c1
        let label = (((syms[0] >> 1) ^ (syms[1] >> 1)) & 1) as usize;
        let feats: Vec<(u64, i32)> = (0..5)
            .map(|s| (pair_hash(0xAA00 + s as u64, syms[s], 0), 4))
            .collect();
        // Disjoint distractor split: hash(s2, s3, s4) % 5 == 0 -> held-out test ONLY!
        let dist_id = syms[2] * 16 + syms[3] * 4 + syms[4];
        if dist_id % 5 == 0 {
            if te.len() < n_test {
                te.push((feats, label));
            }
        } else if tr.len() < n_train {
            tr.push((feats, label));
        }
    }
    (tr, te)
}

/// Suite A2: 2-Level Hierarchical Compositional 4-Way XOR-Tree + 2 Distractor Slots.
/// `u = XOR(s0, s1)`, `v = XOR(s2, s3)`, `y = XOR(u, v)` (`s0..s3 in {0,1}`, `s4..s5 in 0..4` distractors).
/// Both `L=0` linear features AND ALL pairwise features `(s_i, s_j)` have strictly `50.0%` accuracy!
/// Train & test use strictly disjoint distractor contexts (`s4*4 + s5` split 12 train / 4 test -> 0 exact overlap!).
fn build_deep_xor_tree_split(n_train: usize, n_test: usize) -> (Vec<(Vec<(u64, i32)>, usize)>, Vec<(Vec<(u64, i32)>, usize)>) {
    let mut tr = Vec::with_capacity(n_train);
    let mut te = Vec::with_capacity(n_test);
    let mut st = mix64(0xA200_2026);
    while tr.len() < n_train || te.len() < n_test {
        let mut syms = [0u64; 6];
        for s in 0..4 {
            st = mix64(st);
            syms[s] = st % 2; // 4 binary semantic variables -> 16 core states (4-way parity!)
        }
        for s in 4..6 {
            st = mix64(st);
            syms[s] = st % 4; // 2 distractor slots -> 16 distractor contexts (256 total states)
        }
        let u = syms[0] ^ syms[1];
        let v = syms[2] ^ syms[3];
        let label = (u ^ v) as usize;
        let feats: Vec<(u64, i32)> = (0..6)
            .map(|s| (pair_hash(0xBB00 + s as u64, syms[s], 0), 4))
            .collect();
        let dist_id = syms[4] * 4 + syms[5];
        if dist_id % 4 == 0 {
            if te.len() < n_test {
                te.push((feats, label));
            }
        } else if tr.len() < n_train {
            tr.push((feats, label));
        }
    }
    (tr, te)
}

// ============================================================================
// 3. Suite B: Real Human-Translated Vietnamese NLI (`XNLI-vi`, 3-Class)
// ============================================================================

fn load_xnli_feats(path: &str, vi_brain: &CorticalBrain) -> Vec<(Vec<(u64, i32)>, usize)> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut items = Vec::new();
    for ln in raw.lines() {
        let t = ln.trim();
        if t.is_empty() {
            continue;
        }
        if let (Some(p), Some(h), Some(l)) = (
            extract_jstr(t, "\"premise\":"),
            extract_jstr(t, "\"hypothesis\":"),
            extract_jint(t, "\"label\":"),
        ) {
            if !(0..=2).contains(&l) {
                continue;
            }
            let pw: Vec<String> = tokenize_words(&p).into_iter().map(|w| fold_ascii(&w)).collect();
            let hw: Vec<String> = tokenize_words(&h).into_iter().map(|w| fold_ascii(&w)).collect();
            let pset: HashSet<u64> = pw.iter().map(|w| fnv1a64(w.as_bytes())).collect();
            let hset: HashSet<u64> = hw.iter().map(|w| fnv1a64(w.as_bytes())).collect();
            let pbis: HashSet<u64> = pw
                .windows(2)
                .map(|x| pair_hash(0xB1, fnv1a64(x[0].as_bytes()), fnv1a64(x[1].as_bytes())))
                .collect();
            let hbis: HashSet<u64> = hw
                .windows(2)
                .map(|x| pair_hash(0xB1, fnv1a64(x[0].as_bytes()), fnv1a64(x[1].as_bytes())))
                .collect();

            let mut fs = Vec::with_capacity(48);
            let mut ov = 0i32;
            let mut pmi_ov = 0i32;
            for &hh in &hset {
                if pset.contains(&hh) {
                    ov += 1;
                } else if let Some(nbrs) = vi_brain.pmi_graph.get(&hh) {
                    if nbrs.iter().take(16).any(|&(nh, _)| pset.contains(&nh)) {
                        pmi_ov += 1;
                    }
                }
            }
            let bi_ov = hbis.iter().filter(|b| pbis.contains(b)).count() as i32;
            let h_len = hset.len().max(1) as i32;
            let ov_b = ((ov * 10) / h_len).min(10) as u64;
            let pmi_b = ((pmi_ov * 10) / h_len).min(10) as u64;
            fs.push((pair_hash(0xC001, ov_b, 0), 4));
            fs.push((pair_hash(0xC002, pmi_b, 0), 3));
            fs.push((pair_hash(0xC003, bi_ov.min(6) as u64, 0), 3));
            let mut h_only: Vec<u64> = hset.iter().copied().filter(|x| !pset.contains(x)).collect();
            let mut p_only: Vec<u64> = pset.iter().copied().filter(|x| !hset.contains(x)).collect();
            h_only.truncate(8);
            p_only.truncate(8);
            for &x in &h_only {
                fs.push((pair_hash(0xC101, x, 0), 2));
            }
            for &x in &p_only {
                fs.push((pair_hash(0xC102, x, 0), 2));
            }
            for &hb in hbis.iter().filter(|b| !pbis.contains(b)).take(6) {
                fs.push((pair_hash(0xC103, hb, 0), 3));
            }
            items.push((fs, l as usize));
        }
    }
    items
}

fn extract_jstr(line: &str, key: &str) -> Option<String> {
    let idx = line.find(key)? + key.len();
    let rest = line[idx..].trim_start();
    let bytes = rest.as_bytes();
    if bytes.first().copied() != Some(b'"') {
        return None;
    }
    let mut i = 1usize;
    let mut out = String::new();
    while i < bytes.len() {
        let c = bytes[i];
        if c == b'"' {
            return Some(out);
        }
        if c == b'\\' && i + 1 < bytes.len() {
            i += 1;
            out.push(bytes[i] as char);
            i += 1;
        } else {
            let st = i;
            while i < bytes.len() && bytes[i] != b'"' && bytes[i] != b'\\' {
                i += 1;
            }
            if let Ok(s) = std::str::from_utf8(&bytes[st..i]) {
                out.push_str(s);
            }
        }
    }
    None
}

fn extract_jint(line: &str, key: &str) -> Option<i64> {
    let idx = line.find(key)? + key.len();
    let rest = line[idx..].trim_start();
    let mut end = 0usize;
    for (i, ch) in rest.char_indices() {
        if ch.is_ascii_digit() || (i == 0 && ch == '-') {
            end = i + 1;
        } else {
            break;
        }
    }
    rest[..end].parse::<i64>().ok()
}

// ============================================================================
// 4. Suite C: Plugging the Winning Deep Local Rule into UIT-ViQuAD 2.0 (L = 0,1,2,4,8)
// ============================================================================

#[derive(Clone)]
struct VqSpanData {
    context_text: String,
    toks: Vec<(String, usize, usize, bool, u8, u8)>,
    q_sigs: Vec<u64>,
    in_q: Vec<u8>,
    q_bis: HashSet<u64>,
    gold_span: Option<(usize, usize)>,
    all_answers: Vec<String>,
}

fn shape_code(s: &str) -> u8 {
    let mut ha = false;
    let mut hd = false;
    let mut fu = false;
    let mut first = true;
    for ch in s.chars() {
        if ch.is_alphabetic() {
            ha = true;
            if first {
                fu = ch.is_uppercase();
            }
        } else if ch.is_numeric() {
            hd = true;
        }
        first = false;
    }
    if hd && !ha {
        1
    } else if hd && ha {
        2
    } else if fu {
        4
    } else if ha {
        5
    } else {
        6
    }
}

fn prep_viquad_item(vi_brain: &CorticalBrain, it: &ViquadItem) -> VqSpanData {
    let sents = split_sentences(&it.context);
    let qws: Vec<String> = tokenize_words(&it.question).into_iter().map(|w| fold_ascii(&w)).collect();
    let qset: HashSet<String> = qws.iter().cloned().collect();
    let qbis: HashSet<u64> = qws
        .windows(2)
        .map(|p| pair_hash(0xB16A, fnv1a64(p[0].as_bytes()), fnv1a64(p[1].as_bytes())))
        .collect();

    let mut s_rank: Vec<(usize, i32)> = sents
        .iter()
        .enumerate()
        .map(|(si, s)| {
            let sws: Vec<String> = tokenize_words(s).into_iter().map(|w| fold_ascii(&w)).collect();
            let sset: HashSet<String> = sws.iter().cloned().collect();
            let mut sc = 0i32;
            for qw in &qset {
                if sset.contains(qw) {
                    sc += vi_brain.idf_word(qw) * 4;
                }
            }
            for p in sws.windows(2) {
                let bh = pair_hash(0xB16A, fnv1a64(p[0].as_bytes()), fnv1a64(p[1].as_bytes()));
                if qbis.contains(&bh) {
                    sc += 24;
                }
            }
            (si, sc)
        })
        .collect();
    s_rank.sort_unstable_by(|a, b| b.1.cmp(&a.1));
    let mut picked: Vec<(usize, u8)> = s_rank
        .iter()
        .take(4)
        .enumerate()
        .map(|(rk, &(si, _))| (si, rk as u8))
        .collect();
    picked.sort_unstable_by_key(|&(si, _)| si);

    let mut joined = String::new();
    let mut toks = Vec::new();
    for &(si, rk) in &picked {
        if !joined.is_empty() {
            joined.push(' ');
        }
        let base = joined.len();
        let text = &sents[si];
        joined.push_str(text);
        let mut chars = text.char_indices().peekable();
        while let Some(&(start, ch)) = chars.peek() {
            if ch.is_whitespace() {
                chars.next();
                continue;
            }
            if ch.is_alphanumeric() {
                let mut end = start + ch.len_utf8();
                chars.next();
                while let Some(&(idx, c2)) = chars.peek() {
                    if c2.is_alphanumeric() {
                        end = idx + c2.len_utf8();
                        chars.next();
                    } else {
                        break;
                    }
                }
                let raw = &text[start..end];
                toks.push((fold_ascii(raw), base + start, base + end, false, shape_code(raw), rk));
            } else {
                let end = start + ch.len_utf8();
                chars.next();
                toks.push((text[start..end].to_string(), base + start, base + end, true, 6, rk));
            }
        }
    }

    let in_q: Vec<u8> = toks.iter().map(|t| (!t.3 && qset.contains(&t.0)) as u8).collect();
    let mut q_sigs = Vec::new();
    if let Some(w0) = qws.first() {
        q_sigs.push(pair_hash(0xF1, fnv1a64(w0.as_bytes()), 0));
    }
    if qws.len() >= 2 {
        let n = qws.len();
        q_sigs.push(pair_hash(0xF2, fnv1a64(qws[0].as_bytes()), fnv1a64(qws[1].as_bytes())));
        q_sigs.push(pair_hash(0xF3, fnv1a64(qws[n - 2].as_bytes()), fnv1a64(qws[n - 1].as_bytes())));
    }
    if let Some(wl) = qws.last() {
        q_sigs.push(pair_hash(0xF4, fnv1a64(wl.as_bytes()), 0));
    }

    let aws: Vec<String> = tokenize_words(&it.answer).into_iter().map(|w| fold_ascii(&w)).collect();
    let mut gold_span = None;
    if !aws.is_empty() {
        for s in 0..toks.len() {
            if toks[s].3 || toks[s].0 != aws[0] {
                continue;
            }
            let (mut ai, mut e, mut k) = (0usize, s, s);
            while k < toks.len() && ai < aws.len() {
                if toks[k].3 {
                    k += 1;
                    continue;
                }
                if toks[k].0 == aws[ai] {
                    e = k;
                    ai += 1;
                    k += 1;
                } else {
                    break;
                }
            }
            if ai == aws.len() {
                gold_span = Some((s, e));
                break;
            }
        }
    }

    VqSpanData {
        context_text: joined,
        toks,
        q_sigs,
        in_q,
        q_bis: qbis,
        gold_span,
        all_answers: it.all_answers.clone(),
    }
}

fn vq_span_base_feats(d: &VqSpanData, s: usize, e: usize) -> Vec<(u64, i32)> {
    let n = d.toks.len();
    let len = e - s + 1;
    let lb = (len.min(12) / 2) as u64;
    let sr = d.toks[s].5 as u64;
    let mut q_in = 0usize;
    let mut cap = 0usize;
    let mut num = 0usize;
    for k in s..=e {
        if d.in_q[k] == 1 {
            q_in += 1;
        }
        if d.toks[k].4 == 4 {
            cap += 1;
        }
        if d.toks[k].4 == 1 || d.toks[k].4 == 2 {
            num += 1;
        }
    }
    let q_frac = ((q_in * 4) / len) as u64;
    let fl_l = (s.saturating_sub(5)..s).filter(|&k| d.in_q[k] == 1).count().min(4) as u64;
    let fl_r = ((e + 1)..(e + 6).min(n)).filter(|&k| d.in_q[k] == 1).count().min(4) as u64;
    let lw = if s > 0 { fnv1a64(d.toks[s - 1].0.as_bytes()) } else { 1 };
    let rw = if e + 1 < n { fnv1a64(d.toks[e + 1].0.as_bytes()) } else { 2 };
    let mut fs = Vec::with_capacity(24);
    fs.push((pair_hash(0xD1, sr, lb), 4));
    fs.push((pair_hash(0xD2, fl_l, fl_r), 4));
    fs.push((pair_hash(0xD3, q_frac, (cap == len) as u64), 3));
    fs.push((pair_hash(0xD4, (num > 0) as u64, lb), 3));
    fs.push((pair_hash(0xD5, lw, d.toks[s].4 as u64), 3));
    fs.push((pair_hash(0xD6, rw, d.toks[e].4 as u64), 3));
    let fl_bi_l = (s >= 2
        && d.q_bis.contains(&pair_hash(
            0xB16A,
            fnv1a64(d.toks[s - 2].0.as_bytes()),
            fnv1a64(d.toks[s - 1].0.as_bytes()),
        ))) as u64;
    fs.push((pair_hash(0xD7, fl_bi_l, sr), 4));
    for &qs in &d.q_sigs {
        fs.push((
            pair_hash(0xD8, qs, (num > 0) as u64 * 4 + (cap == len) as u64 * 2 + (lb > 2) as u64),
            3,
        ));
        fs.push((pair_hash(0xD9, qs, lw), 3));
    }
    fs
}

fn vq_tok_f1_em(pred: &str, golds: &[String]) -> (f64, f64) {
    let pt = tokenize_words(pred);
    let pn = pt.join(" ");
    let (mut bem, mut bf1) = (0.0f64, 0.0f64);
    for g in golds {
        let gt = tokenize_words(g);
        if pn == gt.join(" ") && !pn.is_empty() {
            bem = 1.0;
        }
        if pt.is_empty() || gt.is_empty() {
            continue;
        }
        let mut pc: HashMap<&str, usize> = HashMap::new();
        for w in &pt {
            *pc.entry(w.as_str()).or_insert(0) += 1;
        }
        let mut gc: HashMap<&str, usize> = HashMap::new();
        for w in &gt {
            *gc.entry(w.as_str()).or_insert(0) += 1;
        }
        let mut c = 0usize;
        for (k, &v) in &pc {
            if let Some(&gv) = gc.get(k) {
                c += v.min(gv);
            }
        }
        if c > 0 {
            let pr = c as f64 / pt.len() as f64;
            let rc = c as f64 / gt.len() as f64;
            bf1 = bf1.max(2.0 * pr * rc / (pr + rc));
        }
    }
    (bem, bf1)
}

fn eval_viquad_at_depth(
    rule: LocalDeepRule,
    depth: usize,
    train_data: &[VqSpanData],
    val_data: &[VqSpanData],
) -> (f64, f64, f64) {
    let t0 = Instant::now();
    let mut cortex = DeepSparseCortex::new(rule, depth, 2, 2026);
    let mut s_head = SparseMarginLearner::new();
    let mut e_head = SparseMarginLearner::new();
    let mut sp_head = SparseMarginLearner::new();

    let bfeat = |d: &VqSpanData, i: usize| -> Vec<(u64, i32)> {
        let n = d.toks.len();
        let dl = (1..=5).find(|&k| i >= k && d.in_q[i - k] == 1).unwrap_or(6) as u64;
        let dr = (1..=5).find(|&k| i + k < n && d.in_q[i + k] == 1).unwrap_or(6) as u64;
        let p1 = if i > 0 { fnv1a64(d.toks[i - 1].0.as_bytes()) } else { 1 };
        let n1 = if i + 1 < n { fnv1a64(d.toks[i + 1].0.as_bytes()) } else { 2 };
        let mut f = vec![
            (pair_hash(0xE1, d.toks[i].5 as u64, d.in_q[i] as u64), 4),
            (pair_hash(0xE2, dl, dr), 3),
            (pair_hash(0xE3, p1, d.toks[i].4 as u64), 3),
            (pair_hash(0xE4, n1, d.toks[i].4 as u64), 3),
            (triple_hash(0xE5, dl, d.toks[i].4 as u64, d.toks[i].5 as u64), 3),
        ];
        for &qs in d.q_sigs.iter().take(4) {
            f.push((pair_hash(0xE6, qs, d.toks[i].4 as u64), 3));
            f.push((pair_hash(0xE7, qs, p1), 2));
        }
        f
    };

    for _ep in 0..3 {
        for d in train_data {
            let Some((gs, ge)) = d.gold_span else { continue };
            let bfs: Vec<Vec<(u64, i32)>> = (0..d.toks.len()).map(|i| bfeat(d, i)).collect();
            let mut sc: Vec<(usize, i64)> = (0..d.toks.len())
                .filter(|&i| !d.toks[i].3)
                .map(|i| (i, s_head.score_live(&bfs[i])))
                .collect();
            let mut ec: Vec<(usize, i64)> = (0..d.toks.len())
                .filter(|&i| !d.toks[i].3)
                .map(|i| (i, e_head.score_live(&bfs[i])))
                .collect();
            sc.sort_unstable_by(|a, b| b.1.cmp(&a.1));
            ec.sort_unstable_by(|a, b| b.1.cmp(&a.1));
            if let Some(&(ns, _)) = sc.iter().find(|&&(i, _)| i != gs) {
                s_head.update_pair(&bfs[gs], &bfs[ns], 24, 1);
            }
            if let Some(&(ne, _)) = ec.iter().find(|&&(i, _)| i != ge) {
                e_head.update_pair(&bfs[ge], &bfs[ne], 24, 1);
            }

            let g_base = vq_span_base_feats(d, gs, ge);
            let g_exp = cortex.expand_deep_feats(&g_base);
            let mut best_neg: Option<(Vec<(u64, i32)>, Vec<(u64, i32)>, i64)> = None;
            for &(cs, ss) in sc.iter().take(6) {
                for &(ce, es) in ec.iter().take(6) {
                    if ce < cs || ce - cs >= 16 || (cs == gs && ce == ge) || d.toks[cs].5 != d.toks[ce].5 {
                        continue;
                    }
                    let nb = vq_span_base_feats(d, cs, ce);
                    let ne = cortex.expand_deep_feats(&nb);
                    let tot = ss + es + sp_head.score_live(&ne);
                    if best_neg.as_ref().map_or(true, |b| tot > b.2) {
                        best_neg = Some((nb, ne, tot));
                    }
                }
            }
            if let Some((nb, ne, _)) = best_neg {
                if sp_head.update_pair(&g_exp, &ne, 28, 1) {
                    cortex.train_pair_step(&g_base, &nb);
                }
            }
        }
    }

    let mut sum_em = 0.0;
    let mut sum_f1 = 0.0;
    for d in val_data {
        if d.toks.is_empty() {
            continue;
        }
        let mut sc: Vec<(usize, i64)> = (0..d.toks.len())
            .filter(|&i| !d.toks[i].3)
            .map(|i| (i, s_head.score_avg(&bfeat(d, i))))
            .collect();
        let mut ec: Vec<(usize, i64)> = (0..d.toks.len())
            .filter(|&i| !d.toks[i].3)
            .map(|i| (i, e_head.score_avg(&bfeat(d, i))))
            .collect();
        sc.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        ec.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        let mut best = (0usize, d.toks.len().min(5).saturating_sub(1));
        let mut bsc = i64::MIN;
        for &(cs, ss) in sc.iter().take(8) {
            for &(ce, es) in ec.iter().take(8) {
                if ce < cs || ce - cs >= 16 || d.toks[cs].5 != d.toks[ce].5 {
                    continue;
                }
                let nb = vq_span_base_feats(d, cs, ce);
                let ne = cortex.expand_deep_feats(&nb);
                let tot = ss + es + sp_head.score_avg(&ne);
                if tot > bsc {
                    bsc = tot;
                    best = (cs, ce);
                }
            }
        }
        let pred = d.context_text[d.toks[best.0].1..d.toks[best.1].2].trim();
        let (em, f1) = vq_tok_f1_em(pred, &d.all_answers);
        sum_em += em;
        sum_f1 += f1;
    }
    let dt = t0.elapsed().as_secs_f64();
    (
        100.0 * sum_f1 / val_data.len().max(1) as f64,
        100.0 * sum_em / val_data.len().max(1) as f64,
        dt,
    )
}

// ============================================================================
// 5. Unified Depth Scaling Gauntlet Runner (`zero-depth-test`)
// ============================================================================

fn run_gauntlet_suite(
    title: &str,
    train: &[(Vec<(u64, i32)>, usize)],
    test: &[(Vec<(u64, i32)>, usize)],
    n_classes: usize,
    epochs: usize,
) -> (LocalDeepRule, usize, f64) {
    println!("--- {title} (train={}, test={}, classes={}) ---", train.len(), test.len(), n_classes);
    println!(
        "{:<29} | {:>7} | {:>7} | {:>7} | {:>7} | {:>10} | {:>10}",
        "0-Backprop Deep Local Rule", "L=1", "L=2", "L=4", "L=8", "L=8 Time", "L=8 ops/ex"
    );
    println!("{}", "-".repeat(95));

    // L=0 Linear Sparse Baseline first!
    let t0 = Instant::now();
    let mut lin = DeepSparseCortex::new(LocalDeepRule::LinearBaseline, 0, n_classes, 42);
    for _ in 0..epochs {
        for (fs, y) in train {
            lin.train_step(fs, *y);
        }
    }
    let lin_ok = test.iter().filter(|(fs, y)| lin.predict(fs) == *y).count();
    let lin_acc = 100.0 * lin_ok as f64 / test.len().max(1) as f64;
    println!(
        "{:<29} | {:>6.1}% (L=0 baseline, {:.2}s)",
        LocalDeepRule::LinearBaseline.name(),
        lin_acc,
        t0.elapsed().as_secs_f64()
    );

    let rules = [
        LocalDeepRule::SparseDfa,
        LocalDeepRule::SparseFf,
        LocalDeepRule::MultiTickPc,
        LocalDeepRule::SparseLtp,
    ];
    let depths = [1usize, 2, 4, 8];

    let mut best_rule = LocalDeepRule::SparseDfa;
    let mut best_depth = 1usize;
    let mut best_acc = lin_acc;

    for rule in rules {
        let mut accs = [0.0f64; 4];
        let mut l8_t = 0.0;
        let mut l8_ops = 0u64;
        for (di, &depth) in depths.iter().enumerate() {
            reset_dops();
            let ts = Instant::now();
            let mut net = DeepSparseCortex::new(rule, depth, n_classes, 2026);
            for _ in 0..epochs {
                for (fs, y) in train {
                    net.train_step(fs, *y);
                }
            }
            let dt = ts.elapsed().as_secs_f64();
            reset_dops();
            let ok = test.iter().filter(|(fs, y)| net.predict(fs) == *y).count();
            let ops_ex = read_dops() / test.len().max(1) as u64;
            let acc = 100.0 * ok as f64 / test.len().max(1) as f64;
            accs[di] = acc;
            if depth == 8 {
                l8_t = dt;
                l8_ops = ops_ex;
            }
            if acc > best_acc {
                best_acc = acc;
                best_rule = rule;
                best_depth = depth;
            }
        }
        println!(
            "{:<29} | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>9.2}s | {:>10}",
            rule.name(),
            accs[0],
            accs[1],
            accs[2],
            accs[3],
            l8_t,
            l8_ops
        );
    }
    println!(
        "  => Suite Winner: {:?} @ L={} ({:.1}% vs L=0 {:.1}%, delta={:+.1}%)\n",
        best_rule,
        best_depth,
        best_acc,
        lin_acc,
        best_acc - lin_acc
    );
    (best_rule, best_depth, best_acc)
}

pub fn run_zero_depth_gauntlet(bench_dir: &str, pretrain_dir: &str) {
    println!("===============================================================================================");
    println!("  BitLM-Zero v5 — BÀI TEST 1: THE DEPTH SCALING GAUNTLET (L = 0 -> 1 -> 2 -> 4 -> 8 LAYERS)");
    println!("  100% Pure Rust CPU | 0 Dense MatMul | 0 Backpropagation | 4 Local Deep Learning Rules");
    println!("===============================================================================================\n");

    // ---- SUITE A1: Non-Linear Latent XOR + 3 Distractors (Disjoint distractor worlds, L=0 = 50%!) ----
    let (a1_tr, a1_te) = build_latent_xor_split(2500, 1000);
    let (win_a1, _, _) = run_gauntlet_suite(
        "SUITE A1: Non-Linear Latent XOR + 3 Distractor Slots (Disjoint Worlds, Random=50.0%)",
        &a1_tr,
        &a1_te,
        2,
        10,
    );

    // ---- SUITE A2: Deep 2-Level Hierarchical 4-Way XOR-Tree + 2 Distractors (L=0 & 2-way = 50%!) ----
    let (a2_tr, a2_te) = build_deep_xor_tree_split(3000, 1000);
    let (win_a2, _, _) = run_gauntlet_suite(
        "SUITE A2: Deep 2-Level 4-Way Compositional XOR-Tree + Distractors (Disjoint Worlds, Random=50.0%)",
        &a2_tr,
        &a2_te,
        2,
        12,
    );

    // ---- SUITE B: Real Human-Translated Vietnamese NLI (`XNLI-vi`, 3-Class, Random=33.3%) ----
    let vi_brain = CorticalBrain::load_zero2(&format!("{pretrain_dir}/vi_brain.zero2"))
        .unwrap_or_else(|_| CorticalBrain::empty());
    let xnli_all = load_xnli_feats(&format!("{pretrain_dir}/xnli_vi_train.jsonl"), &vi_brain);
    let mut win_b = win_a2;
    if xnli_all.len() >= 1000 {
        let sp = (xnli_all.len() * 4) / 5;
        let (wb, _, _) = run_gauntlet_suite(
            "SUITE B: Real Human-Translated Vietnamese NLI (`XNLI-vi`, 3-Class, Random=33.3%)",
            &xnli_all[..sp],
            &xnli_all[sp..],
            3,
            5,
        );
        win_b = wb;
    }

    // ---- SUITE C: Real Vietnamese Reading Comprehension (`UIT-ViQuAD 2.0`) Depth Curve L=0,1,2,4,8 ----
    if let (Ok(vq_tr), Ok(vq_va)) = (
        load_viquad(&format!("{bench_dir}/viquad_train.jsonl")),
        load_viquad(&format!("{bench_dir}/viquad_validation.jsonl")),
    ) {
        let tr_prep: Vec<VqSpanData> = vq_tr.iter().take(2500).map(|it| prep_viquad_item(&vi_brain, it)).collect();
        let va_prep: Vec<VqSpanData> = vq_va.iter().map(|it| prep_viquad_item(&vi_brain, it)).collect();
        let mut tested = Vec::new();
        for r in [win_a1, win_a2, win_b] {
            if !tested.contains(&r) && tested.len() < 2 {
                tested.push(r);
            }
        }
        println!(
            "--- SUITE C: Real UIT-ViQuAD 2.0 Depth Scaling (Top Rules={:?}, 500 unseen VN val) ---",
            tested
        );
        println!(
            "{:<29} | {:>9} | {:>9} | {:>8}",
            "Rule & Depth (0 Backprop)", "Token F1", "Exact EM", "CPU Time"
        );
        println!("{}", "-".repeat(66));
        let (f0, e0, t0) = eval_viquad_at_depth(LocalDeepRule::LinearBaseline, 0, &tr_prep, &va_prep);
        println!("{:<29} | {:>8.1}% | {:>8.1}% | {:>7.2}s", "L=0 Linear Sparse Baseline", f0, e0, t0);

        for rule in tested {
            for &d in &[1usize, 2, 4, 8] {
                let (f1, em, dt) = eval_viquad_at_depth(rule, d, &tr_prep, &va_prep);
                println!(
                    "{:<29} | {:>8.1}% | {:>8.1}% | {:>7.2}s",
                    format!("{:?} (L={d})", rule),
                    f1,
                    em,
                    dt
                );
            }
        }
    }
    println!("\n===============================================================================================");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_four_deep_local_rules_run_at_depth_4() {
        let (tr, te) = build_latent_xor_split(120, 40);
        for rule in [
            LocalDeepRule::SparseDfa,
            LocalDeepRule::SparseFf,
            LocalDeepRule::MultiTickPc,
            LocalDeepRule::SparseLtp,
        ] {
            let mut net = DeepSparseCortex::new(rule, 4, 2, 123);
            for (fs, y) in &tr {
                net.train_step(fs, *y);
            }
            let p = net.predict(&te[0].0);
            assert!(p < 2);
        }
    }
}
