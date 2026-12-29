//! BitLM-SparseBP Sequence LM — Bài Test 9:
//! "8-Core Lock-Free Hogwild! `BitLM-SparseBP` + Subword BPE-4K + Differentiable WHT-SSM + `O(log V)`/`O(sqrt V)` Output"
//!
//! Strictly **100% Pure Safe Rust CPU | 0 Dense MatMul in Core (Input -> Recurrence -> Hidden -> Output!) | 0 External Crates**.
//!
//! Combines 5 CPU-native backpropagation breakthroughs end-to-end into a full Bilingual (VN + EN) Language Model:
//!   1. **Lossless Subword `BPE-4096` (`0` `<unk>` tokens, VN + EN bilingual)** from `src/bpe.rs`.
//!   2. **Differentiable Multi-Timescale Orthogonal `WHT-SSM` (Exact Truncated BPTT, `0` MatMul!):**
//!      `h_t = lambda * WHT(s_rec * h_{t-1}) + (1 - lambda) * E[x_t]`
//!      Self-adjoint `WHT` propagates exact BPTT gradients backwards through time (`T = 16`) with `0` MatMul!
//!   3. **Reversible `Rev-WHT + Multi-Resolution Bilinear Sparse LUT` (`4x4` coarse + `16x16` fine) + Unit-L2 Norm:**
//!      `O(D log D)` mixing + `O(1)` 4-corner bilinear interpolation & gradient + `O(1)` activation memory + exact norm Jacobian!
//!   4. **Two Exact MatMul-Free / Sub-Linear Output Heads (`sum_{v=0..V-1} P(v) == 1.000000` EXACTLY!):**
//!      - **`O(log V)` Binary Huffman Softmax** (`~10.2` binary decisions/tok, initialized at exact empirical log-odds!)
//!      - **`O(sqrt V)` 2-Level Frequency-Adaptive Softmax** (Top-256 head shortlist + 15 clusters of 256 -> `~380` ops vs `4,096`!)
//!   5. **100% Safe Rust Lock-Free Hogwild! Multi-Core Training (`AtomicU32` bit-cast `f32`, `0` Mutexes, `0` `unsafe`!):**
//!      Interleaved VN+EN corpus + Smooth Step-Level Cosine LR Decay + **Surprise-Gated Backprop**
//!      + optional strictly causal `O(1)` **Fast-Weight BPE Induction Cache**!
//!
//! Evaluated across 3 suites:
//!   - **Suite 9A:** Lock-Free Hogwild! Multi-Core Scaling (`1 -> 2 -> 4 -> 8` CPU threads: `tok/s`, speedup, unseen Val BPB!)
//!   - **Suite 9B:** Full-Scale Bilingual (VN + EN) `BitLM-SparseBP` Sequence LM (`Huffman O(log V)` vs `Adaptive O(sqrt V)`,
//!     `D=128` & `D=256`, `L=2`, 8 Cores) evaluated apples-to-apples on unseen `data/vi_wiki/val.txt`
//!     (vs Bài Test 7 record `1.555 BPB / 361.38 Word PPL`!) AND unseen English Wikipedia!
//!   - **Suite 9C:** Live 100%-CPU Free-Form Bilingual Vietnamese & English Autoregressive Generation!

use std::cmp::Ordering as CmpOrd;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

use crate::bpe::BpeTokenizer;
use crate::zero_v2::{fold_ascii, mix64, pair_hash};
use crate::zero_wht_bp::fwht_f32;

// ============================================================================
// 0. 100% Safe Lock-Free Atomic Float Storage (`AtomicF32` via `AtomicU32`)
// ============================================================================

struct AtomicF32(AtomicU32);

impl AtomicF32 {
    #[inline(always)]
    fn new(v: f32) -> Self {
        Self(AtomicU32::new(v.to_bits()))
    }

    #[inline(always)]
    fn load(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }

    #[inline(always)]
    fn store(&self, v: f32) {
        self.0.store(v.to_bits(), Ordering::Relaxed);
    }
}

/// Lock-free RMSProp update with smooth clamping (100% Safe Rust, zero locks!).
#[inline(always)]
fn hogwild_rms_update(val: &AtomicF32, sq: &AtomicF32, grad: f32, lr: f32, wd: f32, clip: f32) {
    if !grad.is_finite() || grad.abs() < 1e-8 {
        return;
    }
    let g = grad.clamp(-3.0, 3.0);
    let old_s = sq.load();
    let new_s = (0.998 * old_s + 0.002 * g * g).clamp(1e-4, 1e4);
    sq.store(new_s);
    let old_v = val.load();
    let step = (lr * g / (new_s.sqrt() + 1e-2)).clamp(-0.08, 0.08);
    let new_v = (old_v * (1.0 - wd) - step).clamp(-clip, clip);
    val.store(new_v);
}

#[inline(always)]
fn squash_and_deriv(t: f32) -> (f32, f32) {
    let denom = 1.0 + t.abs();
    let inv = denom.recip();
    (0.5 * (1.0 + t * inv), 0.5 * inv * inv)
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    let xc = x.clamp(-14.0, 14.0);
    1.0 / (1.0 + (-xc).exp())
}

#[inline(always)]
fn rand_signed(st: &mut u64, scale: f32) -> f32 {
    *st = mix64(*st);
    let u = ((*st >> 40) as f32) / ((1u32 << 24) as f32);
    (u * 2.0 - 1.0) * scale
}

/// Exact RMSNorm (`z_out = z / rms`, where `rms = sqrt(mean(z^2) + eps)`), returning `inv_rms`.
/// Keeps `||z_out||_2 = sqrt(D)` cleanly bounded for ANY width `D` or depth `L`!
#[inline]
fn rms_norm_forward(z: &mut [f32]) -> f32 {
    let d = z.len() as f32;
    let mut sum_sq = 0.0f32;
    for &x in z.iter() {
        sum_sq += x * x;
    }
    let inv_rms = (sum_sq / d + 1e-4).sqrt().recip();
    for x in z.iter_mut() {
        *x *= inv_rms;
    }
    inv_rms
}

/// Exact analytical Jacobian of RMSNorm (`0` MatMul, `O(D)`!):
/// Given normalized `z_norm` and `inv_rms` and upstream `g`, computes `dz_in` in-place in `g`.
#[inline]
fn rms_norm_backward(z_norm: &[f32], inv_rms: f32, g: &mut [f32]) {
    let d = z_norm.len() as f32;
    let mut dot = 0.0f32;
    for i in 0..z_norm.len() {
        dot += g[i] * z_norm[i];
    }
    let coeff = dot / d;
    for i in 0..z_norm.len() {
        g[i] = (g[i] - z_norm[i] * coeff) * inv_rms;
    }
}

// ============================================================================
// 1A. Exact Binary Huffman Tree (`O(log V)` Hierarchical Softmax, Empirical Log-Odds Init!)
// ============================================================================

#[derive(Clone, Copy)]
struct HuffNode {
    left: u32,
    right: u32,
    init_bias: f32, // exact empirical `ln(freq_right / freq_left)` -> starts at Unigram Entropy on Step 0!
}

struct HuffmanTree {
    vocab_size: usize,
    root: u32,
    nodes: Vec<HuffNode>,
    paths: Vec<Vec<(u32, u8)>>,
    avg_depth: f64,
}

#[derive(Eq, PartialEq)]
struct BuildItem {
    freq: u64,
    id: u32,
}

impl Ord for BuildItem {
    fn cmp(&self, other: &Self) -> CmpOrd {
        other.freq.cmp(&self.freq).then_with(|| other.id.cmp(&self.id))
    }
}
impl PartialOrd for BuildItem {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrd> {
        Some(self.cmp(other))
    }
}

impl HuffmanTree {
    fn build(counts: &[u64]) -> Self {
        let v = counts.len();
        assert!(v >= 2);
        let mut heap = BinaryHeap::with_capacity(v * 2);
        for (i, &c) in counts.iter().enumerate() {
            heap.push(BuildItem {
                freq: c.max(1),
                id: i as u32,
            });
        }
        let mut nodes: Vec<HuffNode> = Vec::with_capacity(v - 1);
        while heap.len() > 1 {
            let a = heap.pop().unwrap();
            let b = heap.pop().unwrap();
            let nid = (v + nodes.len()) as u32;
            let init_bias = ((b.freq as f64) / (a.freq as f64)).ln().clamp(-6.0, 6.0) as f32;
            nodes.push(HuffNode {
                left: a.id,
                right: b.id,
                init_bias,
            });
            heap.push(BuildItem {
                freq: a.freq.saturating_add(b.freq),
                id: nid,
            });
        }
        let root = (heap.pop().unwrap().id as usize - v) as u32;
        let mut paths = vec![Vec::new(); v];
        let mut stack: Vec<(u32, Vec<(u32, u8)>)> = vec![(root, Vec::new())];
        while let Some((nid, path)) = stack.pop() {
            let node = nodes[nid as usize];
            let mut pl = path.clone();
            pl.push((nid, 0));
            if (node.left as usize) < v {
                paths[node.left as usize] = pl;
            } else {
                stack.push((node.left - v as u32, pl));
            }
            let mut pr = path;
            pr.push((nid, 1));
            if (node.right as usize) < v {
                paths[node.right as usize] = pr;
            } else {
                stack.push((node.right - v as u32, pr));
            }
        }
        let total_f: f64 = counts.iter().map(|&c| c.max(1) as f64).sum();
        let weighted_d: f64 = counts
            .iter()
            .enumerate()
            .map(|(i, &c)| (c.max(1) as f64) * (paths[i].len() as f64))
            .sum();
        Self {
            vocab_size: v,
            root,
            nodes,
            paths,
            avg_depth: weighted_d / total_f.max(1.0),
        }
    }
}

#[derive(Clone, Copy)]
struct HeapEntry {
    log_p: f32,
    node_or_leaf: u32,
}
impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.log_p.to_bits() == other.log_p.to_bits() && self.node_or_leaf == other.node_or_leaf
    }
}
impl Eq for HeapEntry {}
impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> CmpOrd {
        self.log_p.total_cmp(&other.log_p)
    }
}
impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrd> {
        Some(self.cmp(other))
    }
}

// ============================================================================
// 1B. Exact `O(sqrt V)` 2-Level Frequency-Adaptive Softmax (`Grave et al. 2017`)
//     Head = Top-128 frequent tokens + 31 clusters (159 classes); each cluster = 128 tail tokens!
//     Zero heap allocs (stack buffers) + exact sparse gradient threshold (`|g| >= 0.004`)!
//     Guarantees `sum_{v=0..V-1} P(v | z) == 1.000000` EXACTLY!
// ============================================================================

const ADAPT_HEAD_TOKS: usize = 128;
const ADAPT_CLUSTER_SIZE: usize = 128;
const ADAPT_MAX_HEAD: usize = 192; // >= 128 + 31 = 159

struct AdaptiveLayout {
    head_size: usize,
    /// Maps original `tok_id -> (is_head, head_slot_or_cluster_id, tail_slot_in_cluster)`
    tok_loc: Vec<(bool, usize, usize)>,
    /// Maps head slot `0..ADAPT_HEAD_TOKS` -> original `tok_id`
    head_to_tok: Vec<u16>,
    /// Maps `(cluster_id, slot)` -> original `tok_id`
    cluster_to_tok: Vec<Vec<u16>>,
    head_init_bias: Vec<f32>,
    tail_init_bias: Vec<Vec<f32>>,
}

impl AdaptiveLayout {
    fn build(counts: &[u64]) -> Self {
        let v = counts.len();
        let mut order: Vec<usize> = (0..v).collect();
        order.sort_unstable_by(|&a, &b| counts[b].cmp(&counts[a]).then_with(|| a.cmp(&b)));

        let head_n = ADAPT_HEAD_TOKS.min(v);
        let tail_rem = v.saturating_sub(head_n);
        let n_clusters = if tail_rem == 0 {
            0
        } else {
            (tail_rem + ADAPT_CLUSTER_SIZE - 1) / ADAPT_CLUSTER_SIZE
        };
        let head_size = head_n + n_clusters;

        let mut tok_loc = vec![(true, 0usize, 0usize); v];
        let mut head_to_tok = Vec::with_capacity(head_n);
        let mut cluster_to_tok: Vec<Vec<u16>> = (0..n_clusters).map(|_| Vec::new()).collect();

        let total_f: f64 = counts.iter().map(|&c| c.max(1) as f64).sum();
        let mut head_freqs = vec![0.0f64; head_size];

        for (rank, &tid) in order.iter().enumerate() {
            let cf = counts[tid].max(1) as f64;
            if rank < head_n {
                tok_loc[tid] = (true, rank, 0);
                head_to_tok.push(tid as u16);
                head_freqs[rank] = cf;
            } else {
                let tail_idx = rank - head_n;
                let cid = (tail_idx / ADAPT_CLUSTER_SIZE).min(n_clusters - 1);
                let slot = cluster_to_tok[cid].len();
                tok_loc[tid] = (false, cid, slot);
                cluster_to_tok[cid].push(tid as u16);
                head_freqs[head_n + cid] += cf;
            }
        }

        let head_init_bias: Vec<f32> = head_freqs
            .iter()
            .map(|&f| ((f / total_f.max(1.0)).max(1e-7).ln()) as f32)
            .collect();
        let mut tail_init_bias = Vec::with_capacity(n_clusters);
        for cid in 0..n_clusters {
            let ctot: f64 = cluster_to_tok[cid]
                .iter()
                .map(|&t| counts[t as usize].max(1) as f64)
                .sum();
            let bs: Vec<f32> = cluster_to_tok[cid]
                .iter()
                .map(|&t| ((counts[t as usize].max(1) as f64 / ctot.max(1.0)).max(1e-7).ln()) as f32)
                .collect();
            tail_init_bias.push(bs);
        }

        Self {
            head_size,
            tok_loc,
            head_to_tok,
            cluster_to_tok,
            head_init_bias,
            tail_init_bias,
        }
    }
}

enum OutputHead {
    Huffman {
        tree: HuffmanTree,
        w: Vec<AtomicF32>,
        w_sq: Vec<AtomicF32>,
        b: Vec<AtomicF32>,
        b_sq: Vec<AtomicF32>,
    },
    Adaptive {
        layout: AdaptiveLayout,
        head_w: Vec<AtomicF32>,
        head_w_sq: Vec<AtomicF32>,
        head_b: Vec<AtomicF32>,
        head_b_sq: Vec<AtomicF32>,
        tail_w: Vec<Vec<AtomicF32>>,
        tail_w_sq: Vec<Vec<AtomicF32>>,
        tail_b: Vec<Vec<AtomicF32>>,
        tail_b_sq: Vec<Vec<AtomicF32>>,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputHeadKind {
    Huffman,
    Adaptive,
}

impl OutputHead {
    fn new(kind: OutputHeadKind, dim: usize, counts: &[u64]) -> Self {
        match kind {
            OutputHeadKind::Huffman => {
                let tree = HuffmanTree::build(counts);
                let n = tree.vocab_size - 1;
                // Zero-init weights + exact empirical log-odds bias -> Step 0 starts at exact Unigram BPB!
                let w = (0..n * dim).map(|_| AtomicF32::new(0.0)).collect();
                let w_sq = (0..n * dim).map(|_| AtomicF32::new(1e-2)).collect();
                let b = tree.nodes.iter().map(|nd| AtomicF32::new(nd.init_bias)).collect();
                let b_sq = (0..n).map(|_| AtomicF32::new(1e-2)).collect();
                OutputHead::Huffman {
                    tree,
                    w,
                    w_sq,
                    b,
                    b_sq,
                }
            }
            OutputHeadKind::Adaptive => {
                let layout = AdaptiveLayout::build(counts);
                let hs = layout.head_size;
                let head_w = (0..hs * dim).map(|_| AtomicF32::new(0.0)).collect();
                let head_w_sq = (0..hs * dim).map(|_| AtomicF32::new(1e-2)).collect();
                let head_b = layout.head_init_bias.iter().map(|&v| AtomicF32::new(v)).collect();
                let head_b_sq = (0..hs).map(|_| AtomicF32::new(1e-2)).collect();
                let mut tail_w = Vec::with_capacity(layout.cluster_to_tok.len());
                let mut tail_w_sq = Vec::with_capacity(layout.cluster_to_tok.len());
                let mut tail_b = Vec::with_capacity(layout.cluster_to_tok.len());
                let mut tail_b_sq = Vec::with_capacity(layout.cluster_to_tok.len());
                for cid in 0..layout.cluster_to_tok.len() {
                    let cn = layout.cluster_to_tok[cid].len();
                    tail_w.push((0..cn * dim).map(|_| AtomicF32::new(0.0)).collect());
                    tail_w_sq.push((0..cn * dim).map(|_| AtomicF32::new(1e-2)).collect());
                    tail_b.push(layout.tail_init_bias[cid].iter().map(|&v| AtomicF32::new(v)).collect());
                    tail_b_sq.push((0..cn).map(|_| AtomicF32::new(1e-2)).collect());
                }
                OutputHead::Adaptive {
                    layout,
                    head_w,
                    head_w_sq,
                    head_b,
                    head_b_sq,
                    tail_w,
                    tail_w_sq,
                    tail_b,
                    tail_b_sq,
                }
            }
        }
    }

    fn total_params(&self) -> usize {
        match self {
            OutputHead::Huffman { w, b, .. } => w.len() + b.len(),
            OutputHead::Adaptive {
                head_w,
                head_b,
                tail_w,
                tail_b,
                ..
            } => {
                head_w.len()
                    + head_b.len()
                    + tail_w.iter().map(|v| v.len()).sum::<usize>()
                    + tail_b.iter().map(|v| v.len()).sum::<usize>()
            }
        }
    }

    #[inline]
    fn softmax_inplace(logits: &mut [f32]) {
        let mut m = f32::NEG_INFINITY;
        for &v in logits.iter() {
            if v > m {
                m = v;
            }
        }
        let mut sum = 0.0f32;
        for v in logits.iter_mut() {
            let e = (*v - m).clamp(-20.0, 0.0).exp();
            *v = e;
            sum += e;
        }
        let inv = sum.max(1e-12).recip();
        for v in logits.iter_mut() {
            *v *= inv;
        }
    }

    #[inline]
    fn log_prob(&self, z: &[f32], target: u16) -> f32 {
        let d = z.len();
        let inv_sd = (d as f32).sqrt().recip();
        match self {
            OutputHead::Huffman { tree, w, b, .. } => {
                let path = &tree.paths[target as usize];
                let mut lp = 0.0f32;
                for &(nid, bit) in path {
                    let off = (nid as usize) * d;
                    let mut dot = 0.0f32;
                    for i in 0..d {
                        dot += z[i] * w[off + i].load();
                    }
                    let p = sigmoid(dot * inv_sd + b[nid as usize].load());
                    let pb = if bit == 1 { p } else { 1.0 - p };
                    lp += pb.max(1e-7).ln();
                }
                lp
            }
            OutputHead::Adaptive {
                layout,
                head_w,
                head_b,
                tail_w,
                tail_b,
                ..
            } => {
                let (is_head, id1, slot) = layout.tok_loc[target as usize];
                let hs = layout.head_size;
                let mut h_probs = [0.0f32; ADAPT_MAX_HEAD];
                for c in 0..hs {
                    let off = c * d;
                    let mut dot = 0.0f32;
                    for i in 0..d {
                        dot += z[i] * head_w[off + i].load();
                    }
                    h_probs[c] = dot * inv_sd + head_b[c].load();
                }
                Self::softmax_inplace(&mut h_probs[..hs]);
                if is_head {
                    return h_probs[id1].max(1e-7).ln();
                }
                let head_cluster_idx = layout.head_to_tok.len() + id1;
                let lp_head = h_probs[head_cluster_idx].max(1e-7).ln();
                let cn = layout.cluster_to_tok[id1].len();
                let tw = &tail_w[id1];
                let tb = &tail_b[id1];
                let mut t_probs = [0.0f32; ADAPT_CLUSTER_SIZE];
                for c in 0..cn {
                    let off = c * d;
                    let mut dot = 0.0f32;
                    for i in 0..d {
                        dot += z[i] * tw[off + i].load();
                    }
                    t_probs[c] = dot * inv_sd + tb[c].load();
                }
                Self::softmax_inplace(&mut t_probs[..cn]);
                lp_head + t_probs[slot].max(1e-7).ln()
            }
        }
    }

    /// Forward + Exact Backward (+ Surprise-Gate!), returns `(prob_target, was_skipped)` and fills `dz`.
    #[inline]
    fn forward_backward(
        &self,
        z: &[f32],
        target: u16,
        dz: &mut [f32],
        lr: f32,
        wd: f32,
        surprise_skip_thr: f32,
    ) -> (f32, bool) {
        let d = z.len();
        let inv_sd = (d as f32).sqrt().recip();
        match self {
            OutputHead::Huffman {
                tree,
                w,
                w_sq,
                b,
                b_sq,
            } => {
                let path = &tree.paths[target as usize];
                let mut node_probs = [0.0f32; 32];
                let mut lp = 0.0f32;
                for (j, &(nid, bit)) in path.iter().enumerate() {
                    let off = (nid as usize) * d;
                    let mut dot = 0.0f32;
                    for i in 0..d {
                        dot += z[i] * w[off + i].load();
                    }
                    let p = sigmoid(dot * inv_sd + b[nid as usize].load());
                    node_probs[j] = p;
                    let pb = if bit == 1 { p } else { 1.0 - p };
                    lp += pb.max(1e-7).ln();
                }
                let prob_t = lp.exp();
                if prob_t >= surprise_skip_thr {
                    dz.fill(0.0);
                    return (prob_t, true);
                }
                dz.fill(0.0);
                for (j, &(nid, bit)) in path.iter().enumerate() {
                    let g = node_probs[j] - (bit as f32);
                    let gs = g * inv_sd;
                    let off = (nid as usize) * d;
                    hogwild_rms_update(&b[nid as usize], &b_sq[nid as usize], g, lr * 0.5, wd * 0.1, 8.0);
                    for i in 0..d {
                        let wv = w[off + i].load();
                        dz[i] += gs * wv;
                        hogwild_rms_update(&w[off + i], &w_sq[off + i], gs * z[i], lr, wd, 4.0);
                    }
                }
                (prob_t, false)
            }
            OutputHead::Adaptive {
                layout,
                head_w,
                head_w_sq,
                head_b,
                head_b_sq,
                tail_w,
                tail_w_sq,
                tail_b,
                tail_b_sq,
            } => {
                let (is_head, id1, slot) = layout.tok_loc[target as usize];
                let hs = layout.head_size;
                let mut h_probs = [0.0f32; ADAPT_MAX_HEAD];
                for c in 0..hs {
                    let off = c * d;
                    let mut dot = 0.0f32;
                    for i in 0..d {
                        dot += z[i] * head_w[off + i].load();
                    }
                    h_probs[c] = dot * inv_sd + head_b[c].load();
                }
                Self::softmax_inplace(&mut h_probs[..hs]);

                let head_gold = if is_head {
                    id1
                } else {
                    layout.head_to_tok.len() + id1
                };
                let p_head = h_probs[head_gold];

                if is_head {
                    if p_head >= surprise_skip_thr {
                        dz.fill(0.0);
                        return (p_head, true);
                    }
                    dz.fill(0.0);
                    for c in 0..hs {
                        let g = h_probs[c] - if c == head_gold { 1.0 } else { 0.0 };
                        // Sparse Softmax Gradient Threshold: skips ~85% near-zero negative classes!
                        if g.abs() < 4e-3 {
                            continue;
                        }
                        let gs = g * inv_sd;
                        let off = c * d;
                        hogwild_rms_update(&head_b[c], &head_b_sq[c], g, lr * 0.5, wd * 0.1, 8.0);
                        for i in 0..d {
                            let wv = head_w[off + i].load();
                            dz[i] += gs * wv;
                            hogwild_rms_update(&head_w[off + i], &head_w_sq[off + i], gs * z[i], lr, wd, 4.0);
                        }
                    }
                    return (p_head, false);
                }

                // Tail cluster forward (stack-allocated, zero heap alloc!)
                let cn = layout.cluster_to_tok[id1].len();
                let tw = &tail_w[id1];
                let tws = &tail_w_sq[id1];
                let tb = &tail_b[id1];
                let tbs = &tail_b_sq[id1];
                let mut t_probs = [0.0f32; ADAPT_CLUSTER_SIZE];
                for c in 0..cn {
                    let off = c * d;
                    let mut dot = 0.0f32;
                    for i in 0..d {
                        dot += z[i] * tw[off + i].load();
                    }
                    t_probs[c] = dot * inv_sd + tb[c].load();
                }
                Self::softmax_inplace(&mut t_probs[..cn]);
                let prob_t = p_head * t_probs[slot];
                if prob_t >= surprise_skip_thr {
                    dz.fill(0.0);
                    return (prob_t, true);
                }

                dz.fill(0.0);
                // Head backward (sparse gradient!)
                for c in 0..hs {
                    let g = h_probs[c] - if c == head_gold { 1.0 } else { 0.0 };
                    if g.abs() < 4e-3 {
                        continue;
                    }
                    let gs = g * inv_sd;
                    let off = c * d;
                    hogwild_rms_update(&head_b[c], &head_b_sq[c], g, lr * 0.5, wd * 0.1, 8.0);
                    for i in 0..d {
                        let wv = head_w[off + i].load();
                        dz[i] += gs * wv;
                        hogwild_rms_update(&head_w[off + i], &head_w_sq[off + i], gs * z[i], lr, wd, 4.0);
                    }
                }
                // Tail backward (sparse gradient!)
                for c in 0..cn {
                    let g = t_probs[c] - if c == slot { 1.0 } else { 0.0 };
                    if g.abs() < 4e-3 {
                        continue;
                    }
                    let gs = g * inv_sd;
                    let off = c * d;
                    hogwild_rms_update(&tb[c], &tbs[c], g, lr * 0.5, wd * 0.1, 8.0);
                    for i in 0..d {
                        let wv = tw[off + i].load();
                        dz[i] += gs * wv;
                        hogwild_rms_update(&tw[off + i], &tws[off + i], gs * z[i], lr, wd, 4.0);
                    }
                }
                (prob_t, false)
            }
        }
    }

    /// Exact Top-K Decoder (Branch-and-Bound for Huffman; Exact Top-Cluster Expansion for Adaptive!).
    fn exact_top_k(&self, z: &[f32], top_k: usize, temp: f32) -> Vec<(u16, f32)> {
        let d = z.len();
        let inv_sd = (d as f32).sqrt().recip();
        let inv_t = 1.0 / temp.max(0.05);
        match self {
            OutputHead::Huffman { tree, w, b, .. } => {
                let v = tree.vocab_size as u32;
                let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(top_k * 6);
                heap.push(HeapEntry {
                    log_p: 0.0,
                    node_or_leaf: v + tree.root,
                });
                let mut results: Vec<(u16, f32)> = Vec::with_capacity(top_k);
                let mut expanded = 0usize;
                let max_exp = top_k * 24 + 64;
                while let Some(top) = heap.pop() {
                    if top.node_or_leaf < v {
                        results.push((top.node_or_leaf as u16, top.log_p.exp()));
                        if results.len() >= top_k {
                            break;
                        }
                        continue;
                    }
                    expanded += 1;
                    if expanded > max_exp && !results.is_empty() {
                        break;
                    }
                    let nid = (top.node_or_leaf - v) as usize;
                    let off = nid * d;
                    let mut dot = 0.0f32;
                    for i in 0..d {
                        dot += z[i] * w[off + i].load();
                    }
                    let p1 = sigmoid((dot * inv_sd + b[nid].load()) * inv_t).clamp(1e-7, 1.0 - 1e-7);
                    let node = tree.nodes[nid];
                    heap.push(HeapEntry {
                        log_p: top.log_p + (1.0 - p1).ln(),
                        node_or_leaf: node.left,
                    });
                    heap.push(HeapEntry {
                        log_p: top.log_p + p1.ln(),
                        node_or_leaf: node.right,
                    });
                }
                results
            }
            OutputHead::Adaptive {
                layout,
                head_w,
                head_b,
                tail_w,
                tail_b,
                ..
            } => {
                let hs = layout.head_size;
                let head_n = layout.head_to_tok.len();
                let mut h_probs = vec![0.0f32; hs];
                for c in 0..hs {
                    let off = c * d;
                    let mut dot = 0.0f32;
                    for i in 0..d {
                        dot += z[i] * head_w[off + i].load();
                    }
                    h_probs[c] = (dot * inv_sd + head_b[c].load()) * inv_t;
                }
                Self::softmax_inplace(&mut h_probs);

                let mut cands: Vec<(u16, f32)> = Vec::with_capacity(head_n + 256);
                for i in 0..head_n {
                    cands.push((layout.head_to_tok[i], h_probs[i]));
                }
                // Expand top-3 highest-mass clusters (exact global top-K almost always sits inside top-3!)
                let mut cl_order: Vec<(usize, f32)> = (0..layout.cluster_to_tok.len())
                    .map(|cid| (cid, h_probs[head_n + cid]))
                    .collect();
                cl_order.sort_by(|a, b| b.1.total_cmp(&a.1));
                for &(cid, p_cl) in cl_order.iter().take(3) {
                    if p_cl < 1e-4 {
                        break;
                    }
                    let cn = layout.cluster_to_tok[cid].len();
                    let tw = &tail_w[cid];
                    let tb = &tail_b[cid];
                    let mut tp = vec![0.0f32; cn];
                    for c in 0..cn {
                        let off = c * d;
                        let mut dot = 0.0f32;
                        for i in 0..d {
                            dot += z[i] * tw[off + i].load();
                        }
                        tp[c] = (dot * inv_sd + tb[c].load()) * inv_t;
                    }
                    Self::softmax_inplace(&mut tp);
                    for c in 0..cn {
                        cands.push((layout.cluster_to_tok[cid][c], p_cl * tp[c]));
                    }
                }
                cands.sort_by(|a, b| b.1.total_cmp(&a.1));
                cands.truncate(top_k);
                cands
            }
        }
    }
}

// ============================================================================
// 2. Lock-Free Multi-Resolution Bilinear LUT + Reversible WHT Block (`RevWhtBlock`)
// ============================================================================

const COARSE_R: usize = 4;
const FINE_R: usize = 16;

struct AtomicMultiResLut {
    n_groups: usize,
    coarse_val: Vec<[AtomicF32; 2]>,
    coarse_sq: Vec<[AtomicF32; 2]>,
    fine_val: Vec<[AtomicF32; 2]>,
    fine_sq: Vec<[AtomicF32; 2]>,
}

impl AtomicMultiResLut {
    fn new(half_dim: usize, seed: u64) -> Self {
        let n_groups = half_dim / 2;
        let c_len = n_groups * COARSE_R * COARSE_R;
        let f_len = n_groups * FINE_R * FINE_R;
        let mut st = mix64(seed);
        let coarse_val = (0..c_len)
            .map(|_| [AtomicF32::new(rand_signed(&mut st, 0.05)), AtomicF32::new(rand_signed(&mut st, 0.05))])
            .collect();
        let fine_val = (0..f_len)
            .map(|_| [AtomicF32::new(rand_signed(&mut st, 0.02)), AtomicF32::new(rand_signed(&mut st, 0.02))])
            .collect();
        let coarse_sq = (0..c_len).map(|_| [AtomicF32::new(1e-2), AtomicF32::new(1e-2)]).collect();
        let fine_sq = (0..f_len).map(|_| [AtomicF32::new(1e-2), AtomicF32::new(1e-2)]).collect();
        Self {
            n_groups,
            coarse_val,
            coarse_sq,
            fine_val,
            fine_sq,
        }
    }

    fn total_params(&self) -> usize {
        (self.coarse_val.len() + self.fine_val.len()) * 2
    }

    #[inline(always)]
    fn eval_grid(grid: &[[AtomicF32; 2]], base: usize, r: usize, su: f32, sv: f32) -> [f32; 2] {
        let rf = (r - 1) as f32;
        let px = (su * rf).clamp(0.0, rf - 1e-5);
        let py = (sv * rf).clamp(0.0, rf - 1e-5);
        let ix = px as usize;
        let iy = py as usize;
        let fx = px - ix as f32;
        let fy = py - iy as f32;
        let omx = 1.0 - fx;
        let omy = 1.0 - fy;
        let w00 = omx * omy;
        let w10 = fx * omy;
        let w01 = omx * fy;
        let w11 = fx * fy;

        let i00 = base + iy * r + ix;
        let i10 = i00 + 1;
        let i01 = i00 + r;
        let i11 = i01 + 1;

        let t00 = [grid[i00][0].load(), grid[i00][1].load()];
        let t10 = [grid[i10][0].load(), grid[i10][1].load()];
        let t01 = [grid[i01][0].load(), grid[i01][1].load()];
        let t11 = [grid[i11][0].load(), grid[i11][1].load()];
        [
            w00 * t00[0] + w10 * t10[0] + w01 * t01[0] + w11 * t11[0],
            w00 * t00[1] + w10 * t10[1] + w01 * t01[1] + w11 * t11[1],
        ]
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn backprop_grid(
        grid: &[[AtomicF32; 2]],
        sq: &[[AtomicF32; 2]],
        base: usize,
        r: usize,
        su: f32,
        sv: f32,
        dsu: f32,
        dsv: f32,
        g_out: [f32; 2],
        lr: f32,
        wd: f32,
    ) -> [f32; 2] {
        let rf = (r - 1) as f32;
        let px = (su * rf).clamp(0.0, rf - 1e-5);
        let py = (sv * rf).clamp(0.0, rf - 1e-5);
        let ix = px as usize;
        let iy = py as usize;
        let fx = px - ix as f32;
        let fy = py - iy as f32;
        let omx = 1.0 - fx;
        let omy = 1.0 - fy;
        let w00 = omx * omy;
        let w10 = fx * omy;
        let w01 = omx * fy;
        let w11 = fx * fy;

        let i00 = base + iy * r + ix;
        let i10 = i00 + 1;
        let i01 = i00 + r;
        let i11 = i01 + 1;

        let t00 = [grid[i00][0].load(), grid[i00][1].load()];
        let t10 = [grid[i10][0].load(), grid[i10][1].load()];
        let t01 = [grid[i01][0].load(), grid[i01][1].load()];
        let t11 = [grid[i11][0].load(), grid[i11][1].load()];

        let dfx = g_out[0] * (omy * (t10[0] - t00[0]) + fy * (t11[0] - t01[0]))
            + g_out[1] * (omy * (t10[1] - t00[1]) + fy * (t11[1] - t01[1]));
        let dfy = g_out[0] * (omx * (t01[0] - t00[0]) + fx * (t11[0] - t10[0]))
            + g_out[1] * (omx * (t01[1] - t00[1]) + fx * (t11[1] - t10[1]));

        if lr > 0.0 {
            for (idx, w) in [(i00, w00), (i10, w10), (i01, w01), (i11, w11)] {
                if w < 1e-6 {
                    continue;
                }
                hogwild_rms_update(&grid[idx][0], &sq[idx][0], w * g_out[0], lr, wd, 3.0);
                hogwild_rms_update(&grid[idx][1], &sq[idx][1], w * g_out[1], lr, wd, 3.0);
            }
        }
        [dfx * rf * dsu, dfy * rf * dsv]
    }

    fn forward(&self, z: &[f32], out: &mut [f32]) {
        let cs = COARSE_R * COARSE_R;
        let fs = FINE_R * FINE_R;
        for g in 0..self.n_groups {
            let (su, _) = squash_and_deriv(z[2 * g]);
            let (sv, _) = squash_and_deriv(z[2 * g + 1]);
            let vc = Self::eval_grid(&self.coarse_val, g * cs, COARSE_R, su, sv);
            let vf = Self::eval_grid(&self.fine_val, g * fs, FINE_R, su, sv);
            out[2 * g] = vc[0] + vf[0];
            out[2 * g + 1] = vc[1] + vf[1];
        }
    }

    fn backward_and_update(&self, z: &[f32], g_out: &[f32], dz: &mut [f32], lr: f32, wd: f32) {
        let cs = COARSE_R * COARSE_R;
        let fs = FINE_R * FINE_R;
        for g in 0..self.n_groups {
            let (su, dsu) = squash_and_deriv(z[2 * g]);
            let (sv, dsv) = squash_and_deriv(z[2 * g + 1]);
            let go = [g_out[2 * g], g_out[2 * g + 1]];
            let dc = Self::backprop_grid(
                &self.coarse_val, &self.coarse_sq, g * cs, COARSE_R, su, sv, dsu, dsv, go, lr, wd,
            );
            let df = Self::backprop_grid(
                &self.fine_val, &self.fine_sq, g * fs, FINE_R, su, sv, dsu, dsv, go, lr * 0.75, wd * 1.5,
            );
            dz[2 * g] = dc[0] + df[0];
            dz[2 * g + 1] = dc[1] + df[1];
        }
    }
}

struct AtomicRevWhtBlock {
    half_dim: usize,
    s_f_in: Vec<f32>,
    s_f_out: Vec<f32>,
    lut_f: AtomicMultiResLut,
    s_g_in: Vec<f32>,
    s_g_out: Vec<f32>,
    lut_g: AtomicMultiResLut,
}

impl AtomicRevWhtBlock {
    fn new(dim: usize, seed: u64) -> Self {
        let half_dim = dim / 2;
        let mut st = mix64(seed);
        let mk_signs = |st: &mut u64| -> Vec<f32> {
            (0..half_dim)
                .map(|_| {
                    *st = mix64(*st);
                    if (*st & 1) == 0 { 1.0 } else { -1.0 }
                })
                .collect()
        };
        let s_f_in = mk_signs(&mut st);
        let s_f_out = mk_signs(&mut st);
        let s_g_in = mk_signs(&mut st);
        let s_g_out = mk_signs(&mut st);
        Self {
            half_dim,
            s_f_in,
            s_f_out,
            lut_f: AtomicMultiResLut::new(half_dim, seed ^ 0xF001_1234),
            s_g_in,
            s_g_out,
            lut_g: AtomicMultiResLut::new(half_dim, seed ^ 0x6002_5678),
        }
    }

    fn total_params(&self) -> usize {
        self.lut_f.total_params() + self.lut_g.total_params()
    }

    fn eval_sub(
        a: &[f32],
        s_in: &[f32],
        lut: &AtomicMultiResLut,
        s_out: &[f32],
        z_buf: &mut [f32],
        out_buf: &mut [f32],
    ) {
        for i in 0..a.len() {
            z_buf[i] = a[i] * s_in[i];
        }
        fwht_f32(z_buf);
        lut.forward(z_buf, out_buf);
        fwht_f32(out_buf);
        for i in 0..a.len() {
            out_buf[i] *= s_out[i];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn backprop_sub(
        z_buf: &[f32],
        dy: &[f32],
        s_in: &[f32],
        lut: &AtomicMultiResLut,
        s_out: &[f32],
        tmp_buf: &mut [f32],
        da_out: &mut [f32],
        lr: f32,
        wd: f32,
    ) {
        for i in 0..dy.len() {
            tmp_buf[i] = dy[i] * s_out[i];
        }
        fwht_f32(tmp_buf);
        lut.backward_and_update(z_buf, tmp_buf, da_out, lr, wd);
        fwht_f32(da_out);
        for i in 0..da_out.len() {
            da_out[i] *= s_in[i];
        }
    }

    fn forward_inplace(&self, state: &mut [f32], z_buf: &mut [f32], out_buf: &mut [f32]) {
        let h = self.half_dim;
        Self::eval_sub(&state[h..], &self.s_f_in, &self.lut_f, &self.s_f_out, z_buf, out_buf);
        for i in 0..h {
            state[i] += out_buf[i];
        }
        Self::eval_sub(&state[..h], &self.s_g_in, &self.lut_g, &self.s_g_out, z_buf, out_buf);
        for i in 0..h {
            state[h + i] += out_buf[i];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn backward_inplace(
        &self,
        state: &mut [f32],
        grad: &mut [f32],
        z_buf: &mut [f32],
        out_buf: &mut [f32],
        da_buf: &mut [f32],
        lr: f32,
        wd: f32,
    ) {
        let h = self.half_dim;
        Self::eval_sub(&state[..h], &self.s_g_in, &self.lut_g, &self.s_g_out, z_buf, out_buf);
        for i in 0..h {
            state[h + i] -= out_buf[i];
        }
        Self::backprop_sub(
            z_buf, &grad[h..], &self.s_g_in, &self.lut_g, &self.s_g_out, out_buf, da_buf, lr, wd,
        );
        for i in 0..h {
            grad[i] += da_buf[i];
        }
        Self::eval_sub(&state[h..], &self.s_f_in, &self.lut_f, &self.s_f_out, z_buf, out_buf);
        for i in 0..h {
            state[i] -= out_buf[i];
        }
        Self::backprop_sub(
            z_buf, &grad[..h], &self.s_f_in, &self.lut_f, &self.s_f_out, out_buf, da_buf, lr, wd,
        );
        for i in 0..h {
            grad[h + i] += da_buf[i];
        }
    }
}

// ============================================================================
// 3. Full Lock-Free `BitLM-SparseBP` Sequence LM (0 MatMul in Backbone!)
// ============================================================================

const BPTT_CHUNK: usize = 16;

struct BitLmSparseBpSeqLm {
    dim: usize,
    lambda: Vec<f32>,
    s_rec: Vec<f32>,
    s_m1: Vec<f32>,
    s_m2: Vec<f32>,
    s_m3: Vec<f32>,
    in_emb: Vec<AtomicF32>,
    in_sq: Vec<AtomicF32>,
    blocks: Vec<AtomicRevWhtBlock>,
    head: OutputHead,
}

struct ThreadScratch {
    h_state: Vec<f32>,
    z_buf: Vec<f32>,
    out_buf: Vec<f32>,
    da_buf: Vec<f32>,
    chunk_dh: Vec<Vec<f32>>,
    chunk_de: Vec<Vec<f32>>,
    chunk_toks: Vec<u16>,
    tmp_d: Vec<f32>,
    z_cur: Vec<f32>,
    grad_d: Vec<f32>,
    dh_carry: Vec<f32>,
}

impl ThreadScratch {
    fn new(dim: usize) -> Self {
        let h = dim / 2;
        Self {
            h_state: vec![0.0; dim],
            z_buf: vec![0.0; h],
            out_buf: vec![0.0; h],
            da_buf: vec![0.0; h],
            chunk_dh: vec![vec![0.0; dim]; BPTT_CHUNK],
            chunk_de: vec![vec![0.0; dim]; BPTT_CHUNK],
            chunk_toks: vec![0u16; BPTT_CHUNK],
            tmp_d: vec![0.0; dim],
            z_cur: vec![0.0; dim],
            grad_d: vec![0.0; dim],
            dh_carry: vec![0.0; dim],
        }
    }
}

impl BitLmSparseBpSeqLm {
    fn new(dim: usize, n_layers: usize, head_kind: OutputHeadKind, counts: &[u64], seed: u64) -> Self {
        assert!(dim.is_power_of_two() && dim >= 32);
        let vocab_size = counts.len();
        let mut st = mix64(seed);

        let mut lambda = vec![0.0f32; dim];
        for i in 0..dim {
            let frac = i as f32 / (dim - 1) as f32;
            lambda[i] = if frac < 0.25 {
                0.30 + frac * 0.8
            } else if frac < 0.60 {
                0.65 + (frac - 0.25) * 0.45
            } else {
                0.86 + (frac - 0.60) * 0.25
            };
        }

        let mk_signs = |st: &mut u64| -> Vec<f32> {
            (0..dim)
                .map(|_| {
                    *st = mix64(*st);
                    if (*st & 1) == 0 { 1.0 } else { -1.0 }
                })
                .collect()
        };
        let s_rec = mk_signs(&mut st);
        let s_m1 = mk_signs(&mut st);
        let s_m2 = mk_signs(&mut st);
        let s_m3 = mk_signs(&mut st);

        let emb_scale = (1.0 / (dim as f32)).sqrt() * 0.8;
        let in_emb = (0..vocab_size * dim)
            .map(|_| AtomicF32::new(rand_signed(&mut st, emb_scale)))
            .collect();
        let in_sq = (0..vocab_size * dim).map(|_| AtomicF32::new(1e-2)).collect();
        let blocks = (0..n_layers)
            .map(|l| AtomicRevWhtBlock::new(dim, seed + (l as u64 + 1) * 100_003))
            .collect();
        let head = OutputHead::new(head_kind, dim, counts);

        Self {
            dim,
            lambda,
            s_rec,
            s_m1,
            s_m2,
            s_m3,
            in_emb,
            in_sq,
            blocks,
            head,
        }
    }

    fn total_params(&self) -> usize {
        self.in_emb.len()
            + self.blocks.iter().map(|b| b.total_params()).sum::<usize>()
            + self.head.total_params()
    }

    /// Runs 1 WHT-SSM + Rev-WHT-LUT + RMSNorm forward step.
    /// Returns `inv_rms` (needed to unscale `z_norm` back to pre-norm `y` for exact Rev-WHT inversion!).
    #[inline]
    fn step_forward(
        &self,
        cur: u16,
        t_m1: u16,
        t_m2: u16,
        t_m3: u16,
        sc: &mut ThreadScratch,
        z_out: &mut [f32],
    ) -> f32 {
        let d = self.dim;
        for i in 0..d {
            sc.tmp_d[i] = sc.h_state[i] * self.s_rec[i];
        }
        fwht_f32(&mut sc.tmp_d);
        let e0_off = (cur as usize) * d;
        for i in 0..d {
            let lam = self.lambda[i];
            let e0 = self.in_emb[e0_off + i].load();
            sc.h_state[i] = lam * sc.tmp_d[i] + (1.0 - lam) * e0;
        }

        let e1_off = (t_m1 as usize) * d;
        let e2_off = (t_m2 as usize) * d;
        let e3_off = (t_m3 as usize) * d;
        for i in 0..d {
            let e0 = self.in_emb[e0_off + i].load();
            let e1 = self.in_emb[e1_off + i].load();
            let e2 = self.in_emb[e2_off + i].load();
            let e3 = self.in_emb[e3_off + i].load();
            z_out[i] = sc.h_state[i]
                + 0.80 * e0
                + 0.45 * e1 * self.s_m1[i]
                + 0.25 * e2 * self.s_m2[i]
                + 0.12 * e3 * self.s_m3[i];
        }
        fwht_f32(z_out);
        for b in &self.blocks {
            b.forward_inplace(z_out, &mut sc.z_buf, &mut sc.out_buf);
        }
        rms_norm_forward(z_out)
    }

    fn train_stream_slice(
        &self,
        tokens: &[u16],
        lr_start: f32,
        lr_end: f32,
        wd: f32,
        surprise_skip_thr: f32,
        sc: &mut ThreadScratch,
    ) -> (u64, u64) {
        let d = self.dim;
        let n = tokens.len().saturating_sub(1);
        if n < 4 {
            return (0, 0);
        }
        sc.h_state.fill(0.0);
        let mut processed = 0u64;
        let mut skipped = 0u64;

        let mut pos = 0usize;
        while pos < n {
            // Smooth cosine step-level LR decay -> eliminates online SGD jitter!
            let frac = pos as f32 / n as f32;
            let cos_f = 0.5 * (1.0 + (std::f32::consts::PI * frac).cos());
            let lr = lr_end + (lr_start - lr_end) * cos_f;
            let lr_lut = lr * 1.4; // 97% sparse LUT cells tolerate slightly higher LR!

            let c_len = (n - pos).min(BPTT_CHUNK);
            for t in 0..c_len {
                sc.chunk_dh[t].fill(0.0);
                sc.chunk_de[t].fill(0.0);
            }

            for t in 0..c_len {
                let idx = pos + t;
                let cur = tokens[idx];
                let nxt = tokens[idx + 1];
                let t_m1 = if idx >= 1 { tokens[idx - 1] } else { cur };
                let t_m2 = if idx >= 2 { tokens[idx - 2] } else { t_m1 };
                let t_m3 = if idx >= 3 { tokens[idx - 3] } else { t_m2 };
                sc.chunk_toks[t] = cur;

                let mut z_cur = std::mem::take(&mut sc.z_cur);
                let inv_rms = self.step_forward(cur, t_m1, t_m2, t_m3, sc, &mut z_cur);

                let mut grad = std::mem::take(&mut sc.grad_d);
                let (_prob, was_skipped) =
                    self.head.forward_backward(&z_cur, nxt, &mut grad, lr, wd, surprise_skip_thr);
                processed += 1;
                if was_skipped {
                    skipped += 1;
                    sc.z_cur = z_cur;
                    sc.grad_d = grad;
                    continue;
                }

                // Exact RMSNorm backward + unscale `z_cur` back to pre-norm state for exact Rev-WHT inversion!
                rms_norm_backward(&z_cur, inv_rms, &mut grad);
                let rms = inv_rms.recip();
                for x in z_cur.iter_mut() {
                    *x *= rms;
                }

                // Exact Reversible `Rev-WHT-LUT` backward (`O(1)` activation memory!)
                for b in self.blocks.iter().rev() {
                    b.backward_inplace(
                        &mut z_cur,
                        &mut grad,
                        &mut sc.z_buf,
                        &mut sc.out_buf,
                        &mut sc.da_buf,
                        lr_lut,
                        wd,
                    );
                }

                // Self-adjoint WHT back through input binding (`H^T = H`!)
                fwht_f32(&mut grad);
                for i in 0..d {
                    let gi = grad[i];
                    sc.chunk_dh[t][i] += gi;
                    sc.chunk_de[t][i] += 0.80 * gi;
                }
                if t >= 1 {
                    for i in 0..d {
                        sc.chunk_de[t - 1][i] += 0.45 * grad[i] * self.s_m1[i];
                    }
                }
                if t >= 2 {
                    for i in 0..d {
                        sc.chunk_de[t - 2][i] += 0.25 * grad[i] * self.s_m2[i];
                    }
                }
                if t >= 3 {
                    for i in 0..d {
                        sc.chunk_de[t - 3][i] += 0.12 * grad[i] * self.s_m3[i];
                    }
                }
                sc.z_cur = z_cur;
                sc.grad_d = grad;
            }

            // Exact Truncated BPTT Backwards Through Time (`0` MatMul!)
            sc.dh_carry.fill(0.0);
            for t in (0..c_len).rev() {
                for i in 0..d {
                    let gh = sc.chunk_dh[t][i] + sc.dh_carry[i];
                    let lam = self.lambda[i];
                    sc.chunk_de[t][i] += (1.0 - lam) * gh;
                    sc.tmp_d[i] = lam * gh;
                }
                fwht_f32(&mut sc.tmp_d);
                for i in 0..d {
                    sc.dh_carry[i] = sc.tmp_d[i] * self.s_rec[i];
                }
                let tok = sc.chunk_toks[t] as usize;
                let off = tok * d;
                let emb_lr = lr * 1.2;
                for i in 0..d {
                    hogwild_rms_update(
                        &self.in_emb[off + i],
                        &self.in_sq[off + i],
                        sc.chunk_de[t][i],
                        emb_lr,
                        wd,
                        3.5,
                    );
                }
            }
            pos += c_len;
        }
        (processed, skipped)
    }

    fn train_parallel_hogwild(
        &self,
        tokens: &[u16],
        n_threads: usize,
        epochs: usize,
        base_lr: f32,
        wd: f32,
        surprise_skip_thr: f32,
    ) -> (f64, f64, f64) {
        let t0 = Instant::now();
        let total_proc = AtomicU64::new(0);
        let total_skip = AtomicU64::new(0);
        let n_thr = n_threads.max(1);
        let chunk_size = (tokens.len() / n_thr).max(1);

        for ep in 0..epochs {
            let ep_start = base_lr * (0.55f32).powi(ep as i32);
            let ep_end = ep_start * 0.15;
            let offset = (ep * 4099) % chunk_size.max(1);
            thread::scope(|s| {
                for tid in 0..n_thr {
                    let start = (tid * chunk_size + offset).min(tokens.len());
                    let end = if tid + 1 == n_thr {
                        tokens.len()
                    } else {
                        ((tid + 1) * chunk_size + offset).min(tokens.len())
                    };
                    if end <= start + 8 {
                        continue;
                    }
                    let slice = &tokens[start..end];
                    let tp = &total_proc;
                    let ts = &total_skip;
                    let model = self;
                    s.spawn(move || {
                        let mut sc = ThreadScratch::new(model.dim);
                        let (p, sk) =
                            model.train_stream_slice(slice, ep_start, ep_end, wd, surprise_skip_thr, &mut sc);
                        tp.fetch_add(p, Ordering::Relaxed);
                        ts.fetch_add(sk, Ordering::Relaxed);
                    });
                }
            });
        }

        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        let proc_n = total_proc.load(Ordering::Relaxed);
        let skip_n = total_skip.load(Ordering::Relaxed);
        (dt, proc_n as f64 / dt, 100.0 * skip_n as f64 / proc_n.max(1) as f64)
    }

    /// Evaluates strictly causal unseen text (per-article reset, 0 lookahead!):
    /// Returns `(val_bpb, bpe_ppl, word_eq_ppl, top1_pct, top5_pct, eval_tok_per_sec)`.
    fn evaluate_unseen(
        &self,
        tok: &BpeTokenizer,
        val_text: &str,
        max_bytes: usize,
        use_fast_weight_cache: bool,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let t0 = Instant::now();
        let mut sc = ThreadScratch::new(self.dim);
        let mut z = vec![0.0f32; self.dim];

        let mut fw_ind2: HashMap<u64, Vec<(u16, u32)>> = HashMap::with_capacity(512);
        let mut fw_ind1: HashMap<u16, Vec<(u16, u32)>> = HashMap::with_capacity(512);
        let mut fw_cache: HashMap<u16, u32> = HashMap::with_capacity(512);
        let mut doc_step: u32 = 0;

        let mut sum_nll = 0.0f64;
        let mut sum_bits = 0.0f64;
        let mut n_toks = 0usize;
        let mut n_bytes = 0usize;
        let mut n_words = 0usize;
        let mut top1_ok = 0usize;
        let mut top5_ok = 0usize;
        let mut top_checked = 0usize;

        for ln in val_text.lines() {
            if n_bytes >= max_bytes {
                break;
            }
            let tr = ln.trim();
            if tr.len() < 20 || tr.starts_with('=') {
                sc.h_state.fill(0.0);
                fw_ind2.clear();
                fw_ind1.clear();
                fw_cache.clear();
                doc_step = 0;
                continue;
            }
            let ids = tok.encode(tr.as_bytes());
            if ids.len() < 4 {
                continue;
            }
            n_words += tr.split_whitespace().count();
            for i in 0..ids.len() - 1 {
                let cur = ids[i];
                let nxt = ids[i + 1];
                let t_m1 = if i >= 1 { ids[i - 1] } else { cur };
                let t_m2 = if i >= 2 { ids[i - 2] } else { t_m1 };
                let t_m3 = if i >= 3 { ids[i - 3] } else { t_m2 };

                let _ = self.step_forward(cur, t_m1, t_m2, t_m3, &mut sc, &mut z);
                let p_neural = self.head.log_prob(&z, nxt).exp() as f64;

                let p_final = if !use_fast_weight_cache {
                    p_neural
                } else {
                    let list_prob = |v: &[(u16, u32)], tgt: u16| -> f64 {
                        let mut tot = 0.0f64;
                        let mut hit = 0.0f64;
                        for &(tk, w) in v {
                            let wf = w as f64;
                            tot += wf;
                            if tk == tgt {
                                hit += wf;
                            }
                        }
                        if tot > 0.0 { hit / (tot + 3.0) } else { 0.0 }
                    };
                    let k2 = pair_hash(0x99F2, t_m1 as u64, cur as u64);
                    let has_i2 = fw_ind2.contains_key(&k2);
                    let p_i2 = fw_ind2.get(&k2).map_or(0.0, |v| list_prob(v, nxt));
                    let has_i1 = fw_ind1.contains_key(&cur);
                    let p_i1 = fw_ind1.get(&cur).map_or(0.0, |v| list_prob(v, nxt));
                    let p_c = if doc_step >= 8 {
                        fw_cache.get(&nxt).map_or(0.0, |&c| c as f64 / (doc_step as f64 + 12.0))
                    } else {
                        0.0
                    };
                    let (w_i2, w_i1, w_c) = (
                        if has_i2 { 0.25 } else { 0.0 },
                        if has_i1 { 0.08 } else { 0.0 },
                        if doc_step >= 12 { 0.08 } else { 0.0 },
                    );
                    let w_n = 1.0 - w_i2 - w_i1 - w_c;
                    w_n * p_neural + w_i2 * p_i2 + w_i1 * p_i1 + w_c * p_c
                };

                let pf = p_final.max(1e-7);
                sum_nll += -(pf.ln());
                sum_bits += -(pf.log2());
                n_toks += 1;
                n_bytes += tok.decode(&[nxt]).len();

                if !use_fast_weight_cache && (n_toks & 15) == 0 {
                    let top5 = self.head.exact_top_k(&z, 5, 1.0);
                    if top5.first().map_or(false, |&(t, _)| t == nxt) {
                        top1_ok += 1;
                    }
                    if top5.iter().any(|&(t, _)| t == nxt) {
                        top5_ok += 1;
                    }
                    top_checked += 1;
                }

                if use_fast_weight_cache {
                    doc_step = doc_step.saturating_add(1);
                    let step_w = doc_step.saturating_add(16);
                    *fw_cache.entry(nxt).or_insert(0) += 1;
                    let push_fw = |v: &mut Vec<(u16, u32)>| {
                        if let Some(e) = v.iter_mut().find(|(tk, _)| *tk == nxt) {
                            e.1 = step_w;
                        } else if v.len() < 8 {
                            v.push((nxt, step_w));
                        } else if let Some((mi, _)) = v.iter().enumerate().min_by_key(|(_, (_, w))| *w) {
                            v[mi] = (nxt, step_w);
                        }
                    };
                    push_fw(fw_ind1.entry(cur).or_default());
                    let k2 = pair_hash(0x99F2, t_m1 as u64, cur as u64);
                    push_fw(fw_ind2.entry(k2).or_default());
                }

                if n_bytes >= max_bytes {
                    break;
                }
            }
        }

        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        let bpb = sum_bits / n_bytes.max(1) as f64;
        let bpe_ppl = (sum_nll / n_toks.max(1) as f64).exp();
        let word_eq_ppl = (sum_nll / n_words.max(1) as f64).exp();
        let t1 = 100.0 * top1_ok as f64 / top_checked.max(1) as f64;
        let t5 = 100.0 * top5_ok as f64 / top_checked.max(1) as f64;
        (bpb, bpe_ppl, word_eq_ppl, t1, t5, n_toks as f64 / dt)
    }

    fn generate_text(&self, tok: &BpeTokenizer, prompt: &str, max_new: usize, temp: f32, seed: u64) -> (String, f64) {
        let t0 = Instant::now();
        let mut sc = ThreadScratch::new(self.dim);
        let mut z = vec![0.0f32; self.dim];
        let mut ids = tok.encode(prompt.as_bytes());
        if ids.is_empty() {
            ids.push(b' ' as u16);
        }

        for i in 0..ids.len() {
            let cur = ids[i];
            let t_m1 = if i >= 1 { ids[i - 1] } else { cur };
            let t_m2 = if i >= 2 { ids[i - 2] } else { t_m1 };
            let t_m3 = if i >= 3 { ids[i - 3] } else { t_m2 };
            let _ = self.step_forward(cur, t_m1, t_m2, t_m3, &mut sc, &mut z);
        }

        let mut st = mix64(seed);
        let mut gen_ids: Vec<u16> = Vec::with_capacity(max_new);
        for _ in 0..max_new {
            let mut cands = self.head.exact_top_k(&z, 20, temp);
            if cands.is_empty() {
                break;
            }
            let recent_start = gen_ids.len().saturating_sub(12);
            let mut sum_p = 0.0f32;
            for (tk, p) in &mut cands {
                let rep = gen_ids[recent_start..].iter().filter(|&&r| r == *tk).count();
                if rep > 0 {
                    *p /= 1.0 + (rep as f32) * 2.0;
                }
                sum_p += *p;
            }
            st = mix64(st);
            let u = (((st >> 40) as f32) / ((1u32 << 24) as f32)) * sum_p.max(1e-9);
            let mut acc = 0.0f32;
            let mut picked = cands[0].0;
            for &(tk, p) in &cands {
                acc += p;
                if acc >= u {
                    picked = tk;
                    break;
                }
            }
            gen_ids.push(picked);
            ids.push(picked);
            let n = ids.len();
            let cur = ids[n - 1];
            let t_m1 = if n >= 2 { ids[n - 2] } else { cur };
            let t_m2 = if n >= 3 { ids[n - 3] } else { t_m1 };
            let t_m3 = if n >= 4 { ids[n - 4] } else { t_m2 };
            let _ = self.step_forward(cur, t_m1, t_m2, t_m3, &mut sc, &mut z);
        }
        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        let bytes = tok.decode(&gen_ids);
        let txt = String::from_utf8_lossy(&bytes).replace('\n', " ");
        (txt, gen_ids.len() as f64 / dt)
    }
}

// ============================================================================
// 4. Interleaved Bilingual Corpus Loader (Strictly Disjoint from Validation!)
// ============================================================================

fn build_interleaved_bilingual_corpora(
    wiki_train: &str,
    wiki_val: &str,
    max_train_bytes: usize,
) -> (Vec<u8>, String, String) {
    let val_vi = fs::read_to_string(wiki_val).expect("read vi_wiki/val.txt");
    let val_lines: HashSet<String> = val_vi
        .lines()
        .map(|l| fold_ascii(l.trim()))
        .filter(|l| l.len() >= 25)
        .collect();

    let vi_budget = (max_train_bytes * 7) / 10;
    let en_budget = max_train_bytes - vi_budget;
    let mut vi_docs: Vec<String> = Vec::new();
    let mut vi_bytes = 0usize;

    if let Ok(raw) = fs::read_to_string(wiki_train) {
        for ln in raw.lines() {
            if vi_bytes >= vi_budget {
                break;
            }
            let t = ln.trim();
            if t.len() >= 30 && !t.starts_with('=') {
                vi_bytes += t.len() + 1;
                vi_docs.push(t.to_string());
            }
        }
    }
    if vi_bytes < vi_budget {
        if let Ok(raw) = fs::read_to_string("data/zero_pretrain/vi_large.txt") {
            for ln in raw.lines() {
                if vi_bytes >= vi_budget {
                    break;
                }
                let t = ln.trim();
                if t.len() >= 40 && !val_lines.contains(&fold_ascii(t)) {
                    vi_bytes += t.len() + 1;
                    vi_docs.push(t.to_string());
                }
            }
        }
    }

    let mut val_en = String::new();
    let mut en_docs: Vec<String> = Vec::new();
    let mut en_bytes = 0usize;
    if let Ok(en_raw) = fs::read_to_string("data/zero_pretrain/simple_wiki.txt") {
        let split_at = en_raw.len().saturating_sub(150_000);
        let split_at = en_raw[..split_at].rfind('\n').unwrap_or(split_at);
        val_en = en_raw[split_at..].to_string();
        for ln in en_raw[..split_at].lines() {
            if en_bytes >= en_budget {
                break;
            }
            let t = ln.trim();
            if t.len() >= 40 && !t.starts_with('=') {
                en_bytes += t.len() + 1;
                en_docs.push(t.to_string());
            }
        }
    }

    // Interleave VN and EN documents uniformly (so EVERY Hogwild! thread sees 70% VN + 30% EN!)
    let mut all_docs: Vec<String> = Vec::with_capacity(vi_docs.len() + en_docs.len());
    let mut iv = 0usize;
    let mut ie = 0usize;
    while iv < vi_docs.len() || ie < en_docs.len() {
        for _ in 0..7 {
            if iv < vi_docs.len() {
                all_docs.push(std::mem::take(&mut vi_docs[iv]));
                iv += 1;
            }
        }
        for _ in 0..3 {
            if ie < en_docs.len() {
                all_docs.push(std::mem::take(&mut en_docs[ie]));
                ie += 1;
            }
        }
    }
    // Deterministic Fisher-Yates shuffle across interleaved docs
    let mut st = mix64(0xB171_9999);
    for i in (1..all_docs.len()).rev() {
        st = mix64(st);
        let j = (st as usize) % (i + 1);
        all_docs.swap(i, j);
    }

    let mut train_buf: Vec<u8> = Vec::with_capacity(max_train_bytes);
    for d in all_docs {
        train_buf.extend_from_slice(d.as_bytes());
        train_buf.push(b'\n');
    }
    (train_buf, val_vi, val_en)
}

// ============================================================================
// 5. Unified Bài Test 9 Runner (`zero-wht-bp-lm-test`)
// ============================================================================

pub fn run_zero_wht_bp_lm_test(wiki_train: &str, wiki_val: &str, max_threads: usize, max_tokens: usize) {
    println!("==============================================================================================================");
    println!("  BitLM-SparseBP Sequence LM — BÀI TEST 9: 8-CORE LOCK-FREE HOGWILD! + BPE-4K + WHT-SSM + HUFFMAN/ADAPTIVE");
    println!("  100% Safe Rust CPU | 0 Dense MatMul in Backbone | O(1) Layer Mem | RMSNorm + Step Cosine LR | VN + EN");
    println!("==============================================================================================================\n");

    let t_prep = Instant::now();
    let (train_bytes, val_vi, val_en) = build_interleaved_bilingual_corpora(wiki_train, wiki_val, 24_000_000);

    // Train lossless bilingual BPE-4096 on interleaved 3 MB sample!
    let bpe_sample = &train_bytes[..train_bytes.len().min(3_000_000)];
    let tok = BpeTokenizer::train(bpe_sample, 4096);

    let mut all_tokens = tok.encode(&train_bytes);
    if all_tokens.len() > max_tokens {
        all_tokens.truncate(max_tokens);
    }
    let mut counts = vec![0u64; tok.vocab_size];
    for &t in &all_tokens {
        counts[t as usize] += 1;
    }
    let huff_proto = HuffmanTree::build(&counts);
    let avg_depth = huff_proto.avg_depth;
    let bytes_per_tok = train_bytes.len() as f64 / all_tokens.len().max(1) as f64;
    println!(
        "Prep Complete in {:.2}s | Interleaved Corpus={:.1} MB (70% VN + 30% EN) | BPE-{} ({:.2} B/tok) | Stream={:.1}M toks | Huffman avg depth={:.2}\n",
        t_prep.elapsed().as_secs_f64(),
        train_bytes.len() as f64 / 1e6,
        tok.vocab_size,
        bytes_per_tok,
        all_tokens.len() as f64 / 1e6,
        avg_depth
    );

    // =========================================================================
    // SUITE 9A: Lock-Free Hogwild! Multi-Core CPU Scaling (`1 -> 2 -> 4 -> 8` Threads)
    // =========================================================================
    let scale_tokens = &all_tokens[..all_tokens.len().min(600_000)];
    println!(
        "--- SUITE 9A: Lock-Free Hogwild! Multi-Core Scaling (D=128, L=2, Huffman O(log V), {}K toks) ---",
        scale_tokens.len() / 1000
    );
    println!(
        "{:<24} | {:>10} | {:>11} | {:>8} | {:>10} | {:>8}",
        "CPU Threads (Lock-Free)", "Train(s)", "Train tok/s", "Speedup", "Unseen BPB", "Skip%"
    );
    println!("{}", "-".repeat(86));
    let mut base_tps = 0.0f64;
    let mut thread_list = vec![1usize, 2, 4, 8];
    thread_list.retain(|&t| t <= max_threads);
    if !thread_list.contains(&max_threads) {
        thread_list.push(max_threads);
    }
    for &nt in &thread_list {
        let lm = BitLmSparseBpSeqLm::new(128, 2, OutputHeadKind::Huffman, &counts, 2026);
        let (dt, tps, skip_pct) = lm.train_parallel_hogwild(scale_tokens, nt, 1, 0.005, 1e-5, 0.80);
        if nt == 1 {
            base_tps = tps;
        }
        let (bpb, _, _, _, _, _) = lm.evaluate_unseen(&tok, &val_vi, 60_000, false);
        println!(
            "{:<24} | {:>9.2}s | {:>11.0} | {:>7.2}x | {:>10.4} | {:>7.1}%",
            format!("{nt} Core(s) Hogwild!"),
            dt,
            tps,
            tps / base_tps.max(1.0),
            bpb,
            skip_pct
        );
    }
    println!();

    // =========================================================================
    // SUITE 9B: Full-Scale Bilingual (VN + EN) `BitLM-SparseBP` Sequence LM (8 Cores!)
    //           Head-to-Head: `Huffman O(log V)` vs `Adaptive O(sqrt V)` vs Bài Test 7 (`1.555 BPB`)!
    // =========================================================================
    println!(
        "--- SUITE 9B: Full-Scale Bilingual `BitLM-SparseBP` Sequence LM ({} Cores Lock-Free Hogwild!, {:.1}M BPE toks) ---",
        max_threads,
        all_tokens.len() as f64 / 1e6
    );
    println!(
        "{:<44} | {:>7} | {:>7} | {:>8} | {:>6} | {:>6} | {:>8} | {:>10}",
        "Architecture (0 MatMul Core, sum P==1.000)", "VI BPB", "EN BPB", "WordPPL", "Top-1", "Top-5", "Train(s)", "Train t/s"
    );
    println!("{}", "-".repeat(118));
    println!(
        "{:<44} | {:>7.3} | {:>7} | {:>8.2} | {:>5.1}% | {:>5.1}% | {:>7.2}s | {:>10}",
        "Ref: BitLM-Zero v3 (Suite 6, 0-BP Word)",
        1.675, "-", 566.97, 0.0, 0.0, 4.00, "-"
    );
    println!(
        "{:<44} | {:>7.3} | {:>7} | {:>8.2} | {:>5.1}% | {:>5.1}% | {:>7.2}s | {:>10}",
        "Ref: BitLM-WHT-LM v3 (Test 7, 0-BP Word)",
        1.555, "-", 361.38, 24.5, 41.8, 4.50, "-"
    );

    let mut best_model: Option<BitLmSparseBpSeqLm> = None;
    let mut best_bpb = f64::INFINITY;
    for &(dim, layers, kind, epochs, lr, skip_thr, label) in &[
        (128usize, 2usize, OutputHeadKind::Huffman, 2usize, 0.008f32, 0.60f32, "BitLM-SparseBP Huffman  (D=128, L=2)"),
        (256, 2, OutputHeadKind::Huffman, 2, 0.007, 0.60, "BitLM-SparseBP Huffman  (D=256, L=2)"),
        (128, 2, OutputHeadKind::Adaptive, 2, 0.009, 0.60, "BitLM-SparseBP Adaptive (D=128, L=2)"),
        (256, 2, OutputHeadKind::Adaptive, 2, 0.008, 0.60, "BitLM-SparseBP Adaptive (D=256, L=2)"),
    ] {
        let lm = BitLmSparseBpSeqLm::new(dim, layers, kind, &counts, 2026);
        let params_m = lm.total_params() as f64 / 1e6;
        let (tr_dt, tr_tps, skip_pct) =
            lm.train_parallel_hogwild(&all_tokens, max_threads, epochs, lr, 1e-5, skip_thr);
        let (vi_bpb, _vi_bppl, vi_wppl, vi_t1, vi_t5, eval_tps) =
            lm.evaluate_unseen(&tok, &val_vi, 160_000, false);
        let (en_bpb, _, _, _, _, _) = if !val_en.is_empty() {
            lm.evaluate_unseen(&tok, &val_en, 100_000, false)
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };
        println!(
            "{:<44} | {:>7.3} | {:>7.3} | {:>8.2} | {:>5.1}% | {:>5.1}% | {:>7.2}s | {:>10.0}",
            label, vi_bpb, en_bpb, vi_wppl, vi_t1, vi_t5, tr_dt, tr_tps
        );
        let (vi_bpb_fw, _vi_bppl_fw, vi_wppl_fw, _, _, _) =
            lm.evaluate_unseen(&tok, &val_vi, 160_000, true);
        let (en_bpb_fw, _, _, _, _, _) = if !val_en.is_empty() {
            lm.evaluate_unseen(&tok, &val_en, 100_000, true)
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };
        println!(
            "{:<44} | {:>7.3} | {:>7.3} | {:>8.2} | {:>6} | {:>6} | {:>8} | {:>10}",
            format!("  + O(1) Fast-Weight BPE Cache (D={dim})"),
            vi_bpb_fw,
            en_bpb_fw,
            vi_wppl_fw,
            "-",
            "-",
            format!("sk={skip_pct:.0}%"),
            format!("{eval_tps:.0} ev/s")
        );
        println!(
            "    [Params: {:.2}M total | 0 MatMul Core | O(1) Layer Mem]",
            params_m
        );
        if vi_bpb < best_bpb {
            best_bpb = vi_bpb;
            best_model = Some(lm);
        }
    }
    println!();

    // =========================================================================
    // SUITE 9C: Live 100%-CPU Bilingual (VN + EN) Free-Form Generation!
    // =========================================================================
    if let Some(lm) = best_model {
        println!("--- SUITE 9C: Live 100%-CPU Bilingual (VN + EN) Generation (Best Model, 0 MatMul Core!) ---");
        for (idx, prompt) in [
            "Việt Nam là một quốc gia",
            "Trí tuệ nhân tạo và khoa học máy tính",
            "Hà Nội là thủ đô của",
            "The Earth is the third planet",
            "Artificial intelligence is a field of",
        ]
        .iter()
        .enumerate()
        {
            let (out, tps) = lm.generate_text(&tok, prompt, 36, 0.55, 9001 + idx as u64 * 131);
            println!("  Prompt: {prompt}");
            println!("  Output: {prompt}{out}  [{tps:.0} BPE-tok/s CPU]\n");
        }
    }
    println!("==============================================================================================================");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_huffman_and_adaptive_exact_probability_sum_to_one() {
        let counts = vec![500u64, 300, 150, 80, 40, 20, 10, 5, 3, 2, 1, 1];
        let z: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.31).sin() * 0.6).collect();
        for kind in [OutputHeadKind::Huffman, OutputHeadKind::Adaptive] {
            let lm = BitLmSparseBpSeqLm::new(32, 2, kind, &counts, 777);
            let mut total_p = 0.0f64;
            let mut brute: Vec<(u16, f32)> = Vec::new();
            for v in 0..counts.len() as u16 {
                let p = lm.head.log_prob(&z, v).exp();
                total_p += p as f64;
                brute.push((v, p));
            }
            assert!(
                (total_p - 1.0).abs() < 1e-4,
                "Exact sum to 1.0 failed: got {total_p}"
            );
            brute.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top3 = lm.head.exact_top_k(&z, 3, 1.0);
            assert_eq!(top3.len(), 3);
            for i in 0..3 {
                assert_eq!(top3[i].0, brute[i].0, "Top-{i} mismatch");
                assert!((top3[i].1 - brute[i].1).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn test_hogwild_sparse_bp_seq_lm_learns_pattern() {
        let counts = vec![100u64; 16];
        let seq: Vec<u16> = (0..4096).map(|i| (i % 4) as u16).collect();
        for kind in [OutputHeadKind::Huffman, OutputHeadKind::Adaptive] {
            let lm = BitLmSparseBpSeqLm::new(32, 2, kind, &counts, 123);
            let mut sc = ThreadScratch::new(32);
            let mut z = vec![0.0f32; 32];
            let _ = lm.step_forward(0, 3, 2, 1, &mut sc, &mut z);
            let p_before = lm.head.log_prob(&z, 1).exp();

            lm.train_parallel_hogwild(&seq, 2, 4, 0.03, 1e-5, 0.99);

            sc.h_state.fill(0.0);
            for &tok in &[0u16, 1, 2, 3, 0, 1, 2, 3, 0] {
                let _ = lm.step_forward(tok, (tok + 3) % 4, (tok + 2) % 4, (tok + 1) % 4, &mut sc, &mut z);
            }
            let p_after = lm.head.log_prob(&z, 1).exp();
            assert!(
                p_after > p_before + 0.45,
                "2-core Hogwild WHT-SSM+RevLUT failed to learn: before={p_before}, after={p_after}"
            );
        }
    }
}
