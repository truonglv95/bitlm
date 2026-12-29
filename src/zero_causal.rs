//! BitLM-Zero v5 — Bài Test 2: "LATENT CAUSAL CONCEPT GRAPH + SIGNED POLARITY ALGEBRA"
//!
//! Strictly **100% Pure Rust CPU | 0 Dense MatMul | 0 Backpropagation | 0 External Crates | 0 Test Leakage**.
//!
//! Evaluates whether structured unsupervised causal reasoning over **2.0M real encyclopedic + STEM
//! documents** (`1.25M` Wiki/SimpleWiki/Sci + `743K` OpenStax/Khan Academy STEM, strictly deduplicated)
//! breaks past retrieval+PMI limits on **adversarially-filtered `AI2 ARC-Challenge` (`1,172` test)**
//! and **`AI2 ARC-Easy` (`500` test)**:
//!   1. **Dual-Brain `.zero3` Retrieval** (`1.25M` Wiki `.zero3` + `743K` STEM `.zero3`, `< 180 MB` active RAM).
//!   2. **2M-Doc Unsupervised Directed Causal, Taxonomic & Contrastive Graph (`CAUSES`, `BECAUSE`, `IS_A`, `CONTRAST`)**
//!      with sparse 2-hop spreading activation (`Q -> M -> C_i` and `C_i -> M -> Q`).
//!   3. **Core-Question-Sentence Focus** (separates the final interrogative clause from high-IDF story
//!      context distractors like `"copper wires"` or `"farmers in Wyoming"`).
//!   4. **Choice-Internal Factuality & Causal Truth Verification (`S_truth(C_i)`)** — checks whether
//!      concepts *inside* candidate choice `C_i` itself are factually/causally supported in the corpus!
//!   5. **Signed Qualitative Polarity Algebra (`+1 / -1` edges)** + Negation-Aware Question Flipping.
//!   6. **`L=1` Local 0-Backprop PC Cortical Reranker** (winning `L=1` rule from Bài Test 1!) trained
//!      on strictly zero-leakage science train splits (`ARC-C train + ARC-E train + SciMC train`).

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::zero_v2::{
    McItem, SparseMarginLearner, fnv1a64, fold_ascii, load_arc, load_babi, mix64, pair_hash,
    split_sentences, tokenize_words,
};
use crate::zero_v4::Zero3Brain;
use crate::zero_world::SymbolicWorldModel;

// ============================================================================
// 0. Op Counter, Inflectional Stemmer & Universal Discourse Cues (0 Hardcoded Physics!)
// ============================================================================

static CAUSAL_OPS: AtomicU64 = AtomicU64::new(0);

#[inline(always)]
fn reset_cops() {
    CAUSAL_OPS.store(0, Ordering::Relaxed);
}

#[inline(always)]
fn read_cops() -> u64 {
    CAUSAL_OPS.load(Ordering::Relaxed)
}

#[inline(always)]
fn add_cops(n: u64) {
    CAUSAL_OPS.fetch_add(n, Ordering::Relaxed);
}

/// Lightweight universal English inflectional stemmer (`0` external crates).
pub fn stem_en(raw: &str) -> String {
    let w = fold_ascii(raw);
    let n = w.len();
    if n <= 3 {
        return w;
    }
    if n >= 5 && w.ends_with("ies") {
        return format!("{}y", &w[..n - 3]);
    }
    if n >= 6 && w.ends_with("ing") {
        let base = &w[..n - 3];
        if base.len() >= 3 && base.as_bytes()[base.len() - 1] == base.as_bytes()[base.len() - 2] {
            return base[..base.len() - 1].to_string();
        }
        return base.to_string();
    }
    if n >= 5 && w.ends_with("ied") {
        return format!("{}y", &w[..n - 3]);
    }
    if n >= 5 && w.ends_with("ed") && !w.ends_with("eed") {
        let base = &w[..n - 2];
        if base.len() >= 3 && base.as_bytes()[base.len() - 1] == base.as_bytes()[base.len() - 2] {
            return base[..base.len() - 1].to_string();
        }
        return base.to_string();
    }
    if n >= 5 && (w.ends_with("ses") || w.ends_with("xes") || w.ends_with("ches") || w.ends_with("shes")) {
        return w[..n - 2].to_string();
    }
    if n >= 4 && w.ends_with('s') && !w.ends_with("ss") && !w.ends_with("us") && !w.ends_with("is") {
        return w[..n - 1].to_string();
    }
    w
}

#[inline(always)]
fn hash32(h64: u64) -> u32 {
    let m = mix64(h64);
    ((m ^ (m >> 32)) as u32).max(1)
}

#[inline(always)]
fn stem_id(s: &str) -> u32 {
    hash32(fnv1a64(s.as_bytes()))
}

#[inline(always)]
fn uni32(folded: &str) -> u32 {
    hash32(fnv1a64(folded.as_bytes()))
}

#[inline(always)]
fn bi32(a: &str, b: &str) -> u32 {
    hash32(pair_hash(0xB16A, fnv1a64(a.as_bytes()), fnv1a64(b.as_bytes())))
}

fn is_func_word(w: &str) -> bool {
    matches!(
        w,
        "the"
            | "and"
            | "for"
            | "that"
            | "with"
            | "from"
            | "this"
            | "are"
            | "was"
            | "were"
            | "have"
            | "has"
            | "had"
            | "not"
            | "but"
            | "can"
            | "will"
            | "would"
            | "could"
            | "should"
            | "may"
            | "might"
            | "into"
            | "onto"
            | "over"
            | "under"
            | "between"
            | "through"
            | "during"
            | "about"
            | "such"
            | "than"
            | "then"
            | "when"
            | "where"
            | "which"
            | "what"
            | "who"
            | "whom"
            | "whose"
            | "how"
            | "why"
            | "their"
            | "there"
            | "they"
            | "them"
            | "these"
            | "those"
            | "its"
            | "our"
            | "your"
            | "his"
            | "her"
            | "she"
            | "him"
            | "you"
            | "all"
            | "any"
            | "each"
            | "some"
            | "other"
            | "most"
            | "many"
            | "much"
            | "very"
            | "also"
            | "only"
            | "just"
            | "because"
            | "since"
            | "while"
            | "being"
            | "been"
            | "does"
            | "did"
            | "make"
            | "made"
            | "used"
            | "using"
            | "use"
            | "one"
            | "two"
            | "three"
            | "four"
            | "both"
            | "same"
            | "different"
            | "following"
            | "statement"
            | "best"
            | "likely"
            | "example"
            | "describe"
            | "describes"
            | "student"
            | "students"
            | "scientist"
            | "group"
    )
}

/// Universal English directional polarity cue (`+1` UP / `-1` DOWN / `0` neutral).
fn polarity_cue(w: &str) -> i8 {
    match w {
        "increase" | "increases" | "increasing" | "increased" | "increas" | "higher" | "high"
        | "more" | "faster" | "fast" | "greater" | "great" | "larger" | "large" | "longer"
        | "long" | "warmer" | "warm" | "hotter" | "hot" | "stronger" | "strong" | "rise"
        | "rises" | "rising" | "gain" | "gains" | "gaining" | "expand" | "expands" | "expanding"
        | "grow" | "grows" | "growing" | "heavier" | "heavy" | "thicker" | "thick" | "denser"
        | "dense" | "brighter" | "bright" | "louder" | "loud" | "accelerate" | "accelerates"
        | "accelerating" | "above" | "add" | "added" | "adding" | "double" | "doubles"
        | "maximum" => 1,
        "decrease" | "decreases" | "decreasing" | "decreased" | "decreas" | "lower" | "low"
        | "less" | "fewer" | "few" | "slower" | "slow" | "slows" | "slowing" | "smaller"
        | "small" | "shorter" | "short" | "cooler" | "cool" | "colder" | "cold" | "weaker"
        | "weak" | "drop" | "drops" | "dropping" | "fall" | "falls" | "falling" | "lose"
        | "loses" | "losing" | "loss" | "shrink" | "shrinks" | "shrinking" | "contract"
        | "contracts" | "lighter" | "thinner" | "thin" | "dimmer" | "quieter" | "reduce"
        | "reduces" | "reducing" | "reduced" | "reduc" | "below" | "remove" | "removed"
        | "removing" | "half" | "halves" | "minimum" | "stop" | "stops" => -1,
        _ => 0,
    }
}

fn extract_clause_concepts(clause: &str) -> (Vec<u32>, i8, Vec<(u32, String)>) {
    let raw_toks = tokenize_words(clause);
    let mut ids = Vec::with_capacity(16);
    let mut dbg = Vec::with_capacity(16);
    let mut seen = HashSet::new();
    let mut pos_c = 0i32;
    let mut neg_c = 0i32;
    let mut negate_next = false;

    for raw in &raw_toks {
        let low = fold_ascii(raw);
        if low.len() < 2 {
            continue;
        }
        if matches!(low.as_str(), "not" | "no" | "never" | "without" | "cannot" | "dont" | "doesnt") {
            negate_next = true;
            continue;
        }
        let pol = polarity_cue(&low);
        if pol != 0 {
            let eff = if negate_next { -pol } else { pol };
            if eff > 0 {
                pos_c += 1;
            } else {
                neg_c += 1;
            }
            negate_next = false;
            continue;
        }
        negate_next = false;
        if low.len() < 3 || is_func_word(&low) {
            continue;
        }
        let st = stem_en(&low);
        if st.len() < 3 || is_func_word(&st) {
            continue;
        }
        let id = stem_id(&st);
        if seen.insert(id) {
            ids.push(id);
            dbg.push((id, st));
        }
    }
    let net_pol = if pos_c > 0 && neg_c == 0 {
        1
    } else if neg_c > 0 && pos_c == 0 {
        -1
    } else {
        0
    };
    (ids, net_pol, dbg)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RelationKind {
    ForwardCause,
    ReverseCause,
    TaxoMech,
    Contrast,
}

fn split_causal_sentence(sent: &str) -> Option<(&str, &str, RelationKind)> {
    let lower = sent.to_ascii_lowercase();
    const REV_MARKERS: &[&str] = &[
        " because ",
        " caused by ",
        " due to ",
        " results from ",
        " resulting from ",
        " produced by ",
        " formed by ",
        " depends on ",
        " depend on ",
        " driven by ",
        " powered by ",
        " requires ",
        " require ",
    ];
    for m in REV_MARKERS {
        if let Some(idx) = lower.find(m) {
            let l = &sent[..idx];
            let r = &sent[idx + m.len()..];
            if l.len() >= 10 && r.len() >= 10 {
                return Some((l, r, RelationKind::ReverseCause));
            }
        }
    }

    const FWD_MARKERS: &[&str] = &[
        " causes ",
        " cause ",
        " caused ",
        " leads to ",
        " lead to ",
        " results in ",
        " result in ",
        " produces ",
        " produce ",
        " creates ",
        " triggers ",
        " forms ",
        " converts ",
        " transforms ",
        " turns into ",
        " enables ",
        " allows ",
        " therefore ",
        " thus ",
        " consequently ",
        " as a result ",
        " so that ",
        " means ",
        " determines ",
        " controls ",
    ];
    for m in FWD_MARKERS {
        if let Some(idx) = lower.find(m) {
            let l = &sent[..idx];
            let r = &sent[idx + m.len()..];
            if l.len() >= 10 && r.len() >= 10 {
                return Some((l, r, RelationKind::ForwardCause));
            }
        }
    }

    if lower.starts_with("if ") || lower.starts_with("when ") || lower.starts_with("as ") {
        if let Some(comma) = sent.find(',') {
            let l = &sent[..comma];
            let r = &sent[comma + 1..];
            if l.len() >= 10 && r.len() >= 10 {
                return Some((l, r, RelationKind::ForwardCause));
            }
        }
    }

    const CONTRAST_MARKERS: &[&str] = &[
        " whereas ",
        " unlike ",
        " instead of ",
        " rather than ",
        " opposite of ",
        " in contrast to ",
        " in contrast, ",
    ];
    for m in CONTRAST_MARKERS {
        if let Some(idx) = lower.find(m) {
            let l = &sent[..idx];
            let r = &sent[idx + m.len()..];
            if l.len() >= 8 && r.len() >= 8 {
                return Some((l, r, RelationKind::Contrast));
            }
        }
    }

    const TAXO_MARKERS: &[&str] = &[
        " is a ",
        " is an ",
        " is the ",
        " are the ",
        " refers to ",
        " defined as ",
        " known as ",
        " consists of ",
        " composed of ",
        " contains ",
        " made of ",
        " used to ",
        " measures ",
        " absorbs ",
        " releases ",
        " transfers ",
        " carries ",
        " breaks down ",
        " protects ",
        " regulates ",
    ];
    for m in TAXO_MARKERS {
        if let Some(idx) = lower.find(m) {
            let l = &sent[..idx];
            let r = &sent[idx + m.len()..];
            if l.len() >= 6 && r.len() >= 10 {
                return Some((l, r, RelationKind::TaxoMech));
            }
        }
    }

    None
}

// ============================================================================
// 1. CausalConceptGraph — Multi-Core 2M-Doc Unsupervised Graph Builder (0 MatMul!)
// ============================================================================

pub struct CausalConceptGraph {
    pub n_sents: u32,
    pub n_causal_sents: u32,
    pub n_signed_sents: u32,
    pub df: HashMap<u32, u32>,
    pub id_to_word: HashMap<u32, String>,
    pub fwd_cause: HashMap<u32, Vec<(u32, i16)>>,
    pub rev_cause: HashMap<u32, Vec<(u32, i16)>>,
    pub taxo_mech: HashMap<u32, Vec<(u32, i16)>>,
    pub contrast: HashMap<u32, Vec<(u32, i16)>>,
    pub signed_cause: HashMap<u32, Vec<(u32, i16, i8)>>,
}

struct WorkerCausalStats {
    n_sents: u32,
    n_causal: u32,
    n_signed: u32,
    df: HashMap<u32, u32>,
    words: HashMap<u32, String>,
    fwd_edges: HashMap<(u32, u32), u32>,
    taxo_edges: HashMap<(u32, u32), u32>,
    contrast_edges: HashMap<(u32, u32), u32>,
    signed_edges: HashMap<(u32, u32), (u32, u32)>,
}

impl WorkerCausalStats {
    fn new() -> Self {
        Self {
            n_sents: 0,
            n_causal: 0,
            n_signed: 0,
            df: HashMap::with_capacity(32_768),
            words: HashMap::with_capacity(32_768),
            fwd_edges: HashMap::with_capacity(131_072),
            taxo_edges: HashMap::with_capacity(131_072),
            contrast_edges: HashMap::with_capacity(16_384),
            signed_edges: HashMap::with_capacity(32_768),
        }
    }
}

impl CausalConceptGraph {
    pub fn build_from_corpora(corpus_paths: &[&str], threads: usize) -> Result<Self, String> {
        let mut lines: Vec<String> = Vec::with_capacity(1_500_000);
        for &p in corpus_paths {
            if !std::path::Path::new(p).exists() {
                continue;
            }
            let f = File::open(p).map_err(|e| format!("open {p}: {e}"))?;
            let reader = BufReader::with_capacity(1 << 20, f);
            for ln in reader.lines().map_while(Result::ok) {
                if ln.len() >= 30 {
                    lines.push(ln);
                }
            }
        }
        let nt = threads.max(1).min(lines.len().max(1));
        let chunk = (lines.len() + nt - 1) / nt;

        let partials: Vec<WorkerCausalStats> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(nt);
            for t in 0..nt {
                let lo = t * chunk;
                let hi = (lo + chunk).min(lines.len());
                if lo >= hi {
                    continue;
                }
                let slice = &lines[lo..hi];
                handles.push(s.spawn(move || {
                    let mut st = WorkerCausalStats::new();
                    for doc in slice {
                        // Split multi-sentence paragraphs cleanly so Wikipedia docs yield every causal sentence!
                        let sents = if doc.len() > 220 {
                            split_sentences(doc)
                        } else {
                            vec![doc.clone()]
                        };
                        for sent in &sents {
                            st.n_sents += 1;
                            if sent.len() < 30 || sent.len() > 420 {
                                continue;
                            }
                            let Some((l_str, r_str, kind)) = split_causal_sentence(sent) else {
                                continue;
                            };
                            let (mut l_ids, l_pol, l_dbg) = extract_clause_concepts(l_str);
                            let (mut r_ids, r_pol, r_dbg) = extract_clause_concepts(r_str);
                            if l_ids.is_empty() || r_ids.is_empty() {
                                continue;
                            }
                            l_ids.truncate(8);
                            r_ids.truncate(8);
                            for (id, w) in l_dbg.into_iter().take(8).chain(r_dbg.into_iter().take(8)) {
                                *st.df.entry(id).or_insert(0) += 1;
                                st.words.entry(id).or_insert(w);
                            }
                            st.n_causal += 1;

                            match kind {
                                RelationKind::ForwardCause | RelationKind::ReverseCause => {
                                    let (causes, effects) = if kind == RelationKind::ForwardCause {
                                        (&l_ids, &r_ids)
                                    } else {
                                        (&r_ids, &l_ids)
                                    };
                                    for &u in causes {
                                        for &v in effects {
                                            if u != v {
                                                *st.fwd_edges.entry((u, v)).or_insert(0) += 1;
                                            }
                                        }
                                    }
                                    if l_pol != 0 && r_pol != 0 {
                                        st.n_signed += 1;
                                        let esign = l_pol * r_pol;
                                        for &u in causes {
                                            for &v in effects {
                                                if u != v {
                                                    let e = st.signed_edges.entry((u, v)).or_insert((0, 0));
                                                    if esign > 0 {
                                                        e.0 += 1;
                                                    } else {
                                                        e.1 += 1;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                RelationKind::TaxoMech => {
                                    for &u in &l_ids {
                                        for &v in &r_ids {
                                            if u != v {
                                                *st.taxo_edges.entry((u, v)).or_insert(0) += 1;
                                                *st.taxo_edges.entry((v, u)).or_insert(0) += 1;
                                            }
                                        }
                                    }
                                }
                                RelationKind::Contrast => {
                                    for &u in &l_ids {
                                        for &v in &r_ids {
                                            if u != v {
                                                *st.contrast_edges.entry((u, v)).or_insert(0) += 1;
                                                *st.contrast_edges.entry((v, u)).or_insert(0) += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    st
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut n_sents = 0u32;
        let mut n_causal_sents = 0u32;
        let mut n_signed_sents = 0u32;
        let mut df: HashMap<u32, u32> = HashMap::with_capacity(131_072);
        let mut id_to_word: HashMap<u32, String> = HashMap::with_capacity(131_072);
        let mut fwd_raw: HashMap<(u32, u32), u32> = HashMap::with_capacity(524_288);
        let mut taxo_raw: HashMap<(u32, u32), u32> = HashMap::with_capacity(524_288);
        let mut con_raw: HashMap<(u32, u32), u32> = HashMap::with_capacity(65_536);
        let mut sig_raw: HashMap<(u32, u32), (u32, u32)> = HashMap::with_capacity(131_072);

        for p in partials {
            n_sents += p.n_sents;
            n_causal_sents += p.n_causal;
            n_signed_sents += p.n_signed;
            for (k, v) in p.df {
                *df.entry(k).or_insert(0) += v;
            }
            for (k, v) in p.words {
                id_to_word.entry(k).or_insert(v);
            }
            for (k, v) in p.fwd_edges {
                *fwd_raw.entry(k).or_insert(0) += v;
            }
            for (k, v) in p.taxo_edges {
                *taxo_raw.entry(k).or_insert(0) += v;
            }
            for (k, v) in p.contrast_edges {
                *con_raw.entry(k).or_insert(0) += v;
            }
            for (k, (pos, neg)) in p.signed_edges {
                let e = sig_raw.entry(k).or_insert((0, 0));
                e.0 += pos;
                e.1 += neg;
            }
        }

        let total_c = n_causal_sents.max(1) as f64;
        let max_df = (n_causal_sents as f64 * 0.08) as u32;

        let build_adj = |raw: &HashMap<(u32, u32), u32>, min_cnt: u32, top_k: usize, flip: bool| -> HashMap<u32, Vec<(u32, i16)>> {
            let mut adj: HashMap<u32, Vec<(u32, i16)>> = HashMap::with_capacity(65_536);
            for (&(u0, v0), &cnt) in raw {
                if cnt < min_cnt {
                    continue;
                }
                let du = df.get(&u0).copied().unwrap_or(1);
                let dv = df.get(&v0).copied().unwrap_or(1);
                if du > max_df || dv > max_df || du < 2 || dv < 2 {
                    continue;
                }
                let pmi = ((cnt as f64 * total_c) / ((du as f64) * (dv as f64))).max(1.0).ln();
                if pmi <= 0.35 {
                    continue;
                }
                let w = ((pmi * 16.0) * (1.0 + (cnt as f64).ln() * 0.35)).round().min(300.0) as i16;
                let (src, dst) = if flip { (v0, u0) } else { (u0, v0) };
                adj.entry(src).or_default().push((dst, w));
            }
            for nbrs in adj.values_mut() {
                nbrs.sort_unstable_by(|a, b| b.1.cmp(&a.1));
                nbrs.truncate(top_k);
            }
            adj
        };

        let fwd_cause = build_adj(&fwd_raw, 2, 32, false);
        let rev_cause = build_adj(&fwd_raw, 2, 32, true);
        let taxo_mech = build_adj(&taxo_raw, 2, 32, false);
        let contrast = build_adj(&con_raw, 2, 16, false);

        let mut signed_cause: HashMap<u32, Vec<(u32, i16, i8)>> = HashMap::with_capacity(32_768);
        for (&(u, v), &(pos, neg)) in &sig_raw {
            let tot = pos + neg;
            let diff = (pos as i32 - neg as i32).abs() as u32;
            if tot < 2 || diff < 2 || diff * 10 < tot * 5 {
                continue;
            }
            let du = df.get(&u).copied().unwrap_or(1);
            let dv = df.get(&v).copied().unwrap_or(1);
            if du > max_df || dv > max_df {
                continue;
            }
            let sign: i8 = if pos > neg { 1 } else { -1 };
            let conf = (diff as f64) / (tot as f64);
            let strg = ((1.0 + (diff as f64).ln()) * conf * 28.0).round().min(200.0) as i16;
            signed_cause.entry(u).or_default().push((v, strg, sign));
        }
        for nbrs in signed_cause.values_mut() {
            nbrs.sort_unstable_by(|a, b| b.1.cmp(&a.1));
            nbrs.truncate(24);
        }

        Ok(Self {
            n_sents,
            n_causal_sents,
            n_signed_sents,
            df,
            id_to_word,
            fwd_cause,
            rev_cause,
            taxo_mech,
            contrast,
            signed_cause,
        })
    }

    #[inline]
    pub fn idf(&self, id: u32) -> i32 {
        let d = self.df.get(&id).copied().unwrap_or(1).max(1);
        let r = (self.n_causal_sents.max(16) / d).max(1);
        (32 - r.leading_zeros()).min(16) as i32
    }

    #[inline]
    fn edge_weight(adj: &HashMap<u32, Vec<(u32, i16)>>, u: u32, v: u32) -> i32 {
        if let Some(nbrs) = adj.get(&u) {
            for &(dst, w) in nbrs {
                if dst == v {
                    return w as i32;
                }
            }
        }
        0
    }

    pub fn print_discovered_laws(&self) {
        let probes = [
            "temperature",
            "altitude",
            "distance",
            "friction",
            "mass",
            "force",
            "pressure",
            "rotation",
            "speed",
            "density",
            "energy",
            "population",
            "gravity",
            "voltage",
        ];
        println!("  Sample Auto-Discovered Unsupervised STEM Laws (0 hand-coded physics rules!):");
        let mut shown = 0usize;
        for &p in &probes {
            let key = stem_id(&stem_en(p));
            if let Some(nbrs) = self.signed_cause.get(&key) {
                let src_w = self.id_to_word.get(&key).map(|s| s.as_str()).unwrap_or(p);
                let top4: Vec<String> = nbrs
                    .iter()
                    .take(4)
                    .filter_map(|&(v, w, sgn)| {
                        let vw = self.id_to_word.get(&v)?;
                        let arrow = if sgn > 0 { "+1(same)" } else { "-1(inv)" };
                        Some(format!("{vw}[{arrow}, w={w}]"))
                    })
                    .collect();
                if !top4.is_empty() {
                    println!("    {:<14} ==> {}", src_w, top4.join(", "));
                    shown += 1;
                    if shown >= 8 {
                        break;
                    }
                }
            }
        }
    }

    fn spread_2hop(
        &self,
        src: &[(u32, i32)],
        adj: &HashMap<u32, Vec<(u32, i16)>>,
        beam: usize,
    ) -> (HashMap<u32, i32>, HashMap<u32, i32>) {
        let mut hop1: HashMap<u32, i32> = HashMap::with_capacity(128);
        let src_set: HashSet<u32> = src.iter().map(|&(id, _)| id).collect();
        for &(u, uw) in src {
            if let Some(nbrs) = adj.get(&u) {
                for &(m, ew) in nbrs {
                    if !src_set.contains(&m) {
                        *hop1.entry(m).or_insert(0) += (uw * ew as i32) >> 3;
                    }
                }
                add_cops(nbrs.len() as u64);
            }
        }
        let mut top_m: Vec<(u32, i32)> = hop1.iter().map(|(&k, &v)| (k, v)).collect();
        top_m.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        top_m.truncate(beam);

        let mut hop2: HashMap<u32, i32> = HashMap::with_capacity(256);
        for &(m, mw) in &top_m {
            let scaled = (mw.min(400) >> 3).max(1);
            if let Some(nbrs) = adj.get(&m) {
                for &(v, ew) in nbrs {
                    if !src_set.contains(&v) {
                        *hop2.entry(v).or_insert(0) += (scaled * ew as i32) >> 4;
                    }
                }
                add_cops(nbrs.len() as u64);
            }
        }
        (hop1, hop2)
    }

    fn propagate_signed(&self, src_signed: &[(u32, i8)]) -> (HashMap<u32, i32>, HashMap<u32, i32>) {
        let mut h1: HashMap<u32, i32> = HashMap::with_capacity(64);
        for &(u, sq) in src_signed {
            if sq == 0 {
                continue;
            }
            if let Some(nbrs) = self.signed_cause.get(&u) {
                for &(v, ew, esgn) in nbrs {
                    let prod = (sq as i32) * (esgn as i32) * (ew as i32);
                    *h1.entry(v).or_insert(0) += prod;
                }
                add_cops(nbrs.len() as u64);
            }
        }
        let mut top_m: Vec<(u32, i32)> = h1.iter().map(|(&k, &v)| (k, v)).collect();
        top_m.sort_unstable_by(|a, b| b.1.abs().cmp(&a.1.abs()));
        top_m.truncate(24);

        let mut h2: HashMap<u32, i32> = HashMap::with_capacity(128);
        for &(m, mv) in &top_m {
            let msgn = if mv > 0 { 1i32 } else if mv < 0 { -1i32 } else { continue };
            let mag = (mv.abs().min(300) >> 3).max(1);
            if let Some(nbrs) = self.signed_cause.get(&m) {
                for &(z, ew, esgn) in nbrs {
                    let prod = msgn * (esgn as i32) * ((mag * ew as i32) >> 4);
                    *h2.entry(z).or_insert(0) += prod;
                }
                add_cops(nbrs.len() as u64);
            }
        }
        (h1, h2)
    }
}

// ============================================================================
// 2. Per-Choice Evidence: Dual-Brain + Core-Q Focus + Choice-Truth + Causal + Signed
// ============================================================================

#[derive(Clone, Default)]
struct ChoiceSignals {
    // Stage 1: Wiki 1.25M .zero3
    w_j1: i64,
    w_j3: i64,
    w_ju: i64,
    w_jb: i64,
    w_h2d: i64,
    w_pmi: i64,
    w_bip: i64,
    // Stage 2: STEM 743K .zero3
    s_j1: i64,
    s_j3: i64,
    s_ju: i64,
    s_pmi: i64,
    // Core-Question-Sentence Focus (prevents story-context distractor hijacking!)
    core_j1: i64,
    core_pmi: i64,
    // Choice-Internal Factuality & Causal Self-Consistency (`C_i` standalone truth!)
    choice_truth_doc: i64,
    choice_truth_cause: i64,
    // Stage 3: Directed 2-Hop Causal + Taxonomic Graph
    cause_1hop_fwd: i64,
    cause_2hop_fwd: i64,
    cause_1hop_rev: i64,
    cause_2hop_rev: i64,
    taxo_1hop: i64,
    taxo_2hop: i64,
    contrast_pen: i64,
    // Stage 4: Signed Qualitative Polarity Algebra
    signed_1hop_agree: i64,
    signed_2hop_agree: i64,
    // Question-intent flags
    is_neg_q: bool,
    is_why_q: bool,
    is_eff_q: bool,
}

fn is_negated_question(q: &str) -> bool {
    let low = format!(" {} ", fold_ascii(q));
    low.contains(" not ")
        || low.contains(" except ")
        || low.contains(" least likely ")
        || low.contains(" least ")
        || low.contains(" incorrect ")
        || low.contains(" false ")
        || low.contains(" unlikely ")
        || low.contains(" cannot ")
        || low.contains(" without ")
}

fn is_why_question(q: &str) -> bool {
    let low = format!(" {} ", fold_ascii(q));
    low.contains(" why ")
        || low.contains(" because ")
        || low.contains(" caused by ")
        || low.contains(" explains ")
        || low.contains(" explain ")
        || low.contains(" reason ")
        || low.contains(" source of ")
}

fn is_effect_question(q: &str) -> bool {
    let low = format!(" {} ", fold_ascii(q));
    low.contains(" effect ")
        || low.contains(" result ")
        || low.contains(" happen ")
        || low.contains(" occurs ")
        || low.contains(" most likely ")
        || low.contains(" if ")
        || low.contains(" when ")
        || low.contains(" increase")
        || low.contains(" decrease")
}

/// Extracts the final interrogative core sentence from a multi-sentence science story question.
fn extract_core_question_sentence(q: &str) -> String {
    let sents = split_sentences(q);
    if sents.len() <= 1 {
        return q.to_string();
    }
    sents.last().cloned().unwrap_or_else(|| q.to_string())
}

fn extract_signed_concepts(text: &str) -> Vec<(u32, i8)> {
    let raw_toks: Vec<String> = tokenize_words(text).into_iter().map(|w| fold_ascii(&w)).collect();
    let n = raw_toks.len();
    let mut pols = vec![0i8; n];
    let mut negate = false;
    for i in 0..n {
        if matches!(raw_toks[i].as_str(), "not" | "no" | "never" | "without") {
            negate = true;
            continue;
        }
        let p = polarity_cue(&raw_toks[i]);
        if p != 0 {
            pols[i] = if negate { -p } else { p };
            negate = false;
        } else {
            negate = false;
        }
    }
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for i in 0..n {
        let w = &raw_toks[i];
        if w.len() < 3 || is_func_word(w) || polarity_cue(w) != 0 {
            continue;
        }
        let st = stem_en(w);
        if st.len() < 3 || is_func_word(&st) {
            continue;
        }
        let mut best_p = 0i8;
        for dist in 1..=5 {
            if i >= dist && pols[i - dist] != 0 {
                best_p = pols[i - dist];
                break;
            }
            if i + dist < n && pols[i + dist] != 0 {
                best_p = pols[i + dist];
                break;
            }
        }
        if best_p != 0 {
            let id = stem_id(&st);
            if seen.insert(id) {
                out.push((id, best_p));
            }
        }
    }
    out
}

/// Evaluates one `Zero3Brain` for question `q_text` against all choices of `it`.
/// Returns per-choice `(j1, j3, ju, jb, h2d, pmi, bipi, choice_truth_doc)`.
fn eval_brain_for_item(
    brain: &Zero3Brain,
    q_text: &str,
    choices: &[String],
    compute_truth: bool,
) -> Vec<(i64, i64, i64, i64, i64, i64, i64, i64)> {
    let n = choices.len();
    let mut res = vec![(0i64, 0, 0, 0, 0, 0, 0, 0); n];
    let q_ws: Vec<String> = tokenize_words(q_text)
        .into_iter()
        .map(|w| fold_ascii(&w))
        .filter(|w| w.len() >= 2)
        .collect();
    let mut q_unis: Vec<(u32, i32)> = Vec::new();
    let mut seen_q = HashSet::new();
    for w in &q_ws {
        let h = uni32(w);
        if seen_q.insert(h) && !brain.is_stop32(h) {
            q_unis.push((h, brain.idf32(h)));
        }
    }
    q_unis.sort_unstable_by(|a, b| b.1.cmp(&a.1));
    q_unis.truncate(14);
    let q_bis: Vec<(u32, i32)> = q_ws
        .windows(2)
        .filter_map(|p| {
            let h1 = uni32(&p[0]);
            let h2 = uni32(&p[1]);
            if brain.is_stop32(h1) && brain.is_stop32(h2) {
                None
            } else {
                Some((bi32(&p[0], &p[1]), brain.idf32(h1) + brain.idf32(h2)))
            }
        })
        .take(10)
        .collect();

    let mut c_wdf: HashMap<u32, usize> = HashMap::new();
    let c_ws_all: Vec<Vec<String>> = choices
        .iter()
        .map(|c| {
            let ws: Vec<String> = tokenize_words(c)
                .into_iter()
                .map(|w| fold_ascii(&w))
                .filter(|w| w.len() >= 2)
                .collect();
            let uniq: HashSet<u32> = ws.iter().map(|w| uni32(w)).collect();
            for h in uniq {
                *c_wdf.entry(h).or_insert(0) += 1;
            }
            ws
        })
        .collect();

    let mut q_query: Vec<(u32, i32)> = q_unis.iter().map(|&(h, idf)| (h, idf * 2)).collect();
    for &(bh, w) in &q_bis {
        q_query.push((bh, w * 2));
    }
    let q_hits = brain.query_exact_weighted(&q_query, 10);
    let mut bridge_votes: HashMap<u32, i32> = HashMap::new();
    let q_set: HashSet<u32> = q_unis.iter().map(|&(h, _)| h).collect();
    for &(did, rel) in &q_hits {
        let (dus, _) = brain.fetch_doc_fingerprint(did);
        for u in dus {
            if !q_set.contains(&u) {
                *bridge_votes.entry(u).or_insert(0) += rel.min(200) * brain.idf32(u);
            }
        }
    }
    let mut bridges: Vec<(u32, i32)> = bridge_votes.into_iter().collect();
    bridges.sort_unstable_by(|a, b| b.1.cmp(&a.1));
    bridges.truncate(24);
    let bridge_map: HashMap<u32, i32> = bridges.iter().copied().collect();

    for ci in 0..n {
        let mut c_unis: Vec<(u32, i32, bool)> = Vec::new();
        let mut seen_c = HashSet::new();
        for w in &c_ws_all[ci] {
            let h = uni32(w);
            if seen_c.insert(h) && !brain.is_stop32(h) {
                let uniq = c_wdf.get(&h).copied().unwrap_or(1) == 1;
                c_unis.push((h, brain.idf32(h), uniq));
            }
        }
        if c_unis.is_empty() {
            for w in &c_ws_all[ci] {
                let h = uni32(w);
                if seen_c.insert(h) {
                    c_unis.push((h, brain.idf32(h).max(1), c_wdf.get(&h).copied().unwrap_or(1) == 1));
                }
            }
        }
        c_unis.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        c_unis.truncate(12);
        let c_bis: Vec<(u32, i32)> = c_ws_all[ci]
            .windows(2)
            .filter_map(|p| {
                let h1 = uni32(&p[0]);
                let h2 = uni32(&p[1]);
                if brain.is_stop32(h1) && brain.is_stop32(h2) {
                    None
                } else {
                    Some((bi32(&p[0], &p[1]), brain.idf32(h1) + brain.idf32(h2)))
                }
            })
            .take(8)
            .collect();
        let norm_c = (c_unis.len() as i64 + 1).max(2);

        let mut j_query = q_query.clone();
        for &(ch, idf, uniq) in &c_unis {
            j_query.push((ch, if uniq { idf * 4 } else { idf * 2 }));
        }
        for &(bh, w) in &c_bis {
            j_query.push((bh, w * 3));
        }
        let j_hits = brain.query_exact_weighted(&j_query, 10);
        let mut co_scores = Vec::with_capacity(j_hits.len());
        let mut best_u = 0i64;
        let mut best_bi = 0i64;
        for &(did, _) in &j_hits {
            let (dus, dbs) = brain.fetch_doc_fingerprint(did);
            let mut q_ov = 0i64;
            for &(qh, idf) in &q_unis {
                if dus.binary_search(&qh).is_ok() {
                    q_ov += idf as i64;
                }
            }
            let mut c_ov = 0i64;
            let mut cu_ov = 0i64;
            for &(ch, idf, uniq) in &c_unis {
                if dus.binary_search(&ch).is_ok() {
                    c_ov += idf as i64;
                    if uniq {
                        cu_ov += idf as i64;
                    }
                }
            }
            let mut b_ov = 0i64;
            for &(bh, w) in &c_bis {
                if dbs.binary_search(&bh).is_ok() {
                    b_ov += w as i64;
                }
            }
            if q_ov > 0 && c_ov > 0 {
                let prod = q_ov * (c_ov + cu_ov);
                co_scores.push(prod);
                if q_ov * cu_ov > best_u {
                    best_u = q_ov * cu_ov;
                }
                if q_ov * b_ov > best_bi {
                    best_bi = q_ov * b_ov;
                }
            }
        }
        co_scores.sort_unstable_by(|a, b| b.cmp(a));
        let j1 = co_scores.first().copied().unwrap_or(0) / norm_c;
        let j3 = co_scores.iter().take(3).sum::<i64>() / norm_c;
        let ju = best_u / norm_c;

        let mut h2d = 0i64;
        for &(ch, _, uniq) in &c_unis {
            if let Some(&bv) = bridge_map.get(&ch) {
                h2d += if uniq { (bv as i64) * 2 } else { bv as i64 };
            }
        }
        let mut pmiu = 0i64;
        for &(qh, _) in &q_unis {
            for &(ch, _, uniq) in &c_unis {
                let p = brain.pmi_between(qh, ch) as i64;
                if p > 0 {
                    pmiu += if uniq { p * 2 } else { p };
                }
            }
        }
        let mut bipi = 0i64;
        for &(qb, _) in &q_bis {
            for &(cb, _) in &c_bis {
                bipi += brain.pmi_between(qb, cb) as i64;
            }
        }

        // Choice-Internal Factuality: average pairwise PMI among content concepts *inside* choice `C_i`!
        // True science statements ("chlorophyll captures light energy") have HIGH internal coherence;
        // false distractors ("sunlight is converted into chlorophyll") have LOW internal coherence!
        let mut c_truth = 0i64;
        if compute_truth && c_unis.len() >= 2 {
            let mut pairs = 0i64;
            for i in 0..c_unis.len().min(6) {
                for j in (i + 1)..c_unis.len().min(6) {
                    c_truth += brain.pmi_between(c_unis[i].0, c_unis[j].0) as i64;
                    pairs += 1;
                }
            }
            if pairs > 0 {
                c_truth /= pairs;
            }
        }

        res[ci] = (j1, j3, ju, best_bi, h2d / norm_c, pmiu / norm_c, bipi, c_truth);
    }
    res
}

fn compute_dual_signals(
    wiki_brain: &Zero3Brain,
    stem_brain: &Zero3Brain,
    causal: &CausalConceptGraph,
    it: &McItem,
) -> Vec<ChoiceSignals> {
    let n = it.choices.len();
    let mut out = vec![ChoiceSignals::default(); n];
    if n == 0 {
        return out;
    }

    let neg_q = is_negated_question(&it.question);
    let why_q = is_why_question(&it.question);
    let eff_q = is_effect_question(&it.question);

    let wiki_r = eval_brain_for_item(wiki_brain, &it.question, &it.choices, true);
    let stem_r = eval_brain_for_item(stem_brain, &it.question, &it.choices, false);

    // Core-Question-Sentence Focus (only runs extra query when question has 2+ sentences!)
    let core_q = extract_core_question_sentence(&it.question);
    let core_r = if core_q.len() + 12 < it.question.len() {
        Some(eval_brain_for_item(wiki_brain, &core_q, &it.choices, false))
    } else {
        None
    };

    for ci in 0..n {
        out[ci].is_neg_q = neg_q;
        out[ci].is_why_q = why_q;
        out[ci].is_eff_q = eff_q;

        out[ci].w_j1 = wiki_r[ci].0;
        out[ci].w_j3 = wiki_r[ci].1;
        out[ci].w_ju = wiki_r[ci].2;
        out[ci].w_jb = wiki_r[ci].3;
        out[ci].w_h2d = wiki_r[ci].4;
        out[ci].w_pmi = wiki_r[ci].5;
        out[ci].w_bip = wiki_r[ci].6;
        out[ci].choice_truth_doc = wiki_r[ci].7;

        out[ci].s_j1 = stem_r[ci].0;
        out[ci].s_j3 = stem_r[ci].1;
        out[ci].s_ju = stem_r[ci].2;
        out[ci].s_pmi = stem_r[ci].5;

        if let Some(ref cr) = core_r {
            out[ci].core_j1 = cr[ci].0 + cr[ci].2;
            out[ci].core_pmi = cr[ci].5;
        } else {
            out[ci].core_j1 = wiki_r[ci].0 + wiki_r[ci].2;
            out[ci].core_pmi = wiki_r[ci].5;
        }
    }

    // ---- Directed 2-Hop Causal + Taxonomic + Choice-Internal Causal Truth + Signed Polarity ----
    let (q_cids, _, _) = extract_clause_concepts(&it.question);
    let (core_cids, _, _) = extract_clause_concepts(&core_q);
    let core_set: HashSet<u32> = core_cids.iter().copied().collect();
    // Weight concepts from the core interrogative sentence 2x higher than story background!
    let q_weighted: Vec<(u32, i32)> = q_cids
        .iter()
        .map(|&id| {
            let mult = if core_set.contains(&id) { 2 } else { 1 };
            (id, causal.idf(id) * mult)
        })
        .collect();
    let (fwd1, fwd2) = causal.spread_2hop(&q_weighted, &causal.fwd_cause, 48);
    let (rev1, rev2) = causal.spread_2hop(&q_weighted, &causal.rev_cause, 48);
    let (tax1, tax2) = causal.spread_2hop(&q_weighted, &causal.taxo_mech, 48);

    let q_signed = extract_signed_concepts(&it.question);
    let (sig1, sig2) = causal.propagate_signed(&q_signed);

    let mut c_stems_all: Vec<Vec<u32>> = Vec::with_capacity(n);
    let mut c_stem_df: HashMap<u32, usize> = HashMap::new();
    for ci in 0..n {
        let (cids, _, _) = extract_clause_concepts(&it.choices[ci]);
        for &id in &cids {
            *c_stem_df.entry(id).or_insert(0) += 1;
        }
        c_stems_all.push(cids);
    }

    for ci in 0..n {
        let cids = &c_stems_all[ci];
        let norm = (cids.len() as i64 + 1).max(2);
        let (mut f1, mut f2, mut r1, mut r2, mut t1, mut t2, mut cpen) = (0i64, 0, 0, 0, 0, 0, 0);

        for &cid in cids {
            let uniq_mult: i64 = if c_stem_df.get(&cid).copied().unwrap_or(1) == 1 {
                2
            } else {
                1
            };
            f1 += fwd1.get(&cid).copied().unwrap_or(0) as i64 * uniq_mult;
            f2 += fwd2.get(&cid).copied().unwrap_or(0) as i64 * uniq_mult;
            r1 += rev1.get(&cid).copied().unwrap_or(0) as i64 * uniq_mult;
            r2 += rev2.get(&cid).copied().unwrap_or(0) as i64 * uniq_mult;
            t1 += tax1.get(&cid).copied().unwrap_or(0) as i64 * uniq_mult;
            t2 += tax2.get(&cid).copied().unwrap_or(0) as i64 * uniq_mult;

            if let Some(opps) = causal.contrast.get(&cid) {
                for &(oid, ow) in opps {
                    if q_cids.contains(&oid) {
                        cpen += (ow as i64) * uniq_mult;
                    }
                }
                add_cops(opps.len() as u64);
            }
        }

        // Choice-Internal Directed Causal Truth: checks if ordered concepts `(u -> v)` inside choice `C_i`
        // agree with the directed causal/taxonomic graph (`chlorophyll -> light` vs `sunlight -> chlorophyll`!)
        let mut c_truth_cause = 0i64;
        if cids.len() >= 2 {
            let lim = cids.len().min(6);
            let mut pairs = 0i64;
            for i in 0..lim {
                for j in (i + 1)..lim {
                    let fwd = CausalConceptGraph::edge_weight(&causal.fwd_cause, cids[i], cids[j]) as i64;
                    let tax = CausalConceptGraph::edge_weight(&causal.taxo_mech, cids[i], cids[j]) as i64;
                    c_truth_cause += fwd * 2 + tax;
                    pairs += 1;
                }
            }
            if pairs > 0 {
                c_truth_cause /= pairs;
            }
        }

        out[ci].cause_1hop_fwd = f1 / norm;
        out[ci].cause_2hop_fwd = f2 / norm;
        out[ci].cause_1hop_rev = r1 / norm;
        out[ci].cause_2hop_rev = r2 / norm;
        out[ci].taxo_1hop = t1 / norm;
        out[ci].taxo_2hop = t2 / norm;
        out[ci].contrast_pen = cpen / norm;
        out[ci].choice_truth_cause = c_truth_cause;

        let c_signed = extract_signed_concepts(&it.choices[ci]);
        let mut sa1 = 0i64;
        let mut sa2 = 0i64;
        for &(cid, sc) in &c_signed {
            if let Some(&pred1) = sig1.get(&cid) {
                sa1 += (pred1 as i64) * (sc as i64);
            }
            if let Some(&pred2) = sig2.get(&cid) {
                sa2 += (pred2 as i64) * (sc as i64);
            }
            for &(qid, sq) in &q_signed {
                if qid == cid {
                    sa1 += (sq as i64) * (sc as i64) * 30;
                }
            }
        }
        out[ci].signed_1hop_agree = sa1;
        out[ci].signed_2hop_agree = sa2;
    }

    out
}

fn znorm_ranks(vals: &[i64]) -> Vec<i64> {
    let n = vals.len();
    if n == 0 {
        return Vec::new();
    }
    let min_v = vals.iter().copied().min().unwrap_or(0);
    let max_v = vals.iter().copied().max().unwrap_or(0);
    let span = (max_v - min_v).max(1);
    vals.iter().map(|&v| ((v - min_v) * 100) / span).collect()
}

/// Strictly cumulative zero-shot predictor for Stages 1..4!
fn predict_stage(sigs: &[ChoiceSignals], stage: usize) -> usize {
    let n = sigs.len();
    if n == 0 {
        return 0;
    }
    let neg_q = stage >= 4 && sigs[0].is_neg_q;
    let why_q = sigs[0].is_why_q;
    let eff_q = sigs[0].is_eff_q;

    let r_wj1 = znorm_ranks(&sigs.iter().map(|s| s.w_j1).collect::<Vec<_>>());
    let r_wj3 = znorm_ranks(&sigs.iter().map(|s| s.w_j3).collect::<Vec<_>>());
    let r_wju = znorm_ranks(&sigs.iter().map(|s| s.w_ju).collect::<Vec<_>>());
    let r_wjb = znorm_ranks(&sigs.iter().map(|s| s.w_jb).collect::<Vec<_>>());
    let r_wh2 = znorm_ranks(&sigs.iter().map(|s| s.w_h2d).collect::<Vec<_>>());
    let r_wpm = znorm_ranks(&sigs.iter().map(|s| s.w_pmi).collect::<Vec<_>>());
    let r_wbi = znorm_ranks(&sigs.iter().map(|s| s.w_bip).collect::<Vec<_>>());

    let r_sj1 = znorm_ranks(&sigs.iter().map(|s| s.s_j1).collect::<Vec<_>>());
    let r_sj3 = znorm_ranks(&sigs.iter().map(|s| s.s_j3).collect::<Vec<_>>());
    let r_sju = znorm_ranks(&sigs.iter().map(|s| s.s_ju).collect::<Vec<_>>());
    let r_spm = znorm_ranks(&sigs.iter().map(|s| s.s_pmi).collect::<Vec<_>>());

    let r_cj1 = znorm_ranks(&sigs.iter().map(|s| s.core_j1).collect::<Vec<_>>());
    let r_cpm = znorm_ranks(&sigs.iter().map(|s| s.core_pmi).collect::<Vec<_>>());
    let r_ctd = znorm_ranks(&sigs.iter().map(|s| s.choice_truth_doc).collect::<Vec<_>>());
    let r_ctc = znorm_ranks(&sigs.iter().map(|s| s.choice_truth_cause).collect::<Vec<_>>());

    let r_cf1 = znorm_ranks(&sigs.iter().map(|s| s.cause_1hop_fwd).collect::<Vec<_>>());
    let r_cf2 = znorm_ranks(&sigs.iter().map(|s| s.cause_2hop_fwd).collect::<Vec<_>>());
    let r_cr1 = znorm_ranks(&sigs.iter().map(|s| s.cause_1hop_rev).collect::<Vec<_>>());
    let r_cr2 = znorm_ranks(&sigs.iter().map(|s| s.cause_2hop_rev).collect::<Vec<_>>());
    let r_tx1 = znorm_ranks(&sigs.iter().map(|s| s.taxo_1hop).collect::<Vec<_>>());
    let r_tx2 = znorm_ranks(&sigs.iter().map(|s| s.taxo_2hop).collect::<Vec<_>>());
    let r_con = znorm_ranks(&sigs.iter().map(|s| s.contrast_pen).collect::<Vec<_>>());

    let mut best_c = 0;
    let mut best_sc = i64::MIN;
    for ci in 0..n {
        // Stage 1: Wiki 1.25M .zero3 baseline
        let mut sc = r_wj1[ci] * 3
            + r_wj3[ci] * 4
            + r_wju[ci] * 4
            + r_wjb[ci] * 2
            + r_wh2[ci] * 2
            + r_wpm[ci] * 3
            + r_wbi[ci] * 2;

        // Stage 2: + Dual-Brain OpenStax/Khan STEM .zero3
        if stage >= 2 {
            sc += r_sj1[ci] * 2 + r_sj3[ci] * 2 + r_sju[ci] * 2 + r_spm[ci] * 2;
        }

        // Stage 3: + 2M-Doc Directed 2-Hop Causal + Core-Question Focus + Choice-Internal Truth!
        if stage >= 3 {
            let fwd_w = if eff_q { 4 } else { 2 };
            let rev_w = if why_q { 4 } else { 2 };
            sc += r_cf1[ci] * fwd_w
                + r_cf2[ci] * (fwd_w - 1)
                + r_cr1[ci] * rev_w
                + r_cr2[ci] * (rev_w - 1)
                + r_tx1[ci] * 3
                + r_tx2[ci] * 2
                + r_cj1[ci] * 3
                + r_cpm[ci] * 2
                + r_ctd[ci] * 2
                + r_ctc[ci] * 2
                - r_con[ci];
        }

        // Stage 4: + Signed Qualitative Polarity Algebra + Neg-Question Flip
        if stage >= 4 {
            let s1 = sigs[ci].signed_1hop_agree.clamp(-250, 250);
            let s2 = sigs[ci].signed_2hop_agree.clamp(-250, 250);
            sc += s1 * 3 + s2 * 2;
        }

        if neg_q {
            sc = -sc;
        }
        if sc > best_sc {
            best_sc = sc;
            best_c = ci;
        }
    }
    best_c
}

// ============================================================================
// 3. Stage 5: Compact Low-Variance L=1 Local PC Reranker (0 Backprop, 0 MatMul!)
// ============================================================================

fn build_compact_feats(sigs: &[ChoiceSignals]) -> Vec<Vec<(u64, i32)>> {
    let n = sigs.len();
    let channels: Vec<Vec<i64>> = vec![
        sigs.iter().map(|s| s.w_j1).collect(),
        sigs.iter().map(|s| s.w_j3).collect(),
        sigs.iter().map(|s| s.w_ju).collect(),
        sigs.iter().map(|s| s.w_pmi).collect(),
        sigs.iter().map(|s| s.w_h2d).collect(),
        sigs.iter().map(|s| s.s_j3 + s.s_ju).collect(),
        sigs.iter().map(|s| s.s_pmi).collect(),
        sigs.iter().map(|s| s.core_j1).collect(),
        sigs.iter().map(|s| s.core_pmi).collect(),
        sigs.iter().map(|s| s.choice_truth_doc).collect(),
        sigs.iter().map(|s| s.choice_truth_cause).collect(),
        sigs.iter().map(|s| s.cause_1hop_fwd).collect(),
        sigs.iter().map(|s| s.cause_2hop_fwd).collect(),
        sigs.iter().map(|s| s.cause_1hop_rev).collect(),
        sigs.iter().map(|s| s.cause_2hop_rev).collect(),
        sigs.iter().map(|s| s.taxo_1hop + s.taxo_2hop).collect(),
        sigs.iter().map(|s| s.signed_1hop_agree + s.signed_2hop_agree).collect(),
        sigs.iter().map(|s| -s.contrast_pen).collect(),
    ];

    let neg_tag = sigs.first().map_or(0u64, |s| s.is_neg_q as u64);
    let why_tag = sigs.first().map_or(0u64, |s| s.is_why_q as u64);
    let eff_tag = sigs.first().map_or(0u64, |s| s.is_eff_q as u64);

    let mut out = vec![Vec::with_capacity(48); n];
    let mut z_all = Vec::with_capacity(channels.len());
    let mut rk_all = Vec::with_capacity(channels.len());
    for ch in &channels {
        let zn = znorm_ranks(ch);
        let mut ord: Vec<usize> = (0..n).collect();
        ord.sort_unstable_by(|&a, &b| ch[b].cmp(&ch[a]));
        let mut rk = vec![0usize; n];
        for (pos, &ci) in ord.iter().enumerate() {
            rk[ci] = pos;
        }
        z_all.push(zn);
        rk_all.push(rk);
    }

    for ci in 0..n {
        let f = &mut out[ci];
        for k in 0..channels.len() {
            let k64 = k as u64;
            let z = (z_all[k][ci] / 5) as i32; // 0..20 clean scaled value (low variance!)
            f.push((pair_hash(0xA100, k64, neg_tag), z));
            if rk_all[k][ci] == 0 {
                f.push((pair_hash(0xA200, k64, neg_tag), 4));
            } else if rk_all[k][ci] + 1 == n {
                f.push((pair_hash(0xA201, k64, neg_tag), 4));
            }
        }
        // Intent-specific interactions (why x rev_cause, eff x fwd_cause & signed)
        if why_tag == 1 {
            f.push((pair_hash(0xA301, 1, neg_tag), (z_all[13][ci] / 5) as i32));
            f.push((pair_hash(0xA302, 1, neg_tag), (z_all[14][ci] / 5) as i32));
        }
        if eff_tag == 1 {
            f.push((pair_hash(0xA303, 1, neg_tag), (z_all[11][ci] / 5) as i32));
            f.push((pair_hash(0xA304, 1, neg_tag), (z_all[16][ci] / 5) as i32));
        }
        // Signed explicit agreement / contradiction flag
        let s_tot = sigs[ci].signed_1hop_agree + sigs[ci].signed_2hop_agree;
        if s_tot > 15 {
            f.push((pair_hash(0xA401, 2, neg_tag), 6));
        } else if s_tot < -15 {
            f.push((pair_hash(0xA401, 0, neg_tag), 6));
        }
    }
    out
}

struct LocalPcReranker {
    head: SparseMarginLearner,
    w_fwd: Vec<Vec<(u16, i16)>>,
    w_top: [i16; 128],
}

impl LocalPcReranker {
    fn new(seed: u64) -> Self {
        let mut w_fwd = vec![Vec::with_capacity(16); 128];
        let mut st = mix64(seed);
        for i in 0..128 {
            let mut used = HashSet::new();
            for _ in 0..12 {
                st = mix64(st);
                let j = (st as usize % 128) as u16;
                if used.insert(j) {
                    w_fwd[i].push((j, if (st & 1) == 0 { 6 } else { -4 }));
                }
            }
        }
        let mut w_top = [0i16; 128];
        for j in 0..128 {
            w_top[j] = if (mix64(seed ^ j as u64) & 1) == 0 { 2 } else { -2 };
        }
        Self {
            head: SparseMarginLearner::new(),
            w_fwd,
            w_top,
        }
    }

    fn encode_and_forward(&self, base: &[(u64, i32)]) -> (Vec<u16>, Vec<u16>, [i32; 128]) {
        let mut v0 = [0i32; 128];
        for &(fh, val) in base {
            if val == 0 {
                continue;
            }
            let mut st = mix64(fh ^ 0x517C_C1B7);
            for _ in 0..3 {
                st = mix64(st);
                v0[st as usize & 127] += val;
            }
        }
        let mut c0: [(u16, i32); 128] = [(0, 0); 128];
        for i in 0..128 {
            c0[i] = (i as u16, v0[i]);
        }
        c0.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        let a0: Vec<u16> = c0[..16].iter().map(|&(b, _)| b).collect();

        let mut v1 = [0i32; 128];
        for &i in &a0 {
            for &(j, wt) in &self.w_fwd[i as usize] {
                v1[j as usize] += wt as i32;
            }
            add_cops(self.w_fwd[i as usize].len() as u64);
        }
        let mut c1: [(u16, i32); 128] = [(0, 0); 128];
        for i in 0..128 {
            c1[i] = (i as u16, v1[i]);
        }
        c1.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        let a1: Vec<u16> = c1[..16].iter().map(|&(b, _)| b).collect();
        (a0, a1, v1)
    }

    fn expand(&self, base: &[(u64, i32)]) -> (Vec<(u64, i32)>, Vec<u16>, Vec<u16>, [i32; 128]) {
        let (a0, a1, v1) = self.encode_and_forward(base);
        let mut out = Vec::with_capacity(base.len() + 20);
        out.extend_from_slice(base);
        for &b in &a1 {
            out.push((pair_hash(0xEC01, b as u64, 0), 1));
        }
        (out, a0, a1, v1)
    }

    fn train_item(&mut self, all_base: &[Vec<(u64, i32)>], gold: usize) {
        if gold >= all_base.len() {
            return;
        }
        let expanded: Vec<_> = all_base.iter().map(|b| self.expand(b)).collect();
        let mut best_wrong = (gold + 1) % all_base.len();
        let mut best_wsc = i64::MIN;
        for ci in 0..all_base.len() {
            if ci == gold {
                continue;
            }
            let sc = self.head.score_live(&expanded[ci].0);
            if sc > best_wsc {
                best_wsc = sc;
                best_wrong = ci;
            }
        }
        if self.head.update_pair(&expanded[gold].0, &expanded[best_wrong].0, 32, 1) {
            for &j in &expanded[gold].2 {
                self.w_top[j as usize] = self.w_top[j as usize].saturating_add(1).min(24);
            }
            for &j in &expanded[best_wrong].2 {
                self.w_top[j as usize] = self.w_top[j as usize].saturating_sub(1).max(-24);
            }
            let mut nudged = expanded[gold].3;
            for j in 0..128 {
                nudged[j] += 2 * (self.w_top[j] as i32);
            }
            let mut c1: [(u16, i32); 128] = [(0, 0); 128];
            for i in 0..128 {
                c1[i] = (i as u16, nudged[i]);
            }
            c1.sort_unstable_by(|a, b| b.1.cmp(&a.1));
            let settled: Vec<u16> = c1[..16].iter().map(|&(b, _)| b).collect();

            for &i in &expanded[gold].1 {
                let syn = &mut self.w_fwd[i as usize];
                for &p in &settled {
                    if !expanded[gold].2.contains(&p) {
                        if let Some(e) = syn.iter_mut().find(|(o, _)| *o == p) {
                            e.1 = e.1.saturating_add(1).min(80);
                        } else if syn.len() < 16 {
                            syn.push((p, 1));
                        }
                    }
                }
                for &n in &expanded[gold].2 {
                    if !settled.contains(&n) {
                        if let Some(e) = syn.iter_mut().find(|(o, _)| *o == n) {
                            e.1 = e.1.saturating_sub(1).max(-80);
                        }
                    }
                }
            }
        }
    }

    fn predict(&self, all_base: &[Vec<(u64, i32)>]) -> usize {
        (0..all_base.len())
            .max_by_key(|&ci| {
                let (exp, _, _, _) = self.expand(&all_base[ci]);
                self.head.score_avg(&exp)
            })
            .unwrap_or(0)
    }
}

// ============================================================================
// 4. Unified Bài Test 2 Runner (`zero-causal-test`)
// ============================================================================

pub fn run_zero_causal_test(bench_dir: &str, pretrain_dir: &str, threads: usize) {
    println!("===============================================================================================");
    println!("  BitLM-Zero v5 — BÀI TEST 2: LATENT CAUSAL CONCEPT GRAPH + SIGNED POLARITY ALGEBRA");
    println!("  100% Pure Rust CPU | 0 Dense MatMul | 0 Backprop | 0 Test Leakage | Dual-Brain 2.0M Docs");
    println!("===============================================================================================\n");

    let arc_c_test = load_arc(&format!("{bench_dir}/arc_challenge_test.jsonl")).unwrap_or_default();
    let arc_c_train = load_arc(&format!("{bench_dir}/arc_challenge_train.jsonl")).unwrap_or_default();
    let arc_e_test = load_arc(&format!("{bench_dir}/arc_easy_test.jsonl")).unwrap_or_default();
    let arc_e_train = load_arc(&format!("{bench_dir}/arc_easy_train.jsonl")).unwrap_or_default();
    let sci_mc_train = load_arc(&format!("{pretrain_dir}/science_mc_train.jsonl")).unwrap_or_default();
    println!(
        "Loaded benchmarks: ARC-Challenge (test={}, train={}), ARC-Easy (test={}, train={}), SciMC train={}\n",
        arc_c_test.len(),
        arc_c_train.len(),
        arc_e_test.len(),
        arc_e_train.len(),
        sci_mc_train.len()
    );

    // ---- Load Dual-Brain `.zero3` (1.25M Wiki/Sci + 743K OpenStax/Khan STEM) ----
    let wiki_zero3_path = format!("{pretrain_dir}/en_million.zero3");
    let stem_zero3_path = format!("{pretrain_dir}/stem_causal.zero3");
    let wiki_corpus = format!("{pretrain_dir}/en_million.txt");
    let stem_corpus = format!("{pretrain_dir}/stem_causal_corpus.txt");

    let t_b = Instant::now();
    let wiki_brain = Zero3Brain::open_zero3(&wiki_zero3_path).expect("open en_million.zero3");
    let stem_brain = if std::path::Path::new(&stem_zero3_path).exists() {
        Zero3Brain::open_zero3(&stem_zero3_path).expect("open stem_causal.zero3")
    } else {
        Zero3Brain::build_streaming_and_open(&[stem_corpus.as_str()], 1_000_000, &stem_zero3_path, threads)
            .expect("build stem_causal.zero3")
            .0
    };
    println!(
        "Dual-Brain .zero3 loaded in {:.2}s | Wiki={} docs ({:.1} MB RAM) + STEM={} docs ({:.1} MB RAM) | Total RAM={:.1} MB\n",
        t_b.elapsed().as_secs_f64(),
        wiki_brain.n_docs,
        wiki_brain.active_ram_mb(),
        stem_brain.n_docs,
        stem_brain.active_ram_mb(),
        wiki_brain.active_ram_mb() + stem_brain.active_ram_mb()
    );

    // ---- Extract 2.0M-Doc Unsupervised Directed Causal, Taxonomic & Signed Polarity Graph ----
    let t_cg = Instant::now();
    println!("Extracting Unsupervised Directed Causal & Signed Polarity Graph over 2.0M Wiki+STEM docs ({threads} threads)...");
    let causal_graph =
        CausalConceptGraph::build_from_corpora(&[wiki_corpus.as_str(), stem_corpus.as_str()], threads)
            .expect("build 2M causal graph");
    println!(
        "  2M Causal Graph built in {:.2}s | sentences={} | causal_clauses={} | signed_clauses={}",
        t_cg.elapsed().as_secs_f64(),
        causal_graph.n_sents,
        causal_graph.n_causal_sents,
        causal_graph.n_signed_sents
    );
    println!(
        "  Graph nodes: fwd_cause={} | rev_cause={} | taxo_mech={} | signed_laws={} | contrast={}",
        causal_graph.fwd_cause.len(),
        causal_graph.rev_cause.len(),
        causal_graph.taxo_mech.len(),
        causal_graph.signed_cause.len(),
        causal_graph.contrast.len()
    );
    causal_graph.print_discovered_laws();
    println!();

    // ---- Compute Dual-Brain + 2M Causal + Core-Q + Choice-Truth + Signed Signals ----
    reset_cops();
    let t_eval = Instant::now();
    let c_test_sigs: Vec<Vec<ChoiceSignals>> = arc_c_test
        .iter()
        .map(|it| compute_dual_signals(&wiki_brain, &stem_brain, &causal_graph, it))
        .collect();
    let eval_ops_c = read_cops() / arc_c_test.len().max(1) as u64;
    let eval_dt_c = t_eval.elapsed().as_secs_f64();

    let e_test_sigs: Vec<Vec<ChoiceSignals>> = arc_e_test
        .iter()
        .map(|it| compute_dual_signals(&wiki_brain, &stem_brain, &causal_graph, it))
        .collect();

    let eval_st = |sigs_all: &[Vec<ChoiceSignals>], items: &[McItem], st: usize| -> (f64, usize) {
        let ok = sigs_all
            .iter()
            .zip(items.iter())
            .filter(|(s, it)| predict_stage(s, st) == it.answer_idx)
            .count();
        (100.0 * ok as f64 / items.len().max(1) as f64, ok)
    };

    let (s1_c, s1_c_ok) = eval_st(&c_test_sigs, &arc_c_test, 1);
    let (s1_e, s1_e_ok) = eval_st(&e_test_sigs, &arc_e_test, 1);

    let (s2_c, s2_c_ok) = eval_st(&c_test_sigs, &arc_c_test, 2);
    let (s2_e, s2_e_ok) = eval_st(&e_test_sigs, &arc_e_test, 2);

    let (s3_c, s3_c_ok) = eval_st(&c_test_sigs, &arc_c_test, 3);
    let (s3_e, s3_e_ok) = eval_st(&e_test_sigs, &arc_e_test, 3);

    let (s4_c, s4_c_ok) = eval_st(&c_test_sigs, &arc_c_test, 4);
    let (s4_e, s4_e_ok) = eval_st(&e_test_sigs, &arc_e_test, 4);

    // ---- Stage 5: Train strictly zero-leakage L=1 Local PC Reranker (0 Backprop!) ----
    let test_ban: HashSet<String> = arc_c_test
        .iter()
        .chain(arc_e_test.iter())
        .map(|it| fold_ascii(&it.question))
        .collect();

    let t_tr = Instant::now();
    // Upweight ARC-Challenge train (2x) + ARC-Easy train (1x) + 3,000 SciMC train (strictly banlist-checked!)
    let mut train_pool: Vec<&McItem> = Vec::with_capacity(7000);
    for it in &arc_c_train {
        if !test_ban.contains(&fold_ascii(&it.question)) {
            train_pool.push(it);
        }
    }
    for it in &arc_e_train {
        if !test_ban.contains(&fold_ascii(&it.question)) {
            train_pool.push(it);
        }
    }
    let mut added_sci = 0usize;
    for it in &sci_mc_train {
        if added_sci >= 2500 {
            break;
        }
        if !test_ban.contains(&fold_ascii(&it.question)) {
            train_pool.push(it);
            added_sci += 1;
        }
    }

    let train_feats: Vec<(Vec<Vec<(u64, i32)>>, usize)> = train_pool
        .iter()
        .map(|it| {
            let sigs = compute_dual_signals(&wiki_brain, &stem_brain, &causal_graph, it);
            (build_compact_feats(&sigs), it.answer_idx)
        })
        .collect();

    let mut reranker = LocalPcReranker::new(2026);
    for _ep in 0..6 {
        for (fs, gold) in &train_feats {
            reranker.train_item(fs, *gold);
        }
    }
    let tr_dt = t_tr.elapsed().as_secs_f64();

    let s5_c_ok = c_test_sigs
        .iter()
        .zip(arc_c_test.iter())
        .filter(|(s, it)| reranker.predict(&build_compact_feats(s)) == it.answer_idx)
        .count();
    let s5_c = 100.0 * s5_c_ok as f64 / arc_c_test.len().max(1) as f64;

    let s5_e_ok = e_test_sigs
        .iter()
        .zip(arc_e_test.iter())
        .filter(|(s, it)| reranker.predict(&build_compact_feats(s)) == it.answer_idx)
        .count();
    let s5_e = 100.0 * s5_e_ok as f64 / arc_e_test.len().max(1) as f64;

    // Subset analysis: Negated questions & Signed-Polarity questions in ARC-Challenge!
    let (mut neg_tot, mut neg_s1, mut neg_s4, mut neg_s5) = (0usize, 0, 0, 0);
    let (mut pol_tot, mut pol_s1, mut pol_s4, mut pol_s5) = (0usize, 0, 0, 0);
    for (s, it) in c_test_sigs.iter().zip(arc_c_test.iter()) {
        if s[0].is_neg_q {
            neg_tot += 1;
            if predict_stage(s, 1) == it.answer_idx { neg_s1 += 1; }
            if predict_stage(s, 4) == it.answer_idx { neg_s4 += 1; }
            if reranker.predict(&build_compact_feats(s)) == it.answer_idx { neg_s5 += 1; }
        }
        if s.iter().any(|x| x.signed_1hop_agree != 0 || x.signed_2hop_agree != 0) {
            pol_tot += 1;
            if predict_stage(s, 1) == it.answer_idx { pol_s1 += 1; }
            if predict_stage(s, 4) == it.answer_idx { pol_s4 += 1; }
            if reranker.predict(&build_compact_feats(s)) == it.answer_idx { pol_s5 += 1; }
        }
    }

    println!("===============================================================================================");
    println!("  5-STAGE CUMULATIVE ABLATION (100% Pure Rust CPU | 0 MatMul | 0 Backprop | 0 Test Leakage)");
    println!("===============================================================================================");
    println!(
        "{:<54} | {:>17} | {:>17}",
        "Stage (Strictly Cumulative)", "ARC-Challenge (1172)", "ARC-Easy (500)"
    );
    println!("{}", "-".repeat(95));
    println!(
        "{:<54} | {:>9.1}% ({:>4}) | {:>9.1}% ({:>4})",
        "Stage 1: v4 Wiki 1.25M .zero3 (Baseline)", s1_c, s1_c_ok, s1_e, s1_e_ok
    );
    println!(
        "{:<54} | {:>9.1}% ({:>4}) | {:>9.1}% ({:>4})",
        "Stage 2: + Dual-Brain OpenStax/Khan STEM .zero3", s2_c, s2_c_ok, s2_e, s2_e_ok
    );
    println!(
        "{:<54} | {:>9.1}% ({:>4}) | {:>9.1}% ({:>4})",
        "Stage 3: + 2M Causal Graph + Core-Q + Choice-Truth", s3_c, s3_c_ok, s3_e, s3_e_ok
    );
    println!(
        "{:<54} | {:>9.1}% ({:>4}) | {:>9.1}% ({:>4})",
        "Stage 4: + Signed Polarity Algebra + Neg-Flip", s4_c, s4_c_ok, s4_e, s4_e_ok
    );
    println!(
        "{:<54} | {:>9.1}% ({:>4}) | {:>9.1}% ({:>4})",
        "Stage 5: + L=1 Local PC Reranker (0-Backprop)", s5_c, s5_c_ok, s5_e, s5_e_ok
    );
    println!("{}", "-".repeat(95));
    println!(
        "  Reference: Qwen2.5-0.5B BF16 (500M GPU Transformer): ~32-35% ARC-Challenge | 48.5% ARC-Easy"
    );
    println!(
        "  Dual-Brain + 2M Causal Eval: {:.2}s for 1,172 ARC-C ({:.2} ms/Q) | causal int-ops/Q = {}",
        eval_dt_c,
        1000.0 * eval_dt_c / arc_c_test.len().max(1) as f64,
        eval_ops_c
    );
    println!(
        "  L=1 Local PC Reranker Train Time ({} zero-leakage train Qs): {:.2}s CPU",
        train_feats.len(),
        tr_dt
    );
    if neg_tot > 0 {
        println!(
            "  Negated-Q Subset of ARC-Challenge ({neg_tot} Qs): Stage1={:.1}% -> Stage4={:.1}% -> Stage5={:.1}%",
            100.0 * neg_s1 as f64 / neg_tot as f64,
            100.0 * neg_s4 as f64 / neg_tot as f64,
            100.0 * neg_s5 as f64 / neg_tot as f64,
        );
    }
    if pol_tot > 0 {
        println!(
            "  Signed-Polarity Subset of ARC-Challenge ({pol_tot} Qs): Stage1={:.1}% -> Stage4={:.1}% -> Stage5={:.1}%",
            100.0 * pol_s1 as f64 / pol_tot as f64,
            100.0 * pol_s4 as f64 / pol_tot as f64,
            100.0 * pol_s5 as f64 / pol_tot as f64,
        );
    }
    println!("===============================================================================================");
}

// ============================================================================
// 5. Bài Test 4 Bridge: Fast `.zero3` (2.0M Docs) + Causal + World-Model Exporter
// ============================================================================

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {}
            c => out.push(c),
        }
    }
    out
}

/// Streams a corpus `.txt` file ONCE and collects exact text lines for only the requested `doc_id`s (`~0.8s` for 1.25M lines!).
/// Note: `.zero3` assigns `doc_id` sequentially to non-empty lines with `>= 4` folded tokens (`>= 2` chars).
fn materialize_zero3_docs(corpus_path: &str, wanted: &HashSet<u32>, max_docs: usize) -> HashMap<u32, String> {
    let mut out = HashMap::with_capacity(wanted.len());
    if wanted.is_empty() {
        return out;
    }
    let Ok(f) = File::open(corpus_path) else {
        return out;
    };
    let reader = BufReader::with_capacity(1 << 20, f);
    let mut doc_id = 0u32;
    for ln in reader.lines().map_while(Result::ok) {
        let t = ln.trim();
        if t.is_empty() {
            continue;
        }
        // Match Zero3Brain::build_streaming_and_open exact filtering (lines with >= 4 folded tokens!)
        let tok_cnt = tokenize_words(t)
            .into_iter()
            .filter(|w| fold_ascii(w).len() >= 2)
            .count();
        if tok_cnt < 4 {
            continue;
        }
        if wanted.contains(&doc_id) {
            let trimmed: String = t.chars().take(360).collect();
            out.insert(doc_id, trimmed);
            if out.len() == wanted.len() {
                break;
            }
        }
        doc_id += 1;
        if doc_id as usize >= max_docs {
            break;
        }
    }
    out
}

/// Queries one `Zero3Brain` for top-`k` document IDs matching `query_text`.
fn query_brain_top_docs(brain: &Zero3Brain, query_text: &str, top_k: usize) -> Vec<u32> {
    let ws: Vec<String> = tokenize_words(query_text)
        .into_iter()
        .map(|w| fold_ascii(&w))
        .filter(|w| w.len() >= 2)
        .collect();
    let mut q: Vec<(u32, i32)> = Vec::new();
    let mut seen = HashSet::new();
    for w in &ws {
        let h = uni32(w);
        if seen.insert(h) && !brain.is_stop32(h) {
            q.push((h, brain.idf32(h) * 2));
        }
    }
    for p in ws.windows(2) {
        let h1 = uni32(&p[0]);
        let h2 = uni32(&p[1]);
        if !brain.is_stop32(h1) || !brain.is_stop32(h2) {
            q.push((bi32(&p[0], &p[1]), (brain.idf32(h1) + brain.idf32(h2)) * 2));
        }
    }
    brain
        .query_exact_weighted(&q, top_k)
        .into_iter()
        .map(|(did, _)| did)
        .collect()
}

/// Computes Stage-3/4 BitLM-Zero score vector for all choices (for calibrated neuro-symbolic fusion!).
fn stage_choice_scores(sigs: &[ChoiceSignals], stage: usize) -> Vec<i64> {
    let n = sigs.len();
    if n == 0 {
        return Vec::new();
    }
    let neg_q = stage >= 4 && sigs[0].is_neg_q;
    let why_q = sigs[0].is_why_q;
    let eff_q = sigs[0].is_eff_q;

    let r_wj1 = znorm_ranks(&sigs.iter().map(|s| s.w_j1).collect::<Vec<_>>());
    let r_wj3 = znorm_ranks(&sigs.iter().map(|s| s.w_j3).collect::<Vec<_>>());
    let r_wju = znorm_ranks(&sigs.iter().map(|s| s.w_ju).collect::<Vec<_>>());
    let r_wjb = znorm_ranks(&sigs.iter().map(|s| s.w_jb).collect::<Vec<_>>());
    let r_wh2 = znorm_ranks(&sigs.iter().map(|s| s.w_h2d).collect::<Vec<_>>());
    let r_wpm = znorm_ranks(&sigs.iter().map(|s| s.w_pmi).collect::<Vec<_>>());
    let r_wbi = znorm_ranks(&sigs.iter().map(|s| s.w_bip).collect::<Vec<_>>());
    let r_sj1 = znorm_ranks(&sigs.iter().map(|s| s.s_j1).collect::<Vec<_>>());
    let r_sj3 = znorm_ranks(&sigs.iter().map(|s| s.s_j3).collect::<Vec<_>>());
    let r_sju = znorm_ranks(&sigs.iter().map(|s| s.s_ju).collect::<Vec<_>>());
    let r_spm = znorm_ranks(&sigs.iter().map(|s| s.s_pmi).collect::<Vec<_>>());
    let r_cj1 = znorm_ranks(&sigs.iter().map(|s| s.core_j1).collect::<Vec<_>>());
    let r_cpm = znorm_ranks(&sigs.iter().map(|s| s.core_pmi).collect::<Vec<_>>());
    let r_ctd = znorm_ranks(&sigs.iter().map(|s| s.choice_truth_doc).collect::<Vec<_>>());
    let r_ctc = znorm_ranks(&sigs.iter().map(|s| s.choice_truth_cause).collect::<Vec<_>>());
    let r_cf1 = znorm_ranks(&sigs.iter().map(|s| s.cause_1hop_fwd).collect::<Vec<_>>());
    let r_cf2 = znorm_ranks(&sigs.iter().map(|s| s.cause_2hop_fwd).collect::<Vec<_>>());
    let r_cr1 = znorm_ranks(&sigs.iter().map(|s| s.cause_1hop_rev).collect::<Vec<_>>());
    let r_cr2 = znorm_ranks(&sigs.iter().map(|s| s.cause_2hop_rev).collect::<Vec<_>>());
    let r_tx1 = znorm_ranks(&sigs.iter().map(|s| s.taxo_1hop).collect::<Vec<_>>());
    let r_tx2 = znorm_ranks(&sigs.iter().map(|s| s.taxo_2hop).collect::<Vec<_>>());
    let r_con = znorm_ranks(&sigs.iter().map(|s| s.contrast_pen).collect::<Vec<_>>());

    let mut out = Vec::with_capacity(n);
    for ci in 0..n {
        let mut sc = r_wj1[ci] * 3
            + r_wj3[ci] * 4
            + r_wju[ci] * 4
            + r_wjb[ci] * 2
            + r_wh2[ci] * 2
            + r_wpm[ci] * 3
            + r_wbi[ci] * 2
            + r_sj1[ci] * 2
            + r_sj3[ci] * 2
            + r_sju[ci] * 2
            + r_spm[ci] * 2;
        if stage >= 3 {
            let fwd_w = if eff_q { 4 } else { 2 };
            let rev_w = if why_q { 4 } else { 2 };
            sc += r_cf1[ci] * fwd_w
                + r_cf2[ci] * (fwd_w - 1)
                + r_cr1[ci] * rev_w
                + r_cr2[ci] * (rev_w - 1)
                + r_tx1[ci] * 3
                + r_tx2[ci] * 2
                + r_cj1[ci] * 3
                + r_cpm[ci] * 2
                + r_ctd[ci] * 2
                + r_ctc[ci] * 2
                - r_con[ci];
        }
        if stage >= 4 {
            sc += sigs[ci].signed_1hop_agree.clamp(-250, 250) * 3
                + sigs[ci].signed_2hop_agree.clamp(-250, 250) * 2;
        }
        if neg_q {
            sc = -sc;
        }
        out.push(sc);
    }
    out
}

/// Formats top concise causal & signed-polarity hints from `CausalConceptGraph` for question `q`.
fn format_causal_hints(cg: &CausalConceptGraph, q: &str) -> String {
    let (q_ids, _, _) = extract_clause_concepts(q);
    let mut hints: Vec<String> = Vec::new();
    for &uid in q_ids.iter().take(6) {
        let Some(uw) = cg.id_to_word.get(&uid) else { continue };
        if let Some(snbrs) = cg.signed_cause.get(&uid) {
            if let Some(&(vid, _w, sgn)) = snbrs.first() {
                if let Some(vw) = cg.id_to_word.get(&vid) {
                    let rel = if sgn > 0 { "increases with" } else { "decreases as" };
                    hints.push(format!("{vw} {rel} {uw}"));
                }
            }
        } else if let Some(fnbrs) = cg.fwd_cause.get(&uid) {
            if let Some(&(vid, _w)) = fnbrs.first() {
                if let Some(vw) = cg.id_to_word.get(&vid) {
                    hints.push(format!("{uw} causes/relates to {vw}"));
                }
            }
        }
        if hints.len() >= 4 {
            break;
        }
    }
    hints.join("; ")
}

/// Exports Neuro-Symbolic Packets (Mode A) or resolves a batch of neural-decomposed queries (Mode B)
/// across the 2.0M-doc Dual-Brain `.zero3` in pure Rust CPU (`0` MatMul, `0` Backprop!).
pub fn run_zero_neuro_export(
    bench_dir: &str,
    pretrain_dir: &str,
    out_path: &str,
    query_file: Option<&str>,
    threads: usize,
) {
    let t0 = Instant::now();
    let wiki_z3 = format!("{pretrain_dir}/en_million.zero3");
    let stem_z3 = format!("{pretrain_dir}/stem_causal.zero3");
    let wiki_txt = format!("{pretrain_dir}/en_million.txt");
    let stem_txt = format!("{pretrain_dir}/stem_causal_corpus.txt");

    let wiki_brain = Zero3Brain::open_zero3(&wiki_z3).expect("open en_million.zero3");
    let stem_brain = Zero3Brain::open_zero3(&stem_z3).expect("open stem_causal.zero3");

    // ---- Mode B: Fast batch `.zero3` text retrieval for Neural-Decomposed Queries (System 5!) ----
    if let Some(qf) = query_file {
        let f = File::open(qf).expect("open query_file");
        let queries: Vec<String> = BufReader::new(f).lines().map_while(Result::ok).collect();
        let mut per_q_wiki: Vec<Vec<u32>> = Vec::with_capacity(queries.len());
        let mut per_q_stem: Vec<Vec<u32>> = Vec::with_capacity(queries.len());
        let mut want_w = HashSet::new();
        let mut want_s = HashSet::new();
        for q in &queries {
            let wd = query_brain_top_docs(&wiki_brain, q, 2);
            let sd = query_brain_top_docs(&stem_brain, q, 2);
            for &d in &wd { want_w.insert(d); }
            for &d in &sd { want_s.insert(d); }
            per_q_wiki.push(wd);
            per_q_stem.push(sd);
        }
        let map_w = materialize_zero3_docs(&wiki_txt, &want_w, 1_300_000);
        let map_s = materialize_zero3_docs(&stem_txt, &want_s, 1_000_000);
        let out_f = File::create(out_path).expect("create out_path");
        let mut bw = BufWriter::new(out_f);
        for i in 0..queries.len() {
            let mut facts: Vec<String> = Vec::new();
            for &d in &per_q_wiki[i] {
                if let Some(s) = map_w.get(&d) { facts.push(s.clone()); }
            }
            for &d in &per_q_stem[i] {
                if let Some(s) = map_s.get(&d) { facts.push(s.clone()); }
            }
            let joined = facts.iter().map(|s| format!("\"{}\"", json_escape(s))).collect::<Vec<_>>().join(",");
            writeln!(bw, "{{\"idx\":{i},\"facts\":[{joined}]}}").unwrap();
        }
        bw.flush().unwrap();
        println!(
            "[zero-neuro-export] Resolved {} neural-decomposed queries over 2.0M .zero3 docs in {:.2}s -> {out_path}",
            queries.len(),
            t0.elapsed().as_secs_f64()
        );
        return;
    }

    // ---- Mode A: Full Neuro-Symbolic Packet Export (ARC-C 300 + ARC-E 150 + bAbI Hard 150) ----
    let causal_graph =
        CausalConceptGraph::build_from_corpora(&[wiki_txt.as_str(), stem_txt.as_str()], threads)
            .expect("build 2M causal graph");

    let arc_c: Vec<McItem> = load_arc(&format!("{bench_dir}/arc_challenge_test.jsonl"))
        .unwrap_or_default()
        .into_iter()
        .take(300)
        .collect();
    let arc_e: Vec<McItem> = load_arc(&format!("{bench_dir}/arc_easy_test.jsonl"))
        .unwrap_or_default()
        .into_iter()
        .take(150)
        .collect();

    // Train SymbolicWorldModel on bAbI Hard train in 0.02s CPU!
    let babi_tr = load_babi(&format!("{bench_dir}/babi_hard_train.jsonl")).unwrap_or_default();
    let babi_te_all = load_babi(&format!("{bench_dir}/babi_hard_test.jsonl")).unwrap_or_default();
    let mut wm = SymbolicWorldModel::new();
    if !babi_tr.is_empty() {
        wm.fit(&babi_tr, 6);
    }
    // Select balanced 30 test items per task (T4, T16, T17, T18, T19 = 150 bAbI Hard test items!)
    let mut babi_sub = Vec::with_capacity(150);
    let mut t_cnt: HashMap<usize, usize> = HashMap::new();
    for it in &babi_te_all {
        let c = t_cnt.entry(it.task).or_insert(0);
        if *c < 30 {
            *c += 1;
            babi_sub.push(it.clone());
        }
    }

    // Collect top doc IDs & zero scores for all MC items first
    let mut want_w = HashSet::new();
    let mut want_s = HashSet::new();
    struct McPacket {
        suite: &'static str,
        item: McItem,
        wiki_dids: Vec<u32>,
        stem_dids: Vec<u32>,
        zero_scores: Vec<i64>,
        causal_hints: String,
    }
    let mut packets: Vec<McPacket> = Vec::with_capacity(arc_c.len() + arc_e.len());

    for (suite, list) in [("arc_challenge", &arc_c), ("arc_easy", &arc_e)] {
        for it in list {
            let sigs = compute_dual_signals(&wiki_brain, &stem_brain, &causal_graph, it);
            let z_sc = stage_choice_scores(&sigs, 3);
            let core_q = extract_core_question_sentence(&it.question);
            let combined_q = format!("{} {} {}", core_q, it.question, it.choices.join(" "));
            let wd = query_brain_top_docs(&wiki_brain, &combined_q, 2);
            let sd = query_brain_top_docs(&stem_brain, &combined_q, 2);
            for &d in &wd { want_w.insert(d); }
            for &d in &sd { want_s.insert(d); }
            let hints = format_causal_hints(&causal_graph, &it.question);
            packets.push(McPacket {
                suite,
                item: it.clone(),
                wiki_dids: wd,
                stem_dids: sd,
                zero_scores: z_sc,
                causal_hints: hints,
            });
        }
    }

    let map_w = materialize_zero3_docs(&wiki_txt, &want_w, 1_300_000);
    let map_s = materialize_zero3_docs(&stem_txt, &want_s, 1_000_000);

    let out_f = File::create(out_path).expect("create neuro_sym_packets.jsonl");
    let mut bw = BufWriter::new(out_f);

    for p in &packets {
        let mut facts: Vec<String> = Vec::new();
        for &d in &p.wiki_dids {
            if let Some(s) = map_w.get(&d) { facts.push(s.clone()); }
        }
        for &d in &p.stem_dids {
            if let Some(s) = map_s.get(&d) { facts.push(s.clone()); }
        }
        let ch_json = p.item.choices.iter().map(|c| format!("\"{}\"", json_escape(c))).collect::<Vec<_>>().join(",");
        let f_json = facts.iter().map(|s| format!("\"{}\"", json_escape(s))).collect::<Vec<_>>().join(",");
        let sc_json = p.zero_scores.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
        writeln!(
            bw,
            "{{\"suite\":\"{}\",\"question\":\"{}\",\"choices\":[{}],\"answer_idx\":{},\"facts\":[{}],\"causal_hints\":\"{}\",\"zero_scores\":[{}]}}",
            p.suite,
            json_escape(&p.item.question),
            ch_json,
            p.item.answer_idx,
            f_json,
            json_escape(&p.causal_hints),
            sc_json
        )
        .unwrap();
    }

    for it in &babi_sub {
        let wm_pred = wm.predict(it);
        writeln!(
            bw,
            "{{\"suite\":\"babi_hard\",\"task\":{},\"passage\":\"{}\",\"question\":\"{}\",\"answer\":\"{}\",\"wm_pred\":\"{}\"}}",
            it.task,
            json_escape(&it.passage),
            json_escape(&it.question),
            json_escape(&it.answer),
            json_escape(&wm_pred)
        )
        .unwrap();
    }
    bw.flush().unwrap();
    println!(
        "[zero-neuro-export] Exported {} ARC-C + {} ARC-E + {} bAbI Hard Neuro-Symbolic packets in {:.2}s CPU -> {out_path}",
        arc_c.len(),
        arc_e.len(),
        babi_sub.len(),
        t0.elapsed().as_secs_f64()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_causal_split_and_signed_polarity_extraction() {
        let s1 = "As altitude increases, atmospheric pressure decreases.";
        let (l, r, k) = split_causal_sentence(s1).unwrap();
        assert_eq!(k, RelationKind::ForwardCause);
        let (li, lp, _) = extract_clause_concepts(l);
        let (ri, rp, _) = extract_clause_concepts(r);
        assert!(!li.is_empty() && !ri.is_empty());
        assert_eq!(lp, 1);
        assert_eq!(rp, -1);
        assert_eq!(lp * rp, -1);

        let s2 = "Evaporation increases because temperature increases.";
        let (_, _, k2) = split_causal_sentence(s2).unwrap();
        assert_eq!(k2, RelationKind::ReverseCause);
    }
}
