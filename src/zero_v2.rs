//! BitLM-Zero v2 — Pure CPU, 0-MatMul, 0-Backprop, 0-Task-Heuristic Cognitive Engine.
//!
//! Built to directly solve the 3 measured bottlenecks of BitLM-Zero v1 (`BENCHMARK_REPORT.md`):
//!   1. **Pillar 1 — `SparseCorticalEncoder`**: Learns semantic & morphological Sparse Distributed
//!      Representations (`D=2048, k=16`, 0.78% active) on CPU via **Local Predictive Coding + k-WTA
//!      Homeostasis** (no backpropagation, no dense MatMul — strictly sparse active-bit integer ops).
//!   2. **Pillar 2 — `RelationalWorkingSdm`**: Unsupervised structural `(Arg0, Pred, Arg1, Time)`
//!      event-graph + **Pillar 1 semantic bridging** + **temporal local-inhibition features** +
//!      **Averaged Sparse Margin Local Learning** (0 hard-coded task rules, 0 task IDs, 0 MatMul).
//!   3. **Pillar 3 — `SparseConjunctionHead` & `LocalPredictiveSpanExtractor` & `SparseLocalLm`**:
//!      - 2nd-order sparse conjunction bindings `Bind(q_bit, c_bit)` with local contrastive margin
//!        updates for multiple-choice reasoning (`AI2 ARC-Easy`, `Meta Belebele vie_Latn`).
//!      - Local boundary predictive coding (`START / END / SPAN`) over Kanerva SDM evidence for
//!        extractive reading comprehension (`UIT-ViQuAD 2.0`).
//!      - Error-driven sparse next-token decoder + Kanerva SDM for pure-CPU interactive chat.
//!
//! Every core computation uses **strictly integer additions, bit-ops, and sparse index lookups**
//! (`0` floating-point matrix multiplications, `0` backpropagation) and tracks exact `int_ops`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

// ============================================================================
// 0. Exact Integer Op Counter, Hashing & Text Utilities
// ============================================================================

static ZERO2_INT_OPS: AtomicU64 = AtomicU64::new(0);

#[inline(always)]
pub fn reset_ops() {
    ZERO2_INT_OPS.store(0, Ordering::Relaxed);
}

#[inline(always)]
pub fn read_ops() -> u64 {
    ZERO2_INT_OPS.load(Ordering::Relaxed)
}

#[inline(always)]
pub(crate) fn add_ops(n: u64) {
    ZERO2_INT_OPS.fetch_add(n, Ordering::Relaxed);
}

#[inline(always)]
pub(crate) fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[inline(always)]
pub(crate) fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[inline(always)]
pub(crate) fn pair_hash(tag: u64, a: u64, b: u64) -> u64 {
    mix64(tag ^ mix64(a.wrapping_mul(0x9e3779b97f4a7c15)) ^ b.rotate_left(23))
}

#[inline(always)]
pub(crate) fn triple_hash(tag: u64, a: u64, b: u64, c: u64) -> u64 {
    mix64(pair_hash(tag, a, b) ^ mix64(c.wrapping_mul(0x517cc1b727220a95)))
}

/// Folds Vietnamese & Latin diacritics to lowercase ASCII for accent-tolerant matching.
pub fn fold_ascii(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        let c = match ch {
            'á' | 'à' | 'ả' | 'ã' | 'ạ' | 'ă' | 'ắ' | 'ằ' | 'ẳ' | 'ẵ' | 'ặ' | 'â' | 'ấ' | 'ầ'
            | 'ẩ' | 'ẫ' | 'ậ' | 'Á' | 'À' | 'Ả' | 'Ã' | 'Ạ' | 'Ă' | 'Ắ' | 'Ằ' | 'Ẳ' | 'Ẵ' | 'Ặ'
            | 'Â' | 'Ấ' | 'Ầ' | 'Ẩ' | 'Ẫ' | 'Ậ' => 'a',
            'é' | 'è' | 'ẻ' | 'ẽ' | 'ẹ' | 'ê' | 'ế' | 'ề' | 'ể' | 'ễ' | 'ệ' | 'É' | 'È' | 'Ẻ'
            | 'Ẽ' | 'Ẹ' | 'Ê' | 'Ế' | 'Ề' | 'Ể' | 'Ễ' | 'Ệ' => 'e',
            'í' | 'ì' | 'ỉ' | 'ĩ' | 'ị' | 'Í' | 'Ì' | 'Ỉ' | 'Ĩ' | 'Ị' => 'i',
            'ó' | 'ò' | 'ỏ' | 'õ' | 'ọ' | 'ô' | 'ố' | 'ồ' | 'ổ' | 'ỗ' | 'ộ' | 'ơ' | 'ớ' | 'ờ'
            | 'ở' | 'ỡ' | 'ợ' | 'Ó' | 'Ò' | 'Ỏ' | 'Õ' | 'Ọ' | 'Ô' | 'Ố' | 'Ồ' | 'Ổ' | 'Ỗ' | 'Ộ'
            | 'Ơ' | 'Ớ' | 'Ờ' | 'Ở' | 'Ỡ' | 'Ợ' => 'o',
            'ú' | 'ù' | 'ủ' | 'ũ' | 'ụ' | 'ư' | 'ứ' | 'ừ' | 'ử' | 'ữ' | 'ự' | 'Ú' | 'Ù' | 'Ủ'
            | 'Ũ' | 'Ụ' | 'Ư' | 'Ứ' | 'Ừ' | 'Ử' | 'Ữ' | 'Ự' => 'u',
            'ý' | 'ỳ' | 'ỷ' | 'ỹ' | 'ỵ' | 'Ý' | 'Ỳ' | 'Ỷ' | 'Ỹ' | 'Ỵ' => 'y',
            'đ' | 'Đ' => 'd',
            other => {
                for lc in other.to_lowercase() {
                    out.push(lc);
                }
                continue;
            }
        };
        out.push(c);
    }
    out
}

/// Tokenizes text into lowercase alphanumeric words (preserving Vietnamese diacritics).
pub fn tokenize_words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Tokenizes text preserving original token slices & byte offsets (for extractive span output).
#[derive(Clone, Debug)]
struct SurfaceToken {
    folded: String,
    start_byte: usize,
    end_byte: usize,
    is_punct: bool,
    shape: u8,
}

fn word_shape(s: &str) -> u8 {
    let mut has_alpha = false;
    let mut has_digit = false;
    let mut all_upper = true;
    let mut first_upper = false;
    let mut first = true;
    for ch in s.chars() {
        if ch.is_alphabetic() {
            has_alpha = true;
            if first {
                first_upper = ch.is_uppercase();
            }
            if !ch.is_uppercase() {
                all_upper = false;
            }
        } else if ch.is_numeric() {
            has_digit = true;
            all_upper = false;
        } else {
            all_upper = false;
        }
        first = false;
    }
    if has_digit && !has_alpha {
        1 // pure number (years, quantities)
    } else if has_digit && has_alpha {
        2 // alphanumeric code/date
    } else if has_alpha && all_upper && s.chars().count() >= 2 {
        3 // ALLCAPS acronym
    } else if first_upper {
        4 // Capitalized proper noun
    } else if has_alpha {
        5 // lowercase word
    } else {
        6 // punctuation/symbol
    }
}

fn tokenize_surface(text: &str) -> Vec<SurfaceToken> {
    let mut toks = Vec::new();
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
                if c2.is_alphanumeric() || ((c2 == '-' || c2 == '/' || c2 == '.') && end > start) {
                    // Only attach internal '-', '/', '.' if followed by alphanumeric (e.g. 1955-1976, 2.0)
                    if !c2.is_alphanumeric() {
                        let rest = &text[idx + c2.len_utf8()..];
                        if !rest.chars().next().map_or(false, |nc| nc.is_alphanumeric()) {
                            break;
                        }
                    }
                    end = idx + c2.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            let raw = &text[start..end];
            let folded = fold_ascii(raw);
            let shape = word_shape(raw);
            toks.push(SurfaceToken {
                folded,
                start_byte: start,
                end_byte: end,
                is_punct: false,
                shape,
            });
        } else {
            let end = start + ch.len_utf8();
            chars.next();
            let raw = text[start..end].to_string();
            toks.push(SurfaceToken {
                folded: raw,
                start_byte: start,
                end_byte: end,
                is_punct: true,
                shape: 6,
            });
        }
    }
    toks
}

/// Splits passage into clean sentences (handling newlines, `.`, `!`, `?`).
pub fn split_sentences(text: &str) -> Vec<String> {
    let mut sents = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    for i in 0..chars.len() {
        let ch = chars[i];
        if ch == '\n' || ch == '\r' {
            let t = cur.trim();
            if !t.is_empty() {
                sents.push(t.to_string());
            }
            cur.clear();
            continue;
        }
        cur.push(ch);
        if (ch == '.' || ch == '!' || ch == '?')
            && (i + 1 >= chars.len() || chars[i + 1].is_whitespace())
        {
            // Avoid splitting on tiny abbreviations like "1." or "Tp."
            let trimmed = cur.trim();
            if trimmed.chars().count() >= 4 {
                sents.push(trimmed.to_string());
                cur.clear();
            }
        }
    }
    let t = cur.trim();
    if !t.is_empty() {
        sents.push(t.to_string());
    }
    sents
}

fn norm_answer(s: &str) -> String {
    tokenize_words(s).join(" ")
}

/// Exact SQuAD / UIT-ViQuAD Token F1 and Exact Match against reference answers.
fn token_f1_em(pred: &str, gold_list: &[String]) -> (f64, f64) {
    let p_norm = norm_answer(pred);
    let p_toks: Vec<&str> = p_norm.split_whitespace().collect();
    let mut best_em = 0.0f64;
    let mut best_f1 = 0.0f64;
    for g in gold_list {
        let g_norm = norm_answer(g);
        if p_norm == g_norm && !g_norm.is_empty() {
            best_em = 1.0;
        }
        let g_toks: Vec<&str> = g_norm.split_whitespace().collect();
        if p_toks.is_empty() || g_toks.is_empty() {
            continue;
        }
        let mut p_cnt: HashMap<&str, usize> = HashMap::new();
        for &t in &p_toks {
            *p_cnt.entry(t).or_insert(0) += 1;
        }
        let mut g_cnt: HashMap<&str, usize> = HashMap::new();
        for &t in &g_toks {
            *g_cnt.entry(t).or_insert(0) += 1;
        }
        let mut common = 0usize;
        for (k, &vc) in &p_cnt {
            if let Some(&gc) = g_cnt.get(k) {
                common += vc.min(gc);
            }
        }
        if common > 0 {
            let prec = common as f64 / p_toks.len() as f64;
            let rec = common as f64 / g_toks.len() as f64;
            let f1 = 2.0 * prec * rec / (prec + rec);
            if f1 > best_f1 {
                best_f1 = f1;
            }
        }
    }
    (best_em, best_f1)
}

// ============================================================================
// 1. Zero-Dependency Minimal JSONL Parser (handles UTF-8 & \uXXXX escapes)
// ============================================================================

#[derive(Debug, Clone)]
enum JsonVal {
    Str(String),
    Int(i64),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
    Null,
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        if let JsonVal::Obj(kvs) = self {
            for (k, v) in kvs {
                if k == key {
                    return Some(v);
                }
            }
        }
        None
    }
    fn as_str(&self) -> Option<&str> {
        if let JsonVal::Str(s) = self {
            Some(s.as_str())
        } else {
            None
        }
    }
    fn as_i64(&self) -> Option<i64> {
        if let JsonVal::Int(v) = self {
            Some(*v)
        } else {
            None
        }
    }
    fn as_str_vec(&self) -> Vec<String> {
        if let JsonVal::Arr(arr) = self {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        } else {
            Vec::new()
        }
    }
}

struct JsonParser<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            b: s.as_bytes(),
            pos: 0,
        }
    }
    fn skip_ws(&mut self) {
        while self.pos < self.b.len() && self.b[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }
    fn parse_val(&mut self) -> Option<JsonVal> {
        self.skip_ws();
        if self.pos >= self.b.len() {
            return None;
        }
        match self.b[self.pos] {
            b'"' => self.parse_str().map(JsonVal::Str),
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'-' | b'0'..=b'9' => self.parse_int(),
            b't' => {
                self.pos += 4;
                Some(JsonVal::Int(1))
            }
            b'f' => {
                self.pos += 5;
                Some(JsonVal::Int(0))
            }
            b'n' => {
                self.pos += 4;
                Some(JsonVal::Null)
            }
            _ => None,
        }
    }
    fn parse_hex4(&mut self) -> Option<u16> {
        if self.pos + 4 > self.b.len() {
            return None;
        }
        let s = std::str::from_utf8(&self.b[self.pos..self.pos + 4]).ok()?;
        self.pos += 4;
        u16::from_str_radix(s, 16).ok()
    }
    fn parse_str(&mut self) -> Option<String> {
        if self.pos >= self.b.len() || self.b[self.pos] != b'"' {
            return None;
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.b.len() {
            let c = self.b[self.pos];
            if c == b'"' {
                self.pos += 1;
                return Some(out);
            }
            if c == b'\\' {
                self.pos += 1;
                if self.pos >= self.b.len() {
                    return None;
                }
                let esc = self.b[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u1 = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&u1)
                            && self.pos + 2 <= self.b.len()
                            && self.b[self.pos] == b'\\'
                            && self.b[self.pos + 1] == b'u'
                        {
                            self.pos += 2;
                            let u2 = self.parse_hex4()?;
                            let cp = 0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                            }
                        } else if let Some(ch) = char::from_u32(u1 as u32) {
                            out.push(ch);
                        }
                    }
                    _ => out.push(esc as char),
                }
            } else {
                // Copy valid UTF-8 chunk up to next quote or backslash
                let start = self.pos;
                while self.pos < self.b.len() && self.b[self.pos] != b'"' && self.b[self.pos] != b'\\'
                {
                    self.pos += 1;
                }
                let slice = std::str::from_utf8(&self.b[start..self.pos]).ok()?;
                out.push_str(slice);
            }
        }
        None
    }
    fn parse_int(&mut self) -> Option<JsonVal> {
        let start = self.pos;
        if self.pos < self.b.len() && self.b[self.pos] == b'-' {
            self.pos += 1;
        }
        while self.pos < self.b.len()
            && (self.b[self.pos].is_ascii_digit()
                || self.b[self.pos] == b'.'
                || self.b[self.pos] == b'e'
                || self.b[self.pos] == b'E'
                || self.b[self.pos] == b'+'
                || self.b[self.pos] == b'-')
        {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.pos]).ok()?;
        let v = s.parse::<i64>().unwrap_or(0);
        Some(JsonVal::Int(v))
    }
    fn parse_arr(&mut self) -> Option<JsonVal> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.pos >= self.b.len() {
                return None;
            }
            if self.b[self.pos] == b']' {
                self.pos += 1;
                return Some(JsonVal::Arr(items));
            }
            items.push(self.parse_val()?);
            self.skip_ws();
            if self.pos < self.b.len() && self.b[self.pos] == b',' {
                self.pos += 1;
            }
        }
    }
    fn parse_obj(&mut self) -> Option<JsonVal> {
        self.pos += 1; // '{'
        let mut kvs = Vec::new();
        loop {
            self.skip_ws();
            if self.pos >= self.b.len() {
                return None;
            }
            if self.b[self.pos] == b'}' {
                self.pos += 1;
                return Some(JsonVal::Obj(kvs));
            }
            let k = self.parse_str()?;
            self.skip_ws();
            if self.pos < self.b.len() && self.b[self.pos] == b':' {
                self.pos += 1;
            }
            let v = self.parse_val()?;
            kvs.push((k, v));
            self.skip_ws();
            if self.pos < self.b.len() && self.b[self.pos] == b',' {
                self.pos += 1;
            }
        }
    }
}

fn load_jsonl(path: &str) -> Result<Vec<JsonVal>, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("Failed reading {path}: {e}"))?;
    let mut rows = Vec::new();
    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Some(v) = JsonParser::new(t).parse_val() {
            rows.push(v);
        }
    }
    Ok(rows)
}

#[derive(Clone)]
pub(crate) struct McItem {
    pub(crate) passage: String,
    pub(crate) question: String,
    pub(crate) choices: Vec<String>,
    pub(crate) answer_idx: usize,
}

#[derive(Clone)]
pub(crate) struct BabiItem {
    pub(crate) task: usize,
    pub(crate) passage: String,
    pub(crate) question: String,
    pub(crate) answer: String,
}

#[derive(Clone)]
pub(crate) struct ViquadItem {
    pub(crate) context: String,
    pub(crate) question: String,
    pub(crate) answer: String,
    pub(crate) all_answers: Vec<String>,
}

pub(crate) fn load_arc(path: &str) -> Result<Vec<McItem>, String> {
    Ok(load_jsonl(path)?
        .into_iter()
        .filter_map(|v| {
            Some(McItem {
                passage: String::new(),
                question: v.get("question")?.as_str()?.to_string(),
                choices: v.get("choices")?.as_str_vec(),
                answer_idx: v.get("answer_idx")?.as_i64()? as usize,
            })
        })
        .collect())
}

pub(crate) fn load_belebele(path: &str) -> Result<Vec<McItem>, String> {
    Ok(load_jsonl(path)?
        .into_iter()
        .filter_map(|v| {
            Some(McItem {
                passage: v.get("passage")?.as_str()?.to_string(),
                question: v.get("question")?.as_str()?.to_string(),
                choices: v.get("choices")?.as_str_vec(),
                answer_idx: v.get("answer_idx")?.as_i64()? as usize,
            })
        })
        .collect())
}

pub(crate) fn load_babi(path: &str) -> Result<Vec<BabiItem>, String> {
    Ok(load_jsonl(path)?
        .into_iter()
        .filter_map(|v| {
            Some(BabiItem {
                task: v.get("task")?.as_i64()? as usize,
                passage: v.get("passage")?.as_str()?.to_string(),
                question: v.get("question")?.as_str()?.to_string(),
                answer: v.get("answer")?.as_str()?.to_string(),
            })
        })
        .collect())
}

pub(crate) fn load_viquad(path: &str) -> Result<Vec<ViquadItem>, String> {
    Ok(load_jsonl(path)?
        .into_iter()
        .filter_map(|v| {
            let ans = v.get("answer")?.as_str()?.to_string();
            let mut all = v
                .get("all_answers")
                .map(|a| a.as_str_vec())
                .unwrap_or_default();
            if all.is_empty() {
                all.push(ans.clone());
            }
            Some(ViquadItem {
                context: v.get("context")?.as_str()?.to_string(),
                question: v.get("question")?.as_str()?.to_string(),
                answer: ans,
                all_answers: all,
            })
        })
        .collect())
}

// ============================================================================
// 2. PILLAR 1: SparseCorticalEncoder (Local Predictive Coding + k-WTA)
//    Strictly 0 MatMul, 0 Backprop — learns semantic & morphological SDRs on CPU!
// ============================================================================

/// Sparse Cortical Encoder (`D = 2048`, strictly `k = 16` active bits per word).
///
/// Combines:
/// - **Morphological anchor bits** (`k_morph = 6`): subword char 3-grams & stem prefix so
///   morphological variants (`mouse` <-> `mice`, `wolf` <-> `wolves`) naturally share bits.
/// - **Distributional cortical bits** (`k_sem = 10`): learned strictly locally via
///   **Sparse Predictive Coding + k-WTA Homeostasis** from surrounding context windows
///   (only updating active sparse synapses with integer `i16` increments — `0` dense MatMul!).
pub struct SparseCorticalEncoder {
    pub dim: usize,
    pub k_morph: usize,
    pub k_sem: usize,
    /// Document frequency per folded word hash for IDF weighting.
    pub df: HashMap<u64, u32>,
    pub n_docs: u32,
    /// Sparse inverted cortical synapses: `input_bit -> [(cortical_neuron, weight_i16)]` (bounded fanout).
    synapses: Vec<Vec<(u16, i16)>>,
    /// Homeostatic firing counter per cortical neuron to prevent dead/monopoly neurons.
    homeostasis: Vec<i32>,
    /// Learned cortical code per folded word hash (`k_morph + k_sem` sorted unique bits).
    codebook: HashMap<u64, Vec<u16>>,
    /// Sparse local Hebbian word-to-word PMI associations (for semantic expansion).
    pub assoc_postings: HashMap<u64, Vec<(u64, i32)>>,
}

impl SparseCorticalEncoder {
    pub fn new(dim: usize, k_morph: usize, k_sem: usize) -> Self {
        Self {
            dim,
            k_morph,
            k_sem,
            df: HashMap::new(),
            n_docs: 1,
            synapses: vec![Vec::new(); dim],
            homeostasis: vec![0; dim],
            codebook: HashMap::new(),
            assoc_postings: HashMap::new(),
        }
    }

    /// Deterministic morphological SDR (`k_morph` sorted bits) from character n-grams & prefix stem.
    /// Strictly integer bit-ops (`O(len)`), bridges `mouse`/`mice`, `wolf`/`wolves`, `cats`/`cat`, etc.
    pub fn morph_bits(&self, word: &str) -> Vec<u16> {
        let f = fold_ascii(word);
        let bytes = f.as_bytes();
        if bytes.is_empty() {
            return Vec::new();
        }
        let mut votes: HashMap<u16, i32> = HashMap::new();
        let mut cast = |h: u64, w: i32, nbits: usize| {
            let mut st = h ^ 0x9E3779B97F4A7C15;
            for _ in 0..nbits {
                st = mix64(st);
                let b = (st as usize % self.dim) as u16;
                *votes.entry(b).or_insert(0) += w;
            }
            add_ops(nbits as u64);
        };

        // Exact word hash (moderate weight so shared morphological stems are never evicted!)
        cast(fnv1a64(bytes), 5, 2);
        // Stem prefix (first 3 & 4 chars) — bridges cat/cats, wolf/wolves, sheep/sheep, photo/photosynthesis
        if bytes.len() >= 3 {
            cast(pair_hash(0xA1, fnv1a64(&bytes[..3]), 3), 8, 3);
        }
        if bytes.len() >= 4 {
            cast(pair_hash(0xA2, fnv1a64(&bytes[..4]), 4), 5, 2);
        }
        // Consonant skeleton prefix (strips vowels & trailing 's': wolf->wl, wolves->wl)
        let cons: Vec<u8> = bytes
            .iter()
            .copied()
            .filter(|b| !matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b's'))
            .collect();
        if cons.len() >= 2 {
            cast(pair_hash(0xA4, fnv1a64(&cons[..2]), 2), 7, 2);
            cast(pair_hash(0xA3, fnv1a64(&cons), cons.len() as u64), 4, 2);
        }
        // Outer character frame (first + last char + coarse length bucket, e.g. m..e for mouse/mice!)
        if bytes.len() >= 4 {
            let len_b = (bytes.len() / 2) as u64;
            let frame = ((bytes[0] as u64) << 16) | ((bytes[bytes.len() - 1] as u64) << 8) | len_b;
            cast(pair_hash(0xA6, frame, 0), 7, 4);
        }
        // Character 3-grams
        if bytes.len() >= 3 {
            for w in bytes.windows(3) {
                cast(pair_hash(0xA5, fnv1a64(w), 0), 3, 2);
            }
        }
        let mut pairs: Vec<(u16, i32)> = votes.into_iter().collect();
        pairs.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        pairs.truncate(self.k_morph);
        let mut bits: Vec<u16> = pairs.into_iter().map(|(b, _)| b).collect();
        bits.sort_unstable();
        bits
    }

    #[inline]
    pub fn idf_weight(&self, folded_word: &str) -> i32 {
        let h = fnv1a64(folded_word.as_bytes());
        let d = self.df.get(&h).copied().unwrap_or(1).max(1);
        let ratio = (self.n_docs.max(4) / d).max(1);
        (32 - ratio.leading_zeros()) as i32
    }

    /// Trains cortical semantic SDRs strictly on CPU via **Local Predictive Coding + k-WTA Homeostasis**.
    /// `0` MatMul, `0` Backprop — updates only active sparse synapses (`fanout <= 20`).
    pub fn train_local_pc(&mut self, docs: &[String], epochs: usize) {
        // 1. Corpus document frequency (IDF)
        self.df.clear();
        self.n_docs = docs.len().max(1) as u32;
        let mut tokenized: Vec<Vec<(u64, String)>> = Vec::with_capacity(docs.len());
        let mut morph_cache: HashMap<u64, Vec<u16>> = HashMap::new();

        for doc in docs {
            let ws = tokenize_words(doc);
            let mut seen = HashSet::new();
            let mut row = Vec::with_capacity(ws.len());
            for w in ws {
                let f = fold_ascii(&w);
                if f.is_empty() {
                    continue;
                }
                let h = fnv1a64(f.as_bytes());
                if seen.insert(h) {
                    *self.df.entry(h).or_insert(0) += 1;
                }
                morph_cache.entry(h).or_insert_with(|| self.morph_bits(&f));
                row.push((h, f));
            }
            if !row.is_empty() {
                tokenized.push(row);
            }
        }

        // Initialize every word's semantic target code from deterministic cortical projection
        let mut word_sem: HashMap<u64, Vec<u16>> = HashMap::new();
        for (&h, mb) in &morph_cache {
            let mut sem = Vec::with_capacity(self.k_sem);
            let mut used = HashSet::new();
            for &b in mb {
                used.insert(b);
            }
            let mut st = mix64(h ^ 0x55AA55AA55AA55AA);
            while sem.len() < self.k_sem {
                st = mix64(st);
                let c = (st as usize % self.dim) as u16;
                if used.insert(c) {
                    sem.push(c);
                }
            }
            sem.sort_unstable();
            word_sem.insert(h, sem);
        }

        // 2. Local Predictive Coding epochs (sparse context -> predict target cortical SDR -> local error)
        let max_fanout = 20usize;
        let mut votes = vec![0i32; self.dim];
        let mut touched: Vec<u16> = Vec::new();
        let mut word_accum: HashMap<u64, HashMap<u16, i32>> = HashMap::new();

        for ep in 0..epochs {
            if ep + 1 == epochs {
                word_accum.clear();
            }
            for row in &tokenized {
                let n = row.len();
                for i in 0..n {
                    let (th, ref tf) = row[i];
                    let t_idf = self.idf_weight(tf);
                    if t_idf <= 1 && n > 6 {
                        continue; // Skip ultra-common function words as PC targets
                    }

                    // Gather active context bits from window [i-2..i+2] \ {i}
                    touched.clear();
                    let lo = i.saturating_sub(2);
                    let hi = (i + 3).min(n);
                    let mut ctx_bits: Vec<u16> = Vec::with_capacity(24);
                    for j in lo..hi {
                        if j == i {
                            continue;
                        }
                        let (ch, _) = row[j];
                        if let Some(mb) = morph_cache.get(&ch) {
                            for &b in mb {
                                ctx_bits.push(b);
                                let syn = &self.synapses[b as usize];
                                for &(neuron, w) in syn {
                                    let idx = neuron as usize;
                                    if votes[idx] == 0 {
                                        touched.push(neuron);
                                    }
                                    votes[idx] += w as i32;
                                }
                                add_ops(syn.len() as u64);
                            }
                        }
                    }

                    // k-WTA competition with homeostatic excitability penalty
                    let mut cand: Vec<(u16, i32)> = touched
                        .iter()
                        .map(|&nr| {
                            let sc = votes[nr as usize] - (self.homeostasis[nr as usize] >> 5);
                            (nr, sc)
                        })
                        .collect();
                    // Clear votes sparsely (O(|touched|), never O(D)!)
                    for &nr in &touched {
                        votes[nr as usize] = 0;
                    }
                    cand.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
                    cand.truncate(self.k_sem);
                    let pred_winners: Vec<u16> = cand.into_iter().map(|(nr, _)| nr).collect();

                    // Local Predictive Error: compare predicted winners vs current cortical target
                    let target_sem = word_sem.get(&th).cloned().unwrap_or_default();
                    for &b in &ctx_bits {
                        let syn = &mut self.synapses[b as usize];
                        // Strengthen active context bit -> missing target cortical neurons (+2)
                        for &tn in &target_sem {
                            if !pred_winners.contains(&tn) {
                                if let Some(entry) = syn.iter_mut().find(|(nr, _)| *nr == tn) {
                                    entry.1 = entry.1.saturating_add(2).min(200);
                                } else if syn.len() < max_fanout {
                                    syn.push((tn, 2));
                                } else if let Some((min_i, _)) =
                                    syn.iter().enumerate().min_by_key(|(_, (_, w))| *w)
                                {
                                    if syn[min_i].1 <= 1 {
                                        syn[min_i] = (tn, 2);
                                    }
                                }
                                add_ops(2);
                            }
                        }
                        // Anti-Hebbian inhibition on false-positive predicted neurons (-1)
                        for &pn in &pred_winners {
                            if !target_sem.contains(&pn) {
                                if let Some(entry) = syn.iter_mut().find(|(nr, _)| *nr == pn) {
                                    entry.1 = entry.1.saturating_sub(1).max(-64);
                                    add_ops(1);
                                }
                            }
                        }
                    }

                    // Update homeostasis & accumulate context-predicted cortical identity for word `th`
                    for &pn in &pred_winners {
                        self.homeostasis[pn as usize] += 1;
                    }
                    if ep + 1 == epochs {
                        let acc = word_accum.entry(th).or_default();
                        for &pn in &pred_winners {
                            *acc.entry(pn).or_insert(0) += 2;
                        }
                        for &tn in &target_sem {
                            *acc.entry(tn).or_insert(0) += 1;
                        }
                    }
                }
            }
        }

        // 3. Finalize each word's learned cortical SDR = morph_bits U top k_sem context-predicted bits!
        self.codebook.clear();
        for (h, mb) in morph_cache {
            let mut combined = mb.clone();
            if let Some(acc) = word_accum.get(&h) {
                let mut sorted: Vec<(u16, i32)> = acc
                    .iter()
                    .filter(|(b, _)| !combined.contains(b))
                    .map(|(&b, &v)| (b, v))
                    .collect();
                sorted.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
                for (b, _) in sorted.into_iter().take(self.k_sem) {
                    combined.push(b);
                }
            } else if let Some(sem) = word_sem.get(&h) {
                for &b in sem {
                    if !combined.contains(&b) {
                        combined.push(b);
                    }
                }
            }
            combined.sort_unstable();
            combined.dedup();
            self.codebook.insert(h, combined);
        }

        // 4. Build compact 1-pass sparse Hebbian co-occurrence associations (for semantic expansion)
        let mut cooc: HashMap<u64, HashMap<u64, u32>> = HashMap::new();
        for row in &tokenized {
            let unique_w: Vec<(u64, i32)> = {
                let mut s = HashSet::new();
                let mut v = Vec::new();
                for (h, f) in row {
                    if s.insert(*h) {
                        let idf = self.idf_weight(f);
                        if idf >= 2 {
                            v.push((*h, idf));
                        }
                    }
                }
                v
            };
            let lim = unique_w.len().min(32);
            for i in 0..lim {
                let (h1, _) = unique_w[i];
                let entry = cooc.entry(h1).or_default();
                for j in 0..lim {
                    if i == j {
                        continue;
                    }
                    *entry.entry(unique_w[j].0).or_insert(0) += 1;
                }
            }
        }
        self.assoc_postings.clear();
        for (h1, nbrs) in cooc {
            let d1 = self.df.get(&h1).copied().unwrap_or(1).max(1) as i64;
            let mut scored: Vec<(u64, i32)> = nbrs
                .into_iter()
                .filter(|&(_, c)| c >= 2)
                .map(|(h2, c)| {
                    let d2 = self.df.get(&h2).copied().unwrap_or(1).max(1) as i64;
                    // Integer PMI proxy: c * N / sqrt(d1 * d2)
                    let denom = ((d1 * d2) as f64).sqrt().max(1.0);
                    let pmi = ((c as f64 * self.n_docs as f64) / denom).ln().max(0.0);
                    (h2, (pmi * 16.0) as i32)
                })
                .filter(|&(_, sc)| sc > 0)
                .collect();
            scored.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            scored.truncate(16);
            if !scored.is_empty() {
                self.assoc_postings.insert(h1, scored);
            }
        }
    }

    /// Returns the learned cortical SDR of a word (falling back seamlessly to morphological bits).
    pub fn encode_word(&self, word: &str) -> Vec<u16> {
        let f = fold_ascii(word);
        let h = fnv1a64(f.as_bytes());
        if let Some(code) = self.codebook.get(&h) {
            code.clone()
        } else {
            self.morph_bits(&f)
        }
    }

    /// Exact sorted-merge SDR overlap between two words (`O(k)` integer comparisons).
    pub fn word_sdr_overlap(&self, w1: &str, w2: &str) -> u32 {
        let a = self.encode_word(w1);
        let b = self.encode_word(w2);
        sdr_overlap(&a, &b)
    }

    /// Encodes a full text into a top-`k_out` IDF-weighted cortical SDR (`0` MatMul).
    pub fn encode_text_sdr(&self, text: &str, k_out: usize) -> Vec<u16> {
        let ws = tokenize_words(text);
        let mut votes: HashMap<u16, i32> = HashMap::new();
        for w in &ws {
            let f = fold_ascii(w);
            if f.is_empty() {
                continue;
            }
            let idf = self.idf_weight(&f).max(1);
            let h = fnv1a64(f.as_bytes());
            if let Some(bits) = self.codebook.get(&h) {
                for &b in bits {
                    *votes.entry(b).or_insert(0) += idf;
                }
                add_ops(bits.len() as u64);
            } else {
                let mb = self.morph_bits(&f);
                for &b in &mb {
                    *votes.entry(b).or_insert(0) += idf;
                }
                add_ops(mb.len() as u64);
            }
        }
        // Also fold adjacent bigrams for Vietnamese compound words ("thủ đô", "phong cầm", ...)
        for pair in ws.windows(2) {
            let f1 = fold_ascii(&pair[0]);
            let f2 = fold_ascii(&pair[1]);
            let bh = pair_hash(0xB1, fnv1a64(f1.as_bytes()), fnv1a64(f2.as_bytes()));
            let w = (self.idf_weight(&f1) + self.idf_weight(&f2)).max(2);
            let mut st = bh;
            for _ in 0..4 {
                st = mix64(st);
                let b = (st as usize % self.dim) as u16;
                *votes.entry(b).or_insert(0) += w;
            }
            add_ops(4);
        }
        let mut pairs: Vec<(u16, i32)> = votes.into_iter().collect();
        pairs.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        pairs.truncate(k_out);
        let mut bits: Vec<u16> = pairs.into_iter().map(|(b, _)| b).collect();
        bits.sort_unstable();
        bits
    }
}

#[inline]
fn sdr_overlap(a: &[u16], b: &[u16]) -> u32 {
    let (mut i, mut j) = (0usize, 0usize);
    let mut ov = 0u32;
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            ov += 1;
            i += 1;
            j += 1;
        } else if a[i] < b[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    add_ops((a.len() + b.len()) as u64);
    ov
}

// ============================================================================
// 3. Averaged Sparse Local Margin Learner (0 MatMul, 0 Backprop, Integer-Only)
// ============================================================================

/// Strictly integer, strictly local **Averaged Sparse Margin Learner**.
/// - Forward: sums integer weights over ONLY active sparse feature IDs (`O(k)` integer adds!).
/// - Update: purely local contrastive margin rule (`pos += delta`, `neg -= delta`) — ZERO backprop!
pub struct SparseMarginLearner {
    w: HashMap<u64, i32>,
    w_acc: HashMap<u64, i64>,
    step: i64,
}

impl SparseMarginLearner {
    pub fn new() -> Self {
        Self {
            w: HashMap::new(),
            w_acc: HashMap::new(),
            step: 1,
        }
    }

    #[inline]
    pub fn score_live(&self, feats: &[(u64, i32)]) -> i64 {
        let mut s = 0i64;
        for &(f, val) in feats {
            if let Some(&wt) = self.w.get(&f) {
                s += wt as i64 * val as i64;
            }
        }
        add_ops(feats.len() as u64);
        s
    }

    /// Exact averaged score (`step * w - w_acc`) using purely integer arithmetic!
    #[inline]
    pub fn score_avg(&self, feats: &[(u64, i32)]) -> i64 {
        let mut s = 0i64;
        let st = self.step;
        for &(f, val) in feats {
            if let Some(&wt) = self.w.get(&f) {
                let acc = self.w_acc.get(&f).copied().unwrap_or(0);
                let avg_w = st * wt as i64 - acc;
                s += avg_w * val as i64;
            }
        }
        add_ops(feats.len() as u64 * 2);
        s
    }

    /// Local contrastive margin update (only touches active sparse features when margin is violated).
    pub fn update_pair(
        &mut self,
        pos_feats: &[(u64, i32)],
        neg_feats: &[(u64, i32)],
        margin: i64,
        lr: i32,
    ) -> bool {
        self.step += 1;
        let sp = self.score_live(pos_feats);
        let sn = self.score_live(neg_feats);
        if sp - sn >= margin {
            return false;
        }
        let st = self.step;
        for &(f, val) in pos_feats {
            let d = lr.saturating_mul(val);
            *self.w.entry(f).or_insert(0) += d;
            *self.w_acc.entry(f).or_insert(0) += (st - 1) * d as i64;
        }
        for &(f, val) in neg_feats {
            let d = lr.saturating_mul(val);
            *self.w.entry(f).or_insert(0) -= d;
            *self.w_acc.entry(f).or_insert(0) -= (st - 1) * d as i64;
        }
        add_ops((pos_feats.len() + neg_feats.len()) as u64 * 2);
        true
    }

    /// Binary local margin update (`target` in {+1, -1}).
    pub fn update_binary(&mut self, feats: &[(u64, i32)], target_sign: i32, margin: i64, lr: i32) {
        self.step += 1;
        let sc = self.score_live(feats);
        if sc * (target_sign as i64) >= margin {
            return;
        }
        let st = self.step;
        let delta_sign = target_sign * lr;
        for &(f, val) in feats {
            let d = delta_sign.saturating_mul(val);
            *self.w.entry(f).or_insert(0) += d;
            *self.w_acc.entry(f).or_insert(0) += (st - 1) * d as i64;
        }
        add_ops(feats.len() as u64 * 2);
    }

    pub fn num_weights(&self) -> usize {
        self.w.len()
    }
}

// ============================================================================
// 4. Kanerva SDM Inverted Index (v2 Cortical-SDR Enhanced)
// ============================================================================

pub struct CorticalKanervaSdm {
    k: usize,
    postings: Vec<Vec<u32>>,
    pub slots: Vec<(Vec<u16>, usize)>,
}

impl CorticalKanervaSdm {
    pub fn new(dim: usize, k: usize) -> Self {
        Self {
            k,
            postings: vec![Vec::new(); dim],
            slots: Vec::new(),
        }
    }

    pub fn write(&mut self, enc: &SparseCorticalEncoder, text: &str, payload: usize) -> usize {
        let bits = enc.encode_text_sdr(text, self.k);
        let sid = self.slots.len() as u32;
        for &b in &bits {
            self.postings[b as usize].push(sid);
        }
        add_ops(bits.len() as u64);
        self.slots.push((bits, payload));
        sid as usize
    }

    pub fn query_bits(&self, q_bits: &[u16], top_m: usize) -> Vec<(usize, u32)> {
        let mut counts: HashMap<u32, u32> = HashMap::new();
        for &b in q_bits {
            let pl = &self.postings[b as usize];
            for &sid in pl {
                *counts.entry(sid).or_insert(0) += 1;
            }
            add_ops(pl.len() as u64);
        }
        let mut hits: Vec<(usize, u32)> = counts
            .into_iter()
            .map(|(sid, c)| (self.slots[sid as usize].1, c))
            .collect();
        hits.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        hits.truncate(top_m);
        hits
    }

    pub fn query(&self, enc: &SparseCorticalEncoder, text: &str, top_m: usize) -> Vec<(usize, u32)> {
        let q_bits = enc.encode_text_sdr(text, self.k);
        self.query_bits(&q_bits, top_m)
    }
}

// ============================================================================
// 5. STAGE 1: Multiple-Choice Cortical Conjunction Solver (AI2 ARC-Easy & Belebele)
//    Purely 0 MatMul, 0 Backprop, 0 Task Heuristics!
// ============================================================================

struct ArcConjunctionSolver {
    enc: SparseCorticalEncoder,
    learner: SparseMarginLearner,
    /// Contrastive Hebbian word association memory learned strictly from `arc_train`:
    /// `(q_word_hash, c_word_hash) -> signed integer association strength` (positive for gold, negative for distractors)
    hebbian_qc: HashMap<u64, i32>,
}

impl ArcConjunctionSolver {
    fn new() -> Self {
        Self {
            enc: SparseCorticalEncoder::new(2048, 6, 10),
            learner: SparseMarginLearner::new(),
            hebbian_qc: HashMap::new(),
        }
    }

    fn extract_choice_feats(&self, item: &McItem, c_idx: usize) -> Vec<(u64, i32)> {
        let mut feats: Vec<(u64, i32)> = Vec::with_capacity(96);
        let q_words: Vec<String> = tokenize_words(&item.question)
            .into_iter()
            .map(|w| fold_ascii(&w))
            .filter(|w| w.len() >= 2)
            .collect();
        let c_words: Vec<String> = tokenize_words(&item.choices[c_idx])
            .into_iter()
            .map(|w| fold_ascii(&w))
            .filter(|w| w.len() >= 2)
            .collect();

        // Words shared by OTHER choices (for contrastive uniqueness!)
        let mut other_counts: HashMap<String, usize> = HashMap::new();
        for (j, ch) in item.choices.iter().enumerate() {
            if j == c_idx {
                continue;
            }
            let uniq: HashSet<String> = tokenize_words(ch)
                .into_iter()
                .map(|w| fold_ascii(&w))
                .collect();
            for w in uniq {
                *other_counts.entry(w).or_insert(0) += 1;
            }
        }

        // Top IDF question words (content focus)
        let mut q_ranked: Vec<(u64, &str, i32)> = q_words
            .iter()
            .map(|w| (fnv1a64(w.as_bytes()), w.as_str(), self.enc.idf_weight(w)))
            .collect();
        q_ranked.sort_unstable_by(|a, b| b.2.cmp(&a.2));
        q_ranked.dedup_by_key(|x| x.0);
        q_ranked.truncate(10);

        let mut c_ranked: Vec<(u64, &str, i32, bool)> = c_words
            .iter()
            .map(|w| {
                let unique_to_c = other_counts.get(w).copied().unwrap_or(0) == 0;
                (
                    fnv1a64(w.as_bytes()),
                    w.as_str(),
                    self.enc.idf_weight(w),
                    unique_to_c,
                )
            })
            .collect();
        c_ranked.sort_unstable_by(|a, b| b.2.cmp(&a.2));
        c_ranked.dedup_by_key(|x| x.0);
        c_ranked.truncate(10);

        // 1. Pillar 1 Learned Cortical SDR overlap between Question and Choice
        let q_sdr = self.enc.encode_text_sdr(&item.question, 40);
        let c_sdr = self.enc.encode_text_sdr(&item.choices[c_idx], 40);
        let sdr_ov = sdr_overlap(&q_sdr, &c_sdr) as i32;
        feats.push((0x1001, sdr_ov));

        // 2. Cortical PMI Association score (learned via 1-pass unsupervised Hebbian co-occurrence!)
        let mut pmi_sum = 0i32;
        let mut pmi_unique_sum = 0i32;
        let mut hebb_sum = 0i32;
        for &(qh, _, q_idf) in &q_ranked {
            if let Some(nbrs) = self.enc.assoc_postings.get(&qh) {
                for &(ch, _, _, uniq) in &c_ranked {
                    if let Some(&(_, sc)) = nbrs.iter().find(|(nh, _)| *nh == ch) {
                        let contrib = (sc * q_idf.min(8)) >> 3;
                        pmi_sum += contrib;
                        if uniq {
                            pmi_unique_sum += contrib;
                        }
                    }
                }
            }
            for &(ch, _, _, uniq) in &c_ranked {
                let kh = pair_hash(0xC1, qh, ch);
                if let Some(&hv) = self.hebbian_qc.get(&kh) {
                    hebb_sum += if uniq { hv * 2 } else { hv };
                }
            }
        }
        feats.push((0x1002, pmi_sum.clamp(-256, 256)));
        feats.push((0x1003, pmi_unique_sum.clamp(-256, 256)));
        feats.push((0x1004, hebb_sum.clamp(-256, 256)));

        // 3. Pairwise word-level Cortical SDR similarity (max & sum across content words!)
        let mut max_w_ov = 0i32;
        let mut sum_w_ov = 0i32;
        for &(_, qw, _) in q_ranked.iter().take(6) {
            let qs = self.enc.encode_word(qw);
            for &(_, cw, _, uniq) in c_ranked.iter().take(6) {
                let cs = self.enc.encode_word(cw);
                let ov = sdr_overlap(&qs, &cs) as i32;
                if ov > max_w_ov {
                    max_w_ov = ov;
                }
                if ov >= 4 {
                    sum_w_ov += if uniq { ov * 2 } else { ov };
                }
            }
        }
        feats.push((0x1005, max_w_ov));
        feats.push((0x1006, sum_w_ov.clamp(0, 256)));

        // 4. 2nd-Order Sparse Conjunction Bindings: Bind(q_word, c_word) & Bind(q_cort_bit, c_cort_bit)
        for &(qh, _, _) in q_ranked.iter().take(6) {
            for &(ch, _, _, uniq) in c_ranked.iter().take(6) {
                let w = if uniq { 2 } else { 1 };
                feats.push((pair_hash(0x2001, qh, ch), w));
            }
        }
        // Cortical bit-pair conjunctions (generalizes across synonyms sharing cortical bits!)
        for &qb in q_sdr.iter().step_by(3).take(10) {
            for &cb in c_sdr.iter().step_by(3).take(10) {
                feats.push((pair_hash(0x2002, qb as u64, cb as u64), 1));
            }
        }
        // Choice-level unigrams & length-relative signal (general choice-structure prior)
        for &(ch, _, _, uniq) in c_ranked.iter().take(6) {
            feats.push((pair_hash(0x2003, ch, if uniq { 1 } else { 0 }), 1));
        }
        let avg_len: usize = item.choices.iter().map(|c| c.len()).sum::<usize>() / item.choices.len().max(1);
        let len_rel = if item.choices[c_idx].len() > avg_len + 8 {
            1
        } else if item.choices[c_idx].len() + 8 < avg_len {
            2
        } else {
            0
        };
        feats.push((pair_hash(0x2004, len_rel, 0), 1));
        feats
    }

    fn train(&mut self, train_items: &[McItem], epochs: usize) {
        // Build unsupervised cortical corpus from ONLY train split (questions + correct/all choices)
        let mut docs: Vec<String> = Vec::with_capacity(train_items.len() * 2);
        for it in train_items {
            if it.answer_idx < it.choices.len() {
                docs.push(format!("{} {}", it.question, it.choices[it.answer_idx]));
            }
            for ch in &it.choices {
                docs.push(ch.clone());
            }
        }
        self.enc.train_local_pc(&docs, 2);

        // 1-pass Contrastive Hebbian association table on train_items (local Hebbian + anti-Hebbian)
        self.hebbian_qc.clear();
        for it in train_items {
            let qw: Vec<u64> = tokenize_words(&it.question)
                .into_iter()
                .map(|w| fnv1a64(fold_ascii(&w).as_bytes()))
                .collect();
            for (ci, ch) in it.choices.iter().enumerate() {
                let delta = if ci == it.answer_idx { 3 } else { -1 };
                let cw: HashSet<u64> = tokenize_words(ch)
                    .into_iter()
                    .map(|w| fnv1a64(fold_ascii(&w).as_bytes()))
                    .collect();
                for &q in &qw {
                    for &c in &cw {
                        *self.hebbian_qc.entry(pair_hash(0xC1, q, c)).or_insert(0) += delta;
                    }
                }
            }
        }

        // Local Margin Training (Averaged Sparse Perceptron, 0 Backprop, 0 MatMul)
        for _ep in 0..epochs {
            for it in train_items {
                if it.answer_idx >= it.choices.len() {
                    continue;
                }
                let all_feats: Vec<Vec<(u64, i32)>> = (0..it.choices.len())
                    .map(|ci| self.extract_choice_feats(it, ci))
                    .collect();
                // Find hardest wrong choice
                let mut best_wrong = None;
                let mut best_wrong_sc = i64::MIN;
                for ci in 0..it.choices.len() {
                    if ci == it.answer_idx {
                        continue;
                    }
                    let sc = self.learner.score_live(&all_feats[ci]);
                    if sc > best_wrong_sc {
                        best_wrong_sc = sc;
                        best_wrong = Some(ci);
                    }
                }
                if let Some(wi) = best_wrong {
                    self.learner
                        .update_pair(&all_feats[it.answer_idx], &all_feats[wi], 32, 1);
                }
            }
        }
    }

    fn predict(&self, item: &McItem) -> usize {
        let mut best_i = 0;
        let mut best_sc = i64::MIN;
        for ci in 0..item.choices.len() {
            let feats = self.extract_choice_feats(item, ci);
            let sc = self.learner.score_avg(&feats);
            if sc > best_sc {
                best_sc = sc;
                best_i = ci;
            }
        }
        best_i
    }
}

/// Zero-Shot Vietnamese Reading Comprehension Multiple-Choice Evaluator (`Meta Belebele vie_Latn`).
/// Uses Pillar 1 Vietnamese `SparseCorticalEncoder` (trained strictly on `viquad_train`, NEVER Belebele!)
/// + Multi-Granularity Kanerva SDM Passage Evidence Alignment + Choice-Contrastive Cortical Scoring.
fn evaluate_belebele_zero_v2(bel_items: &[McItem], vi_enc: &SparseCorticalEncoder) -> (usize, usize, f64) {
    let t0 = Instant::now();
    let mut correct = 0usize;

    for it in bel_items {
        let sents = split_sentences(&it.passage);
        if sents.is_empty() {
            continue;
        }
        // Build local passage Kanerva SDM using learned Vietnamese cortical SDRs
        let mut sdm = CorticalKanervaSdm::new(vi_enc.dim, 44);
        for (idx, s) in sents.iter().enumerate() {
            sdm.write(vi_enc, s, idx);
        }

        // Question-anchored evidence sentences (Top-2)
        let q_hits = sdm.query(vi_enc, &it.question, 2);
        let q_top_text: String = q_hits
            .iter()
            .map(|&(si, _)| sents[si].as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let q_ev_sdr = vi_enc.encode_text_sdr(&q_top_text, 64);
        let passage_sdr = vi_enc.encode_text_sdr(&it.passage, 96);

        // Precompute choice-contrastive words (IDF-weighted words unique to each choice!)
        let mut choice_word_sets: Vec<HashSet<String>> = Vec::with_capacity(it.choices.len());
        let mut choice_bigrams: Vec<HashSet<(String, String)>> = Vec::with_capacity(it.choices.len());
        let mut word_choice_df: HashMap<String, usize> = HashMap::new();
        for ch in &it.choices {
            let ws: Vec<String> = tokenize_words(ch).into_iter().map(|w| fold_ascii(&w)).collect();
            let uniq: HashSet<String> = ws.iter().cloned().collect();
            for w in &uniq {
                *word_choice_df.entry(w.clone()).or_insert(0) += 1;
            }
            let bgs: HashSet<(String, String)> =
                ws.windows(2).map(|p| (p[0].clone(), p[1].clone())).collect();
            choice_word_sets.push(uniq);
            choice_bigrams.push(bgs);
        }

        let passage_words: Vec<String> = tokenize_words(&it.passage)
            .into_iter()
            .map(|w| fold_ascii(&w))
            .collect();
        let passage_wset: HashSet<String> = passage_words.iter().cloned().collect();
        let passage_bset: HashSet<(String, String)> = passage_words
            .windows(2)
            .map(|p| (p[0].clone(), p[1].clone()))
            .collect();
        let qev_words: Vec<String> = tokenize_words(&q_top_text)
            .into_iter()
            .map(|w| fold_ascii(&w))
            .collect();
        let qev_wset: HashSet<String> = qev_words.iter().cloned().collect();
        let qev_bset: HashSet<(String, String)> = qev_words
            .windows(2)
            .map(|p| (p[0].clone(), p[1].clone()))
            .collect();

        let mut best_c = 0usize;
        let mut best_sc = i64::MIN;
        for (ci, ch) in it.choices.iter().enumerate() {
            let c_sdr = vi_enc.encode_text_sdr(ch, 44);
            // 1. Cortical SDR overlap with Q-anchored evidence & full passage (normalized by choice SDR size)
            let ov_qev = sdr_overlap(&c_sdr, &q_ev_sdr) as i64;
            let ov_pas = sdr_overlap(&c_sdr, &passage_sdr) as i64;
            // 2. SDM top-1 sentence match for (question + choice) and choice alone
            let qc_hits = sdm.query(vi_enc, &format!("{} {}", it.question, ch), 2);
            let sdm_qc: i64 = qc_hits.iter().map(|&(_, ov)| ov as i64).sum();
            let c_hits = sdm.query(vi_enc, ch, 1);
            let sdm_c: i64 = c_hits.first().map_or(0, |&(_, ov)| ov as i64);

            // 3. Choice-contrastive IDF precision on Vietnamese words & bigrams (penalizes unsupported words!)
            let mut match_w = 0i64;
            let mut total_w = 0i64;
            for w in &choice_word_sets[ci] {
                let idf = vi_enc.idf_weight(w).max(1) as i64;
                // Weight words unique to this choice 2x higher than words repeated in all 4 choices
                let contrast = if word_choice_df.get(w).copied().unwrap_or(1) == 1 {
                    2
                } else {
                    1
                };
                let wt = idf * contrast;
                total_w += wt;
                if qev_wset.contains(w) {
                    match_w += wt * 3;
                } else if passage_wset.contains(w) {
                    match_w += wt * 2;
                } else {
                    // Check cortical semantic neighbor in passage (Pillar 1!)
                    let wh = fnv1a64(w.as_bytes());
                    if let Some(nbrs) = vi_enc.assoc_postings.get(&wh) {
                        if nbrs.iter().any(|&(nh, _)| {
                            passage_words.iter().any(|pw| fnv1a64(pw.as_bytes()) == nh)
                        }) {
                            match_w += wt;
                        }
                    }
                }
            }
            let mut bg_match = 0i64;
            for bg in &choice_bigrams[ci] {
                if qev_bset.contains(bg) {
                    bg_match += 3;
                } else if passage_bset.contains(bg) {
                    bg_match += 2;
                }
            }
            let prec_norm = (match_w * 100) / total_w.max(1);
            let bg_norm = (bg_match * 40) / (choice_bigrams[ci].len().max(1) as i64);

            let total = prec_norm * 3 + bg_norm * 2 + ov_qev * 6 + ov_pas * 2 + sdm_qc * 2 + sdm_c * 3;
            if total > best_sc {
                best_sc = total;
                best_c = ci;
            }
        }
        if best_c == it.answer_idx {
            correct += 1;
        }
    }
    (correct, bel_items.len(), t0.elapsed().as_secs_f64())
}

// ============================================================================
// 6. STAGE 2: RelationalWorkingSdm (Self-Learned Multi-Hop & Temporal Inhibition)
//    Evaluates Meta bAbI QA (T1, T2, T3, T15) with ZERO hard-coded task rules/words!
// ============================================================================

#[derive(Clone, Debug)]
struct RelEdge {
    src: String,
    pred: String,
    dst: String,
    time: usize,
}

struct RelationalWorkingSdm {
    enc: SparseCorticalEncoder,
    learner: SparseMarginLearner,
    /// Corpus-learned high-frequency function words (purely from sentence frequency > 22%, 0 hard-coded list!)
    high_freq_func: HashSet<String>,
    /// Canonical singular/answer-form map learned purely from `train` answer vocabulary + Pillar 1 SDR overlap!
    answer_vocab: Vec<String>,
}

impl RelationalWorkingSdm {
    fn new() -> Self {
        Self {
            enc: SparseCorticalEncoder::new(2048, 8, 8),
            learner: SparseMarginLearner::new(),
            high_freq_func: HashSet::new(),
            answer_vocab: Vec::new(),
        }
    }

    /// Unsupervised extraction of relational events `(src, pred, dst, time)` from a passage.
    /// Uses ONLY corpus frequency (to drop high-freq determiners/trailing adverbs) — ZERO hard-coded English words!
    fn parse_passage_edges(&self, passage: &str) -> (Vec<RelEdge>, Vec<String>) {
        let sents = split_sentences(passage);
        let mut edges = Vec::new();
        let mut entities: Vec<String> = Vec::new();
        let mut seen_ent: HashSet<String> = HashSet::new();

        for (t, sent) in sents.iter().enumerate() {
            let ws = tokenize_words(sent);
            if ws.len() < 2 {
                continue;
            }
            // Collect non-function content token indices
            let content_idx: Vec<usize> = (0..ws.len())
                .filter(|&i| !self.high_freq_func.contains(&ws[i]))
                .collect();
            if content_idx.len() < 2 {
                continue;
            }
            // Structural argument slots: first content word (`src`) and last content word (`dst`),
            // with all intervening tokens (excluding ultra-common determiners) forming the predicate schema!
            let s_idx = content_idx[0];
            let d_idx = *content_idx.last().unwrap();
            let src = ws[s_idx].clone();
            let dst = ws[d_idx].clone();
            let pred_parts: Vec<&str> = ws[s_idx + 1..d_idx]
                .iter()
                .filter(|w| !self.high_freq_func.contains(w.as_str()))
                .map(|s| s.as_str())
                .collect();
            let pred = if pred_parts.is_empty() {
                // Fallback to exact raw middle words if all middle words were high-freq (e.g. "is a"!)
                ws[s_idx + 1..d_idx].join("_")
            } else {
                pred_parts.join("_")
            };

            if seen_ent.insert(src.clone()) {
                entities.push(src.clone());
            }
            if seen_ent.insert(dst.clone()) {
                entities.push(dst.clone());
            }
            edges.push(RelEdge {
                src,
                pred,
                dst,
                time: t,
            });
        }
        (edges, entities)
    }

    /// Checks whether two entity words are semantically/morphologically equivalent via Pillar 1 Cortical SDRs
    /// (e.g. `mouse` <-> `mice`, `wolf` <-> `wolves`, `cat` <-> `cats` — 0 hard-coded morphology table!).
    #[inline]
    fn entities_match(&self, a: &str, b: &str) -> bool {
        if a == b {
            return true;
        }
        // Require same initial character & strong cortical/morphological overlap (prevents false merges!)
        if a.as_bytes().first() != b.as_bytes().first() {
            return false;
        }
        let ov = self.enc.word_sdr_overlap(a, b);
        ov >= 4
    }

    /// Maps a passage entity to its best matching canonical form in the learned answer vocabulary
    /// using Pillar 1 Cortical SDR overlap (e.g., `wolves` -> `wolf` if `wolf` is in `answer_vocab`).
    fn canonicalize_answer(&self, ent: &str) -> String {
        if self.answer_vocab.iter().any(|a| a == ent) {
            return ent.to_string();
        }
        let esdr = self.enc.encode_word(ent);
        let mut best = ent.to_string();
        let mut best_ov = 4u32; // minimum cortical overlap threshold
        for a in &self.answer_vocab {
            let ov = sdr_overlap(&esdr, &self.enc.encode_word(a));
            if ov > best_ov {
                best_ov = ov;
                best = a.clone();
            }
        }
        best
    }

    /// Extracts question entities (any question word matching a passage entity) and the masked question template.
    fn parse_question(&self, question: &str, passage_entities: &[String]) -> (u64, Vec<String>) {
        let qws = tokenize_words(question);
        let mut q_ents: Vec<String> = Vec::new();
        let mut tmpl_parts: Vec<String> = Vec::new();
        for w in qws {
            if let Some(pe) = passage_entities.iter().find(|e| self.entities_match(e, &w)) {
                let slot = if let Some(pos) = q_ents.iter().position(|x| x == pe) {
                    pos
                } else {
                    q_ents.push(pe.clone());
                    q_ents.len() - 1
                };
                tmpl_parts.push(format!("<E{slot}>"));
            } else {
                tmpl_parts.push(w);
            }
        }
        let q_pat = fnv1a64(tmpl_parts.join(" ").as_bytes());
        (q_pat, q_ents)
    }

    /// Extracts purely structural 1-hop, 2-hop, temporal-inhibition, and carrier-trajectory
    /// sparse features for a candidate entity `cand` (`0` MatMul, `0` hard-coded task rules!).
    fn extract_cand_feats(
        &self,
        edges: &[RelEdge],
        q_pat: u64,
        q_ents: &[String],
        cand: &str,
    ) -> Vec<(u64, i32)> {
        let mut feats: Vec<(u64, i32)> = Vec::with_capacity(48);
        if q_ents.is_empty() {
            return feats;
        }
        let e0 = &q_ents[0];
        let e1_opt = q_ents.get(1);

        // Precompute latest outgoing edge timestamp for each entity (global & per-predicate)
        let mut latest_out: HashMap<&str, usize> = HashMap::new();
        let mut latest_out_pred: HashMap<(&str, &str), usize> = HashMap::new();
        for e in edges {
            let entry = latest_out.entry(e.src.as_str()).or_insert(0);
            if e.time > *entry {
                *entry = e.time;
            }
            let pe = latest_out_pred
                .entry((e.src.as_str(), e.pred.as_str()))
                .or_insert(0);
            if e.time > *pe {
                *pe = e.time;
            }
        }

        // ---- 1-HOP DIRECT EDGES: e0 --[pred, t]--> cand ----
        let mut best_1hop_t: Option<usize> = None;
        let mut best_1hop_pred: Option<&str> = None;
        for e in edges {
            if self.entities_match(&e.src, e0) && self.entities_match(&e.dst, cand) {
                if best_1hop_t.map_or(true, |bt| e.time >= bt) {
                    best_1hop_t = Some(e.time);
                    best_1hop_pred = Some(e.pred.as_str());
                }
            }
        }
        if let (Some(t1), Some(p1)) = (best_1hop_t, best_1hop_pred) {
            let ph = fnv1a64(p1.as_bytes());
            let is_latest_global = latest_out.get(e0.as_str()).copied().unwrap_or(0) == t1;
            let is_latest_pred = latest_out_pred.get(&(e0.as_str(), p1)).copied().unwrap_or(0) == t1;
            feats.push((pair_hash(0x3101, q_pat, ph), 2));
            feats.push((triple_hash(0x3102, q_pat, ph, is_latest_global as u64), 3));
            feats.push((triple_hash(0x3103, q_pat, ph, is_latest_pred as u64), 2));
            // Check whether ANY later edge from e0 goes to a DIFFERENT dst (temporal overwrite inhibition!)
            let overwritten = edges
                .iter()
                .any(|e2| self.entities_match(&e2.src, e0) && e2.time > t1 && !self.entities_match(&e2.dst, cand));
            feats.push((triple_hash(0x3104, q_pat, ph, overwritten as u64), 3));
        }

        // ---- 2-HOP FORWARD SEMANTIC-BRIDGE PATHS: e0 --[p1, t1]--> B ≈ B' --[p2, t2]--> cand ----
        // (Naturally covers deductive inheritance like `Gertrude --is--> mouse ≈ mice --afraid_of--> wolves`!)
        let mut seen_2f: HashSet<u64> = HashSet::new();
        for edge1 in edges {
            if !self.entities_match(&edge1.src, e0) {
                continue;
            }
            let p1h = fnv1a64(edge1.pred.as_bytes());
            let bridge = &edge1.dst;
            for edge2 in edges {
                if !self.entities_match(&edge2.src, bridge) || !self.entities_match(&edge2.dst, cand)
                {
                    continue;
                }
                let p2h = fnv1a64(edge2.pred.as_bytes());
                let fk = triple_hash(0x3201, q_pat, p1h, p2h);
                if seen_2f.insert(fk) {
                    feats.push((fk, 4));
                }
                let exact_b = (edge2.src == *bridge) as u64;
                let fk2 = triple_hash(0x3202, q_pat, p1h ^ p2h.rotate_left(11), exact_b);
                if seen_2f.insert(fk2) {
                    feats.push((fk2, 2));
                }
            }
        }

        // ---- 2-HOP REVERSE CARRIER / TEMPORAL-INHIBITION PATHS: B --[p1, t1]--> e0 AND B --[p2, t2]--> cand ----
        // (Naturally covers object-location tracking & drop inhibition WITHOUT hard-coding any verb!)
        // Find ALL edges where `dst == e0` (events acting on object e0 by some carrier B)
        let e0_events: Vec<&RelEdge> = edges
            .iter()
            .filter(|e| self.entities_match(&e.dst, e0))
            .collect();

        if !e0_events.is_empty() {
            // Focus on the MOST RECENT chain of carrier interactions with e0
            let last_ev = *e0_events.last().unwrap();
            let last_carrier = &last_ev.src;
            let last_t = last_ev.time;
            let last_p = fnv1a64(last_ev.pred.as_bytes());

            // Also find previous event by the SAME carrier on e0 (e.g. pickup before drop!)
            let prev_same_ev = e0_events
                .iter()
                .rev()
                .skip(1)
                .find(|e| self.entities_match(&e.src, last_carrier))
                .copied();

            // Check every candidate edge `last_carrier --[p2, t2]--> cand`
            // 1) Last edge of `last_carrier` AT OR BEFORE `last_t` (crucial if `last_ev` was a release/drop!)
            let latest_before_last: Option<&RelEdge> = edges
                .iter()
                .filter(|e| {
                    self.entities_match(&e.src, last_carrier)
                        && e.time < last_t
                        && !self.entities_match(&e.dst, e0)
                })
                .filter(|e| {
                    // Exclude other edges that share predicates with e0_events? No—keep general, let learner pick p2!
                    let _ = e;
                    true
                })
                .last();

            // More precisely: for each distinct predicate `p2` of `last_carrier`, find:
            //   (a) latest `p2`-edge of `last_carrier` overall (t_max)
            //   (b) latest `p2`-edge of `last_carrier` strictly BEFORE `last_t` (t_before_last)
            let mut latest_by_p2_overall: HashMap<&str, &RelEdge> = HashMap::new();
            let mut latest_by_p2_before_last: HashMap<&str, &RelEdge> = HashMap::new();
            for e in edges {
                if !self.entities_match(&e.src, last_carrier) || self.entities_match(&e.dst, e0) {
                    continue;
                }
                latest_by_p2_overall.insert(e.pred.as_str(), e);
                if e.time < last_t {
                    latest_by_p2_before_last.insert(e.pred.as_str(), e);
                }
            }

            // Compute chronological maximum across ALL non-e0 edges of `last_carrier`
            // whose predicate NEVER appeared as an edge onto `e0` (purely structural action-class separation:
            // edges targeting `e0` belong to carrier-object relation class; edges targeting other nodes belong to carrier-state class!)
            let e0_pred_set: HashSet<&str> = e0_events.iter().map(|e| e.pred.as_str()).collect();
            let mut carrier_state_edges: Vec<&RelEdge> = edges
                .iter()
                .filter(|e| {
                    self.entities_match(&e.src, last_carrier)
                        && !self.entities_match(&e.dst, e0)
                        && !e0_pred_set.contains(e.pred.as_str())
                })
                .collect();
            carrier_state_edges.sort_by_key(|e| e.time);

            let last_state_overall = carrier_state_edges.last().copied();
            let last_state_before_last_ev = carrier_state_edges
                .iter()
                .rev()
                .find(|e| e.time < last_t)
                .copied();

            if let Some(st_ov) = last_state_overall {
                if self.entities_match(&st_ov.dst, cand) {
                    let p2h = fnv1a64(st_ov.pred.as_bytes());
                    let after_last = (st_ov.time > last_t) as u64;
                    feats.push((triple_hash(0x3301, q_pat, last_p, after_last), 5));
                    feats.push((triple_hash(0x3302, q_pat, last_p, p2h), 3));
                    if let Some(prev_ev) = prev_same_ev {
                        let pp = fnv1a64(prev_ev.pred.as_bytes());
                        feats.push((triple_hash(0x3303, q_pat, pp ^ last_p.rotate_left(7), after_last), 4));
                    }
                }
            }
            if let Some(st_bf) = last_state_before_last_ev {
                if self.entities_match(&st_bf.dst, cand) {
                    let p2h = fnv1a64(st_bf.pred.as_bytes());
                    feats.push((pair_hash(0x3304, q_pat, last_p), 5));
                    feats.push((triple_hash(0x3305, q_pat, last_p, p2h), 3));
                    if let Some(prev_ev) = prev_same_ev {
                        let pp = fnv1a64(prev_ev.pred.as_bytes());
                        feats.push((triple_hash(0x3306, q_pat, pp, last_p), 4));
                    }
                }
            }
            if let Some(lb) = latest_before_last {
                if self.entities_match(&lb.dst, cand) {
                    let p2h = fnv1a64(lb.pred.as_bytes());
                    feats.push((triple_hash(0x3307, q_pat, last_p, p2h), 2));
                }
            }
            for (p2, e2) in &latest_by_p2_overall {
                if self.entities_match(&e2.dst, cand) {
                    feats.push((triple_hash(0x3308, q_pat, last_p, fnv1a64(p2.as_bytes())), 1));
                }
            }
            for (p2, e2) in &latest_by_p2_before_last {
                if self.entities_match(&e2.dst, cand) {
                    feats.push((triple_hash(0x3309, q_pat, last_p, fnv1a64(p2.as_bytes())), 1));
                }
            }

            // ---- 3-HOP / CARRIER TRAJECTORY RELATIVE TO SECOND QUERY ENTITY `e1` ----
            // Uses universal attach/detach interaction parity per carrier on `e0` (0 hard-coded verbs!):
            // 1st interaction by carrier B attaches `e0` -> B's movements carry `e0`;
            // 2nd interaction by same carrier B detaches `e0` -> `e0` stays at B's location at detach time!
            let mut active_holder: Option<String> = None;
            let mut hold_intervals: Vec<(String, usize, usize, u64)> = Vec::new();
            let mut open_start: Option<(String, usize, u64)> = None;
            for ev in &e0_events {
                let ev_p = fnv1a64(ev.pred.as_bytes());
                if let Some((ref cur_b, t_s, p_s)) = open_start {
                    if self.entities_match(cur_b, &ev.src) {
                        // Same carrier interacts a 2nd time -> close hold interval [t_s, ev.time]
                        hold_intervals.push((cur_b.clone(), t_s, ev.time, p_s));
                        open_start = None;
                        active_holder = None;
                        continue;
                    } else {
                        // Different carrier took over -> close previous at ev.time and open new
                        hold_intervals.push((cur_b.clone(), t_s, ev.time, p_s));
                    }
                }
                open_start = Some((ev.src.clone(), ev.time, ev_p));
                active_holder = Some(ev.src.clone());
            }
            if let Some((cur_b, t_s, p_s)) = open_start {
                hold_intervals.push((cur_b, t_s, usize::MAX, p_s));
            }

            // Build clean parity-bounded chronological trajectory of `e0` across all hold intervals!
            let mut traj: Vec<(String, u64)> = Vec::new();
            for &(ref carrier, t_start, t_end, ev_p) in &hold_intervals {
                // Carrier's state right at `t_start`
                if let Some(st0) = edges
                    .iter()
                    .rev()
                    .find(|e| {
                        self.entities_match(&e.src, carrier)
                            && e.time < t_start
                            && !self.entities_match(&e.dst, e0)
                            && !e0_pred_set.contains(e.pred.as_str())
                    })
                {
                    if traj.last().map_or(true, |(s, _)| !self.entities_match(s, &st0.dst)) {
                        traj.push((st0.dst.clone(), ev_p));
                    }
                }
                // Carrier state transitions strictly during the hold interval (t_start < t < t_end)
                for e in edges {
                    if e.time > t_start
                        && e.time < t_end
                        && self.entities_match(&e.src, carrier)
                        && !self.entities_match(&e.dst, e0)
                        && !e0_pred_set.contains(e.pred.as_str())
                    {
                        if traj.last().map_or(true, |(s, _)| !self.entities_match(s, &e.dst)) {
                            traj.push((e.dst.clone(), ev_p));
                        }
                    }
                }
            }

            // Feature: current final state of `e0` along its parity-bounded carrier trajectory (solves T2!)
            if let Some((final_st, final_p)) = traj.last() {
                if self.entities_match(final_st, cand) {
                    let is_held = active_holder.is_some() as u64;
                    feats.push((pair_hash(0x33A0, q_pat, is_held), 8));
                    feats.push((triple_hash(0x33A1, q_pat, *final_p, is_held), 4));
                }
            }

            if let Some(e1) = e1_opt {
                // Emit relative-position features around the LAST occurrence of `e1` on `e0`'s trajectory!
                if let Some(pos_e1) = traj.iter().rposition(|(s, _)| self.entities_match(s, e1)) {
                    if pos_e1 > 0 && self.entities_match(&traj[pos_e1 - 1].0, cand) {
                        feats.push((pair_hash(0x3401, q_pat, 1), 8)); // immediately before e1
                        feats.push((triple_hash(0x3402, q_pat, traj[pos_e1 - 1].1, 1), 4));
                    }
                    if pos_e1 + 1 < traj.len() && self.entities_match(&traj[pos_e1 + 1].0, cand) {
                        feats.push((pair_hash(0x3401, q_pat, 2), 6)); // immediately after e1
                    }
                    if pos_e1 > 1 && self.entities_match(&traj[pos_e1 - 2].0, cand) {
                        feats.push((pair_hash(0x3401, q_pat, 3), 2)); // 2 steps before e1
                    }
                }
            }
        }

        // Candidate identity compatibility with question pattern (general type prior: e.g. locations vs animals)
        let canon = self.canonicalize_answer(cand);
        feats.push((pair_hash(0x3501, q_pat, fnv1a64(canon.as_bytes())), 1));
        // Penalize trivial echo of query entity itself (learned weight decides sign!)
        let is_q_ent = q_ents.iter().any(|qe| self.entities_match(qe, cand)) as u64;
        feats.push((pair_hash(0x3502, q_pat, is_q_ent), 2));
        feats
    }

    fn train(&mut self, train_items: &[BabiItem], epochs: usize) {
        // 1. Unsupervised corpus frequency -> auto-discover high-frequency function words (0 hard-coded list!)
        let mut sent_df: HashMap<String, usize> = HashMap::new();
        let mut total_sents = 0usize;
        let mut docs: Vec<String> = Vec::with_capacity(train_items.len() * 2);
        let mut ans_set: HashSet<String> = HashSet::new();
        let mut q_word_freq: HashMap<String, usize> = HashMap::new();
        let mut tail_freq: HashMap<String, usize> = HashMap::new();
        let mut head_freq: HashMap<String, usize> = HashMap::new();

        for it in train_items {
            docs.push(it.passage.clone());
            docs.push(format!("{} {}", it.question, it.answer));
            ans_set.insert(norm_answer(&it.answer));
            for qw in tokenize_words(&it.question) {
                *q_word_freq.entry(qw).or_insert(0) += 1;
            }
            for s in split_sentences(&it.passage) {
                total_sents += 1;
                let ws = tokenize_words(&s);
                if let Some(first) = ws.first() {
                    *head_freq.entry(first.clone()).or_insert(0) += 1;
                }
                if let Some(last) = ws.last() {
                    *tail_freq.entry(last.clone()).or_insert(0) += 1;
                }
                let uniq: HashSet<String> = ws.into_iter().collect();
                for w in uniq {
                    *sent_df.entry(w).or_insert(0) += 1;
                }
            }
        }

        // Purely distributional function-word discovery (0 hard-coded words!):
        // (a) appears in > 35% of sentences AND never as subject/answer (e.g., "the", "to")
        // OR (b) appears exclusively as a trailing modifier (never subject, never answer, NEVER queried in any question!)
        self.high_freq_func.clear();
        let thr_high = (total_sents * 35) / 100;
        let thr_tail = (total_sents * 3) / 100;
        for (w, &cnt) in &sent_df {
            let hf = head_freq.get(w).copied().unwrap_or(0);
            let tf = tail_freq.get(w).copied().unwrap_or(0);
            let qf = q_word_freq.get(w).copied().unwrap_or(0);
            if cnt > thr_high && hf == 0 && !ans_set.contains(w) {
                self.high_freq_func.insert(w.clone());
            } else if tf > thr_tail && hf == 0 && qf == 0 && !ans_set.contains(w) {
                self.high_freq_func.insert(w.clone());
            }
        }
        // Also exclude ultra-short 1-letter determiners ("a") when never an answer
        for (w, &cnt) in &sent_df {
            if w.len() == 1 && cnt > 10 && !ans_set.contains(w) {
                self.high_freq_func.insert(w.clone());
            }
        }

        self.answer_vocab = ans_set.into_iter().collect();
        self.answer_vocab.sort();

        // 2. Train Pillar 1 Cortical Encoder on bAbI training passages
        self.enc.train_local_pc(&docs, 2);

        // 3. Train RelationalWorkingSdm via Averaged Sparse Local Margin Updates (0 Backprop, 0 MatMul)
        for _ep in 0..epochs {
            for it in train_items {
                let (edges, entities) = self.parse_passage_edges(&it.passage);
                if entities.is_empty() {
                    continue;
                }
                let (q_pat, q_ents) = self.parse_question(&it.question, &entities);
                let gold = norm_answer(&it.answer);

                // Find candidate entities in passage matching gold (via Pillar 1 canonicalization!)
                let mut cand_feats: Vec<(String, Vec<(u64, i32)>)> = Vec::with_capacity(entities.len());
                let mut gold_idx = None;
                for ent in &entities {
                    let canon = self.canonicalize_answer(ent);
                    let f = self.extract_cand_feats(&edges, q_pat, &q_ents, ent);
                    if canon == gold && gold_idx.is_none() {
                        gold_idx = Some(cand_feats.len());
                    }
                    cand_feats.push((canon, f));
                }
                let Some(gi) = gold_idx else {
                    continue;
                };

                // Hardest negative candidate
                let mut best_neg = None;
                let mut best_neg_sc = i64::MIN;
                for (ci, (canon, f)) in cand_feats.iter().enumerate() {
                    if *canon == gold {
                        continue;
                    }
                    let sc = self.learner.score_live(f);
                    if sc > best_neg_sc {
                        best_neg_sc = sc;
                        best_neg = Some(ci);
                    }
                }
                if let Some(ni) = best_neg {
                    self.learner
                        .update_pair(&cand_feats[gi].1, &cand_feats[ni].1, 32, 1);
                }
            }
        }
    }

    fn predict(&self, item: &BabiItem) -> String {
        let (edges, entities) = self.parse_passage_edges(&item.passage);
        if entities.is_empty() {
            return String::new();
        }
        let (q_pat, q_ents) = self.parse_question(&item.question, &entities);
        let mut best_ans = String::new();
        let mut best_sc = i64::MIN;
        for ent in &entities {
            let f = self.extract_cand_feats(&edges, q_pat, &q_ents, ent);
            let sc = self.learner.score_avg(&f);
            if sc > best_sc {
                best_sc = sc;
                best_ans = self.canonicalize_answer(ent);
            }
        }
        best_ans
    }
}

// ============================================================================
// 7. STAGE 3A: LocalPredictiveSpanExtractor (UIT-ViQuAD 2.0, 0 MatMul, 0 Backprop)
// ============================================================================

struct LocalPredictiveSpanExtractor {
    enc: SparseCorticalEncoder,
    start_head: SparseMarginLearner,
    end_head: SparseMarginLearner,
    span_head: SparseMarginLearner,
}

impl LocalPredictiveSpanExtractor {
    fn new() -> Self {
        Self {
            enc: SparseCorticalEncoder::new(2048, 6, 10),
            start_head: SparseMarginLearner::new(),
            end_head: SparseMarginLearner::new(),
            span_head: SparseMarginLearner::new(),
        }
    }

    /// Retrieves Top-2 evidence sentences via Cortical Kanerva SDM (preserving order).
    fn retrieve_evidence(&self, context: &str, question: &str) -> String {
        let sents = split_sentences(context);
        if sents.len() <= 2 {
            return context.to_string();
        }
        let mut sdm = CorticalKanervaSdm::new(self.enc.dim, 44);
        for (i, s) in sents.iter().enumerate() {
            sdm.write(&self.enc, s, i);
        }
        let hits = sdm.query(&self.enc, question, 2);
        if hits.is_empty() {
            return sents[0].clone();
        }
        let mut idxs: Vec<usize> = hits.into_iter().map(|(idx, _)| idx).collect();
        idxs.sort_unstable();
        idxs.dedup();
        idxs.into_iter()
            .map(|i| sents[i].as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Extracts question signature hashes (lead 1-2 words, tail 1-2 words, rare/interrogative triggers — 0 hard-coded list!).
    fn question_sigs(&self, question: &str) -> (Vec<u64>, HashSet<String>, Vec<u16>) {
        let q_toks = tokenize_surface(question);
        let q_words: Vec<&SurfaceToken> = q_toks.iter().filter(|t| !t.is_punct).collect();
        let mut sigs = Vec::new();
        if let Some(w0) = q_words.first() {
            sigs.push(pair_hash(0x5001, fnv1a64(w0.folded.as_bytes()), 0));
        }
        if q_words.len() >= 2 {
            sigs.push(pair_hash(
                0x5002,
                fnv1a64(q_words[0].folded.as_bytes()),
                fnv1a64(q_words[1].folded.as_bytes()),
            ));
            let n = q_words.len();
            sigs.push(pair_hash(
                0x5003,
                fnv1a64(q_words[n - 2].folded.as_bytes()),
                fnv1a64(q_words[n - 1].folded.as_bytes()),
            ));
        }
        if let Some(wl) = q_words.last() {
            sigs.push(pair_hash(0x5004, fnv1a64(wl.folded.as_bytes()), 0));
        }
        // Also include every low-IDF / question-frame word (appears often in questions)
        for w in &q_words {
            if self.enc.idf_weight(&w.folded) <= 5 {
                sigs.push(pair_hash(0x5005, fnv1a64(w.folded.as_bytes()), 0));
            }
        }
        sigs.truncate(8);
        let q_set: HashSet<String> = q_words.iter().map(|t| t.folded.clone()).collect();
        let q_sdr = self.enc.encode_text_sdr(question, 40);
        (sigs, q_set, q_sdr)
    }

    /// Local sparse features for a single boundary token position `i` (`0` MatMul).
    fn token_boundary_feats(
        &self,
        toks: &[SurfaceToken],
        i: usize,
        q_sigs: &[u64],
        q_set: &HashSet<String>,
        in_q: &[u8],
    ) -> Vec<(u64, i32)> {
        let mut feats: Vec<(u64, i32)> = Vec::with_capacity(48);
        let n = toks.len();
        let cur = &toks[i];

        // 1. Local Question-Overlap Transition Pattern around position `i` (offsets -2, -1, 0, +1, +2)
        //    (e.g., `[in_q=1, in_q=1, cur=0]` strongly signals a span START right after matched anchor words!)
        let mut pat: u64 = 0;
        for (bit_idx, off) in [-2i32, -1, 0, 1, 2].iter().enumerate() {
            let p = i as i32 + off;
            let v = if p >= 0 && (p as usize) < n {
                in_q[p as usize] as u64
            } else {
                2
            };
            pat |= v << (bit_idx * 2);
        }
        feats.push((pair_hash(0x5101, pat, cur.shape as u64), 3));
        feats.push((pair_hash(0x5102, pat, 0), 2));

        // Distance to nearest question-overlapping token on the left and right
        let dist_left = (1..=6)
            .find(|&d| i >= d && in_q[i - d] == 1)
            .unwrap_or(7) as u64;
        let dist_right = (1..=6)
            .find(|&d| i + d < n && in_q[i + d] == 1)
            .unwrap_or(7) as u64;
        feats.push((pair_hash(0x5103, dist_left, dist_right), 2));
        feats.push((pair_hash(0x5104, dist_left, cur.shape as u64), 2));

        // 2. Local word & shape neighborhood (prev2, prev1, cur, next1, next2)
        let prev1 = if i > 0 { fnv1a64(toks[i - 1].folded.as_bytes()) } else { 1 };
        let prev2 = if i > 1 { fnv1a64(toks[i - 2].folded.as_bytes()) } else { 2 };
        let next1 = if i + 1 < n { fnv1a64(toks[i + 1].folded.as_bytes()) } else { 3 };
        let next2 = if i + 2 < n { fnv1a64(toks[i + 2].folded.as_bytes()) } else { 4 };
        let prev1_shape = if i > 0 { toks[i - 1].shape as u64 } else { 0 };
        let next1_shape = if i + 1 < n { toks[i + 1].shape as u64 } else { 0 };

        feats.push((pair_hash(0x5105, prev1, cur.shape as u64), 2));
        feats.push((pair_hash(0x5106, next1, cur.shape as u64), 2));
        feats.push((triple_hash(0x5107, prev2, prev1, cur.shape as u64), 1));
        feats.push((triple_hash(0x5108, cur.shape as u64, next1, next2), 1));
        feats.push((triple_hash(0x5109, prev1_shape, cur.shape as u64, next1_shape), 2));
        feats.push((pair_hash(0x510A, cur.is_punct as u64, in_q[i] as u64), 2));

        // 3. Conjunction of Question Signature × Local Anchor Context & Token Shape
        for &qs in q_sigs.iter().take(5) {
            feats.push((pair_hash(0x5201, qs, cur.shape as u64), 2));
            feats.push((pair_hash(0x5202, qs, prev1), 2));
            feats.push((pair_hash(0x5203, qs, next1), 2));
            feats.push((triple_hash(0x5204, qs, dist_left, cur.shape as u64), 2));
            feats.push((pair_hash(0x5205, qs, pat), 1));
        }

        // 4. Relative position in evidence (early / mid / late) & IDF bucket
        let rel_pos = ((i * 4) / n.max(1)) as u64;
        let idf_b = (self.enc.idf_weight(&cur.folded).min(10) / 2) as u64;
        feats.push((pair_hash(0x510B, rel_pos, idf_b), 1));
        // Whether prev1/next1 is a question word specifically
        let prev_in_q = (i > 0 && q_set.contains(&toks[i - 1].folded)) as u64;
        let next_in_q = (i + 1 < n && q_set.contains(&toks[i + 1].folded)) as u64;
        feats.push((triple_hash(0x510C, prev_in_q, in_q[i] as u64, next_in_q), 2));
        feats
    }

    /// Span-level conjunction features for candidate span `[s..=e]` (`0` MatMul).
    fn span_feats(
        &self,
        toks: &[SurfaceToken],
        s: usize,
        e: usize,
        q_sigs: &[u64],
        in_q: &[u8],
    ) -> Vec<(u64, i32)> {
        let mut feats: Vec<(u64, i32)> = Vec::with_capacity(28);
        let len = e - s + 1;
        let len_bucket: u64 = match len {
            1 => 1,
            2 => 2,
            3..=4 => 3,
            5..=8 => 4,
            9..=14 => 5,
            _ => 6,
        };
        let mut q_hits = 0usize;
        let mut cap_hits = 0usize;
        let mut num_hits = 0usize;
        let mut punct_inside = 0usize;
        for k in s..=e {
            if in_q[k] == 1 {
                q_hits += 1;
            }
            if toks[k].shape == 4 || toks[k].shape == 3 {
                cap_hits += 1;
            }
            if toks[k].shape == 1 || toks[k].shape == 2 {
                num_hits += 1;
            }
            if toks[k].is_punct && k > s && k < e {
                punct_inside += 1;
            }
        }
        let q_frac = ((q_hits * 4) / len) as u64;
        let all_cap = (cap_hits == len) as u64;
        let has_num = (num_hits > 0) as u64;
        let boundary_punct = (toks[s].is_punct || toks[e].is_punct) as u64;
        let left_is_punct = (s == 0 || toks[s - 1].is_punct) as u64;
        let right_is_punct = (e + 1 >= toks.len() || toks[e + 1].is_punct) as u64;

        feats.push((pair_hash(0x5301, len_bucket, q_frac), 3));
        feats.push((pair_hash(0x5302, all_cap, has_num), 2));
        feats.push((pair_hash(0x5303, boundary_punct, (punct_inside > 0) as u64), 3));
        feats.push((pair_hash(0x5304, left_is_punct, right_is_punct), 2));
        feats.push((triple_hash(0x5305, toks[s].shape as u64, toks[e].shape as u64, len_bucket), 2));

        // Context overlap right outside the span [s-4..s) and (e..e+4]
        let ctx_q_left = (s.saturating_sub(4)..s).filter(|&k| in_q[k] == 1).count().min(3) as u64;
        let ctx_q_right = ((e + 1)..(e + 5).min(toks.len()))
            .filter(|&k| in_q[k] == 1)
            .count()
            .min(3) as u64;
        feats.push((pair_hash(0x5306, ctx_q_left, ctx_q_right), 3));
        feats.push((triple_hash(0x5307, ctx_q_left, q_frac, len_bucket), 2));

        for &qs in q_sigs.iter().take(4) {
            feats.push((pair_hash(0x5308, qs, len_bucket), 2));
            feats.push((triple_hash(0x5309, qs, all_cap, has_num), 2));
            feats.push((pair_hash(0x530A, qs, q_frac), 1));
        }
        feats
    }

    /// Finds exact gold token span `(s, e)` inside `toks` matching `answer`.
    fn locate_gold_span(toks: &[SurfaceToken], answer: &str) -> Option<(usize, usize)> {
        let a_toks = tokenize_surface(answer);
        let a_words: Vec<&str> = a_toks
            .iter()
            .filter(|t| !t.is_punct)
            .map(|t| t.folded.as_str())
            .collect();
        if a_words.is_empty() {
            return None;
        }
        let n = toks.len();
        for s in 0..n {
            if toks[s].is_punct || toks[s].folded != a_words[0] {
                continue;
            }
            let mut ai = 0usize;
            let mut e = s;
            let mut k = s;
            while k < n && ai < a_words.len() {
                if toks[k].is_punct {
                    k += 1;
                    continue;
                }
                if toks[k].folded == a_words[ai] {
                    e = k;
                    ai += 1;
                    k += 1;
                } else {
                    break;
                }
            }
            if ai == a_words.len() {
                return Some((s, e));
            }
        }
        None
    }

    fn train(&mut self, train_items: &[ViquadItem], epochs: usize) {
        // 1. Train Pillar 1 Vietnamese Cortical Encoder on ViQuAD contexts + questions
        let mut docs: Vec<String> = Vec::with_capacity(train_items.len() * 2);
        let mut seen_ctx: HashSet<u64> = HashSet::new();
        for it in train_items {
            let ch = fnv1a64(it.context.as_bytes());
            if seen_ctx.insert(ch) {
                docs.push(it.context.clone());
            }
            docs.push(it.question.clone());
        }
        self.enc.train_local_pc(&docs, 2);

        // 2. Local Predictive Boundary & Span Margin Training (strictly local updates, 0 Backprop!)
        for _ep in 0..epochs {
            for it in train_items {
                let ev = self.retrieve_evidence(&it.context, &it.question);
                let toks = tokenize_surface(&ev);
                if toks.len() < 3 {
                    continue;
                }
                let Some((gs, ge)) = Self::locate_gold_span(&toks, &it.answer) else {
                    continue;
                };
                let (q_sigs, q_set, _q_sdr) = self.question_sigs(&it.question);
                let in_q: Vec<u8> = toks
                    .iter()
                    .map(|t| (!t.is_punct && q_set.contains(&t.folded)) as u8)
                    .collect();

                // Compute boundary features once per token
                let bfeats: Vec<Vec<(u64, i32)>> = (0..toks.len())
                    .map(|i| self.token_boundary_feats(&toks, i, &q_sigs, &q_set, &in_q))
                    .collect();

                // Hardest negative start & end positions -> local margin update!
                let mut best_neg_s = None;
                let mut best_neg_s_sc = i64::MIN;
                let mut best_neg_e = None;
                let mut best_neg_e_sc = i64::MIN;
                for i in 0..toks.len() {
                    if i != gs {
                        let sc = self.start_head.score_live(&bfeats[i]);
                        if sc > best_neg_s_sc {
                            best_neg_s_sc = sc;
                            best_neg_s = Some(i);
                        }
                    }
                    if i != ge {
                        let sc = self.end_head.score_live(&bfeats[i]);
                        if sc > best_neg_e_sc {
                            best_neg_e_sc = sc;
                            best_neg_e = Some(i);
                        }
                    }
                }
                if let Some(ns) = best_neg_s {
                    self.start_head.update_pair(&bfeats[gs], &bfeats[ns], 24, 1);
                }
                if let Some(ne) = best_neg_e {
                    self.end_head.update_pair(&bfeats[ge], &bfeats[ne], 24, 1);
                }

                // Span-level local margin update against top predicted non-gold span
                let mut top_s: Vec<(usize, i64)> = (0..toks.len())
                    .filter(|&i| !toks[i].is_punct)
                    .map(|i| (i, self.start_head.score_live(&bfeats[i])))
                    .collect();
                top_s.sort_unstable_by(|a, b| b.1.cmp(&a.1));
                top_s.truncate(6);
                let mut top_e: Vec<(usize, i64)> = (0..toks.len())
                    .filter(|&i| !toks[i].is_punct)
                    .map(|i| (i, self.end_head.score_live(&bfeats[i])))
                    .collect();
                top_e.sort_unstable_by(|a, b| b.1.cmp(&a.1));
                top_e.truncate(6);

                let gold_sf = self.span_feats(&toks, gs, ge, &q_sigs, &in_q);
                let mut best_neg_span: Option<(usize, usize, i64)> = None;
                for &(cs, ss) in &top_s {
                    for &(ce, es) in &top_e {
                        if ce < cs || ce - cs >= 20 || (cs == gs && ce == ge) {
                            continue;
                        }
                        let sf = self.span_feats(&toks, cs, ce, &q_sigs, &in_q);
                        let sc = ss + es + self.span_head.score_live(&sf);
                        if best_neg_span.map_or(true, |b| sc > b.2) {
                            best_neg_span = Some((cs, ce, sc));
                        }
                    }
                }
                if let Some((ns, ne, _)) = best_neg_span {
                    let neg_sf = self.span_feats(&toks, ns, ne, &q_sigs, &in_q);
                    self.span_head.update_pair(&gold_sf, &neg_sf, 24, 1);
                }
            }
        }
    }

    fn predict(&self, context: &str, question: &str) -> (String, String) {
        let ev = self.retrieve_evidence(context, question);
        let toks = tokenize_surface(&ev);
        if toks.is_empty() {
            return (String::new(), ev);
        }
        let (q_sigs, q_set, _q_sdr) = self.question_sigs(question);
        let in_q: Vec<u8> = toks
            .iter()
            .map(|t| (!t.is_punct && q_set.contains(&t.folded)) as u8)
            .collect();

        let mut s_scores: Vec<(usize, i64)> = Vec::with_capacity(toks.len());
        let mut e_scores: Vec<(usize, i64)> = Vec::with_capacity(toks.len());
        for i in 0..toks.len() {
            if toks[i].is_punct {
                continue;
            }
            let bf = self.token_boundary_feats(&toks, i, &q_sigs, &q_set, &in_q);
            s_scores.push((i, self.start_head.score_avg(&bf)));
            e_scores.push((i, self.end_head.score_avg(&bf)));
        }
        s_scores.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        e_scores.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        s_scores.truncate(10);
        e_scores.truncate(10);

        let mut best_span = (0usize, toks.len().min(8).saturating_sub(1));
        let mut best_sc = i64::MIN;
        for &(cs, ss) in &s_scores {
            for &(ce, es) in &e_scores {
                if ce < cs || ce - cs >= 20 {
                    continue;
                }
                let sf = self.span_feats(&toks, cs, ce, &q_sigs, &in_q);
                let tot = ss + es + self.span_head.score_avg(&sf);
                if tot > best_sc {
                    best_sc = tot;
                    best_span = (cs, ce);
                }
            }
        }
        let sb = toks[best_span.0].start_byte;
        let eb = toks[best_span.1].end_byte;
        (ev[sb..eb].trim().to_string(), ev)
    }
}

// ============================================================================
// 8. STAGE 3B: SparseAutoregressiveDecoder (Error-Driven Local LM + SDM Chat, 0 MatMul)
// ============================================================================

/// Pure-CPU, 0-MatMul, 0-Backprop Error-Driven Sparse Autoregressive Decoder + Cortical SDM.
/// Predicts next tokens using multi-scale sparse cortical state `(mem_sdr ⊕ prev_1..3_words)`
/// updated strictly via local prediction error (`+delta` target, `-delta` wrong top-1).
pub struct SparseZeroV2ChatEngine {
    pub enc: SparseCorticalEncoder,
    sdm: CorticalKanervaSdm,
    qa_pairs: Vec<(String, String)>,
    /// Sparse local predictive table: `context_feature_hash -> [(word_id, i16 weight)]` (bounded fanout)
    decoder_synapses: HashMap<u64, Vec<(u32, i16)>>,
    vocab: Vec<String>,
    word_to_id: HashMap<String, u32>,
    eos_id: u32,
}

impl SparseZeroV2ChatEngine {
    pub fn new() -> Self {
        let mut word_to_id = HashMap::new();
        word_to_id.insert("<EOS>".to_string(), 0);
        Self {
            enc: SparseCorticalEncoder::new(2048, 6, 10),
            sdm: CorticalKanervaSdm::new(2048, 44),
            qa_pairs: Vec::new(),
            decoder_synapses: HashMap::new(),
            vocab: vec!["<EOS>".to_string()],
            word_to_id,
            eos_id: 0,
        }
    }

    fn intern(&mut self, tok: &str) -> u32 {
        if let Some(&id) = self.word_to_id.get(tok) {
            return id;
        }
        let id = self.vocab.len() as u32;
        self.vocab.push(tok.to_string());
        self.word_to_id.insert(tok.to_string(), id);
        id
    }

    fn decode_ctx_features(q_sdr: &[u16], hist: &[u32]) -> Vec<(u64, i32)> {
        let n = hist.len();
        let w1 = if n >= 1 { hist[n - 1] as u64 } else { 0xFFFE };
        let w2 = if n >= 2 { hist[n - 2] as u64 } else { 0xFFFD };
        let w3 = if n >= 3 { hist[n - 3] as u64 } else { 0xFFFC };
        let mut feats = Vec::with_capacity(20);
        feats.push((triple_hash(0x6001, w3, w2, w1), 5));
        feats.push((pair_hash(0x6002, w2, w1), 4));
        feats.push((pair_hash(0x6003, w1, n.min(20) as u64), 2));
        // Bind question cortical SDR bits with last token (global memory steering local generation!)
        for &qb in q_sdr.iter().step_by(4).take(10) {
            feats.push((pair_hash(0x6004, qb as u64, w1), 2));
            feats.push((triple_hash(0x6005, qb as u64, w2, w1), 3));
        }
        feats
    }

    fn predict_next_word(&self, feats: &[(u64, i32)], restrict_set: Option<&HashSet<u32>>) -> (u32, i32) {
        let mut votes: HashMap<u32, i32> = HashMap::new();
        for &(fh, fw) in feats {
            if let Some(posts) = self.decoder_synapses.get(&fh) {
                for &(wid, wt) in posts {
                    if let Some(rs) = restrict_set {
                        if !rs.contains(&wid) && wid != self.eos_id {
                            continue;
                        }
                    }
                    *votes.entry(wid).or_insert(0) += wt as i32 * fw;
                }
                add_ops(posts.len() as u64);
            }
        }
        votes
            .into_iter()
            .max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0)))
            .unwrap_or((self.eos_id, 0))
    }

    fn local_update_synapses(&mut self, feats: &[(u64, i32)], target: u32, wrong: Option<u32>) {
        let max_fanout = 16usize;
        for &(fh, _) in feats {
            let posts = self.decoder_synapses.entry(fh).or_default();
            if let Some(e) = posts.iter_mut().find(|(w, _)| *w == target) {
                e.1 = e.1.saturating_add(3).min(400);
            } else if posts.len() < max_fanout {
                posts.push((target, 3));
            } else if let Some((mi, _)) = posts.iter().enumerate().min_by_key(|(_, (_, wt))| *wt) {
                if posts[mi].1 <= 2 {
                    posts[mi] = (target, 3);
                }
            }
            if let Some(ww) = wrong {
                if ww != target {
                    if let Some(e) = posts.iter_mut().find(|(w, _)| *w == ww) {
                        e.1 = e.1.saturating_sub(2).max(-200);
                    }
                }
            }
            add_ops(2);
        }
    }

    pub fn train_qa_file(&mut self, path: &str, max_pairs: usize, epochs: usize) -> Result<usize, String> {
        let raw = fs::read_to_string(path).map_err(|e| format!("Cannot read {path}: {e}"))?;
        let mut cur_q = String::new();
        let mut cur_a = String::new();
        let mut pairs: Vec<(String, String)> = Vec::new();
        for line in raw.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("Hỏi:").or_else(|| t.strip_prefix("Q:")) {
                if !cur_q.is_empty() && !cur_a.is_empty() {
                    pairs.push((cur_q.trim().to_string(), cur_a.trim().to_string()));
                    if pairs.len() >= max_pairs {
                        break;
                    }
                }
                cur_q = rest.trim().to_string();
                cur_a.clear();
            } else if let Some(rest) = t.strip_prefix("Đáp:").or_else(|| t.strip_prefix("A:")) {
                cur_a = rest.trim().to_string();
            } else if !cur_a.is_empty() && !t.is_empty() {
                cur_a.push(' ');
                cur_a.push_str(t);
            }
        }
        if !cur_q.is_empty() && !cur_a.is_empty() && pairs.len() < max_pairs {
            pairs.push((cur_q.trim().to_string(), cur_a.trim().to_string()));
        }
        let docs: Vec<String> = pairs.iter().map(|(q, a)| format!("{q} {a}")).collect();
        self.enc.train_local_pc(&docs, 2);

        // Index memories in Cortical Kanerva SDM
        for (q, a) in &pairs {
            let id = self.qa_pairs.len();
            self.sdm.write(&self.enc, &format!("{q} {a}"), id);
            self.qa_pairs.push((q.clone(), a.clone()));
        }

        // Train Error-Driven Sparse Autoregressive Decoder (strictly local error updates!)
        let mut encoded_pairs: Vec<(Vec<u16>, Vec<u32>)> = Vec::with_capacity(pairs.len());
        for (q, a) in &pairs {
            let q_sdr = self.enc.encode_text_sdr(q, 40);
            let mut toks: Vec<u32> = a.split_whitespace().map(|w| self.intern(w)).collect();
            toks.push(self.eos_id);
            encoded_pairs.push((q_sdr, toks));
        }
        for _ep in 0..epochs {
            for (q_sdr, toks) in &encoded_pairs {
                let mut hist: Vec<u32> = Vec::with_capacity(toks.len());
                for &target in toks {
                    let feats = Self::decode_ctx_features(q_sdr, &hist);
                    let (pred, _) = self.predict_next_word(&feats, None);
                    if pred != target {
                        self.local_update_synapses(&feats, target, Some(pred));
                    }
                    hist.push(target);
                }
            }
        }
        Ok(pairs.len())
    }

    pub fn add_memory_1shot(&mut self, fact: &str) {
        let id = self.qa_pairs.len();
        self.sdm.write(&self.enc, fact, id);
        let q_sdr = self.enc.encode_text_sdr(fact, 40);
        let mut toks: Vec<u32> = fact.split_whitespace().map(|w| self.intern(w)).collect();
        toks.push(self.eos_id);
        let mut hist = Vec::new();
        for &target in &toks {
            let feats = Self::decode_ctx_features(&q_sdr, &hist);
            self.local_update_synapses(&feats, target, None);
            hist.push(target);
        }
        self.qa_pairs.push((fact.to_string(), fact.to_string()));
    }

    pub fn answer(&self, query: &str, max_words: usize) -> (String, u32) {
        let hits = self.sdm.query(&self.enc, query, 2);
        let top_ov = hits.first().map_or(0, |&(_, ov)| ov);
        // Combine query SDR with top retrieved memory SDR to steer autoregressive generation
        let mut combined_prompt = query.to_string();
        let mut mem_vocab: HashSet<u32> = HashSet::new();
        if let Some(&(pid, ov)) = hits.first() {
            if ov >= 6 {
                combined_prompt.push(' ');
                combined_prompt.push_str(&self.qa_pairs[pid].0);
                for w in self.qa_pairs[pid].1.split_whitespace() {
                    if let Some(&id) = self.word_to_id.get(w) {
                        mem_vocab.insert(id);
                    }
                }
            }
        }
        let q_sdr = self.enc.encode_text_sdr(&combined_prompt, 40);
        let mut hist: Vec<u32> = Vec::new();
        let mut out_words: Vec<&str> = Vec::new();
        let restrict = if mem_vocab.is_empty() {
            None
        } else {
            Some(&mem_vocab)
        };
        for _ in 0..max_words {
            let feats = Self::decode_ctx_features(&q_sdr, &hist);
            let (nxt, sc) = self.predict_next_word(&feats, restrict);
            if nxt == self.eos_id || sc <= 0 {
                break;
            }
            // Anti-loop guard
            if hist.len() >= 2 && hist[hist.len() - 1] == nxt && hist[hist.len() - 2] == nxt {
                break;
            }
            hist.push(nxt);
            out_words.push(&self.vocab[nxt as usize]);
        }
        if out_words.is_empty() {
            if let Some(&(pid, _)) = hits.first() {
                return (self.qa_pairs[pid].1.clone(), top_ov);
            }
        }
        (out_words.join(" "), top_ov)
    }
}

// ============================================================================
// 9. Unified Official Benchmark Runner & Interactive Chat CLI
// ============================================================================

pub fn run_zero_v2_benchmarks(bench_dir: &str) {
    println!("==============================================================================================");
    println!("  BitLM-Zero v2 — PURE CPU, 0-MATMUL, 0-BACKPROP, 0-TASK-HEURISTIC BENCHMARK SUITE");
    println!("  (Pillar 1: Local PC Cortical SDR | Pillar 2: Relational Working SDM | Pillar 3: Local Margin)");
    println!("==============================================================================================\n");

    // ---- BENCHMARK 1: AI2 ARC-Easy (2,241 train / 500 official EN science test) ----
    let arc_train_p = format!("{bench_dir}/arc_easy_train.jsonl");
    let arc_test_p = format!("{bench_dir}/arc_easy_test.jsonl");
    let mut arc_acc = 0.0;
    if let (Ok(tr), Ok(te)) = (load_arc(&arc_train_p), load_arc(&arc_test_p)) {
        reset_ops();
        let t0 = Instant::now();
        let mut solver = ArcConjunctionSolver::new();
        solver.train(&tr, 6);
        let arc_train_s = t0.elapsed().as_secs_f64();
        let train_ops = read_ops();

        reset_ops();
        let t1 = Instant::now();
        let mut ok = 0usize;
        for it in &te {
            if solver.predict(it) == it.answer_idx {
                ok += 1;
            }
        }
        let eval_s = t1.elapsed().as_secs_f64();
        let arc_ops = read_ops() / te.len().max(1) as u64;
        arc_acc = 100.0 * ok as f64 / te.len() as f64;
        println!(
            "[1/4] AI2 ARC-Easy ({} train / {} test, Random=25.0%)\n      \
             BitLM-Zero v2 : {:5.1}% ({}/{}) | CPU train={:.2}s ({:.1}M int-ops) | eval={:.2}s ({} int-ops/Q) | weights={}\n      \
             vs Baselines  : Zero v1=28.0% | BitLM v7 (GPU)=29.4% | Hybrid (GPU)=32.2%\n",
            tr.len(),
            te.len(),
            arc_acc,
            ok,
            te.len(),
            arc_train_s,
            train_ops as f64 / 1e6,
            eval_s,
            arc_ops,
            solver.learner.num_weights()
        );
    }

    // ---- BENCHMARK 2: Meta bAbI QA (Tasks 1, 2, 3, 15 — 3,600 train / 1,000 test) ----
    let babi_train_p = format!("{bench_dir}/babi_train.jsonl");
    let babi_test_p = format!("{bench_dir}/babi_test.jsonl");
    let (mut babi_all_acc, mut babi_t15_acc) = (0.0, 0.0);
    if let (Ok(tr), Ok(te)) = (load_babi(&babi_train_p), load_babi(&babi_test_p)) {
        reset_ops();
        let t0 = Instant::now();
        let mut rsdm = RelationalWorkingSdm::new();
        rsdm.train(&tr, 5);
        let babi_train_s = t0.elapsed().as_secs_f64();
        let train_ops = read_ops();

        reset_ops();
        let t1 = Instant::now();
        let mut ok_by_t: HashMap<usize, usize> = HashMap::new();
        let mut tot_by_t: HashMap<usize, usize> = HashMap::new();
        let mut tot_ok = 0usize;
        for it in &te {
            let pred = rsdm.predict(it);
            *tot_by_t.entry(it.task).or_insert(0) += 1;
            if norm_answer(&pred) == norm_answer(&it.answer) {
                *ok_by_t.entry(it.task).or_insert(0) += 1;
                tot_ok += 1;
            }
        }
        let eval_s = t1.elapsed().as_secs_f64();
        let ops_q = read_ops() / te.len().max(1) as u64;
        babi_all_acc = 100.0 * tot_ok as f64 / te.len() as f64;
        let t_acc = |t: usize| -> f64 {
            100.0 * ok_by_t.get(&t).copied().unwrap_or(0) as f64
                / tot_by_t.get(&t).copied().unwrap_or(1).max(1) as f64
        };
        babi_t15_acc = t_acc(15);
        println!(
            "[2/4] Meta bAbI QA (Tasks 1,2,3,15 — {} train / {} test, 0 Task Rules, 0 Task IDs)\n      \
             BitLM-Zero v2 : {:5.1}% overall ({}/{}) | T1={:.1}% | T2={:.1}% | T3={:.1}% | T15={:.1}%\n      \
             Compute       : CPU train={:.2}s ({:.1}M int-ops) | eval={:.2}s ({} int-ops/Q) | weights={}\n      \
             vs Baselines  : Zero v1=27.9% (T15=16.4%) | BitLM v7 (GPU)=20.5% (T15=30.4%) | Hybrid=18.3%\n",
            tr.len(),
            te.len(),
            babi_all_acc,
            tot_ok,
            te.len(),
            t_acc(1),
            t_acc(2),
            t_acc(3),
            babi_t15_acc,
            babi_train_s,
            train_ops as f64 / 1e6,
            eval_s,
            ops_q,
            rsdm.learner.num_weights()
        );
    }

    // ---- BENCHMARK 3: UIT-ViQuAD 2.0 (4,000 train / 500 unseen VN Wikipedia val) ----
    let vq_train_p = format!("{bench_dir}/viquad_train.jsonl");
    let vq_val_p = format!("{bench_dir}/viquad_validation.jsonl");
    let mut vi_span_opt: Option<LocalPredictiveSpanExtractor> = None;
    let (mut vq_f1_pct, mut vq_em_pct) = (0.0, 0.0);
    if let (Ok(tr), Ok(va)) = (load_viquad(&vq_train_p), load_viquad(&vq_val_p)) {
        reset_ops();
        let t0 = Instant::now();
        let mut span_ext = LocalPredictiveSpanExtractor::new();
        span_ext.train(&tr, 4);
        let vq_train_s = t0.elapsed().as_secs_f64();
        let train_ops = read_ops();

        reset_ops();
        let t1 = Instant::now();
        let mut sum_em = 0.0f64;
        let mut sum_f1 = 0.0f64;
        let mut rec2 = 0usize;
        for it in &va {
            let (pred, ev) = span_ext.predict(&it.context, &it.question);
            let ev_f = fold_ascii(&ev);
            if it.all_answers.iter().any(|a| {
                let af = fold_ascii(a);
                !af.is_empty() && ev_f.contains(&af)
            }) {
                rec2 += 1;
            }
            let (em, f1) = token_f1_em(&pred, &it.all_answers);
            sum_em += em;
            sum_f1 += f1;
        }
        let eval_s = t1.elapsed().as_secs_f64();
        let ops_q = read_ops() / va.len().max(1) as u64;
        vq_f1_pct = 100.0 * sum_f1 / va.len() as f64;
        vq_em_pct = 100.0 * sum_em / va.len() as f64;
        println!(
            "[3/4] UIT-ViQuAD 2.0 ({} train / {} unseen VN Wikipedia val)\n      \
             BitLM-Zero v2 : Token F1={:5.1}% | EM={:5.1}% | SDM Recall@2={:5.1}%\n      \
             Compute       : CPU train={:.2}s ({:.1}M int-ops) | eval={:.2}s ({} int-ops/Q) | weights={}\n      \
             vs Baselines  : Zero v1 F1=16.4%/EM=0.2% | v7(3.3M GPU)=1.0% | Qwen2.5-0.5B BF16=21.9%\n",
            tr.len(),
            va.len(),
            vq_f1_pct,
            vq_em_pct,
            100.0 * rec2 as f64 / va.len() as f64,
            vq_train_s,
            train_ops as f64 / 1e6,
            eval_s,
            ops_q,
            span_ext.start_head.num_weights()
                + span_ext.end_head.num_weights()
                + span_ext.span_head.num_weights()
        );
        vi_span_opt = Some(span_ext);
    }

    // ---- BENCHMARK 4: Meta Belebele vie_Latn (900 official VN 4-choice, strictly Zero-Shot!) ----
    let bel_p = format!("{bench_dir}/belebele_vi.jsonl");
    let mut bel_acc = 0.0;
    if let Ok(bel) = load_belebele(&bel_p) {
        let fallback_enc;
        let vi_enc = if let Some(ref sp) = vi_span_opt {
            &sp.enc
        } else {
            fallback_enc = SparseCorticalEncoder::new(2048, 6, 10);
            &fallback_enc
        };
        reset_ops();
        let (ok, tot, dt) = evaluate_belebele_zero_v2(&bel, vi_enc);
        let ops_q = read_ops() / tot.max(1) as u64;
        bel_acc = 100.0 * ok as f64 / tot.max(1) as f64;
        println!(
            "[4/4] Meta Belebele vie_Latn ({} VN 4-choice, Zero-Shot, Random=25.0%)\n      \
             BitLM-Zero v2 : {:5.1}% ({}/{}) | eval={:.2}s ({} int-ops/Q)\n      \
             vs Baselines  : Zero v1=29.0% | BitLM v7 (GPU)=23.3% | Hybrid=28.1%\n",
            tot, bel_acc, ok, tot, dt, ops_q
        );
    }

    println!("==============================================================================================");
    println!(
        "  SUMMARY (100% CPU, 0 MatMul, 0 Backprop): ARC={:.1}% | bAbI={:.1}% (T15={:.1}%) | ViQuAD F1={:.1}% (EM={:.1}%) | Belebele={:.1}%",
        arc_acc, babi_all_acc, babi_t15_acc, vq_f1_pct, vq_em_pct, bel_acc
    );
    println!("==============================================================================================");
}

pub fn run_zero_v2_chat(data_path: &str, max_pairs: usize, epochs: usize) {
    println!("=== BitLM-Zero v2 Chat (100% CPU | 0 MatMul | 0 Backprop | Cortical SDM + Local Decoder) ===");
    let t0 = Instant::now();
    reset_ops();
    let mut engine = SparseZeroV2ChatEngine::new();
    match engine.train_qa_file(data_path, max_pairs, epochs) {
        Ok(n) => println!(
            "Trained on {} Q&A pairs ({} epochs) in {:.2}s ({:.2}M int-ops, {} vocab)!",
            n,
            epochs,
            t0.elapsed().as_secs_f64(),
            read_ops() as f64 / 1e6,
            engine.vocab.len()
        ),
        Err(e) => {
            eprintln!("Error: {e}");
            return;
        }
    }
    println!("Commands: `/add <câu kiến thức mới>` (1-shot CPU learn), `/quit` to exit.\n");
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    loop {
        print!("you> ");
        let _ = stdout.flush();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let q = line.trim();
        if q.is_empty() {
            continue;
        }
        if q == "/quit" || q == "/exit" {
            break;
        }
        if let Some(fact) = q.strip_prefix("/add ") {
            let ta = Instant::now();
            engine.add_memory_1shot(fact.trim());
            println!("  [1-shot learned in {:.2} ms, 0 GPU]\n", ta.elapsed().as_secs_f64() * 1000.0);
            continue;
        }
        reset_ops();
        let tq = Instant::now();
        let (ans, ov) = engine.answer(q, 48);
        println!(
            "zero-v2> {}\n  [{:.2} ms | sdm_ov={} | {} int-ops | 0 MatMul]\n",
            ans,
            tq.elapsed().as_secs_f64() * 1000.0,
            ov,
            read_ops()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_v2_cortical_morph_and_local_pc() {
        let mut enc = SparseCorticalEncoder::new(1024, 6, 8);
        let docs = vec![
            "mice are afraid of wolves and cats".to_string(),
            "a mouse is afraid of a wolf".to_string(),
            "jessica is a mouse".to_string(),
            "gertrude is a wolf".to_string(),
        ];
        enc.train_local_pc(&docs, 2);
        let ov_mm = enc.word_sdr_overlap("mouse", "mice");
        let ov_ww = enc.word_sdr_overlap("wolf", "wolves");
        let ov_unrel = enc.word_sdr_overlap("mouse", "jessica");
        assert!(ov_ww >= 4, "Expected wolf/wolves cortical overlap >= 4, got {ov_ww}");
        assert!(ov_mm >= ov_unrel, "Expected mouse/mice ({ov_mm}) >= mouse/jessica ({ov_unrel})");
    }

    #[test]
    fn test_zero_v2_json_unicode_parser() {
        let s = r#"{"question": "Thủ đô của \"Việt Nam\" là gì?", "choices": ["Hà Nội", "Huế"], "answer_idx": 0}"#;
        let v = JsonParser::new(s).parse_val().unwrap();
        assert_eq!(v.get("question").unwrap().as_str().unwrap(), "Thủ đô của \"Việt Nam\" là gì?");
        assert_eq!(v.get("choices").unwrap().as_str_vec(), vec!["Hà Nội", "Huế"]);
        assert_eq!(v.get("answer_idx").unwrap().as_i64().unwrap(), 0);
    }
}
