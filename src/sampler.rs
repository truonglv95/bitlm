//! Text generation & decoding strategies for BitLM v5 (Unified Byte + BPE Token Edition):
//! Greedy, Temperature, Top-K, Top-P (Nucleus) + optional Repetition Penalty!

use crate::model::{BitLm, ThreadContext};
use crate::rng::XorShift64;

#[derive(Clone, Copy, Debug)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// Mild repetition penalty on recent tokens (`1.0` = disabled; `1.1` = gentle anti-loop).
    pub rep_penalty: f32,
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.72,
            top_k: 40,
            top_p: 0.9,
            rep_penalty: 1.08,
            seed: 12345,
        }
    }
}

pub fn sample_token(
    logits: &[f32],
    recent_tokens: &[u16],
    cfg: &SamplingConfig,
    rng: &mut XorShift64,
) -> u16 {
    let v = logits.len();
    if cfg.temperature <= 1e-5 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &l) in logits.iter().enumerate() {
            if l > best_val {
                best_val = l;
                best_idx = i;
            }
        }
        return best_idx as u16;
    }

    let inv_t = 1.0 / cfg.temperature;
    let mut scaled = vec![0.0f32; v];
    let mut max_l = f32::NEG_INFINITY;
    for i in 0..v {
        let mut val = logits[i];
        if cfg.rep_penalty > 1.0 && recent_tokens.contains(&(i as u16)) {
            if val > 0.0 {
                val /= cfg.rep_penalty;
            } else {
                val *= cfg.rep_penalty;
            }
        }
        val *= inv_t;
        scaled[i] = val;
        if val > max_l {
            max_l = val;
        }
    }

    // Fast Top-K shortlist before exp() when top_k is active (avoids sorting all 4096 tokens!)
    let mut pairs: Vec<(u16, f32)> = scaled
        .iter()
        .enumerate()
        .map(|(i, &s)| (i as u16, (s - max_l).exp()))
        .collect();
    let sum: f32 = pairs.iter().map(|&(_, p)| p).sum::<f32>().max(1e-30);
    let inv_sum = 1.0 / sum;
    for pair in &mut pairs {
        pair.1 *= inv_sum;
    }

    let mut limit = if cfg.top_k > 0 && cfg.top_k < v {
        pairs.select_nth_unstable_by(cfg.top_k, |a, b| b.1.total_cmp(&a.1));
        pairs[..cfg.top_k].sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        cfg.top_k
    } else {
        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        v
    };

    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut nucleus_len = 0usize;
        for &(_, p) in &pairs[..limit] {
            cum += p;
            nucleus_len += 1;
            if cum >= cfg.top_p {
                break;
            }
        }
        limit = nucleus_len.max(1);
    }

    let trunc_sum: f32 = pairs[..limit].iter().map(|&(_, p)| p).sum();
    let mut r = rng.next_f32() * trunc_sum;
    for &(tok, p) in &pairs[..limit] {
        r -= p;
        if r <= 0.0 {
            return tok;
        }
    }
    pairs[limit - 1].0
}

/// Generates `max_new_tokens` tokens (or bytes in byte-level mode) starting from raw UTF-8 `prompt`.
/// Returns `(decoded_utf8_bytes, num_new_tokens_generated)`.
pub fn generate_text(
    model: &BitLm,
    prompt: &[u8],
    max_new_tokens: usize,
    cfg: &SamplingConfig,
) -> (Vec<u8>, usize) {
    let mut ctx = model.new_context();
    let mut rng = XorShift64::new(cfg.seed);

    let prompt_tokens = model.tokenizer.encode(prompt);
    let mut all_tokens: Vec<u16> = Vec::with_capacity(prompt_tokens.len() + max_new_tokens);

    if prompt_tokens.is_empty() {
        model.forward_token_with_ctx(&mut ctx, b'\n' as u16, false);
    } else {
        for i in 0..prompt_tokens.len() {
            let tok = prompt_tokens[i];
            all_tokens.push(tok);
            model.forward_token_with_ctx(&mut ctx, tok, false);
            if model.cfg.use_scratchpad && i + 1 < prompt_tokens.len() {
                let _ = BitLm::softmax_slice(&ctx.main_logits, &mut ctx.main_probs);
                let next_t = prompt_tokens[i + 1];
                let surprise = -(ctx.main_probs[next_t as usize].max(1e-12).log2());
                let sk = ctx.last_semantic_key_hash();
                ctx.scratchpad.observe_target(sk, next_t, surprise);
            }
        }
    }

    for _ in 0..max_new_tokens {
        let recent_start = all_tokens.len().saturating_sub(24);
        let next_tok = sample_token(&ctx.fused_logits, &all_tokens[recent_start..], cfg, &mut rng);
        all_tokens.push(next_tok);
        model.forward_token_with_ctx(&mut ctx, next_tok, false);
    }

    (model.tokenizer.decode(&all_tokens), max_new_tokens)
}

/// Backward-compatible wrapper returning decoded UTF-8 bytes.
pub fn generate_bytes(
    model: &BitLm,
    prompt: &[u8],
    max_new_tokens: usize,
    cfg: &SamplingConfig,
) -> Vec<u8> {
    generate_text(model, prompt, max_new_tokens, cfg).0
}

/// Interactive multi-turn streaming generation on a persistent `ThreadContext`.
///
/// - Feeds `user_input` into the existing recurrent Matrix State `S_t` and Scratchpad.
/// - If `online_learn` is true (and the model was loaded with `for_training = true`),
///   performs live zero-backprop local plasticity (`train_step_with_ctx`) on the user's text!
/// - Streams each generated token's bytes immediately via `on_bytes(&[u8])` and stops early
///   if `<|endoftext|>` is emitted.
/// - Returns `(tokens_generated, bytes_generated, optional_prompt_bpb)`.
pub fn chat_turn_stream<F>(
    model: &BitLm,
    ctx: &mut ThreadContext,
    recent_history: &mut Vec<u16>,
    user_input: &[u8],
    max_new_tokens: usize,
    online_learn: bool,
    cfg: &SamplingConfig,
    rng: &mut XorShift64,
    mut on_bytes: F,
) -> (usize, usize, Option<f64>)
where
    F: FnMut(&[u8]),
{
    let prompt_tokens = model.tokenizer.encode(user_input);
    let mut prompt_bits = 0.0f64;
    let mut prompt_pred_bytes = 0usize;

    if prompt_tokens.is_empty() {
        model.forward_token_with_ctx(ctx, b'\n' as u16, false);
    } else if online_learn && prompt_tokens.len() >= 2 {
        for i in 0..prompt_tokens.len() - 1 {
            let cur = prompt_tokens[i];
            let nxt = prompt_tokens[i + 1];
            recent_history.push(cur);
            let m = model.train_step_with_ctx(ctx, cur, nxt);
            prompt_bits += m.bits;
            prompt_pred_bytes += model.tokenizer.token_bytes(nxt).len();
        }
        let last = *prompt_tokens.last().unwrap();
        recent_history.push(last);
        model.forward_token_with_ctx(ctx, last, false);
    } else {
        for i in 0..prompt_tokens.len() {
            let tok = prompt_tokens[i];
            recent_history.push(tok);
            model.forward_token_with_ctx(ctx, tok, false);
            if i + 1 < prompt_tokens.len() {
                let _ = BitLm::softmax_slice(&ctx.main_logits, &mut ctx.main_probs);
                let nxt = prompt_tokens[i + 1];
                let surprise = -(ctx.main_probs[nxt as usize].max(1e-12).log2());
                prompt_bits += surprise as f64;
                prompt_pred_bytes += model.tokenizer.token_bytes(nxt).len();
                if model.cfg.use_scratchpad {
                    let sk = ctx.last_semantic_key_hash();
                    ctx.scratchpad.observe_target(sk, nxt, surprise);
                }
            }
        }
    }

    // Keep recent history bounded to last 64 tokens (O(1) memory!)
    if recent_history.len() > 64 {
        let drop_n = recent_history.len() - 64;
        recent_history.drain(..drop_n);
    }

    let mut gen_tokens = 0usize;
    let mut gen_bytes = 0usize;
    let mut tail_buf: Vec<u8> = Vec::with_capacity(32);

    for _ in 0..max_new_tokens {
        let rstart = recent_history.len().saturating_sub(24);
        let next_tok = sample_token(&ctx.fused_logits, &recent_history[rstart..], cfg, rng);
        recent_history.push(next_tok);
        if recent_history.len() > 64 {
            recent_history.remove(0);
        }

        let piece = model.tokenizer.token_bytes(next_tok);
        if piece == b"<|endoftext|>" {
            break;
        }

        tail_buf.extend_from_slice(piece);
        if tail_buf.len() > 24 {
            let drain_n = tail_buf.len() - 24;
            tail_buf.drain(..drain_n);
        }
        if tail_buf.ends_with(b"<|endoftext|>") {
            break;
        }

        on_bytes(piece);
        gen_tokens += 1;
        gen_bytes += piece.len();

        model.forward_token_with_ctx(ctx, next_tok, false);
    }

    let prompt_bpb = if prompt_pred_bytes > 0 {
        Some(prompt_bits / prompt_pred_bytes as f64)
    } else {
        None
    };

    (gen_tokens, gen_bytes, prompt_bpb)
}
