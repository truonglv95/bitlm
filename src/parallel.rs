//! Single-Copy Shared-Memory Multi-Core Engine (BitLM v5 — Unified Byte + BPE Token Edition).
//!
//! Each worker thread encodes its own newline-aligned byte shard via `model.tokenizer`
//! and trains/evaluates directly against ONE single shared `&BitLm` in RAM (0 model clones!).
//! Always tracks exact raw UTF-8 bytes alongside token count so **BPB (Bits-per-Byte)** is
//! 100% apples-to-apples comparable across `V = 256` (byte) and `V = 4096` (BPE)!

use std::thread;

use crate::model::BitLm;

fn split_shards(data: &[u8], n: usize) -> Vec<&[u8]> {
    if n <= 1 || data.len() < 4096 {
        return vec![data];
    }
    let chunk = data.len() / n;
    let mut shards = Vec::with_capacity(n);
    let mut start = 0usize;

    for i in 0..n {
        if start >= data.len() {
            break;
        }
        let end = if i + 1 == n {
            data.len()
        } else {
            let approx = (start + chunk).min(data.len());
            let search_end = (approx + 2048).min(data.len());
            if let Some(rel) = data[approx..search_end].iter().position(|&b| b == b'\n') {
                approx + rel + 1
            } else {
                approx
            }
        };
        if end.saturating_sub(start) >= 2 {
            shards.push(&data[start..end]);
        }
        start = end;
    }

    if shards.is_empty() {
        shards.push(data);
    }
    shards
}

/// Evaluates raw UTF-8 `data` in parallel across `num_threads` CPU cores.
/// Returns `(val_bpb, main_bpb, top1_token_acc_pct, total_tokens)`.
pub fn evaluate_bytes_parallel(
    model: &BitLm,
    data: &[u8],
    num_threads: usize,
) -> (f64, f64, f64, usize) {
    if num_threads <= 1 || data.len() < 8192 {
        let tokens = model.tokenizer.encode(data);
        let (b, m, a) = model.evaluate_bytes(data);
        return (b, m, a, tokens.len().saturating_sub(1));
    }

    let shards = split_shards(data, num_threads);
    let results: Vec<(f64, f64, u64, usize, usize)> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(shards.len());
        for shard in shards {
            handles.push(s.spawn(move || {
                let tokens = model.tokenizer.encode(shard);
                if tokens.len() < 2 {
                    return (0.0, 0.0, 0, 0, 0);
                }
                let mut ctx = model.new_context();
                let mut sum_bits = 0.0f64;
                let mut sum_main = 0.0f64;
                let mut correct = 0u64;
                let steps = tokens.len() - 1;
                let first_b = model.tokenizer.token_bytes(tokens[0]).len();
                let pred_bytes = shard.len().saturating_sub(first_b).max(1);
                for i in 0..steps {
                    let m = model.eval_step_with_ctx(&mut ctx, tokens[i], tokens[i + 1]);
                    sum_bits += m.bits;
                    sum_main += m.main_bits;
                    if m.pred_token == tokens[i + 1] {
                        correct += 1;
                    }
                }
                (sum_bits, sum_main, correct, steps, pred_bytes)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut total_bits = 0.0f64;
    let mut total_main = 0.0f64;
    let mut total_correct = 0u64;
    let mut total_tokens = 0usize;
    let mut total_bytes = 0usize;
    for (b, m, c, st, nb) in results {
        total_bits += b;
        total_main += m;
        total_correct += c;
        total_tokens += st;
        total_bytes += nb;
    }

    if total_tokens == 0 || total_bytes == 0 {
        return (8.0, 8.0, 0.0, 0);
    }
    (
        total_bits / total_bytes as f64,
        total_main / total_bytes as f64,
        100.0 * (total_correct as f64) / (total_tokens as f64),
        total_tokens,
    )
}

/// Trains a raw UTF-8 chunk concurrently across `num_threads` cores against ONE shared `&BitLm`.
/// Returns `(sum_bits, sum_main_bits, correct_tokens, tokens_processed, bytes_processed)`.
pub fn train_chunk_shared(
    model: &BitLm,
    chunk: &[u8],
    num_threads: usize,
) -> (f64, f64, u64, usize, usize) {
    if chunk.len() < 2 {
        return (0.0, 0.0, 0, 0, 0);
    }
    if num_threads <= 1 || chunk.len() < 8192 {
        let tokens = model.tokenizer.encode(chunk);
        if tokens.len() < 2 {
            return (0.0, 0.0, 0, 0, 0);
        }
        let mut ctx = model.new_context();
        let steps = tokens.len() - 1;
        let first_b = model.tokenizer.token_bytes(tokens[0]).len();
        let pred_bytes = chunk.len().saturating_sub(first_b).max(1);
        let mut sum_bits = 0.0f64;
        let mut sum_main = 0.0f64;
        let mut correct = 0u64;
        for i in 0..steps {
            let m = model.train_step_with_ctx(&mut ctx, tokens[i], tokens[i + 1]);
            sum_bits += m.bits;
            sum_main += m.main_bits;
            if m.pred_token == tokens[i + 1] {
                correct += 1;
            }
        }
        return (sum_bits, sum_main, correct, steps, pred_bytes);
    }

    let shards = split_shards(chunk, num_threads);
    let results: Vec<(f64, f64, u64, usize, usize)> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(shards.len());
        for shard in shards {
            handles.push(s.spawn(move || {
                let tokens = model.tokenizer.encode(shard);
                if tokens.len() < 2 {
                    return (0.0, 0.0, 0, 0, 0);
                }
                let mut ctx = model.new_context();
                let steps = tokens.len() - 1;
                let first_b = model.tokenizer.token_bytes(tokens[0]).len();
                let pred_bytes = shard.len().saturating_sub(first_b).max(1);
                let mut b = 0.0f64;
                let mut mb = 0.0f64;
                let mut corr = 0u64;
                for i in 0..steps {
                    let m = model.train_step_with_ctx(&mut ctx, tokens[i], tokens[i + 1]);
                    b += m.bits;
                    mb += m.main_bits;
                    if m.pred_token == tokens[i + 1] {
                        corr += 1;
                    }
                }
                (b, mb, corr, steps, pred_bytes)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut total_bits = 0.0f64;
    let mut total_main = 0.0f64;
    let mut total_correct = 0u64;
    let mut total_tokens = 0usize;
    let mut total_bytes = 0usize;
    for (b, m, c, st, nb) in results {
        total_bits += b;
        total_main += m;
        total_correct += c;
        total_tokens += st;
        total_bytes += nb;
    }
    (total_bits, total_main, total_correct, total_tokens, total_bytes)
}

/// Convenience wrapper for training one in-memory epoch concurrently against `&BitLm`.
/// Returns `(avg_bpb, avg_main_bpb, top1_token_acc_pct, total_tokens, total_bytes)`.
pub fn train_epoch_parallel(
    model: &BitLm,
    train_data: &[u8],
    num_threads: usize,
) -> (f64, f64, f64, usize, usize) {
    model.reset_diagnostics();
    let (sb, sm, corr, toks, bytes) = train_chunk_shared(model, train_data, num_threads);
    let b_denom = bytes.max(1) as f64;
    let t_denom = toks.max(1) as f64;
    (
        sb / b_denom,
        sm / b_denom,
        100.0 * corr as f64 / t_denom,
        toks,
        bytes,
    )
}
