//! Text generation & decoding strategies for BitLM v4:
//! Greedy, Temperature, Top-K, and Top-P (Nucleus) sampling using a lightweight `ThreadContext`.

use crate::model::BitLm;
use crate::rng::XorShift64;

#[derive(Clone, Copy, Debug)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.9,
            seed: 12345,
        }
    }
}

pub fn sample_byte(logits: &[f32; 256], cfg: &SamplingConfig, rng: &mut XorShift64) -> u8 {
    if cfg.temperature <= 1e-5 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &l) in logits.iter().enumerate() {
            if l > best_val {
                best_val = l;
                best_idx = i;
            }
        }
        return best_idx as u8;
    }

    let inv_t = 1.0 / cfg.temperature;
    let mut scaled = [0.0f32; 256];
    let mut max_l = f32::NEG_INFINITY;
    for i in 0..256 {
        let v = logits[i] * inv_t;
        scaled[i] = v;
        if v > max_l {
            max_l = v;
        }
    }

    let mut pairs: [(u8, f32); 256] = [(0, 0.0); 256];
    let mut sum = 0.0f32;
    for i in 0..256 {
        let p = (scaled[i] - max_l).exp();
        pairs[i] = (i as u8, p);
        sum += p;
    }
    let inv_sum = 1.0 / sum.max(1e-30);
    for pair in &mut pairs {
        pair.1 *= inv_sum;
    }

    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    let mut limit = if cfg.top_k > 0 && cfg.top_k < 256 {
        cfg.top_k
    } else {
        256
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
    for &(b, p) in &pairs[..limit] {
        r -= p;
        if r <= 0.0 {
            return b;
        }
    }
    pairs[limit - 1].0
}

/// Generates `max_new_bytes` starting from `prompt` using `&BitLm` (thread-safe, zero mutation of model).
pub fn generate_bytes(
    model: &BitLm,
    prompt: &[u8],
    max_new_bytes: usize,
    cfg: &SamplingConfig,
) -> Vec<u8> {
    let mut ctx = model.new_context();
    let mut rng = XorShift64::new(cfg.seed);
    let mut output = Vec::with_capacity(prompt.len() + max_new_bytes);

    let mut last_logits = [0.0f32; 256];
    if prompt.is_empty() {
        let (_, fused) = model.forward_byte_with_ctx(&mut ctx, b'\n', false);
        last_logits = fused;
    } else {
        for i in 0..prompt.len() {
            let b = prompt[i];
            output.push(b);
            let (main_l, fused_l) = model.forward_byte_with_ctx(&mut ctx, b, false);
            last_logits = fused_l;
            if model.cfg.use_scratchpad && i + 1 < prompt.len() {
                let (main_p, _) = BitLm::softmax_256(&main_l);
                let surprise = -(main_p[prompt[i + 1] as usize].max(1e-12).log2());
                let sk = ctx.last_semantic_key_hash();
                ctx.scratchpad.observe_target(sk, prompt[i + 1], surprise);
            }
        }
    }

    for _ in 0..max_new_bytes {
        let next_b = sample_byte(&last_logits, cfg, &mut rng);
        output.push(next_b);
        let (_, fused_l) = model.forward_byte_with_ctx(&mut ctx, next_b, false);
        last_logits = fused_l;
    }

    output
}
