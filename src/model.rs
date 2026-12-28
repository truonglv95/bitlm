//! Core BitLM v5 Architecture — Unified Byte-Level (`256`) + Byte-Level BPE (`4096+`) Engine.
//!
//! Moving from raw bytes (`V=256`) to Byte-Level BPE (`V=4096`) multiplies the effective
//! linguistic horizon of the Gated Delta-Rule 2D Matrix State `S_t`, Sparse Experts,
//! 64-byte Sparse-to-Logit Readout Bank, and Surprise Scratchpad by **~4x–5x**, while
//! boosting throughput in bytes/sec on CPU and reporting exact apples-to-apples **BPB**!

use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};

use crate::bitvec::{TernaryMatrix, TernaryVec, ternary_dot_u64, update_ternary_u64_sparse};
use crate::bpe::BpeTokenizer;
use crate::dfa::{SparseError, project_dfa_64, project_residual_dfa_sharded};
use crate::readout::{ReadoutThreadState, SparseLogitBank};
use crate::rng::XorShift64;
use crate::router::LshRouter;
use crate::scratchpad::SurpriseScratchpad;
use crate::state::{MatrixStateWeights, MatrixThreadState};

pub const EXPERT_DIM: usize = 64;
pub const OUT_SHARDS: usize = 16;

#[derive(Clone, Debug)]
pub struct BitLmConfig {
    /// Vocabulary size (`256` = raw byte mode; `2048`/`4096`/`8192` = Byte-Level BPE).
    pub vocab_size: usize,
    /// Width of residual & bit-plane vectors (multiple of 64: 512, 1024, 2048).
    pub d_bits: usize,
    /// Number of sparse bitwise Delta-Rule matrix layers.
    pub num_layers: usize,
    /// Total experts per layer (default 128; top_k=2 => 1.56% active, top_k=1 => 0.78%).
    pub num_experts: usize,
    /// Active experts per token.
    pub top_k: usize,
    /// Base plasticity flip threshold `T` for `i8` accumulators.
    pub flip_threshold: i8,
    /// Maximum annealed flip threshold `T_max`.
    pub flip_threshold_max: i8,
    /// Scratchpad slots per hash table (power of 2).
    pub scratchpad_slots: usize,
    /// Minimum main-model surprise (bits/token) to latch an event into the scratchpad.
    pub surprise_threshold_bits: f32,
    /// Signed capacity exponent for `SparseLogitBank` (`0` => 11.25 MB, `+1` => 22.5 MB, `+2` => 45 MB).
    pub readout_scale_exp: i8,
    /// Deterministic initialization seed.
    pub seed: u64,
    /// Ablation flags.
    pub use_dfa: bool,
    pub use_local_pc: bool,
    pub use_sparse_readout: bool,
    pub use_scratchpad: bool,
    pub use_homeostasis: bool,
    /// Allocate `i8` plasticity accumulators.
    pub trainable: bool,
}

impl Default for BitLmConfig {
    fn default() -> Self {
        Self {
            vocab_size: 256,
            d_bits: 512,
            num_layers: 3,
            num_experts: 128,
            top_k: 2,
            flip_threshold: 40,
            flip_threshold_max: 112,
            scratchpad_slots: 4096,
            surprise_threshold_bits: 2.5,
            readout_scale_exp: 0,
            seed: 42,
            use_dfa: true,
            use_local_pc: true,
            use_sparse_readout: true,
            use_scratchpad: true,
            use_homeostasis: true,
            trainable: true,
        }
    }
}

impl BitLmConfig {
    pub fn validate(&self) {
        assert!(
            self.vocab_size >= 256 && self.vocab_size <= 32_768,
            "vocab_size must be in 256..=32768"
        );
        assert!(
            self.d_bits >= 64 && self.d_bits % 64 == 0,
            "d_bits must be a positive multiple of 64"
        );
        assert!(self.num_layers >= 1, "num_layers must be >= 1");
        assert!(
            self.num_experts >= 1 && self.top_k >= 1 && self.top_k <= self.num_experts,
            "require 1 <= top_k <= num_experts"
        );
        assert!(self.flip_threshold >= 8, "flip_threshold should be >= 8");
        assert!(
            self.scratchpad_slots.is_power_of_two(),
            "scratchpad_slots must be a power of 2"
        );
    }

    pub fn active_sparsity_pct(&self) -> f64 {
        100.0 * (self.top_k as f64) / (self.num_experts as f64)
    }
}

/// Direct ternary logit readout head attached to each final-layer sparse expert (`V x 64`).
#[derive(Clone, Debug)]
pub struct ExpertLogitHead {
    pub pos: Vec<u64>,
    pub neg: Vec<u64>,
    pub acc: Vec<[i8; EXPERT_DIM]>,
}

impl ExpertLogitHead {
    pub fn zeros(vocab_size: usize, trainable: bool) -> Self {
        Self {
            pos: vec![0u64; vocab_size],
            neg: vec![0u64; vocab_size],
            acc: if trainable {
                vec![[0i8; EXPERT_DIM]; vocab_size]
            } else {
                Vec::new()
            },
        }
    }

    #[inline]
    pub fn add_logits(&self, u_pos: u64, u_neg: u64, scale: f32, logits: &mut [f32]) {
        if (u_pos | u_neg) == 0 {
            return;
        }
        let vlen = logits.len().min(self.pos.len());
        for c in 0..vlen {
            let dot = ternary_dot_u64(self.pos[c], self.neg[c], u_pos, u_neg);
            if dot != 0 {
                logits[c] += (dot as f32) * scale;
            }
        }
    }

    #[inline]
    pub fn update_class(
        &mut self,
        class_id: usize,
        u_pos: u64,
        u_neg: u64,
        step: i8,
        flip_threshold: i8,
    ) {
        if step == 0 || self.acc.is_empty() || (u_pos | u_neg) == 0 || class_id >= self.pos.len() {
            return;
        }
        update_ternary_u64_sparse(
            &mut self.pos[class_id],
            &mut self.neg[class_id],
            &mut self.acc[class_id],
            u_pos,
            u_neg,
            step,
            flip_threshold,
        );
    }

    pub fn weight_bytes(&self) -> usize {
        self.pos.len() * 16
    }

    pub fn acc_bytes(&self) -> usize {
        self.acc.len() * EXPERT_DIM
    }

    pub fn param_count(&self) -> usize {
        self.pos.len() * EXPERT_DIM
    }
}

#[derive(Clone, Debug)]
pub struct SparseExpert {
    pub w_up: TernaryMatrix,
    pub w_down_pos: Vec<u64>,
    pub w_down_neg: Vec<u64>,
    pub w_down_acc: Vec<[i8; EXPERT_DIM]>,
    pub w_logit: Option<ExpertLogitHead>,
}

impl SparseExpert {
    pub fn random_balanced(
        d_bits: usize,
        vocab_size: usize,
        trainable: bool,
        with_logit_head: bool,
        rng: &mut XorShift64,
    ) -> Self {
        let w_up = TernaryMatrix::random_balanced(EXPERT_DIM, d_bits, trainable, rng);
        let w_down_pos = vec![0u64; d_bits];
        let w_down_neg = vec![0u64; d_bits];
        let w_down_acc = if trainable {
            vec![[0i8; EXPERT_DIM]; d_bits]
        } else {
            Vec::new()
        };
        let w_logit = if with_logit_head {
            Some(ExpertLogitHead::zeros(vocab_size, trainable))
        } else {
            None
        };
        Self {
            w_up,
            w_down_pos,
            w_down_neg,
            w_down_acc,
            w_logit,
        }
    }

    #[inline]
    pub fn forward(
        &self,
        input: &TernaryVec,
        out_accum: &mut [i32],
        u_pre_out: &mut [i32; EXPERT_DIM],
    ) -> (u64, u64) {
        let mut abs_sum: u32 = 0;
        for r in 0..EXPERT_DIM {
            let dot = self.w_up.row_dot(r, input);
            u_pre_out[r] = dot;
            abs_sum += dot.unsigned_abs();
        }

        let mean_abs = (abs_sum >> 6) as i32;
        let tau = (mean_abs >> 1).max(1);

        let mut u_pos: u64 = 0;
        let mut u_neg: u64 = 0;
        for r in 0..EXPERT_DIM {
            let v = u_pre_out[r];
            if v >= tau {
                u_pos |= 1u64 << r;
            } else if v <= -tau {
                u_neg |= 1u64 << r;
            }
        }

        let d_bits = self.w_down_pos.len();
        for j in 0..d_bits {
            out_accum[j] += ternary_dot_u64(self.w_down_pos[j], self.w_down_neg[j], u_pos, u_neg);
        }

        (u_pos, u_neg)
    }

    pub fn weight_bytes(&self) -> usize {
        self.w_up.weight_bytes()
            + (self.w_down_pos.len() + self.w_down_neg.len()) * 8
            + self.w_logit.as_ref().map_or(0, |h| h.weight_bytes())
    }

    pub fn acc_bytes(&self) -> usize {
        self.w_up.acc_bytes()
            + self.w_down_acc.len() * EXPERT_DIM
            + self.w_logit.as_ref().map_or(0, |h| h.acc_bytes())
    }

    pub fn param_count(&self) -> usize {
        self.w_up.param_count()
            + self.w_down_pos.len() * EXPERT_DIM
            + self.w_logit.as_ref().map_or(0, |h| h.param_count())
    }
}

#[derive(Debug)]
pub struct BitLmLayer {
    pub state_w: RwLock<MatrixStateWeights>,
    pub router: LshRouter,
    pub experts: Vec<Mutex<SparseExpert>>,
}

impl BitLmLayer {
    pub fn new(cfg: &BitLmConfig, layer_idx: usize, is_last: bool, rng: &mut XorShift64) -> Self {
        let state_w = MatrixStateWeights::new(cfg.d_bits, layer_idx, cfg.trainable, rng);
        let router_seed = cfg.seed ^ ((layer_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let router = LshRouter::new(cfg.d_bits, cfg.num_experts, cfg.top_k, router_seed);
        let with_logit = is_last && cfg.use_sparse_readout;
        let mut experts = Vec::with_capacity(cfg.num_experts);
        for _ in 0..cfg.num_experts {
            experts.push(Mutex::new(SparseExpert::random_balanced(
                cfg.d_bits,
                cfg.vocab_size,
                cfg.trainable,
                with_logit,
                rng,
            )));
        }
        Self {
            state_w: RwLock::new(state_w),
            router,
            experts,
        }
    }

    pub fn param_count(&self) -> usize {
        let sp = self.state_w.read().unwrap().param_count();
        let ep: usize = self
            .experts
            .iter()
            .map(|e| e.lock().unwrap().param_count())
            .sum();
        sp + ep
    }

    pub fn weight_bytes(&self) -> usize {
        let sw = self.state_w.read().unwrap().weight_bytes();
        let ew: usize = self
            .experts
            .iter()
            .map(|e| e.lock().unwrap().weight_bytes())
            .sum();
        sw + ew
    }

    pub fn acc_bytes(&self) -> usize {
        let sa = self.state_w.read().unwrap().acc_bytes();
        let ea: usize = self
            .experts
            .iter()
            .map(|e| e.lock().unwrap().acc_bytes())
            .sum();
        sa + ea
    }
}

#[derive(Clone, Debug)]
struct LayerThreadCache {
    a_pre: TernaryVec,
    a_in: TernaryVec,
    h_out: Vec<i32>,
    ffn_pred: Vec<i32>,
    selected_experts: Vec<usize>,
    u_pos: Vec<u64>,
    u_neg: Vec<u64>,
    u_pre: Vec<[i32; EXPERT_DIM]>,
}

impl LayerThreadCache {
    fn new(d_bits: usize, top_k: usize) -> Self {
        Self {
            a_pre: TernaryVec::zeros(d_bits),
            a_in: TernaryVec::zeros(d_bits),
            h_out: vec![0i32; d_bits],
            ffn_pred: vec![0i32; d_bits],
            selected_experts: Vec::with_capacity(top_k),
            u_pos: vec![0u64; top_k],
            u_neg: vec![0u64; top_k],
            u_pre: vec![[0i32; EXPERT_DIM]; top_k],
        }
    }
}

/// Lightweight per-thread execution context (~300 KB total even at `V = 4096`!).
/// Pre-allocates logits & probs buffers so ZERO heap allocations occur per token.
#[derive(Clone, Debug)]
pub struct ThreadContext {
    layer_states: Vec<MatrixThreadState>,
    layer_caches: Vec<LayerThreadCache>,
    readout_state: ReadoutThreadState,
    pub scratchpad: SurpriseScratchpad,
    prev_tokens: [u16; 3],
    has_prev: usize,
    hdc_bi: TernaryVec,
    hdc_tri: TernaryVec,
    hdc_quad: TernaryVec,
    x_buf: Vec<i32>,
    y_state_buf: Vec<i32>,
    mix_buf: Vec<i32>,
    a_out: TernaryVec,
    delta_buf: Vec<i32>,
    pub main_logits: Vec<f32>,
    pub fused_logits: Vec<f32>,
    pub main_probs: Vec<f32>,
    pub fused_probs: Vec<f32>,
    last_semantic_q_hash: u64,
    last_semantic_k_hash: u64,
}

impl ThreadContext {
    pub fn new(cfg: &BitLmConfig) -> Self {
        let d = cfg.d_bits;
        let v = cfg.vocab_size;
        let layer_states = (0..cfg.num_layers)
            .map(|_| MatrixThreadState::new(d))
            .collect();
        let layer_caches = (0..cfg.num_layers)
            .map(|_| LayerThreadCache::new(d, cfg.top_k))
            .collect();
        Self {
            layer_states,
            layer_caches,
            readout_state: ReadoutThreadState::new(),
            scratchpad: SurpriseScratchpad::new(cfg.scratchpad_slots, cfg.surprise_threshold_bits),
            prev_tokens: [0u16; 3],
            has_prev: 0,
            hdc_bi: TernaryVec::zeros(d),
            hdc_tri: TernaryVec::zeros(d),
            hdc_quad: TernaryVec::zeros(d),
            x_buf: vec![0i32; d],
            y_state_buf: vec![0i32; d],
            mix_buf: vec![0i32; d],
            a_out: TernaryVec::zeros(d),
            delta_buf: vec![0i32; d],
            main_logits: vec![0.0f32; v],
            fused_logits: vec![0.0f32; v],
            main_probs: vec![0.0f32; v],
            fused_probs: vec![0.0f32; v],
            last_semantic_q_hash: 0,
            last_semantic_k_hash: 0,
        }
    }

    pub fn reset(&mut self) {
        for st in &mut self.layer_states {
            st.reset();
        }
        self.readout_state.reset();
        self.scratchpad.reset();
        self.prev_tokens = [0u16; 3];
        self.has_prev = 0;
        self.last_semantic_q_hash = 0;
        self.last_semantic_k_hash = 0;
    }

    pub fn last_semantic_key_hash(&self) -> u64 {
        self.last_semantic_k_hash
    }

    pub fn memory_bytes(&self) -> usize {
        let st_bytes: usize = self.layer_states.iter().map(|s| s.memory_bytes()).sum();
        st_bytes
            + self.scratchpad.memory_bytes()
            + self.x_buf.len() * 20
            + self.main_logits.len() * 16
    }
}

#[derive(Clone, Debug)]
pub struct MemoryReport {
    pub total_params: usize,
    pub active_params_per_token: usize,
    pub weight_bytes: usize,
    pub acc_bytes: usize,
    pub readout_bank_bytes: usize,
    pub router_bytes: usize,
    pub per_thread_ctx_bytes: usize,
}

impl MemoryReport {
    pub fn inference_bytes(&self) -> usize {
        self.weight_bytes + self.readout_bank_bytes + self.router_bytes + self.per_thread_ctx_bytes
    }

    pub fn training_bytes(&self) -> usize {
        self.inference_bytes() + self.acc_bytes
    }
}

#[derive(Clone, Debug)]
pub struct StepMetrics {
    /// Combined token loss in Bits (`-log2(p_fused[target])`).
    pub bits: f64,
    /// Backbone+Readout token loss in Bits (before episodic scratchpad).
    pub main_bits: f64,
    /// Predicted top-1 token ID.
    pub pred_token: u16,
}

/// Complete BitLM v5 Language Model (`Send + Sync`, Byte-Level & BPE-4K Unified).
#[derive(Debug)]
pub struct BitLm {
    pub cfg: BitLmConfig,
    pub tokenizer: BpeTokenizer,
    /// Immutable token embeddings (`vocab_size x D_BITS` ternary vectors).
    pub tok_emb: Vec<TernaryVec>,
    /// Stack of O(1) Delta-Rule Matrix + LSH Sparse Bitwise layers.
    pub layers: Vec<BitLmLayer>,
    /// Sharded Output Head (`OUT_SHARDS` shards covering `vocab_size` rows).
    pub out_shards: Vec<RwLock<TernaryMatrix>>,
    pub rows_per_shard: usize,
    /// Lock-free atomic output token biases (`vocab_size` entries).
    pub out_bias: Vec<AtomicI32>,
    /// 4-way set-associative Heavy-Hitter Protected Sparse-to-Logit Readout Bank.
    pub readout_bank: SparseLogitBank,
    logit_scale_inv: f32,
    expert_logit_scale: f32,
    pub total_steps: AtomicU64,
    pub anneal_horizon_steps: AtomicU64,
}

impl BitLm {
    pub fn new(cfg: BitLmConfig) -> Self {
        Self::with_tokenizer(cfg, BpeTokenizer::byte_level())
    }

    pub fn with_tokenizer(mut cfg: BitLmConfig, tokenizer: BpeTokenizer) -> Self {
        cfg.vocab_size = tokenizer.vocab_size;
        cfg.validate();
        let mut rng = XorShift64::new(cfg.seed);

        let mut tok_emb = Vec::with_capacity(cfg.vocab_size);
        for _ in 0..cfg.vocab_size {
            tok_emb.push(TernaryVec::random_dense(cfg.d_bits, &mut rng));
        }

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let is_last = l + 1 == cfg.num_layers;
            layers.push(BitLmLayer::new(&cfg, l, is_last, &mut rng));
        }

        let rows_per_shard = cfg.vocab_size.div_ceil(OUT_SHARDS);
        let mut out_shards = Vec::with_capacity(OUT_SHARDS);
        let mut remaining = cfg.vocab_size;
        for _ in 0..OUT_SHARDS {
            let rows = remaining.min(rows_per_shard).max(1);
            remaining = remaining.saturating_sub(rows_per_shard);
            out_shards.push(RwLock::new(TernaryMatrix::zeros(rows, cfg.d_bits, cfg.trainable)));
        }
        let out_bias: Vec<AtomicI32> = (0..cfg.vocab_size).map(|_| AtomicI32::new(0)).collect();

        let readout_bank = if cfg.use_sparse_readout {
            SparseLogitBank::new(cfg.readout_scale_exp, cfg.vocab_size)
        } else {
            SparseLogitBank::new(-6, 256)
        };

        let logit_scale_inv = 1.0 / ((cfg.d_bits as f32).sqrt() * 1.1);
        let expert_logit_scale = 1.0 / (14.0 * (cfg.top_k as f32).sqrt());

        Self {
            cfg,
            tokenizer,
            tok_emb,
            layers,
            out_shards,
            rows_per_shard,
            out_bias,
            readout_bank,
            logit_scale_inv,
            expert_logit_scale,
            total_steps: AtomicU64::new(0),
            anneal_horizon_steps: AtomicU64::new(1_000_000),
        }
    }

    pub fn new_context(&self) -> ThreadContext {
        ThreadContext::new(&self.cfg)
    }

    pub fn set_anneal_horizon(&self, total_train_steps: u64) {
        self.anneal_horizon_steps
            .store(total_train_steps.max(10_000), Ordering::Relaxed);
    }

    #[inline(always)]
    pub fn current_flip_threshold(&self) -> i8 {
        let t_min = self.cfg.flip_threshold as i64;
        let t_max = self.cfg.flip_threshold_max as i64;
        let horizon = self.anneal_horizon_steps.load(Ordering::Relaxed);
        if t_max <= t_min || horizon == 0 {
            return self.cfg.flip_threshold;
        }
        let steps = self.total_steps.load(Ordering::Relaxed);
        let prog = steps.min(horizon) as i64;
        let span = t_max - t_min;
        let cur = t_min + (span * prog) / (horizon as i64);
        cur.clamp(8, 124) as i8
    }

    pub fn reset_diagnostics(&self) {
        for layer in &self.layers {
            layer.router.reset_stats();
        }
    }

    /// Concurrent, zero-allocation forward pass on `input_token` (`0..vocab_size`).
    /// Writes results directly into `ctx.main_logits` and `ctx.fused_logits`.
    pub fn forward_token_with_ctx(
        &self,
        ctx: &mut ThreadContext,
        input_token: u16,
        update_router_stats: bool,
    ) {
        let d = self.cfg.d_bits;
        let v = self.cfg.vocab_size;
        let tok_idx = (input_token as usize).min(v - 1);
        ctx.x_buf.fill(0);

        // 1. Order-sensitive HDC n-gram token binding (pure AND/OR/rotate/add)
        let e0 = &self.tok_emb[tok_idx];
        e0.add_to_i32(&mut ctx.x_buf, 4);
        if ctx.has_prev >= 1 {
            let e1 = &self.tok_emb[(ctx.prev_tokens[0] as usize).min(v - 1)];
            e0.bind_rotated_into(e1, 17, &mut ctx.hdc_bi);
            ctx.hdc_bi.add_to_i32(&mut ctx.x_buf, 4);
        }
        if ctx.has_prev >= 2 {
            let e2 = &self.tok_emb[(ctx.prev_tokens[1] as usize).min(v - 1)];
            ctx.hdc_bi.bind_rotated_into(e2, 43, &mut ctx.hdc_tri);
            ctx.hdc_tri.add_to_i32(&mut ctx.x_buf, 4);
        }
        if ctx.has_prev >= 3 {
            let e3 = &self.tok_emb[(ctx.prev_tokens[2] as usize).min(v - 1)];
            ctx.hdc_tri.bind_rotated_into(e3, 89, &mut ctx.hdc_quad);
            ctx.hdc_quad.add_to_i32(&mut ctx.x_buf, 3);
        }

        ctx.prev_tokens[2] = ctx.prev_tokens[1];
        ctx.prev_tokens[1] = ctx.prev_tokens[0];
        ctx.prev_tokens[0] = input_token;
        ctx.has_prev = (ctx.has_prev + 1).min(3);

        // 2. Stack of O(1) Gated Delta-Rule Matrix State + 64-bit LSH Sparse Experts
        let use_homeo = self.cfg.use_homeostasis;
        let mut combined_q_hash = 0u64;
        let mut combined_k_hash = 0u64;

        for (l, layer) in self.layers.iter().enumerate() {
            let lcache = &mut ctx.layer_caches[l];
            let lstate = &mut ctx.layer_states[l];

            lcache.a_pre.quantize_from_i32(&ctx.x_buf, 2);
            {
                let sw = layer.state_w.read().unwrap();
                lstate.step_delta(&sw, &lcache.a_pre, &mut ctx.y_state_buf);
            }
            let (kh, qh) = lstate.latest_kq_hashes();
            combined_k_hash ^= kh.rotate_left(7);
            combined_q_hash ^= qh.rotate_left(11);

            for j in 0..d {
                ctx.mix_buf[j] = ctx.x_buf[j] + (ctx.y_state_buf[j] << 1);
            }
            lcache.a_in.quantize_from_i32(&ctx.mix_buf, 2);

            let lsh_code = layer.router.route(
                &lcache.a_in,
                qh,
                use_homeo,
                update_router_stats,
                &mut lcache.selected_experts,
            );
            combined_q_hash ^= lsh_code;

            lcache.ffn_pred.fill(0);
            for (slot_i, &exp_id) in lcache.selected_experts.iter().enumerate() {
                let exp = layer.experts[exp_id].lock().unwrap();
                let (up, un) = exp.forward(
                    &lcache.a_in,
                    &mut lcache.ffn_pred,
                    &mut lcache.u_pre[slot_i],
                );
                lcache.u_pos[slot_i] = up;
                lcache.u_neg[slot_i] = un;
            }

            for j in 0..d {
                let next_x = ctx.mix_buf[j] + lcache.ffn_pred[j];
                ctx.x_buf[j] = next_x;
                lcache.h_out[j] = next_x;
            }
        }

        ctx.last_semantic_q_hash = combined_q_hash;
        ctx.last_semantic_k_hash = combined_k_hash;

        // 3. Backbone Output Head (`OUT_SHARDS` sharded RwLocks + lock-free atomic biases)
        ctx.a_out.quantize_from_i32(&ctx.x_buf, 2);
        let rps = self.rows_per_shard;
        for (s_idx, shard_lock) in self.out_shards.iter().enumerate() {
            let base_c = s_idx * rps;
            if base_c >= v {
                break;
            }
            let end_c = (base_c + rps).min(v);
            let shard = shard_lock.read().unwrap();
            for c in base_c..end_c {
                let dot = shard.row_dot(c - base_c, &ctx.a_out) as f32;
                let bias = (self.out_bias[c].load(Ordering::Relaxed) as f32) * (1.0 / 2048.0);
                ctx.main_logits[c] = dot * self.logit_scale_inv + bias;
            }
        }

        // 4. Sparse-to-Logit Readout (Direct Active Expert Heads + 4-Way Heavy-Hitter Bank)
        if self.cfg.use_sparse_readout {
            if let Some(last_layer) = self.layers.last() {
                let lcache = ctx.layer_caches.last().unwrap();
                for (slot_i, &exp_id) in lcache.selected_experts.iter().enumerate() {
                    let exp = last_layer.experts[exp_id].lock().unwrap();
                    if let Some(ref w_logit) = exp.w_logit {
                        w_logit.add_logits(
                            lcache.u_pos[slot_i],
                            lcache.u_neg[slot_i],
                            self.expert_logit_scale,
                            &mut ctx.main_logits,
                        );
                    }
                }
            }

            self.readout_bank.forward_add(
                &mut ctx.readout_state,
                input_token,
                combined_q_hash,
                &mut ctx.main_logits,
            );
        }

        // 5. Dual-Path Surprise-Gated Episodic Scratchpad
        ctx.scratchpad.push_input(input_token);
        ctx.fused_logits.copy_from_slice(&ctx.main_logits);
        if self.cfg.use_scratchpad {
            ctx.scratchpad
                .apply_to_logits(ctx.last_semantic_q_hash, &mut ctx.fused_logits);
        }
    }

    /// Numerically stable in-place softmax over arbitrary `vocab_size`, returning `argmax`.
    #[inline]
    pub fn softmax_slice(logits: &[f32], probs_out: &mut [f32]) -> u16 {
        let mut max_l = f32::NEG_INFINITY;
        let mut argmax = 0usize;
        for (i, &l) in logits.iter().enumerate() {
            if l > max_l {
                max_l = l;
                argmax = i;
            }
        }
        let mut sum = 0.0f32;
        for (p, &l) in probs_out.iter_mut().zip(logits.iter()) {
            let e = (l - max_l).exp();
            *p = e;
            sum += e;
        }
        let inv = 1.0 / sum.max(1e-30);
        for p in probs_out.iter_mut() {
            *p *= inv;
        }
        argmax as u16
    }

    /// Concurrent online training step (`input_token -> target_token`) against ONE shared `&self`.
    pub fn train_step_with_ctx(
        &self,
        ctx: &mut ThreadContext,
        input_token: u16,
        target_token: u16,
    ) -> StepMetrics {
        let v = self.cfg.vocab_size;
        let t_idx = (target_token as usize).min(v - 1);

        self.forward_token_with_ctx(ctx, input_token, true);
        let _ = Self::softmax_slice(&ctx.main_logits, &mut ctx.main_probs);
        let pred_token = Self::softmax_slice(&ctx.fused_logits, &mut ctx.fused_probs);

        let p_main_t = ctx.main_probs[t_idx].max(1e-12);
        let p_fused_t = ctx.fused_probs[t_idx].max(1e-12);
        let main_bits = -(p_main_t.log2()) as f64;
        let bits = -(p_fused_t.log2()) as f64;

        if self.cfg.use_scratchpad {
            ctx.scratchpad
                .observe_target(ctx.last_semantic_k_hash, target_token, main_bits as f32);
        }

        if self.cfg.use_sparse_readout {
            self.readout_bank
                .update_local(&ctx.readout_state, &ctx.main_probs, target_token);
        }

        let step_num = self.total_steps.fetch_add(1, Ordering::Relaxed);
        let flip_thr = self.current_flip_threshold();
        let bias_scale = if flip_thr > 80 {
            8.0
        } else if flip_thr > 56 {
            12.0
        } else {
            16.0
        };

        // 1. Sparse atomic bias update (only classes with p >= 0.002 or target -> 50x fewer atomics at V=4096!)
        //    + collect top-8 competing wrong tokens
        const TOP_NEG: usize = 8;
        let mut top_neg: [(f32, u16); TOP_NEG] = [(0.0, 0); TOP_NEG];
        let mut neg_min = 0.0f32;

        // Always update true target bias
        {
            let g_t = ((1.0 - p_main_t) * bias_scale).round() as i32;
            if g_t != 0 {
                let prev = self.out_bias[t_idx].load(Ordering::Relaxed);
                self.out_bias[t_idx]
                    .store((prev + g_t).clamp(-12_288, 12_288), Ordering::Relaxed);
            }
        }

        for c in 0..v {
            if c == t_idx {
                continue;
            }
            let p = ctx.main_probs[c];
            if p >= 0.002 {
                let g_bias = (-p * bias_scale).round() as i32;
                if g_bias != 0 {
                    let prev = self.out_bias[c].load(Ordering::Relaxed);
                    self.out_bias[c]
                        .store((prev + g_bias).clamp(-12_288, 12_288), Ordering::Relaxed);
                }
            }
            if p > neg_min {
                let mut pos = TOP_NEG - 1;
                while pos > 0 && p > top_neg[pos - 1].0 {
                    top_neg[pos] = top_neg[pos - 1];
                    pos -= 1;
                }
                top_neg[pos] = (p, c as u16);
                neg_min = top_neg[TOP_NEG - 1].0;
            }
        }

        // 2. Balanced zero-DC contrast for sharded `out_head` & active final-layer `ExpertLogitHead`
        let mut sparse_errors: [SparseError; TOP_NEG + 1] = [SparseError {
            class_id: 0,
            grad: 0,
        }; TOP_NEG + 1];
        let mut num_err = 0usize;
        let rps = self.rows_per_shard;

        if p_main_t < 0.92 {
            let pos_err = 1.0 - p_main_t;
            let pos_step = ((pos_err * 10.0).round() as i32).clamp(1, 10) as i8;
            let pos_grad = ((pos_err * 127.0).round() as i32).clamp(1, 127) as i16;

            {
                let mut shard = self.out_shards[t_idx / rps].write().unwrap();
                shard.update_row(t_idx % rps, &ctx.a_out, pos_step, flip_thr);
            }
            sparse_errors[num_err] = SparseError {
                class_id: target_token,
                grad: pos_grad,
            };
            num_err += 1;

            let mut neg_budget = pos_step as i32;
            for &(p, c_u16) in &top_neg {
                if neg_budget <= 0 || p < 0.01 {
                    break;
                }
                let raw = ((p * 10.0).round() as i32).clamp(1, neg_budget);
                neg_budget -= raw;
                let neg_grad = ((p * 127.0).round() as i32).clamp(1, 127) as i16;
                let ci = c_u16 as usize;
                {
                    let mut shard = self.out_shards[ci / rps].write().unwrap();
                    shard.update_row(ci % rps, &ctx.a_out, -(raw as i8), flip_thr);
                }
                sparse_errors[num_err] = SparseError {
                    class_id: c_u16,
                    grad: -neg_grad,
                };
                num_err += 1;
            }

            if self.cfg.use_sparse_readout {
                if let Some(last_layer) = self.layers.last() {
                    let lcache = ctx.layer_caches.last().unwrap();
                    for (slot_i, &exp_id) in lcache.selected_experts.iter().enumerate() {
                        let u_pos = lcache.u_pos[slot_i];
                        let u_neg = lcache.u_neg[slot_i];
                        let mut exp = last_layer.experts[exp_id].lock().unwrap();
                        if let Some(ref mut w_logit) = exp.w_logit {
                            for e_idx in 0..num_err {
                                let err = sparse_errors[e_idx];
                                let st = (err.grad >> 4).clamp(-8, 8) as i8;
                                if st != 0 {
                                    w_logit.update_class(
                                        err.class_id as usize,
                                        u_pos,
                                        u_neg,
                                        st,
                                        flip_thr,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. Combined DFA + Local Predictive Coding
        if (self.cfg.use_dfa || self.cfg.use_local_pc) && num_err > 0 && p_main_t < 0.78 {
            let errs = &sparse_errors[..num_err];
            let d = self.cfg.d_bits;
            let num_layers = self.layers.len();
            let l = (step_num as usize) % num_layers;

            if self.cfg.use_dfa {
                project_residual_dfa_sharded(l, &self.out_shards, rps, errs, &mut ctx.delta_buf);
            } else {
                ctx.delta_buf.fill(0);
            }

            if self.cfg.use_local_pc {
                if l + 1 < num_layers {
                    for j in 0..d {
                        let target_h = ctx.layer_caches[l + 1].h_out[j];
                        let pred_h = ctx.layer_caches[l].h_out[j];
                        let e_local = (target_h - pred_h).clamp(-64, 64);
                        ctx.delta_buf[j] += e_local >> 1;
                    }
                } else {
                    let target_emb = &self.tok_emb[t_idx];
                    let tp = target_emb.pos_words();
                    let tn = target_emb.neg_words();
                    for j in 0..d {
                        let w = j >> 6;
                        let bit = j & 63;
                        let tgt = if (tp[w] >> bit) & 1 != 0 {
                            32
                        } else if (tn[w] >> bit) & 1 != 0 {
                            -32
                        } else {
                            0
                        };
                        let pred = ctx.layer_caches[l].h_out[j].clamp(-64, 64);
                        let e_local = (tgt - pred).clamp(-64, 64);
                        ctx.delta_buf[j] += e_local >> 1;
                    }
                }
            }

            let mut abs_sum: u32 = 0;
            for j in 0..d {
                abs_sum += ctx.delta_buf[j].unsigned_abs();
            }
            let mean_d = (abs_sum / (d as u32)) as i32;
            let d_thresh = (mean_d + (mean_d >> 1)).max(24);

            let layer = &self.layers[l];
            let lcache = &ctx.layer_caches[l];

            {
                let mut sw = layer.state_w.write().unwrap();
                sw.update_projections(
                    &lcache.a_pre,
                    &ctx.delta_buf,
                    d_thresh + (d_thresh >> 1),
                    flip_thr,
                );
            }

            let mut delta_u = [0i32; EXPERT_DIM];
            for (slot_i, &exp_id) in lcache.selected_experts.iter().enumerate() {
                let u_pos = lcache.u_pos[slot_i];
                let u_neg = lcache.u_neg[slot_i];
                let mut expert_guard = layer.experts[exp_id].lock().unwrap();
                let expert = &mut *expert_guard;

                if !expert.w_down_acc.is_empty() && (u_pos | u_neg) != 0 {
                    for j in 0..d {
                        let dj = ctx.delta_buf[j];
                        if dj.abs() >= d_thresh {
                            let step = (dj >> 5).clamp(-5, 5) as i8;
                            if step != 0 {
                                update_ternary_u64_sparse(
                                    &mut expert.w_down_pos[j],
                                    &mut expert.w_down_neg[j],
                                    &mut expert.w_down_acc[j],
                                    u_pos,
                                    u_neg,
                                    step,
                                    flip_thr,
                                );
                            }
                        }
                    }
                }

                if self.cfg.use_dfa {
                    project_dfa_64(l, exp_id, errs, &mut delta_u);
                    let mut u_abs_sum: u32 = 0;
                    for &du in &delta_u {
                        u_abs_sum += du.unsigned_abs();
                    }
                    let u_mean = (u_abs_sum >> 6) as i32;
                    let u_thresh = (u_mean + (u_mean >> 1)).max(28);

                    let u_pre = &lcache.u_pre[slot_i];
                    for r in 0..EXPERT_DIM {
                        if u_pre[r].abs() > 96 {
                            continue;
                        }
                        let dr = delta_u[r];
                        if dr.abs() >= u_thresh {
                            let step = (dr >> 5).clamp(-5, 5) as i8;
                            if step != 0 {
                                expert.w_up.update_row(r, &lcache.a_in, step, flip_thr);
                            }
                        }
                    }
                }
            }
        }

        StepMetrics {
            bits,
            main_bits,
            pred_token,
        }
    }

    pub fn eval_step_with_ctx(
        &self,
        ctx: &mut ThreadContext,
        input_token: u16,
        target_token: u16,
    ) -> StepMetrics {
        let v = self.cfg.vocab_size;
        let t_idx = (target_token as usize).min(v - 1);

        self.forward_token_with_ctx(ctx, input_token, false);
        let _ = Self::softmax_slice(&ctx.main_logits, &mut ctx.main_probs);
        let pred_token = Self::softmax_slice(&ctx.fused_logits, &mut ctx.fused_probs);

        let p_main_t = ctx.main_probs[t_idx].max(1e-12);
        let p_fused_t = ctx.fused_probs[t_idx].max(1e-12);
        let main_bits = -(p_main_t.log2()) as f64;
        let bits = -(p_fused_t.log2()) as f64;

        if self.cfg.use_scratchpad {
            ctx.scratchpad
                .observe_target(ctx.last_semantic_k_hash, target_token, main_bits as f32);
        }

        StepMetrics {
            bits,
            main_bits,
            pred_token,
        }
    }

    /// Evaluates exact **Bits-per-Byte (BPB)** over raw UTF-8 `data` using the model's tokenizer.
    /// Returns `(val_bpb, main_bpb, top1_token_acc_pct)`.
    pub fn evaluate_bytes(&self, data: &[u8]) -> (f64, f64, f64) {
        let tokens = self.tokenizer.encode(data);
        if tokens.len() < 2 || data.len() < 2 {
            return (8.0, 8.0, 0.0);
        }
        let mut ctx = self.new_context();
        let mut total_bits = 0.0f64;
        let mut total_main_bits = 0.0f64;
        let mut correct = 0u64;
        let steps = tokens.len() - 1;
        // Exact UTF-8 bytes predicted (all tokens from index 1..tokens.len())
        let first_tok_bytes = self.tokenizer.token_bytes(tokens[0]).len();
        let predicted_bytes = data.len().saturating_sub(first_tok_bytes).max(1) as f64;

        for i in 0..steps {
            let m = self.eval_step_with_ctx(&mut ctx, tokens[i], tokens[i + 1]);
            total_bits += m.bits;
            total_main_bits += m.main_bits;
            if m.pred_token == tokens[i + 1] {
                correct += 1;
            }
        }
        (
            total_bits / predicted_bytes,
            total_main_bits / predicted_bytes,
            100.0 * (correct as f64) / (steps as f64),
        )
    }

    pub fn memory_report(&self) -> MemoryReport {
        let emb_params = self.cfg.vocab_size * self.cfg.d_bits;
        let out_params = self.cfg.vocab_size * self.cfg.d_bits;
        let layer_params: usize = self.layers.iter().map(|l| l.param_count()).sum();
        let readout_params = if self.cfg.use_sparse_readout {
            self.readout_bank.param_count()
        } else {
            0
        };
        let total_params = emb_params + out_params + layer_params + readout_params;

        let active_qkv_params = self.cfg.num_layers * (3 * self.cfg.d_bits * 64);
        let active_expert_params =
            self.cfg.num_layers * self.cfg.top_k * (2 * EXPERT_DIM * self.cfg.d_bits);
        let active_readout_params = if self.cfg.use_sparse_readout {
            self.cfg.top_k * (self.cfg.vocab_size * EXPERT_DIM) + (4 * 60 + 4 * 12)
        } else {
            0
        };
        let active_params_per_token =
            self.cfg.d_bits + out_params + active_qkv_params + active_expert_params + active_readout_params;

        let emb_bytes: usize = self.tok_emb.iter().map(|v| v.memory_bytes()).sum();
        let out_w_bytes: usize = self
            .out_shards
            .iter()
            .map(|s| s.read().unwrap().weight_bytes())
            .sum();
        let weight_bytes = emb_bytes
            + out_w_bytes
            + self.cfg.vocab_size * 4
            + self.layers.iter().map(|l| l.weight_bytes()).sum::<usize>();

        let out_acc_bytes: usize = self
            .out_shards
            .iter()
            .map(|s| s.read().unwrap().acc_bytes())
            .sum();
        let acc_bytes = out_acc_bytes + self.layers.iter().map(|l| l.acc_bytes()).sum::<usize>();

        let readout_bank_bytes = if self.cfg.use_sparse_readout {
            self.readout_bank.memory_bytes()
        } else {
            0
        };

        let router_bytes: usize = self.layers.iter().map(|l| l.router.memory_bytes()).sum();
        let per_thread_ctx_bytes = self.new_context().memory_bytes();

        MemoryReport {
            total_params,
            active_params_per_token,
            weight_bytes,
            acc_bytes,
            readout_bank_bytes,
            router_bytes,
            per_thread_ctx_bytes,
        }
    }

    pub fn avg_routing_entropy(&self) -> f64 {
        let sum: f64 = self.layers.iter().map(|l| l.router.normalized_entropy()).sum();
        sum / (self.layers.len() as f64)
    }

    pub fn min_active_experts(&self) -> usize {
        self.layers
            .iter()
            .map(|l| l.router.active_experts_count())
            .min()
            .unwrap_or(0)
    }
}
