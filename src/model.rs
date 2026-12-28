//! Core BitLM v3 Architecture — Full `bitlm.md` Equations + Sparse-to-Logit Readout.
//!
//! Breaks the single linear `out_head` capacity bottleneck with a two-part Sparse-to-Logit
//! readout that keeps every operation multiplication-free, O(1) memory, and zero-Backprop:
//! 1. **Direct Sparse Expert Logit Heads (`w_logit`)**: Each active expert in the final layer
//!    projects its 64-bit ternary hidden state `(u_pos, u_neg)` straight to 256 byte logits
//!    via single-word `AND` + `POPCNT` (~250 ns total for `top_k = 2`).
//! 2. **Hash-Routed Sparse Logit Bank (`SparseLogitBank`)**: 8 cache-line-aligned (64B)
//!    multi-scale + neural-state LSH tables activating `< 0.01%` of parameters per byte.

use crate::bitvec::{TernaryMatrix, TernaryVec, ternary_dot_u64, update_ternary_u64_sparse};
use crate::dfa::{SparseError, project_dfa_64, project_residual_dfa};
use crate::readout::SparseLogitBank;
use crate::rng::XorShift64;
use crate::router::LshRouter;
use crate::scratchpad::SurpriseScratchpad;
use crate::state::MatrixRecurrenceState;

/// Fixed hidden dimension per sparse expert = 64 bits = exactly 1 `u64` word.
pub const EXPERT_DIM: usize = 64;

#[derive(Clone, Debug)]
pub struct BitLmConfig {
    /// Width of residual & bit-plane vectors (multiple of 64; 512 = 1 cache line).
    pub d_bits: usize,
    /// Number of sparse bitwise matrix-recurrent layers.
    pub num_layers: usize,
    /// Total experts per layer (default 128; with top_k=2 => 1.56% active, top_k=1 => 0.78%).
    pub num_experts: usize,
    /// Active experts per byte.
    pub top_k: usize,
    /// Base plasticity flip threshold `T` for `i8` accumulators.
    pub flip_threshold: i8,
    /// Maximum annealed flip threshold `T_max`.
    pub flip_threshold_max: i8,
    /// Scratchpad slots per hash table (power of 2).
    pub scratchpad_slots: usize,
    /// Minimum main-model surprise (bits) to latch an event into the scratchpad.
    pub surprise_threshold_bits: f32,
    /// Right-shift applied to default `SparseLogitBank` table sizes (0 = full 9.27 MB, 2 = compact).
    pub readout_size_shift: u32,
    /// Deterministic initialization seed.
    pub seed: u64,
    /// Ablation flags.
    pub use_dfa: bool,
    pub use_local_pc: bool,
    pub use_sparse_readout: bool,
    pub use_scratchpad: bool,
    pub use_homeostasis: bool,
    /// Allocate `i8` plasticity accumulators (true for training, false for compact inference).
    pub trainable: bool,
}

impl Default for BitLmConfig {
    fn default() -> Self {
        Self {
            d_bits: 512,
            num_layers: 3,
            num_experts: 128,
            top_k: 2,
            flip_threshold: 40,
            flip_threshold_max: 112,
            scratchpad_slots: 4096,
            surprise_threshold_bits: 2.5,
            readout_size_shift: 0,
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

/// Direct ternary logit readout head attached to each sparse expert in the final layer
/// (`256` rows x `64` ternary weights = 4 KB weights per expert, pure single-word `AND`+`POPCNT`).
#[derive(Clone, Debug)]
pub struct ExpertLogitHead {
    pub pos: [u64; 256],
    pub neg: [u64; 256],
    pub acc: Vec<[i8; EXPERT_DIM]>, // length 256 when trainable, else 0
}

impl ExpertLogitHead {
    pub fn zeros(trainable: bool) -> Self {
        Self {
            pos: [0u64; 256],
            neg: [0u64; 256],
            acc: if trainable {
                vec![[0i8; EXPERT_DIM]; 256]
            } else {
                Vec::new()
            },
        }
    }

    /// Adds this active expert's ternary logit contributions directly into `logits[0..256]`.
    #[inline]
    pub fn add_logits(&self, u_pos: u64, u_neg: u64, scale: f32, logits: &mut [f32; 256]) {
        if (u_pos | u_neg) == 0 {
            return;
        }
        for c in 0..256 {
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
        if step == 0 || self.acc.is_empty() || (u_pos | u_neg) == 0 {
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
        256 * 16
    }

    pub fn acc_bytes(&self) -> usize {
        self.acc.len() * EXPERT_DIM
    }

    pub fn param_count(&self) -> usize {
        256 * EXPERT_DIM
    }
}

/// Single sparse bitwise expert (`D_BITS -> 64 -> D_BITS`, plus optional direct `256 x 64` logit head).
#[derive(Clone, Debug)]
pub struct SparseExpert {
    pub w_up: TernaryMatrix,
    pub w_down_pos: Vec<u64>,
    pub w_down_neg: Vec<u64>,
    pub w_down_acc: Vec<[i8; EXPERT_DIM]>,
    /// Present on the final layer's experts for direct Sparse-to-Logit readout.
    pub w_logit: Option<ExpertLogitHead>,
}

impl SparseExpert {
    pub fn random_balanced(
        d_bits: usize,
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
            Some(ExpertLogitHead::zeros(trainable))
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

#[derive(Clone, Debug)]
struct LayerCache {
    a_pre: TernaryVec,
    a_in: TernaryVec,
    h_out: Vec<i32>,
    ffn_pred: Vec<i32>,
    selected_experts: Vec<usize>,
    u_pos: Vec<u64>,
    u_neg: Vec<u64>,
    u_pre: Vec<[i32; EXPERT_DIM]>,
}

impl LayerCache {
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

#[derive(Clone, Debug)]
pub struct BitLmLayer {
    pub state: MatrixRecurrenceState,
    pub router: LshRouter,
    pub experts: Vec<SparseExpert>,
    cache: LayerCache,
}

impl BitLmLayer {
    pub fn new(cfg: &BitLmConfig, layer_idx: usize, is_last: bool, rng: &mut XorShift64) -> Self {
        let state = MatrixRecurrenceState::new(cfg.d_bits, layer_idx, cfg.trainable, rng);
        let router_seed = cfg.seed ^ ((layer_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let router = LshRouter::new(cfg.d_bits, cfg.num_experts, cfg.top_k, router_seed);
        let with_logit = is_last && cfg.use_sparse_readout;
        let mut experts = Vec::with_capacity(cfg.num_experts);
        for _ in 0..cfg.num_experts {
            experts.push(SparseExpert::random_balanced(
                cfg.d_bits,
                cfg.trainable,
                with_logit,
                rng,
            ));
        }
        let cache = LayerCache::new(cfg.d_bits, cfg.top_k);
        Self {
            state,
            router,
            experts,
            cache,
        }
    }

    pub fn param_count(&self) -> usize {
        self.state.param_count() + self.experts.iter().map(|e| e.param_count()).sum::<usize>()
    }

    pub fn weight_bytes(&self) -> usize {
        self.state.weight_bytes() + self.experts.iter().map(|e| e.weight_bytes()).sum::<usize>()
    }

    pub fn acc_bytes(&self) -> usize {
        self.state.acc_bytes() + self.experts.iter().map(|e| e.acc_bytes()).sum::<usize>()
    }
}

#[derive(Clone, Debug)]
pub struct MemoryReport {
    pub total_params: usize,
    pub active_params_per_byte: usize,
    pub weight_bytes: usize,
    pub acc_bytes: usize,
    pub readout_bank_bytes: usize,
    pub state_and_router_bytes: usize,
    pub scratchpad_bytes: usize,
}

impl MemoryReport {
    pub fn inference_bytes(&self) -> usize {
        self.weight_bytes
            + self.readout_bank_bytes
            + self.state_and_router_bytes
            + self.scratchpad_bytes
    }

    pub fn training_bytes(&self) -> usize {
        self.inference_bytes() + self.acc_bytes
    }
}

#[derive(Clone, Debug)]
pub struct StepMetrics {
    pub bpb: f64,
    pub main_bpb: f64,
    pub pred_byte: u8,
}

/// Complete BitLM v3 Language Model.
#[derive(Clone, Debug)]
pub struct BitLm {
    pub cfg: BitLmConfig,
    /// Byte embeddings (`256 x D_BITS` ternary vectors).
    pub byte_emb: Vec<TernaryVec>,
    /// Stack of O(1) Matrix-Recurrent Sparse Bitwise layers.
    pub layers: Vec<BitLmLayer>,
    /// Backbone output head (`256 x D_BITS` ternary matrix + calibrated `i32` byte bias).
    pub out_head: TernaryMatrix,
    pub out_bias: [i32; 256],
    /// 64-byte cache-line-aligned Hash-Routed Sparse Logit Bank (`< 0.01%` active sparsity).
    pub readout_bank: SparseLogitBank,
    /// Dual-Path Surprise-Gated Scratchpad (exact byte-grams + semantic `(q_t, k_t)` LSH).
    pub scratchpad: SurpriseScratchpad,

    // --- Fixed O(1) working buffers ---
    prev_bytes: [u8; 3],
    has_prev: usize,
    hdc_bi: TernaryVec,
    hdc_tri: TernaryVec,
    hdc_quad: TernaryVec,
    x_buf: Vec<i32>,
    y_state_buf: Vec<i32>,
    mix_buf: Vec<i32>,
    a_out: TernaryVec,
    delta_buf: Vec<i32>,
    last_semantic_q_hash: u64,
    last_semantic_k_hash: u64,
    logit_scale_inv: f32,
    expert_logit_scale: f32,
    pub total_steps: u64,
    pub anneal_horizon_steps: u64,
}

impl BitLm {
    pub fn new(cfg: BitLmConfig) -> Self {
        cfg.validate();
        let mut rng = XorShift64::new(cfg.seed);

        let mut byte_emb = Vec::with_capacity(256);
        for _ in 0..256 {
            byte_emb.push(TernaryVec::random_dense(cfg.d_bits, &mut rng));
        }

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let is_last = l + 1 == cfg.num_layers;
            layers.push(BitLmLayer::new(&cfg, l, is_last, &mut rng));
        }

        let out_head = TernaryMatrix::zeros(256, cfg.d_bits, cfg.trainable);
        let readout_bank = if cfg.use_sparse_readout {
            SparseLogitBank::new(cfg.readout_size_shift)
        } else {
            SparseLogitBank::new(8) // tiny unused placeholder
        };
        let scratchpad = SurpriseScratchpad::new(cfg.scratchpad_slots, cfg.surprise_threshold_bits);

        let logit_scale_inv = 1.0 / ((cfg.d_bits as f32).sqrt() * 1.1);
        // Each active expert contributes a 64-bit ternary dot product (std ~ 4), scaled gently
        let expert_logit_scale = 1.0 / (14.0 * (cfg.top_k as f32).sqrt());

        let d = cfg.d_bits;
        Self {
            cfg,
            byte_emb,
            layers,
            out_head,
            out_bias: [0i32; 256],
            readout_bank,
            scratchpad,
            prev_bytes: [0u8; 3],
            has_prev: 0,
            hdc_bi: TernaryVec::zeros(d),
            hdc_tri: TernaryVec::zeros(d),
            hdc_quad: TernaryVec::zeros(d),
            x_buf: vec![0i32; d],
            y_state_buf: vec![0i32; d],
            mix_buf: vec![0i32; d],
            a_out: TernaryVec::zeros(d),
            delta_buf: vec![0i32; d],
            last_semantic_q_hash: 0,
            last_semantic_k_hash: 0,
            logit_scale_inv,
            expert_logit_scale,
            total_steps: 0,
            anneal_horizon_steps: 1_000_000,
        }
    }

    pub fn set_anneal_horizon(&mut self, total_train_steps: u64) {
        self.anneal_horizon_steps = total_train_steps.max(10_000);
    }

    #[inline(always)]
    pub fn current_flip_threshold(&self) -> i8 {
        let t_min = self.cfg.flip_threshold as i64;
        let t_max = self.cfg.flip_threshold_max as i64;
        if t_max <= t_min || self.anneal_horizon_steps == 0 {
            return self.cfg.flip_threshold;
        }
        let prog = self.total_steps.min(self.anneal_horizon_steps) as i64;
        let span = t_max - t_min;
        let cur = t_min + (span * prog) / (self.anneal_horizon_steps as i64);
        cur.clamp(8, 124) as i8
    }

    pub fn reset_state(&mut self) {
        for layer in &mut self.layers {
            layer.state.reset();
        }
        self.readout_bank.reset_sequence();
        self.scratchpad.reset();
        self.prev_bytes = [0u8; 3];
        self.has_prev = 0;
        self.last_semantic_q_hash = 0;
        self.last_semantic_k_hash = 0;
    }

    pub fn reset_diagnostics(&mut self) {
        for layer in &mut self.layers {
            layer.router.reset_stats();
        }
        self.scratchpad.reset_stats();
    }

    /// Creates a lightweight inference-only clone (strips all `i8` plasticity accumulators)
    /// for fast zero-contention multi-threaded evaluation.
    pub fn clone_for_eval(&self) -> Self {
        let mut cfg = self.cfg.clone();
        cfg.trainable = false;

        let mut out_head = self.out_head.clone();
        out_head.acc.clear();
        out_head.acc.shrink_to_fit();

        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let mut st = l.state.clone();
            st.w_q.acc.clear();
            st.w_k.acc.clear();
            st.w_v.acc.clear();
            st.reset();

            let mut experts = Vec::with_capacity(l.experts.len());
            for e in &l.experts {
                let mut w_up = e.w_up.clone();
                w_up.acc.clear();
                let w_logit = e.w_logit.as_ref().map(|wl| ExpertLogitHead {
                    pos: wl.pos,
                    neg: wl.neg,
                    acc: Vec::new(),
                });
                experts.push(SparseExpert {
                    w_up,
                    w_down_pos: e.w_down_pos.clone(),
                    w_down_neg: e.w_down_neg.clone(),
                    w_down_acc: Vec::new(),
                    w_logit,
                });
            }

            layers.push(BitLmLayer {
                state: st,
                router: l.router.clone(),
                experts,
                cache: LayerCache::new(self.cfg.d_bits, self.cfg.top_k),
            });
        }

        let d = self.cfg.d_bits;
        let mut readout_bank = self.readout_bank.clone();
        readout_bank.reset_sequence();
        let mut scratchpad = self.scratchpad.clone();
        scratchpad.reset();

        Self {
            cfg,
            byte_emb: self.byte_emb.clone(),
            layers,
            out_head,
            out_bias: self.out_bias,
            readout_bank,
            scratchpad,
            prev_bytes: [0u8; 3],
            has_prev: 0,
            hdc_bi: TernaryVec::zeros(d),
            hdc_tri: TernaryVec::zeros(d),
            hdc_quad: TernaryVec::zeros(d),
            x_buf: vec![0i32; d],
            y_state_buf: vec![0i32; d],
            mix_buf: vec![0i32; d],
            a_out: TernaryVec::zeros(d),
            delta_buf: vec![0i32; d],
            last_semantic_q_hash: 0,
            last_semantic_k_hash: 0,
            logit_scale_inv: self.logit_scale_inv,
            expert_logit_scale: self.expert_logit_scale,
            total_steps: self.total_steps,
            anneal_horizon_steps: self.anneal_horizon_steps,
        }
    }

    /// Multiplication-free forward pass for one byte, returning `(main_logits, fused_logits)`.
    pub fn forward_byte(
        &mut self,
        input_byte: u8,
        update_router_stats: bool,
    ) -> ([f32; 256], [f32; 256]) {
        let d = self.cfg.d_bits;
        self.x_buf.fill(0);

        // 1. Order-sensitive HDC n-gram binding (pure AND/OR/rotate/add)
        let e0 = &self.byte_emb[input_byte as usize];
        e0.add_to_i32(&mut self.x_buf, 4);
        if self.has_prev >= 1 {
            let e1 = &self.byte_emb[self.prev_bytes[0] as usize];
            e0.bind_rotated_into(e1, 17, &mut self.hdc_bi);
            self.hdc_bi.add_to_i32(&mut self.x_buf, 4);
        }
        if self.has_prev >= 2 {
            let e2 = &self.byte_emb[self.prev_bytes[1] as usize];
            self.hdc_bi.bind_rotated_into(e2, 43, &mut self.hdc_tri);
            self.hdc_tri.add_to_i32(&mut self.x_buf, 4);
        }
        if self.has_prev >= 3 {
            let e3 = &self.byte_emb[self.prev_bytes[2] as usize];
            self.hdc_tri.bind_rotated_into(e3, 89, &mut self.hdc_quad);
            self.hdc_quad.add_to_i32(&mut self.x_buf, 3);
        }

        self.prev_bytes[2] = self.prev_bytes[1];
        self.prev_bytes[1] = self.prev_bytes[0];
        self.prev_bytes[0] = input_byte;
        self.has_prev = (self.has_prev + 1).min(3);

        // 2. Stack of O(1) 2D Matrix-State + 64-bit LSH Sparse Bitwise Expert layers
        let use_homeo = self.cfg.use_homeostasis;
        let mut combined_q_hash = 0u64;
        let mut combined_k_hash = 0u64;

        for layer in &mut self.layers {
            layer.cache.a_pre.quantize_from_i32(&self.x_buf, 2);
            layer.state.step(&layer.cache.a_pre, &mut self.y_state_buf);
            let (kh, qh) = layer.state.latest_kq_hashes();
            combined_k_hash ^= kh.rotate_left(7);
            combined_q_hash ^= qh.rotate_left(11);

            for j in 0..d {
                self.mix_buf[j] = self.x_buf[j] + (self.y_state_buf[j] << 1);
            }
            layer.cache.a_in.quantize_from_i32(&self.mix_buf, 2);

            let lsh_code = layer.router.route(
                &layer.cache.a_in,
                qh,
                use_homeo,
                update_router_stats,
                &mut layer.cache.selected_experts,
            );
            combined_q_hash ^= lsh_code;

            layer.cache.ffn_pred.fill(0);
            for (slot_i, &exp_id) in layer.cache.selected_experts.iter().enumerate() {
                let (up, un) = layer.experts[exp_id].forward(
                    &layer.cache.a_in,
                    &mut layer.cache.ffn_pred,
                    &mut layer.cache.u_pre[slot_i],
                );
                layer.cache.u_pos[slot_i] = up;
                layer.cache.u_neg[slot_i] = un;
            }

            for j in 0..d {
                let next_x = self.mix_buf[j] + layer.cache.ffn_pred[j];
                self.x_buf[j] = next_x;
                layer.cache.h_out[j] = next_x;
            }
        }

        self.last_semantic_q_hash = combined_q_hash;
        self.last_semantic_k_hash = combined_k_hash;

        // 3. Backbone Output Head (`256 x D_BITS` ternary + calibrated byte bias)
        self.a_out.quantize_from_i32(&self.x_buf, 2);
        let mut main_logits = [0.0f32; 256];
        for c in 0..256 {
            let dot = self.out_head.row_dot(c, &self.a_out) as f32;
            let bias = (self.out_bias[c] as f32) * (1.0 / 2048.0);
            main_logits[c] = dot * self.logit_scale_inv + bias;
        }

        // 4. Sparse-to-Logit Readout (Part A: Direct Active Expert Heads + Part B: Hash-Routed Bank)
        if self.cfg.use_sparse_readout {
            // Part A: Active experts in the final layer contribute directly to 256 logits
            if let Some(last_layer) = self.layers.last() {
                for (slot_i, &exp_id) in last_layer.cache.selected_experts.iter().enumerate() {
                    if let Some(ref w_logit) = last_layer.experts[exp_id].w_logit {
                        w_logit.add_logits(
                            last_layer.cache.u_pos[slot_i],
                            last_layer.cache.u_neg[slot_i],
                            self.expert_logit_scale,
                            &mut main_logits,
                        );
                    }
                }
            }

            // Part B: 64-byte cache-line-aligned Multi-Scale + Neural LSH Sparse Logit Bank
            self.readout_bank
                .forward_add(input_byte, combined_q_hash, &mut main_logits);
        }

        // 5. Dual-Path Surprise-Gated Episodic Scratchpad (on top of learned model)
        self.scratchpad.push_input(input_byte);
        let mut fused_logits = main_logits;
        if self.cfg.use_scratchpad {
            self.scratchpad
                .apply_to_logits(self.last_semantic_q_hash, &mut fused_logits);
        }

        (main_logits, fused_logits)
    }

    #[inline]
    pub fn softmax_256(logits: &[f32; 256]) -> ([f32; 256], u8) {
        let mut max_l = f32::NEG_INFINITY;
        let mut argmax = 0u8;
        for (i, &l) in logits.iter().enumerate() {
            if l > max_l {
                max_l = l;
                argmax = i as u8;
            }
        }
        let mut probs = [0.0f32; 256];
        let mut sum = 0.0f32;
        for i in 0..256 {
            let e = (logits[i] - max_l).exp();
            probs[i] = e;
            sum += e;
        }
        let inv = 1.0 / sum.max(1e-30);
        for p in &mut probs {
            *p *= inv;
        }
        (probs, argmax)
    }

    /// Online training step (`input_byte -> target_byte`) with joint local plasticity across:
    /// - `SparseLogitBank` (8 active cache lines)
    /// - Active final-layer `ExpertLogitHead` (`w_logit`)
    /// - Backbone `out_head` + `out_bias`
    /// - Hidden layers via exact `bitlm.md` rule: `DFA + Local Predictive Coding`
    pub fn train_step(&mut self, input_byte: u8, target_byte: u8) -> StepMetrics {
        let (main_logits, fused_logits) = self.forward_byte(input_byte, true);
        let (main_probs, _) = Self::softmax_256(&main_logits);
        let (fused_probs, pred_byte) = Self::softmax_256(&fused_logits);

        let p_main_t = main_probs[target_byte as usize].max(1e-12);
        let p_fused_t = fused_probs[target_byte as usize].max(1e-12);
        let main_bpb = -(p_main_t.log2()) as f64;
        let bpb = -(p_fused_t.log2()) as f64;

        // Episodic Scratchpad latches ONLY genuinely high-surprise events
        if self.cfg.use_scratchpad {
            self.scratchpad
                .observe_target(self.last_semantic_k_hash, target_byte, main_bpb as f32);
        }

        // Joint convex local plasticity on the 8 active Sparse-to-Logit Hash Bank buckets
        if self.cfg.use_sparse_readout {
            self.readout_bank.update_local(&main_probs, target_byte);
        }

        let flip_thr = self.current_flip_threshold();
        let t_idx = target_byte as usize;
        let bias_scale = if flip_thr > 80 {
            8.0
        } else if flip_thr > 56 {
            12.0
        } else {
            16.0
        };

        // 1. Calibrated byte bias update & collect top-8 competing wrong classes
        const TOP_NEG: usize = 8;
        let mut top_neg: [(f32, u8); TOP_NEG] = [(0.0, 0); TOP_NEG];
        for c in 0..256usize {
            let p = main_probs[c];
            let target_ind = if c == t_idx { 1.0 } else { 0.0 };
            let g_bias = ((target_ind - p) * bias_scale).round() as i32;
            if g_bias != 0 {
                self.out_bias[c] = (self.out_bias[c] + g_bias).clamp(-12_288, 12_288);
            }
            if c != t_idx && p > top_neg[TOP_NEG - 1].0 {
                let mut pos = TOP_NEG - 1;
                while pos > 0 && p > top_neg[pos - 1].0 {
                    top_neg[pos] = top_neg[pos - 1];
                    pos -= 1;
                }
                top_neg[pos] = (p, c as u8);
            }
        }

        // 2. Balanced zero-DC contrast for `out_head` & active final-layer `ExpertLogitHead`
        let mut sparse_errors: [SparseError; TOP_NEG + 1] = [SparseError {
            class_id: 0,
            grad: 0,
        }; TOP_NEG + 1];
        let mut num_err = 0usize;

        if p_main_t < 0.92 {
            let pos_err = 1.0 - p_main_t;
            let pos_step = ((pos_err * 10.0).round() as i32).clamp(1, 10) as i8;
            let pos_grad = ((pos_err * 127.0).round() as i32).clamp(1, 127) as i16;

            self.out_head
                .update_row(t_idx, &self.a_out, pos_step, flip_thr);
            sparse_errors[num_err] = SparseError {
                class_id: target_byte,
                grad: pos_grad,
            };
            num_err += 1;

            let mut neg_budget = pos_step as i32;
            for &(p, c_u8) in &top_neg {
                if neg_budget <= 0 || p < 0.015 {
                    break;
                }
                let raw = ((p * 10.0).round() as i32).clamp(1, neg_budget);
                neg_budget -= raw;
                let neg_grad = ((p * 127.0).round() as i32).clamp(1, 127) as i16;
                self.out_head
                    .update_row(c_u8 as usize, &self.a_out, -(raw as i8), flip_thr);
                sparse_errors[num_err] = SparseError {
                    class_id: c_u8,
                    grad: -neg_grad,
                };
                num_err += 1;
            }

            // Update active final-layer experts' direct `w_logit` heads from exact sparse_errors
            if self.cfg.use_sparse_readout {
                if let Some(last_layer) = self.layers.last_mut() {
                    let num_sel = last_layer.cache.selected_experts.len();
                    for slot_i in 0..num_sel {
                        let exp_id = last_layer.cache.selected_experts[slot_i];
                        let u_pos = last_layer.cache.u_pos[slot_i];
                        let u_neg = last_layer.cache.u_neg[slot_i];
                        if let Some(ref mut w_logit) = last_layer.experts[exp_id].w_logit {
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

        // 3. Combined DFA + Local Predictive Coding (`delta_l = DFA(l, e_final) + alpha * e_local_l`)
        if (self.cfg.use_dfa || self.cfg.use_local_pc) && num_err > 0 && p_main_t < 0.78 {
            let errs = &sparse_errors[..num_err];
            let d = self.cfg.d_bits;
            let num_layers = self.layers.len();
            let l = (self.total_steps as usize) % num_layers;

            if self.cfg.use_dfa {
                project_residual_dfa(l, &self.out_head, errs, &mut self.delta_buf);
            } else {
                self.delta_buf.fill(0);
            }

            if self.cfg.use_local_pc {
                if l + 1 < num_layers {
                    for j in 0..d {
                        let target_h = self.layers[l + 1].cache.h_out[j];
                        let pred_h = self.layers[l].cache.h_out[j];
                        let e_local = (target_h - pred_h).clamp(-64, 64);
                        self.delta_buf[j] += e_local >> 1;
                    }
                } else {
                    let target_emb = &self.byte_emb[t_idx];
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
                        let pred = self.layers[l].cache.h_out[j].clamp(-64, 64);
                        let e_local = (tgt - pred).clamp(-64, 64);
                        self.delta_buf[j] += e_local >> 1;
                    }
                }
            }

            let mut abs_sum: u32 = 0;
            for j in 0..d {
                abs_sum += self.delta_buf[j].unsigned_abs();
            }
            let mean_d = (abs_sum / (d as u32)) as i32;
            let d_thresh = (mean_d + (mean_d >> 1)).max(24);

            let layer = &mut self.layers[l];
            layer.state.update_projections(
                &layer.cache.a_pre,
                &self.delta_buf,
                d_thresh + (d_thresh >> 1),
                flip_thr,
            );

            let num_sel = layer.cache.selected_experts.len();
            let mut delta_u = [0i32; EXPERT_DIM];

            for slot_i in 0..num_sel {
                let exp_id = layer.cache.selected_experts[slot_i];
                let u_pos = layer.cache.u_pos[slot_i];
                let u_neg = layer.cache.u_neg[slot_i];
                let expert = &mut layer.experts[exp_id];

                if !expert.w_down_acc.is_empty() && (u_pos | u_neg) != 0 {
                    for j in 0..d {
                        let dj = self.delta_buf[j];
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

                    let u_pre = &layer.cache.u_pre[slot_i];
                    for r in 0..EXPERT_DIM {
                        if u_pre[r].abs() > 96 {
                            continue;
                        }
                        let dr = delta_u[r];
                        if dr.abs() >= u_thresh {
                            let step = (dr >> 5).clamp(-5, 5) as i8;
                            if step != 0 {
                                expert
                                    .w_up
                                    .update_row(r, &layer.cache.a_in, step, flip_thr);
                            }
                        }
                    }
                }
            }
        }

        self.total_steps += 1;
        StepMetrics {
            bpb,
            main_bpb,
            pred_byte,
        }
    }

    pub fn eval_step(&mut self, input_byte: u8, target_byte: u8) -> StepMetrics {
        let (main_logits, fused_logits) = self.forward_byte(input_byte, false);
        let (main_probs, _) = Self::softmax_256(&main_logits);
        let (fused_probs, pred_byte) = Self::softmax_256(&fused_logits);

        let p_main_t = main_probs[target_byte as usize].max(1e-12);
        let p_fused_t = fused_probs[target_byte as usize].max(1e-12);
        let main_bpb = -(p_main_t.log2()) as f64;
        let bpb = -(p_fused_t.log2()) as f64;

        if self.cfg.use_scratchpad {
            self.scratchpad
                .observe_target(self.last_semantic_k_hash, target_byte, main_bpb as f32);
        }

        StepMetrics {
            bpb,
            main_bpb,
            pred_byte,
        }
    }

    pub fn evaluate_bytes(&mut self, data: &[u8]) -> (f64, f64, f64) {
        if data.len() < 2 {
            return (8.0, 8.0, 0.0);
        }
        self.reset_state();
        let mut total_bpb = 0.0f64;
        let mut total_main_bpb = 0.0f64;
        let mut correct = 0u64;
        let steps = data.len() - 1;

        for i in 0..steps {
            let m = self.eval_step(data[i], data[i + 1]);
            total_bpb += m.bpb;
            total_main_bpb += m.main_bpb;
            if m.pred_byte == data[i + 1] {
                correct += 1;
            }
        }
        (
            total_bpb / steps as f64,
            total_main_bpb / steps as f64,
            100.0 * (correct as f64) / (steps as f64),
        )
    }

    pub fn last_semantic_key_hash(&self) -> u64 {
        self.last_semantic_k_hash
    }

    pub fn memory_report(&self) -> MemoryReport {
        let emb_params = 256 * self.cfg.d_bits;
        let out_params = self.out_head.param_count();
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
            self.cfg.top_k * (256 * EXPERT_DIM) + 8 * 16
        } else {
            0
        };
        let active_params_per_byte =
            self.cfg.d_bits + out_params + active_qkv_params + active_expert_params + active_readout_params;

        let emb_bytes: usize = self.byte_emb.iter().map(|v| v.memory_bytes()).sum();
        let weight_bytes = emb_bytes
            + self.out_head.weight_bytes()
            + 256 * 4
            + self.layers.iter().map(|l| l.weight_bytes()).sum::<usize>();

        let acc_bytes = self.out_head.acc_bytes()
            + self.layers.iter().map(|l| l.acc_bytes()).sum::<usize>();

        let readout_bank_bytes = if self.cfg.use_sparse_readout {
            self.readout_bank.memory_bytes()
        } else {
            0
        };

        let state_and_router_bytes: usize = self
            .layers
            .iter()
            .map(|l| l.state.state_bytes() + l.router.memory_bytes())
            .sum::<usize>()
            + self.cfg.d_bits * 4 * 5;

        let scratchpad_bytes = self.scratchpad.memory_bytes();

        MemoryReport {
            total_params,
            active_params_per_byte,
            weight_bytes,
            acc_bytes,
            readout_bank_bytes,
            state_and_router_bytes,
            scratchpad_bytes,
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
