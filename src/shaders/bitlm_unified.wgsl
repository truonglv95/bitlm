// BitLM-Unified — Universal Cross-Vendor Fused WGSL Compute Shaders
// Runs natively on Apple Silicon (Metal), NVIDIA / AMD / Intel (Vulkan & DirectX 12)!
// 0 Dense MatMul ANYWHERE | Full Q+K+V+S_t+beta 2D WHT-DeltaNet BPTT | Smooth 3-Res 64x64 LUT | Semantic Tree!

const WG_SIZE: u32 = 128u;
const MAX_D: u32 = 1024u;
const HD: u32 = 32u;
const TOP_K: u32 = 4u;
const BPTT_CHUNK: u32 = 16u;
const R_COARSE: u32 = 4u;
const R_MED: u32 = 16u;
const R_ULTRA: u32 = 64u;

struct Params {
    dim: u32,
    n_layers: u32,
    vocab_size: u32,
    n_heads: u32,

    batch_size: u32,
    seq_len: u32,
    chunk_pos: u32,
    c_len: u32,

    lr: f32,
    wd: f32,
    skip_thr: f32,
    res_scale: f32,

    off_in_emb: u32,
    off_layers_base: u32,
    layer_stride_w: u32,
    off_out_w: u32,

    off_out_b: u32,
    total_weights: u32,
    off_sq_layers_base: u32,
    layer_stride_sq: u32,

    off_sq_out_w: u32,
    off_sq_out_b: u32,
    total_sq: u32,
    grad_scale: f32,

    // Offsets inside `signs_and_tree` (`array<u32>`)
    off_s_m1: u32,
    off_s_m2: u32,
    off_layer_signs_base: u32,
    layer_signs_stride: u32,

    off_path_offsets: u32,
    off_path_lens: u32,
    off_path_entries: u32,
    // Offsets inside `states` (`array<f32>`) per stream
    stream_stride: u32,

    layer_state_stride: u32,
    off_stream_chunk_base: u32,
    reset_state: u32,
    apply_updates: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> grads: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> sq: array<f32>;
@group(0) @binding(4) var<storage, read> meta_u32: array<u32>;
@group(0) @binding(5) var<storage, read> tokens: array<u32>;
@group(0) @binding(6) var<storage, read_write> states: array<f32>;

// Workgroup Shared Memory strictly <= 13.5 KB (fits WebGPU universal 16 KB minimum on ALL GPUs!)
var<workgroup> sh_x: array<f32, 1024>;
var<workgroup> sh_t1: array<f32, 1024>;
var<workgroup> sh_t2: array<f32, 1024>;
var<workgroup> sh_red: array<f32, 128>;
var<workgroup> sh_scalar: f32;
var<workgroup> sh_flag: u32;
var<workgroup> sh_active: array<u32, 16>;
var<workgroup> sh_dbeta: array<f32, 32>;

// Per-head Top-4 broadcast scratch (`32 heads * 4 = 128` entries = 1 KB)
var<workgroup> sh_q_idx: array<u32, 128>;
var<workgroup> sh_q_val: array<f32, 128>;
var<workgroup> sh_k_idx: array<u32, 128>;
var<workgroup> sh_k_val: array<f32, 128>;
var<workgroup> sh_q_inv: array<f32, 32>;
var<workgroup> sh_q_mask: array<u32, 32>;
var<workgroup> sh_k_inv: array<f32, 32>;
var<workgroup> sh_k_mask: array<u32, 32>;

// ============================================================================
// Portable Atomic FP32 Add + Math Primitives
// ============================================================================

fn atomic_add_f32(idx: u32, delta: f32) {
    if (delta == 0.0) {
        return;
    }
    var old_u = atomicLoad(&grads[idx]);
    loop {
        let new_f = bitcast<f32>(old_u) + delta;
        let new_u = bitcast<u32>(new_f);
        let res = atomicCompareExchangeWeak(&grads[idx], old_u, new_u);
        if (res.exchanged) {
            break;
        }
        old_u = res.old_value;
    }
}

fn meta_f32(idx: u32) -> f32 {
    return bitcast<f32>(meta_u32[idx]);
}

fn sigmoid_f(x: f32) -> f32 {
    let xc = clamp(x, -14.0, 14.0);
    return 1.0 / (1.0 + exp(-xc));
}

fn squash_val(t: f32) -> vec2<f32> {
    let inv = 1.0 / (1.0 + abs(t));
    return vec2<f32>(0.5 * (1.0 + t * inv), 0.5 * inv * inv);
}

fn smoothstep_val(f: f32) -> vec2<f32> {
    return vec2<f32>(f * f * (3.0 - 2.0 * f), 6.0 * f * (1.0 - f));
}

// ============================================================================
// Workgroup-Parallel Self-Adjoint FWHT & RMSNorm (0 MatMul!)
// ============================================================================

fn fwht_sh_x(tid: u32, d: u32) {
    var h = 1u;
    let half = d >> 1u;
    loop {
        if (h >= d) { break; }
        workgroupBarrier();
        for (var p = tid; p < half; p += WG_SIZE) {
            let blk = p / h;
            let off = p % h;
            let i0 = blk * (h << 1u) + off;
            let i1 = i0 + h;
            let a = sh_x[i0];
            let b = sh_x[i1];
            sh_x[i0] = a + b;
            sh_x[i1] = a - b;
        }
        h = h << 1u;
    }
    workgroupBarrier();
    let inv_sd = inverseSqrt(f32(d));
    for (var i = tid; i < d; i += WG_SIZE) {
        sh_x[i] *= inv_sd;
    }
    workgroupBarrier();
}

fn fwht_sh_t1(tid: u32, d: u32) {
    var h = 1u;
    let half = d >> 1u;
    loop {
        if (h >= d) { break; }
        workgroupBarrier();
        for (var p = tid; p < half; p += WG_SIZE) {
            let blk = p / h;
            let off = p % h;
            let i0 = blk * (h << 1u) + off;
            let i1 = i0 + h;
            let a = sh_t1[i0];
            let b = sh_t1[i1];
            sh_t1[i0] = a + b;
            sh_t1[i1] = a - b;
        }
        h = h << 1u;
    }
    workgroupBarrier();
    let inv_sd = inverseSqrt(f32(d));
    for (var i = tid; i < d; i += WG_SIZE) {
        sh_t1[i] *= inv_sd;
    }
    workgroupBarrier();
}

fn fwht_sh_t2(tid: u32, d: u32) {
    var h = 1u;
    let half = d >> 1u;
    loop {
        if (h >= d) { break; }
        workgroupBarrier();
        for (var p = tid; p < half; p += WG_SIZE) {
            let blk = p / h;
            let off = p % h;
            let i0 = blk * (h << 1u) + off;
            let i1 = i0 + h;
            let a = sh_t2[i0];
            let b = sh_t2[i1];
            sh_t2[i0] = a + b;
            sh_t2[i1] = a - b;
        }
        h = h << 1u;
    }
    workgroupBarrier();
    let inv_sd = inverseSqrt(f32(d));
    for (var i = tid; i < d; i += WG_SIZE) {
        sh_t2[i] *= inv_sd;
    }
    workgroupBarrier();
}

// Split-half FWHT (`[0..d/2)` and `[d/2..d)` independently, in parallel!)
fn fwht_split_sh_t1(tid: u32, d: u32) {
    let split = d >> 1u;
    let half_pairs = d >> 1u;
    var h = 1u;
    loop {
        if (h >= split) { break; }
        workgroupBarrier();
        for (var p = tid; p < half_pairs; p += WG_SIZE) {
            let which_half = select(0u, 1u, p >= (split >> 1u));
            let lp = p - which_half * (split >> 1u);
            let blk = lp / h;
            let off = lp % h;
            let i0 = which_half * split + blk * (h << 1u) + off;
            let i1 = i0 + h;
            let a = sh_t1[i0];
            let b = sh_t1[i1];
            sh_t1[i0] = a + b;
            sh_t1[i1] = a - b;
        }
        h = h << 1u;
    }
    workgroupBarrier();
    let inv_sh = inverseSqrt(f32(split));
    for (var i = tid; i < d; i += WG_SIZE) {
        sh_t1[i] *= inv_sh;
    }
    workgroupBarrier();
}

fn fwht_split_sh_t2(tid: u32, d: u32) {
    let split = d >> 1u;
    let half_pairs = d >> 1u;
    var h = 1u;
    loop {
        if (h >= split) { break; }
        workgroupBarrier();
        for (var p = tid; p < half_pairs; p += WG_SIZE) {
            let which_half = select(0u, 1u, p >= (split >> 1u));
            let lp = p - which_half * (split >> 1u);
            let blk = lp / h;
            let off = lp % h;
            let i0 = which_half * split + blk * (h << 1u) + off;
            let i1 = i0 + h;
            let a = sh_t2[i0];
            let b = sh_t2[i1];
            sh_t2[i0] = a + b;
            sh_t2[i1] = a - b;
        }
        h = h << 1u;
    }
    workgroupBarrier();
    let inv_sh = inverseSqrt(f32(split));
    for (var i = tid; i < d; i += WG_SIZE) {
        sh_t2[i] *= inv_sh;
    }
    workgroupBarrier();
}

fn wg_reduce_sum(tid: u32, val: f32) -> f32 {
    sh_red[tid] = val;
    workgroupBarrier();
    var s = WG_SIZE >> 1u;
    loop {
        if (s == 0u) { break; }
        if (tid < s) {
            sh_red[tid] += sh_red[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    return sh_red[0];
}

// Normalizes `sh_x[0..d]` into `sh_t1[0..d]`, returning `inv_rms`
fn rms_norm_x_to_t1(tid: u32, d: u32) -> f32 {
    var acc = 0.0;
    for (var i = tid; i < d; i += WG_SIZE) {
        let v = sh_x[i];
        acc += v * v;
    }
    let tot = wg_reduce_sum(tid, acc);
    let inv_rms = inverseSqrt(tot / f32(d) + 1e-4);
    for (var i = tid; i < d; i += WG_SIZE) {
        sh_t1[i] = sh_x[i] * inv_rms;
    }
    workgroupBarrier();
    return inv_rms;
}

// Normalizes `sh_x[0..d]` in-place, returning `inv_rms`
fn rms_norm_x_inplace(tid: u32, d: u32) -> f32 {
    var acc = 0.0;
    for (var i = tid; i < d; i += WG_SIZE) {
        let v = sh_x[i];
        acc += v * v;
    }
    let tot = wg_reduce_sum(tid, acc);
    let inv_rms = inverseSqrt(tot / f32(d) + 1e-4);
    for (var i = tid; i < d; i += WG_SIZE) {
        sh_x[i] *= inv_rms;
    }
    workgroupBarrier();
    return inv_rms;
}

// RMSNorm backward in-place on `sh_t2[0..d]` given `y_norm` at `states[ynorm_off..]` and `inv_rms`
fn rms_norm_bwd_t2(tid: u32, d: u32, ynorm_off: u32, inv_rms: f32) {
    var dot = 0.0;
    for (var i = tid; i < d; i += WG_SIZE) {
        dot += sh_t2[i] * states[ynorm_off + i];
    }
    let coeff = wg_reduce_sum(tid, dot) / f32(d);
    for (var i = tid; i < d; i += WG_SIZE) {
        sh_t2[i] = (sh_t2[i] - states[ynorm_off + i] * coeff) * inv_rms;
    }
    workgroupBarrier();
}

// ============================================================================
// Smooth3ResLut Helpers (`4x4`, `16x16`, `64x64`, `C^1` Smoothstep)
// ============================================================================

fn eval_lut_grid(w_base: u32, r: u32, su: f32, sv: f32) -> vec2<f32> {
    let rf = f32(r - 1u);
    let px = clamp(su * rf, 0.0, rf - 1e-5);
    let py = clamp(sv * rf, 0.0, rf - 1e-5);
    let ix = u32(px);
    let iy = u32(py);
    let sx = smoothstep_val(px - f32(ix)).x;
    let sy = smoothstep_val(py - f32(iy)).x;
    let omx = 1.0 - sx;
    let omy = 1.0 - sy;
    let w00 = omx * omy;
    let w10 = sx * omy;
    let w01 = omx * sy;
    let w11 = sx * sy;

    let i00 = w_base + (iy * r + ix) * 2u;
    let i10 = i00 + 2u;
    let i01 = i00 + r * 2u;
    let i11 = i01 + 2u;

    let v0 = w00 * weights[i00] + w10 * weights[i10] + w01 * weights[i01] + w11 * weights[i11];
    let v1 = w00 * weights[i00 + 1u] + w10 * weights[i10 + 1u] + w01 * weights[i01 + 1u] + w11 * weights[i11 + 1u];
    return vec2<f32>(v0, v1);
}

fn bwd_lut_grid(
    w_base: u32,
    r: u32,
    su: f32,
    sv: f32,
    dsu: f32,
    dsv: f32,
    go: vec2<f32>,
    coord_damp: f32,
) -> vec2<f32> {
    let rf = f32(r - 1u);
    let px = clamp(su * rf, 0.0, rf - 1e-5);
    let py = clamp(sv * rf, 0.0, rf - 1e-5);
    let ix = u32(px);
    let iy = u32(py);
    let smx = smoothstep_val(px - f32(ix));
    let smy = smoothstep_val(py - f32(iy));
    let sx = smx.x; let dsx = smx.y;
    let sy = smy.x; let dsy = smy.y;
    let omx = 1.0 - sx;
    let omy = 1.0 - sy;
    let w00 = omx * omy;
    let w10 = sx * omy;
    let w01 = omx * sy;
    let w11 = sx * sy;

    let i00 = w_base + (iy * r + ix) * 2u;
    let i10 = i00 + 2u;
    let i01 = i00 + r * 2u;
    let i11 = i01 + 2u;

    let t00_0 = weights[i00]; let t00_1 = weights[i00 + 1u];
    let t10_0 = weights[i10]; let t10_1 = weights[i10 + 1u];
    let t01_0 = weights[i01]; let t01_1 = weights[i01 + 1u];
    let t11_0 = weights[i11]; let t11_1 = weights[i11 + 1u];

    let d_sx = go.x * (omy * (t10_0 - t00_0) + sy * (t11_0 - t01_0))
             + go.y * (omy * (t10_1 - t00_1) + sy * (t11_1 - t01_1));
    let d_sy = go.x * (omx * (t01_0 - t00_0) + sx * (t11_0 - t10_0))
             + go.y * (omx * (t01_1 - t00_1) + sx * (t11_1 - t10_1));

    if (w00 > 1e-5) { atomic_add_f32(i00, w00 * go.x); atomic_add_f32(i00 + 1u, w00 * go.y); }
    if (w10 > 1e-5) { atomic_add_f32(i10, w10 * go.x); atomic_add_f32(i10 + 1u, w10 * go.y); }
    if (w01 > 1e-5) { atomic_add_f32(i01, w01 * go.x); atomic_add_f32(i01 + 1u, w01 * go.y); }
    if (w11 > 1e-5) { atomic_add_f32(i11, w11 * go.x); atomic_add_f32(i11 + 1u, w11 * go.y); }

    return vec2<f32>(d_sx * dsx * rf * dsu * coord_damp, d_sy * dsy * rf * dsv * coord_damp);
}

// ============================================================================
// State Layout Offsets Helper (Exact Match to `zero_wht_gpu.rs`!)
// ============================================================================
// Per layer inside `states[stream_base + l * layer_state_stride ..]`:
//   +0                        : h_state[D]
//   +D                        : n_m1[D]
//   +2*D                      : n_m2[D]
//   +3*D                      : mat_s[H * 1024]
//   +3*D + H*1024             : d_mat_s[H * 1024]
//   +3*D + 2*H*1024           : per-t caches (BPTT_CHUNK * per_t_stride)
//     Inside each step t (per_t_stride):
//       +0*D                  : c_ynorm_t[D]
//       +1*D                  : c_r[D]
//       +2*D                  : c_g[D]
//       +3*D                  : c_h[D]
//       +4*D                  : c_o[D]
//       +5*D                  : c_ynorm_c[D]
//       +6*D                  : c_z_c[D]
//       +7*D                  : c_inv_rms_t (1), c_inv_rms_c (1) -> 2 floats
//       +7*D + 2              : c_q_idx[H*4] (bitcast u32)
//       +7*D + 2 + 4*H        : c_q_val[H*4]
//       +7*D + 2 + 8*H        : c_q_inv[H]
//       +7*D + 2 + 9*H        : c_q_mask[H] (bitcast u32)
//       +7*D + 2 + 10*H       : c_k_idx[H*4] (bitcast u32)
//       +7*D + 2 + 14*H       : c_k_val[H*4]
//       +7*D + 2 + 18*H       : c_k_inv[H]
//       +7*D + 2 + 19*H       : c_k_mask[H] (bitcast u32)
//       +7*D + 2 + 20*H       : c_s_sat_mask[H*4] (bitcast u32)
//       +7*D + 2 + 24*H       : c_diff[H*32] (= D)
//       +8*D + 2 + 24*H       : c_q_cols[H*4*32] (= 4*D)
//       +12*D + 2 + 24*H      : c_k_cols_pre[H*4*32] (= 4*D)
//     Total per_t_stride = 16*D + 2 + 24*H

fn layer_per_t_stride(d: u32, h: u32) -> u32 {
    return 16u * d + 2u + 24u * h;
}

// ============================================================================
// ENTRY POINT 1: `train_chunk` — 1 Workgroup = 1 Stream b, Full T<=16 Chunk!
// ============================================================================

@compute @workgroup_size(128)
fn train_chunk(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let b = wg_id.x;
    if (b >= P.batch_size) {
        return;
    }
    let tid = lid.x;
    let d = P.dim;
    let split = d >> 1u;
    let n_heads = P.n_heads;
    let n_groups = d >> 1u;
    let rs = P.res_scale;
    let c_len = P.c_len;
    let s_base = b * P.stream_stride;
    let tok_base = b * P.seq_len;
    let pt_stride = layer_per_t_stride(d, n_heads);
    let mat_len = n_heads * 1024u;

    // Reset recurrent state if starting a new segment/doc
    if (P.reset_state != 0u) {
        for (var l = 0u; l < P.n_layers; l += 1u) {
            let lb = s_base + l * P.layer_state_stride;
            let clear_len = 3u * d + mat_len;
            for (var i = tid; i < clear_len; i += WG_SIZE) {
                states[lb + i] = 0.0;
            }
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        sh_flag = 0u;
    }
    if (tid < BPTT_CHUNK) {
        sh_active[tid] = 0u;
    }
    workgroupBarrier();

    // Stream-level chunk buffers inside `states[s_base + P.off_stream_chunk_base ..]`
    //   +0              : chunk_grad[16 * D]
    //   +16 * D         : dn_delay1[D]
    //   +17 * D         : dn_delay2[D]
    //   +18 * D         : dh_carry[D]
    let chunk_grad_base = s_base + P.off_stream_chunk_base;
    let dn_delay1_base = chunk_grad_base + BPTT_CHUNK * d;
    let dn_delay2_base = dn_delay1_base + d;
    let dh_carry_base = dn_delay2_base + d;

    // ========================================================================
    // PHASE 1: FORWARD ACROSS `t = 0 .. c_len` + SEMANTIC TREE SOFTMAX BACKWARD
    // ========================================================================
    for (var t = 0u; t < c_len; t += 1u) {
        let idx = P.chunk_pos + t;
        let cur = tokens[tok_base + idx];
        let nxt = tokens[tok_base + idx + 1u];
        let t_m1 = select(cur, tokens[tok_base + idx - 1u], idx >= 1u);
        let t_m2 = select(t_m1, tokens[tok_base + idx - 2u], idx >= 2u);

        let e0 = P.off_in_emb + cur * d;
        let e1 = P.off_in_emb + t_m1 * d;
        let e2 = P.off_in_emb + t_m2 * d;
        for (var i = tid; i < d; i += WG_SIZE) {
            sh_x[i] = weights[e0 + i]
                + 0.45 * weights[e1 + i] * meta_f32(P.off_s_m1 + i)
                + 0.22 * weights[e2 + i] * meta_f32(P.off_s_m2 + i);
        }
        fwht_sh_x(tid, d);

        // Pass through all L Unified Layers
        for (var l = 0u; l < P.n_layers; l += 1u) {
            let lb = s_base + l * P.layer_state_stride;
            let h_off = lb;
            let nm1_off = lb + d;
            let nm2_off = lb + 2u * d;
            let mats_off = lb + 3u * d;
            let tc_off = lb + 3u * d + 2u * mat_len + t * pt_stride;

            let lw = P.off_layers_base + l * P.layer_stride_w;
            let ls = P.off_layer_signs_base + l * P.layer_signs_stride;
            // Sign layout per layer: s_rec(D), s_qk(D), s_bi(D), s_v(D), s_o(D), s_c_in(D), s_c_out(D), gamma(H)
            let s_rec_off = ls;
            let s_qk_off = ls + d;
            let s_bi_off = ls + 2u * d;
            let s_v_off = ls + 3u * d;
            let s_o_off = ls + 4u * d;
            let s_cin_off = ls + 5u * d;
            let s_cout_off = ls + 6u * d;
            let gamma_off = ls + 7u * d;

            // ---- Sub-block 1: Pre-RMSNorm Time-Mix ----
            let inv_rms_t = rms_norm_x_to_t1(tid, d); // sh_t1 = n_cur
            for (var i = tid; i < d; i += WG_SIZE) {
                states[tc_off + i] = sh_t1[i]; // c_ynorm_t = n_cur
                sh_t2[i] = states[h_off + i] * meta_f32(s_rec_off + i);
            }
            if (tid == 0u) {
                states[tc_off + 7u * d] = inv_rms_t;
            }
            // 1A. Selective Mamba WHT-SSM (`sh_t2 = r_t`)
            fwht_sh_t2(tid, d);
            for (var i = tid; i < d; i += WG_SIZE) {
                let ni = sh_t1[i];
                let ri = sh_t2[i];
                let ga = weights[lw + i];
                let gb = weights[lw + d + i];
                let gi = sigmoid_f(ga * ni + gb);
                let hi = (1.0 - gi) * ri + gi * ni;
                states[h_off + i] = hi;
                states[tc_off + d + i] = ri;      // c_r
                states[tc_off + 2u * d + i] = gi; // c_g
                states[tc_off + 3u * d + i] = hi; // c_h
            }
            workgroupBarrier();

            // 1B. Sparse Top-4 2D WHT-DeltaNet
            // Step 1: Compute q_t in sh_t1 and k_t in sh_t2 (split-half WHT!)
            for (var i = tid; i < d; i += WG_SIZE) {
                let n0 = states[tc_off + i];
                let n1 = states[nm1_off + i];
                let n2 = states[nm2_off + i];
                let sqk = meta_f32(s_qk_off + i);
                if (i < split) {
                    sh_t1[i] = n0 * sqk;
                    sh_t2[i] = n1 * sqk;
                } else {
                    let sbi = meta_f32(s_bi_off + i);
                    sh_t1[i] = (n0 + 0.5 * sbi * n1) * sqk;
                    sh_t2[i] = (n1 + 0.5 * sbi * n2) * sqk;
                }
            }
            fwht_split_sh_t1(tid, d);
            fwht_split_sh_t2(tid, d);

            // Top-4 selection per head (1 thread per head `tid < n_heads`!)
            if (tid < n_heads) {
                let h = tid;
                let v_off = h * HD;
                // Query Top-4 from sh_t1
                var qi = array<u32, 4>(0u, 0u, 0u, 0u);
                var qv = array<f32, 4>(-1e30, -1e30, -1e30, -1e30);
                for (var idx_r = 0u; idx_r < HD; idx_r += 1u) {
                    let val = sh_t1[v_off + idx_r];
                    if (val > qv[3]) {
                        var pos = 3u;
                        loop {
                            if (pos == 0u || val <= qv[pos - 1u]) { break; }
                            qv[pos] = qv[pos - 1u];
                            qi[pos] = qi[pos - 1u];
                            pos -= 1u;
                        }
                        qv[pos] = val;
                        qi[pos] = idx_r;
                    }
                }
                var q_ssq = 0.0;
                var q_mask = 0u;
                for (var j = 0u; j < TOP_K; j += 1u) {
                    if (qv[j] > 0.05) { q_mask |= (1u << j); } else { qv[j] = 0.05; }
                    q_ssq += qv[j] * qv[j];
                }
                let q_inv = inverseSqrt(q_ssq);
                sh_q_inv[h] = q_inv;
                sh_q_mask[h] = q_mask;
                for (var j = 0u; j < TOP_K; j += 1u) {
                    qv[j] *= q_inv;
                    sh_q_idx[h * 4u + j] = qi[j];
                    sh_q_val[h * 4u + j] = qv[j];
                }

                // Key Top-4 from sh_t2
                var ki = array<u32, 4>(0u, 0u, 0u, 0u);
                var kv = array<f32, 4>(-1e30, -1e30, -1e30, -1e30);
                for (var idx_r = 0u; idx_r < HD; idx_r += 1u) {
                    let val = sh_t2[v_off + idx_r];
                    if (val > kv[3]) {
                        var pos = 3u;
                        loop {
                            if (pos == 0u || val <= kv[pos - 1u]) { break; }
                            kv[pos] = kv[pos - 1u];
                            ki[pos] = ki[pos - 1u];
                            pos -= 1u;
                        }
                        kv[pos] = val;
                        ki[pos] = idx_r;
                    }
                }
                var k_ssq = 0.0;
                var k_mask = 0u;
                for (var j = 0u; j < TOP_K; j += 1u) {
                    if (kv[j] > 0.05) { k_mask |= (1u << j); } else { kv[j] = 0.05; }
                    k_ssq += kv[j] * kv[j];
                }
                let k_inv = inverseSqrt(k_ssq);
                sh_k_inv[h] = k_inv;
                sh_k_mask[h] = k_mask;
                for (var j = 0u; j < TOP_K; j += 1u) {
                    kv[j] *= k_inv;
                    sh_k_idx[h * 4u + j] = ki[j];
                    sh_k_val[h * 4u + j] = kv[j];
                }

                // Persist compact key/query metadata to chunk cache
                let m_base = tc_off + 7u * d + 2u;
                for (var j = 0u; j < TOP_K; j += 1u) {
                    states[m_base + h * 4u + j] = bitcast<f32>(qi[j]);
                    states[m_base + 4u * n_heads + h * 4u + j] = qv[j];
                    states[m_base + 10u * n_heads + h * 4u + j] = bitcast<f32>(ki[j]);
                    states[m_base + 14u * n_heads + h * 4u + j] = kv[j];
                }
                states[m_base + 8u * n_heads + h] = q_inv;
                states[m_base + 9u * n_heads + h] = bitcast<f32>(q_mask);
                states[m_base + 18u * n_heads + h] = k_inv;
                states[m_base + 19u * n_heads + h] = bitcast<f32>(k_mask);
            }
            workgroupBarrier();

            // Step 2: Compute v_t in sh_t1 (split-half WHT!)
            for (var i = tid; i < d; i += WG_SIZE) {
                sh_t1[i] = states[tc_off + i] * meta_f32(s_v_off + i);
            }
            fwht_split_sh_t1(tid, d);

            // Step 3: Parallel Delta-Rule Write + Read across ALL `d = n_heads * 32` rows simultaneously!
            // Each element `i = h * 32 + r` is 100% independent across rows `r`!
            let diff_base = tc_off + 7u * d + 2u + 24u * n_heads;
            let qcols_base = diff_base + d;
            let kcols_base = qcols_base + 4u * d;
            let sat_base = tc_off + 7u * d + 2u + 20u * n_heads;

            for (var i = tid; i < d; i += WG_SIZE) {
                let h = i >> 5u;
                let r = i & 31u;
                let s_off = mats_off + h * 1024u;
                let gamma = meta_f32(gamma_off + h);
                let beta = sigmoid_f(weights[lw + 4u * d + h]);

                // Read v_hat & save pre-write columns
                var v_hat = 0.0;
                for (var j = 0u; j < TOP_K; j += 1u) {
                    let c_idx = sh_k_idx[h * 4u + j];
                    let col_val = states[s_off + c_idx * HD + r];
                    states[kcols_base + (h * 4u + j) * HD + r] = col_val;
                    v_hat += col_val * sh_k_val[h * 4u + j];
                }
                let diff_r = sh_t1[i] - v_hat;
                states[diff_base + i] = diff_r;

                // Write 4 touched columns (distinct k_idx guaranteed by Top-4!)
                for (var j = 0u; j < TOP_K; j += 1u) {
                    let c_idx = sh_k_idx[h * 4u + j];
                    let cell = s_off + c_idx * HD + r;
                    let raw = gamma * states[cell] + beta * diff_r * sh_k_val[h * 4u + j];
                    states[cell] = clamp(raw, -3.0, 3.0);
                }

                // Read 4 queried columns into `sh_t2[i]` & save exact S_t columns!
                var o_r = 0.0;
                for (var j = 0u; j < TOP_K; j += 1u) {
                    let c_idx = sh_q_idx[h * 4u + j];
                    let col_val = states[s_off + c_idx * HD + r];
                    states[qcols_base + (h * 4u + j) * HD + r] = col_val;
                    o_r += col_val * sh_q_val[h * 4u + j];
                }
                sh_t2[i] = o_r;
            }
            workgroupBarrier();

            // Pack 32-bit saturation masks per (h, j) (`tid < n_heads * 4`)
            for (var hj = tid; hj < n_heads * 4u; hj += WG_SIZE) {
                let h = hj >> 2u;
                let j = hj & 3u;
                let c_idx = sh_k_idx[hj];
                let s_off = mats_off + h * 1024u + c_idx * HD;
                var sm = 0u;
                for (var r = 0u; r < HD; r += 1u) {
                    let v_cell = states[s_off + r];
                    if (v_cell > -2.99999 && v_cell < 2.99999) {
                        sm |= (1u << r);
                    }
                }
                states[sat_base + hj] = bitcast<f32>(sm);
            }
            // Inverse split-half WHT on `o_slice` in `sh_t2`
            fwht_split_sh_t2(tid, d);

            // Residual add + shift `(n_m2 <- n_m1 <- n_cur)`
            for (var i = tid; i < d; i += WG_SIZE) {
                let oi = sh_t2[i] * meta_f32(s_o_off + i);
                states[tc_off + 4u * d + i] = oi; // c_o
                let hi = states[h_off + i];
                let sc_ssm = weights[lw + 2u * d + i];
                let sc_del = weights[lw + 3u * d + i];
                sh_x[i] += rs * (sc_ssm * hi + sc_del * oi);
                states[nm2_off + i] = states[nm1_off + i];
                states[nm1_off + i] = states[tc_off + i];
            }
            workgroupBarrier();

            // ---- Sub-block 2: Pre-RMSNorm Channel-Mix (`WHT` + `Smooth3ResLut` + `WHT`) ----
            let inv_rms_c = rms_norm_x_to_t1(tid, d); // sh_t1 = ynorm_c
            for (var i = tid; i < d; i += WG_SIZE) {
                states[tc_off + 5u * d + i] = sh_t1[i]; // c_ynorm_c
                sh_t2[i] = sh_t1[i] * meta_f32(s_cin_off + i);
            }
            if (tid == 0u) {
                states[tc_off + 7u * d + 1u] = inv_rms_c;
            }
            fwht_sh_t2(tid, d); // sh_t2 = z_c
            let c_base = lw + 4u * d + n_heads;
            let m_base = c_base + n_groups * 16u * 2u;
            let u_base = m_base + n_groups * 256u * 2u;
            for (var g = tid; g < n_groups; g += WG_SIZE) {
                let z0 = sh_t2[2u * g];
                let z1 = sh_t2[2u * g + 1u];
                states[tc_off + 6u * d + 2u * g] = z0;
                states[tc_off + 6u * d + 2u * g + 1u] = z1;
                let su = squash_val(z0).x;
                let sv = squash_val(z1).x;
                let vc = eval_lut_grid(c_base + g * 32u, R_COARSE, su, sv);
                let vm = eval_lut_grid(m_base + g * 512u, R_MED, su, sv);
                let vu = eval_lut_grid(u_base + g * 8192u, R_ULTRA, su, sv);
                sh_t1[2u * g] = vc.x + vm.x + vu.x;
                sh_t1[2u * g + 1u] = vc.y + vm.y + vu.y;
            }
            fwht_sh_t1(tid, d);
            for (var i = tid; i < d; i += WG_SIZE) {
                sh_x[i] += rs * meta_f32(s_cout_off + i) * sh_t1[i];
            }
            workgroupBarrier();
        }

        // ---- Final RMSNorm + Semantic Tree Softmax Forward & Backward ----
        let final_inv_rms = rms_norm_x_inplace(tid, d); // sh_x = z_final
        let p_off = meta_u32[P.off_path_offsets + nxt];
        let p_len = meta_u32[P.off_path_lens + nxt];
        let inv_sd = inverseSqrt(f32(d));

        // Pass 1: Compute exact path log_prob (saving node probs in `sh_t1[0..p_len]`)
        var lp_acc = 0.0;
        for (var j = 0u; j < p_len; j += 1u) {
            let packed = meta_u32[P.off_path_entries + p_off + j];
            let nid = packed >> 1u;
            let bit = packed & 1u;
            let w_off = P.off_out_w + nid * d;
            var dot = 0.0;
            for (var i = tid; i < d; i += WG_SIZE) {
                dot += sh_x[i] * weights[w_off + i];
            }
            let tot_dot = wg_reduce_sum(tid, dot);
            if (tid == 0u) {
                let p1 = sigmoid_f(tot_dot * inv_sd + weights[P.off_out_b + nid]);
                sh_t1[j] = p1;
                let pb = select(1.0 - p1, p1, bit == 1u);
                lp_acc += log(max(pb, 1e-7));
            }
            workgroupBarrier();
        }
        if (tid == 0u) {
            let prob_t = exp(lp_acc);
            sh_scalar = prob_t;
            if (prob_t < P.skip_thr) {
                sh_active[t] = 1u;
                sh_flag = 1u;
            }
        }
        workgroupBarrier();

        let is_act = workgroupUniformLoad(&sh_active[t]);
        if (is_act != 0u) {
            for (var i = tid; i < d; i += WG_SIZE) {
                sh_t2[i] = 0.0;
            }
            workgroupBarrier();
            for (var j = 0u; j < p_len; j += 1u) {
                let packed = meta_u32[P.off_path_entries + p_off + j];
                let nid = packed >> 1u;
                let bit = packed & 1u;
                let g_node = sh_t1[j] - f32(bit);
                let gs = g_node * inv_sd;
                if (tid == 0u) {
                    atomic_add_f32(P.off_out_b + nid, g_node);
                }
                let w_off = P.off_out_w + nid * d;
                for (var i = tid; i < d; i += WG_SIZE) {
                    sh_t2[i] += gs * weights[w_off + i];
                    atomic_add_f32(w_off + i, gs * sh_x[i]);
                }
                workgroupBarrier();
            }
            // Final RMSNorm backward on `sh_t2` given `z_final` in `sh_x`
            var dot_f = 0.0;
            for (var i = tid; i < d; i += WG_SIZE) {
                dot_f += sh_t2[i] * sh_x[i];
            }
            let coeff_f = wg_reduce_sum(tid, dot_f) / f32(d);
            let cg_off = chunk_grad_base + t * d;
            for (var i = tid; i < d; i += WG_SIZE) {
                states[cg_off + i] = (sh_t2[i] - sh_x[i] * coeff_f) * final_inv_rms;
            }
            workgroupBarrier();
        } else {
            let cg_off = chunk_grad_base + t * d;
            for (var i = tid; i < d; i += WG_SIZE) {
                states[cg_off + i] = 0.0;
            }
            workgroupBarrier();
        }
    }

    // ========================================================================
    // PHASE 2: EXACT MULTI-LAYER CHUNK BPTT BACKWARD (`l = L-1 down to 0`)
    // ========================================================================
    let any_active = workgroupUniformLoad(&sh_flag);
    if (any_active == 0u) {
        return;
    }

    for (var l_rev = 0u; l_rev < P.n_layers; l_rev += 1u) {
        let l = P.n_layers - 1u - l_rev;
        let lb = s_base + l * P.layer_state_stride;
        let dmats_off = lb + 3u * d + mat_len;
        let lw = P.off_layers_base + l * P.layer_stride_w;
        let ls = P.off_layer_signs_base + l * P.layer_signs_stride;
        let s_rec_off = ls;
        let s_qk_off = ls + d;
        let s_bi_off = ls + 2u * d;
        let s_v_off = ls + 3u * d;
        let s_o_off = ls + 4u * d;
        let s_cin_off = ls + 5u * d;
        let s_cout_off = ls + 6u * d;
        let gamma_off = ls + 7u * d;

        let c_base = lw + 4u * d + n_heads;
        let m_base = c_base + n_groups * 16u * 2u;
        let u_base = m_base + n_groups * 256u * 2u;

        // Find `last_t` (uniform across workgroup!)
        if (tid == 0u) {
            var lt = 0u;
            for (var tt = 0u; tt < c_len; tt += 1u) {
                if (sh_active[tt] != 0u) { lt = tt; }
            }
            sh_flag = lt;
        }
        workgroupBarrier();
        let last_t = workgroupUniformLoad(&sh_flag);

        // 2.1. Channel-Mix Backward across `t = 0..=last_t`
        for (var t = 0u; t <= last_t; t += 1u) {
            let act_t = workgroupUniformLoad(&sh_active[t]);
            if (act_t == 0u) {
                continue;
            }
            let cg_off = chunk_grad_base + t * d;
            let tc_off = lb + 3u * d + 2u * mat_len + t * pt_stride;
            for (var i = tid; i < d; i += WG_SIZE) {
                sh_t1[i] = states[cg_off + i] * rs * meta_f32(s_cout_off + i);
            }
            fwht_sh_t1(tid, d);
            for (var g = tid; g < n_groups; g += WG_SIZE) {
                let z0 = states[tc_off + 6u * d + 2u * g];
                let z1 = states[tc_off + 6u * d + 2u * g + 1u];
                let sq0 = squash_val(z0);
                let sq1 = squash_val(z1);
                let go = vec2<f32>(sh_t1[2u * g], sh_t1[2u * g + 1u]);
                let dc = bwd_lut_grid(c_base + g * 32u, R_COARSE, sq0.x, sq1.x, sq0.y, sq1.y, go, 1.0);
                let dm = bwd_lut_grid(m_base + g * 512u, R_MED, sq0.x, sq1.x, sq0.y, sq1.y, go, 1.0);
                let du = bwd_lut_grid(u_base + g * 8192u, R_ULTRA, sq0.x, sq1.x, sq0.y, sq1.y, go, 0.08);
                sh_t2[2u * g] = dc.x + dm.x + du.x;
                sh_t2[2u * g + 1u] = dc.y + dm.y + du.y;
            }
            fwht_sh_t2(tid, d);
            for (var i = tid; i < d; i += WG_SIZE) {
                sh_t2[i] *= meta_f32(s_cin_off + i);
            }
            workgroupBarrier();
            let inv_rms_c = states[tc_off + 7u * d + 1u];
            rms_norm_bwd_t2(tid, d, tc_off + 5u * d, inv_rms_c);
            for (var i = tid; i < d; i += WG_SIZE) {
                states[cg_off + i] += sh_t2[i];
            }
            workgroupBarrier();
        }

        // 2.2. Time-Mix Exact Reverse-Mode Chunk BPTT (`t = last_t down to 0`)!
        for (var i = tid; i < mat_len; i += WG_SIZE) {
            states[dmats_off + i] = 0.0;
        }
        for (var i = tid; i < d; i += WG_SIZE) {
            states[dn_delay1_base + i] = 0.0;
            states[dn_delay2_base + i] = 0.0;
            states[dh_carry_base + i] = 0.0;
        }
        if (tid < n_heads) {
            sh_dbeta[tid] = 0.0;
        }
        workgroupBarrier();

        for (var t_rev = 0u; t_rev <= last_t; t_rev += 1u) {
            let t = last_t - t_rev;
            let cg_off = chunk_grad_base + t * d;
            let tc_off = lb + 3u * d + 2u * mat_len + t * pt_stride;
            let m_base_t = tc_off + 7u * d + 2u;
            let sat_base = m_base_t + 20u * n_heads;
            let diff_base = m_base_t + 24u * n_heads;
            let qcols_base = diff_base + d;
            let kcols_base = qcols_base + 4u * d;

            // Load `sh_x = dn_s = dn_delay1`, shift `dn_delay1 <- dn_delay2`, zero `dn_delay2`
            for (var i = tid; i < d; i += WG_SIZE) {
                sh_x[i] = states[dn_delay1_base + i];
                states[dn_delay1_base + i] = states[dn_delay2_base + i];
                states[dn_delay2_base + i] = 0.0;
            }
            // Load cached q/k metadata for this step `t` into shared memory
            if (tid < n_heads) {
                let h = tid;
                sh_q_inv[h] = states[m_base_t + 8u * n_heads + h];
                sh_q_mask[h] = bitcast<u32>(states[m_base_t + 9u * n_heads + h]);
                sh_k_inv[h] = states[m_base_t + 18u * n_heads + h];
                sh_k_mask[h] = bitcast<u32>(states[m_base_t + 19u * n_heads + h]);
                for (var j = 0u; j < TOP_K; j += 1u) {
                    sh_q_idx[h * 4u + j] = bitcast<u32>(states[m_base_t + h * 4u + j]);
                    sh_q_val[h * 4u + j] = states[m_base_t + 4u * n_heads + h * 4u + j];
                    sh_k_idx[h * 4u + j] = bitcast<u32>(states[m_base_t + 10u * n_heads + h * 4u + j]);
                    sh_k_val[h * 4u + j] = states[m_base_t + 14u * n_heads + h * 4u + j];
                }
            }
            workgroupBarrier();

            // 2A. 2D DeltaNet READ backward (`o_h = sum_{j=0..3} S_t[:, q_j] * q_val[j]`)
            let act_t = workgroupUniformLoad(&sh_active[t]);
            if (act_t != 0u) {
                for (var i = tid; i < d; i += WG_SIZE) {
                    let gi_rs = states[cg_off + i] * rs;
                    let oi = states[tc_off + 4u * d + i];
                    atomic_add_f32(lw + 3u * d + i, gi_rs * oi);
                    sh_t1[i] = gi_rs * weights[lw + 3u * d + i] * meta_f32(s_o_off + i);
                    sh_t2[i] = 0.0;
                }
                fwht_split_sh_t1(tid, d); // sh_t1 = do_h

                // Update 4 queried columns of `d_mat_s` in parallel across all `d` rows!
                for (var i = tid; i < d; i += WG_SIZE) {
                    let h = i >> 5u;
                    let r = i & 31u;
                    let dor = sh_t1[i];
                    let ds_off = dmats_off + h * 1024u;
                    for (var j = 0u; j < TOP_K; j += 1u) {
                        let col_idx = sh_q_idx[h * 4u + j];
                        let cell = ds_off + col_idx * HD + r;
                        states[cell] = clamp(states[cell] + dor * sh_q_val[h * 4u + j], -6.0, 6.0);
                    }
                }
                // Compute `dq_raw[j]` & exact L2-norm Jacobian per head (`tid < n_heads`)
                if (tid < n_heads) {
                    let h = tid;
                    let v_off = h * HD;
                    var dq_raw = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
                    var dot_q = 0.0;
                    for (var j = 0u; j < TOP_K; j += 1u) {
                        let qcb = qcols_base + (h * 4u + j) * HD;
                        var acc = 0.0;
                        for (var r = 0u; r < HD; r += 1u) {
                            acc += sh_t1[v_off + r] * states[qcb + r];
                        }
                        dq_raw[j] = acc;
                        dot_q += acc * sh_q_val[h * 4u + j];
                    }
                    let q_inv = sh_q_inv[h];
                    let q_mask = sh_q_mask[h];
                    for (var j = 0u; j < TOP_K; j += 1u) {
                        if (((q_mask >> j) & 1u) != 0u) {
                            let gq = clamp((dq_raw[j] - sh_q_val[h * 4u + j] * dot_q) * q_inv, -4.0, 4.0);
                            sh_t2[v_off + sh_q_idx[h * 4u + j]] = gq;
                        }
                    }
                }
                fwht_split_sh_t2(tid, d);
                for (var i = tid; i < d; i += WG_SIZE) {
                    let vq = sh_t2[i] * meta_f32(s_qk_off + i);
                    sh_x[i] += vq;
                    if (i >= split) {
                        states[dn_delay1_base + i] += 0.5 * vq * meta_f32(s_bi_off + i);
                    }
                }
                workgroupBarrier();
            }

            // 2B. 2D DeltaNet WRITE backward (`dv_t`, `dk_t`, `d_beta_logit[h]`, `dS_t -> dS_{t-1}`)
            // Step 1: Parallel `dv_h[r]` across all `d` rows into `sh_t1[i]`, zero `sh_t2[i]`
            for (var i = tid; i < d; i += WG_SIZE) {
                let h = i >> 5u;
                let r = i & 31u;
                let beta = sigmoid_f(weights[lw + 4u * d + h]);
                let ds_off = dmats_off + h * 1024u;
                var dv_r = 0.0;
                for (var j = 0u; j < TOP_K; j += 1u) {
                    let col_idx = sh_k_idx[h * 4u + j];
                    let sm = bitcast<u32>(states[sat_base + h * 4u + j]);
                    if (((sm >> r) & 1u) != 0u) {
                        dv_r += beta * states[ds_off + col_idx * HD + r] * sh_k_val[h * 4u + j];
                    }
                }
                sh_t1[i] = dv_r;
                sh_t2[i] = 0.0;
            }
            workgroupBarrier();

            // Step 2: Per-head `dk_raw`, `d_beta_h`, and L2-norm Jacobian (`tid < n_heads`)
            if (tid < n_heads) {
                let h = tid;
                let v_off = h * HD;
                let beta = sigmoid_f(weights[lw + 4u * d + h]);
                let ds_off = dmats_off + h * 1024u;
                var dk_raw = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
                var d_beta_h = 0.0;
                var dot_k = 0.0;
                for (var j = 0u; j < TOP_K; j += 1u) {
                    let col_idx = sh_k_idx[h * 4u + j];
                    let kv = sh_k_val[h * 4u + j];
                    let sm = bitcast<u32>(states[sat_base + h * 4u + j]);
                    let pre_off = kcols_base + (h * 4u + j) * HD;
                    var dot_diff = 0.0;
                    var dot_pre = 0.0;
                    for (var r = 0u; r < HD; r += 1u) {
                        if (((sm >> r) & 1u) != 0u) {
                            dot_diff += states[ds_off + col_idx * HD + r] * states[diff_base + v_off + r];
                        }
                        dot_pre += sh_t1[v_off + r] * states[pre_off + r];
                    }
                    dk_raw[j] = beta * dot_diff - dot_pre;
                    d_beta_h += dot_diff * kv;
                    dot_k += dk_raw[j] * kv;
                }
                sh_dbeta[h] += d_beta_h * beta * (1.0 - beta);
                let k_inv = sh_k_inv[h];
                let k_mask = sh_k_mask[h];
                for (var j = 0u; j < TOP_K; j += 1u) {
                    if (((k_mask >> j) & 1u) != 0u) {
                        let gk = clamp((dk_raw[j] - sh_k_val[h * 4u + j] * dot_k) * k_inv, -4.0, 4.0);
                        sh_t2[v_off + sh_k_idx[h * 4u + j]] = gk;
                    }
                }
            }
            workgroupBarrier();

            // Step 3: Propagate `dS_t -> dS_{t-1}` on the 4 touched columns in parallel across all `d` rows!
            for (var i = tid; i < d; i += WG_SIZE) {
                let h = i >> 5u;
                let r = i & 31u;
                let gamma = meta_f32(gamma_off + h);
                let dv_r = sh_t1[i];
                let ds_off = dmats_off + h * 1024u;
                for (var j = 0u; j < TOP_K; j += 1u) {
                    let col_idx = sh_k_idx[h * 4u + j];
                    let kv = sh_k_val[h * 4u + j];
                    let sm = bitcast<u32>(states[sat_base + h * 4u + j]);
                    let cell = ds_off + col_idx * HD + r;
                    let d_eff = select(0.0, states[cell], ((sm >> r) & 1u) != 0u);
                    states[cell] = clamp(gamma * d_eff - dv_r * kv, -6.0, 6.0);
                }
            }
            // Inverse split-half WHT on `dv` (`sh_t1`) and `dk` (`sh_t2`)
            fwht_split_sh_t1(tid, d);
            fwht_split_sh_t2(tid, d);
            for (var i = tid; i < d; i += WG_SIZE) {
                sh_x[i] += sh_t1[i] * meta_f32(s_v_off + i);
                let vk = sh_t2[i] * meta_f32(s_qk_off + i);
                states[dn_delay1_base + i] += vk;
                if (i >= split) {
                    states[dn_delay2_base + i] += 0.5 * vk * meta_f32(s_bi_off + i);
                }
            }
            workgroupBarrier();

            // 2C. Selective Mamba WHT-SSM exact BPTT at layer `l`
            for (var i = tid; i < d; i += WG_SIZE) {
                let gi_rs = select(0.0, states[cg_off + i] * rs, act_t != 0u);
                let hi = states[tc_off + 3u * d + i];
                if (act_t != 0u) {
                    atomic_add_f32(lw + 2u * d + i, gi_rs * hi);
                }
                let gh = gi_rs * weights[lw + 2u * d + i] + states[dh_carry_base + i];
                let gi = states[tc_off + 2u * d + i];
                let ri = states[tc_off + d + i];
                let ni = states[tc_off + i];
                let d_logit = gh * (ni - ri) * gi * (1.0 - gi);
                let alpha_v = weights[lw + i];
                sh_t2[i] = sh_x[i] + gi * gh + d_logit * alpha_v;
                atomic_add_f32(lw + i, d_logit * ni);
                atomic_add_f32(lw + d + i, d_logit);
                sh_t1[i] = (1.0 - gi) * gh;
            }
            fwht_sh_t1(tid, d);
            for (var i = tid; i < d; i += WG_SIZE) {
                states[dh_carry_base + i] = sh_t1[i] * meta_f32(s_rec_off + i);
            }
            // Back through Pre-RMSNorm of Time-Mix (`sh_t2`) and add to residual skip `chunk_grad[t]`!
            let inv_rms_t = states[tc_off + 7u * d];
            rms_norm_bwd_t2(tid, d, tc_off, inv_rms_t);
            for (var i = tid; i < d; i += WG_SIZE) {
                states[cg_off + i] += sh_t2[i];
            }
            if (tid == 0u) {
                sh_active[t] = 1u;
            }
            workgroupBarrier();
        }

        // Flush accumulated per-head `delta_beta_logit` grads once per layer!
        if (tid < n_heads) {
            atomic_add_f32(lw + 4u * d + tid, sh_dbeta[tid]);
        }
        workgroupBarrier();
    }

    // ========================================================================
    // PHASE 3: INPUT EMBEDDING BACKWARD (`FWHT` back into `E[cur, t-1, t-2]`)
    // ========================================================================
    for (var t = 0u; t < c_len; t += 1u) {
        let act_t = workgroupUniformLoad(&sh_active[t]);
        if (act_t == 0u) {
            continue;
        }
        let cg_off = chunk_grad_base + t * d;
        for (var i = tid; i < d; i += WG_SIZE) {
            sh_x[i] = states[cg_off + i];
        }
        fwht_sh_x(tid, d);
        let idx = P.chunk_pos + t;
        let cur = tokens[tok_base + idx];
        let t_m1 = select(cur, tokens[tok_base + idx - 1u], idx >= 1u);
        let t_m2 = select(t_m1, tokens[tok_base + idx - 2u], idx >= 2u);
        let e0 = P.off_in_emb + cur * d;
        let e1 = P.off_in_emb + t_m1 * d;
        let e2 = P.off_in_emb + t_m2 * d;
        for (var i = tid; i < d; i += WG_SIZE) {
            let gi = sh_x[i];
            atomic_add_f32(e0 + i, gi);
            atomic_add_f32(e1 + i, 0.45 * gi * meta_f32(P.off_s_m1 + i));
            atomic_add_f32(e2 + i, 0.22 * gi * meta_f32(P.off_s_m2 + i));
        }
        workgroupBarrier();
    }
}

// ============================================================================
// ENTRY POINT 2: `rmsprop_apply` — Exact Sparse-Skip RMSProp + Gradient Zero!
// ============================================================================

fn apply_rms_scalar(w_idx: u32, sq_idx: u32, lr: f32, decay: f32, clip: f32) {
    let raw_u = atomicExchange(&grads[w_idx], 0u);
    let g_raw = bitcast<f32>(raw_u) * P.grad_scale;
    if (g_raw == 0.0 || P.apply_updates == 0u) {
        return;
    }
    let g = clamp(g_raw, -3.0, 3.0);
    let b2 = select(0.998, 0.980, P.batch_size >= 16u);
    let new_s = clamp(b2 * sq[sq_idx] + (1.0 - b2) * g * g, 1e-4, 1e4);
    sq[sq_idx] = new_s;
    let step = clamp(lr * g / (sqrt(new_s) + 1e-2), -0.10, 0.10);
    weights[w_idx] = clamp(weights[w_idx] * decay - step, -clip, clip);
}

fn apply_rms_pair(w_idx: u32, sq_idx: u32, lr: f32, decay: f32, clip: f32) {
    let raw0 = atomicExchange(&grads[w_idx], 0u);
    let raw1 = atomicExchange(&grads[w_idx + 1u], 0u);
    let g0_r = bitcast<f32>(raw0) * P.grad_scale;
    let g1_r = bitcast<f32>(raw1) * P.grad_scale;
    if ((g0_r == 0.0 && g1_r == 0.0) || P.apply_updates == 0u) {
        return;
    }
    let c0 = clamp(g0_r, -3.0, 3.0);
    let c1 = clamp(g1_r, -3.0, 3.0);
    let g2 = 0.5 * (c0 * c0 + c1 * c1);
    let b2 = select(0.998, 0.980, P.batch_size >= 16u);
    let new_s = clamp(b2 * sq[sq_idx] + (1.0 - b2) * g2, 1e-4, 1e4);
    sq[sq_idx] = new_s;
    let sc = lr / (sqrt(new_s) + 1e-2);
    weights[w_idx] = clamp(weights[w_idx] * decay - clamp(c0 * sc, -0.10, 0.10), -clip, clip);
    weights[w_idx + 1u] = clamp(weights[w_idx + 1u] * decay - clamp(c1 * sc, -0.10, 0.10), -clip, clip);
}

@compute @workgroup_size(256)
fn rmsprop_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= P.total_sq) {
        return;
    }
    let d = P.dim;
    let lr = P.lr;
    let decay = 1.0 - P.wd;

    // 1. Input embeddings (`0 .. V*D`)
    if (idx < P.off_sq_layers_base) {
        apply_rms_scalar(P.off_in_emb + idx, idx, lr * 1.15, decay, 3.5);
        return;
    }
    // 2. Output tree weights (`off_sq_out_w .. off_sq_out_b`)
    if (idx >= P.off_sq_out_w) {
        if (idx < P.off_sq_out_b) {
            let rel = idx - P.off_sq_out_w;
            apply_rms_scalar(P.off_out_w + rel, idx, lr, decay, 4.0);
        } else {
            let rel = idx - P.off_sq_out_b;
            apply_rms_scalar(P.off_out_b + rel, idx, lr * 0.5, 1.0, 8.0);
        }
        return;
    }
    // 3. Per-layer Time-Mix + Channel-Mix (`Smooth3ResLut`)
    let rel_all = idx - P.off_sq_layers_base;
    let l = rel_all / P.layer_stride_sq;
    let r = rel_all % P.layer_stride_sq;
    let lw = P.off_layers_base + l * P.layer_stride_w;
    let n_heads = P.n_heads;
    let n_groups = d >> 1u;
    let c_len = n_groups * 16u;
    let m_len = n_groups * 256u;

    if (r < d) {
        apply_rms_scalar(lw + r, idx, lr * 0.12, decay, 1.5); // gate_alpha
    } else if (r < 2u * d) {
        apply_rms_scalar(lw + r, idx, lr * 0.12, 1.0, 3.0);   // gate_beta
    } else if (r < 3u * d) {
        apply_rms_scalar(lw + r, idx, lr * 0.35, decay, 2.5); // ssm_scale
    } else if (r < 4u * d) {
        apply_rms_scalar(lw + r, idx, lr * 0.35, decay, 2.5); // delta_scale
    } else if (r < 4u * d + n_heads) {
        apply_rms_scalar(lw + r, idx, lr * 0.15, 1.0, 2.5);   // delta_beta_logit
    } else {
        let lut_r = r - (4u * d + n_heads);
        let w_lut = lw + 4u * d + n_heads + lut_r * 2u;
        let lr_lut = lr * 1.4;
        if (lut_r < c_len) {
            apply_rms_pair(w_lut, idx, lr_lut, 1.0 - P.wd, 3.0);
        } else if (lut_r < c_len + m_len) {
            apply_rms_pair(w_lut, idx, lr_lut * 0.85, 1.0 - P.wd * 1.3, 3.0);
        } else {
            apply_rms_pair(w_lut, idx, lr_lut * 0.90, 1.0 - P.wd * 2.0, 3.0);
        }
    }
}
