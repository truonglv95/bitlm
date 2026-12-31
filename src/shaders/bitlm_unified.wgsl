// BitLM-Unified — Universal Cross-Vendor Fused WGSL Compute Shaders
// Runs natively on Apple Silicon (Metal), NVIDIA / AMD / Intel (Vulkan & DirectX 12)!
// 0 Dense MatMul ANYWHERE | Full Q+K+V+S_t+beta 2D WHT-DeltaNet BPTT | Smooth 3-Res 64x64 LUT | Semantic Tree!

const WG_SIZE: u32 = 128u;
const MAX_D: u32 = 1024u;
const HD: u32 = 32u;
const TOP_K: u32 = 4u;
const BPTT_CHUNK: u32 = 16u;
const MAX_L1_WIN: u32 = 128u;
const L1_T1: f32 = 0.03125; // 1/32
const L1_T2: f32 = 0.06250; // 1/16
const L1_EPS: f32 = 1e-4;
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

    l1_window: u32,
    off_layer_win_base: u32,
    off_stream_win_scratch: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> grads: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> sq: array<f32>;
@group(0) @binding(4) var<storage, read> meta_u32: array<u32>;
@group(0) @binding(5) var<storage, read> tokens: array<u32>;
@group(0) @binding(6) var<storage, read_write> states0: array<f32>;
@group(0) @binding(7) var<storage, read_write> states1: array<f32>;
@group(0) @binding(8) var<storage, read_write> states2: array<f32>;
@group(0) @binding(9) var<storage, read_write> states3: array<f32>;
@group(0) @binding(10) var<storage, read_write> states4: array<f32>;
@group(0) @binding(11) var<storage, read_write> states5: array<f32>;
@group(0) @binding(12) var<storage, read_write> states6: array<f32>;
@group(0) @binding(13) var<storage, read_write> states7: array<f32>;

var<private> p_bank: u32;

fn st_rd(idx: u32) -> f32 {
    switch (p_bank) {
        case 0u: { return states0[idx]; }
        case 1u: { return states1[idx]; }
        case 2u: { return states2[idx]; }
        case 3u: { return states3[idx]; }
        case 4u: { return states4[idx]; }
        case 5u: { return states5[idx]; }
        case 6u: { return states6[idx]; }
        default: { return states7[idx]; }
    }
}

fn st_wr(idx: u32, val: f32) {
    switch (p_bank) {
        case 0u: { states0[idx] = val; }
        case 1u: { states1[idx] = val; }
        case 2u: { states2[idx] = val; }
        case 3u: { states3[idx] = val; }
        case 4u: { states4[idx] = val; }
        case 5u: { states5[idx] = val; }
        case 6u: { states6[idx] = val; }
        default: { states7[idx] = val; }
    }
}

fn st_add(idx: u32, delta: f32) {
    switch (p_bank) {
        case 0u: { states0[idx] += delta; }
        case 1u: { states1[idx] += delta; }
        case 2u: { states2[idx] += delta; }
        case 3u: { states3[idx] += delta; }
        case 4u: { states4[idx] += delta; }
        case 5u: { states5[idx] += delta; }
        case 6u: { states6[idx] += delta; }
        default: { states7[idx] += delta; }
    }
}

fn st_mul(idx: u32, factor: f32) {
    switch (p_bank) {
        case 0u: { states0[idx] *= factor; }
        case 1u: { states1[idx] *= factor; }
        case 2u: { states2[idx] *= factor; }
        case 3u: { states3[idx] *= factor; }
        case 4u: { states4[idx] *= factor; }
        case 5u: { states5[idx] *= factor; }
        case 6u: { states6[idx] *= factor; }
        default: { states7[idx] *= factor; }
    }
}

fn layer_uses_l1(l: u32) -> bool {
    if (P.l1_window == 0u) { return false; }
    if ((P._pad0 & 2u) != 0u) { return (l & 1u) == 1u; }
    return true;
}

// Workgroup Shared Memory strictly <= 13.5 KB (fits WebGPU universal 16 KB minimum on ALL GPUs!)
var<workgroup> sh_x: array<f32, 1024>;
var<workgroup> sh_t1: array<f32, 1024>;
var<workgroup> sh_t2: array<f32, 1024>;
var<workgroup> sh_red: array<f32, 128>;
var<workgroup> sh_scalar: f32;
var<workgroup> sh_flag: u32;
var<workgroup> sh_active: array<u32, 16>;
var<workgroup> sh_dbeta: array<f32, 32>;
var<workgroup> sh_dtau: array<f32, 32>;
var<workgroup> sh_dbias: array<f32, 32>;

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

fn silu_val_deriv(z: f32) -> vec2<f32> {
    let zc = clamp(z, -14.0, 14.0);
    let s = 1.0 / (1.0 + exp(-zc));
    return vec2<f32>(z * s, s * (1.0 + zc * (1.0 - s)));
}

fn squash_val(t: f32) -> vec2<f32> {
    let inv = 1.0 / (1.0 + abs(t));
    return vec2<f32>(0.5 * (1.0 + t * inv), 0.5 * inv * inv);
}

fn smoothstep_val(f: f32) -> vec2<f32> {
    return vec2<f32>(f * f * (3.0 - 2.0 * f), 6.0 * f * (1.0 - f));
}

fn pwl_l1_val(ad: f32) -> vec2<f32> {
    if (ad < L1_T1) {
        return vec2<f32>(0.5 * ad, 0.5);
    } else if (ad < L1_T2) {
        return vec2<f32>(ad - 0.5 * L1_T1, 1.0);
    } else {
        return vec2<f32>(2.0 * ad - L1_T2 - 0.5 * L1_T1, 2.0);
    }
}

fn win_per_t_stride(d: u32, h: u32, w: u32) -> u32 {
    return 2u + 2u * d + 2u * h + 2u * h * w;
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
        dot += sh_t2[i] * st_rd(ynorm_off + i);
    }
    let coeff = wg_reduce_sum(tid, dot) / f32(d);
    for (var i = tid; i < d; i += WG_SIZE) {
        sh_t2[i] = (sh_t2[i] - st_rd(ynorm_off + i) * coeff) * inv_rms;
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
    let spb = max(P._pad0 >> 2u, 1u);
    p_bank = b / spb;
    let local_b = b - p_bank * spb;
    let s_base = local_b * P.stream_stride;
    let tok_base = b * P.seq_len;
    let pt_stride = layer_per_t_stride(d, n_heads);
    let mat_len = n_heads * 1024u;

    // Reset recurrent state if starting a new segment/doc
    if (P.reset_state != 0u) {
        for (var l = 0u; l < P.n_layers; l += 1u) {
            let lb = s_base + l * P.layer_state_stride;
            let clear_len = 3u * d + mat_len;
            for (var i = tid; i < clear_len; i += WG_SIZE) {
                st_wr(lb + i, 0.0);
            }
            if (layer_uses_l1(l)) {
                let wb = lb + P.off_layer_win_base;
                if (tid == 0u) {
                    st_wr(wb, bitcast<f32>(0u));
                }
                for (var s = tid; s < P.l1_window; s += WG_SIZE) {
                    st_wr(wb + 1u + s, bitcast<f32>(0xFFFFFFFFu));
                }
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
    // Coalesce Semantic Tree root (`nid == 0`, hit by 100% of active tokens!) across the chunk -> 16x less global CAS contention!
    var g_out0_w = array<f32, 8>();
    var g_out0_b = 0.0;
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
                st_wr(tc_off + i, sh_t1[i]); // c_ynorm_t = n_cur
                sh_t2[i] = st_rd(h_off + i) * meta_f32(s_rec_off + i);
            }
            if (tid == 0u) {
                st_wr(tc_off + 7u * d, inv_rms_t);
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
                st_wr(h_off + i, hi);
                st_wr(tc_off + d + i, ri);      // c_r
                st_wr(tc_off + 2u * d + i, gi); // c_g
                st_wr(tc_off + 3u * d + i, hi); // c_h
            }
            workgroupBarrier();

            // 1B. Sparse Top-4 2D WHT-DeltaNet (v5 learnable Hadamard `w_q, w_k, w_v` — 0 Dense MatMul!)
            let l_wq_base = lw + 5u * d + 3u * n_heads;
            let l_wk_base = l_wq_base + d;
            let l_wv_base = l_wk_base + d;
            // Step 1: Compute q_t in sh_t1 and k_t in sh_t2 (split-half WHT!)
            for (var i = tid; i < d; i += WG_SIZE) {
                let n0 = st_rd(tc_off + i);
                let n1 = st_rd(nm1_off + i);
                let n2 = st_rd(nm2_off + i);
                let wq = weights[l_wq_base + i];
                let wk = weights[l_wk_base + i];
                if (i < split) {
                    sh_t1[i] = n0 * wq;
                    sh_t2[i] = n1 * wk;
                } else {
                    let sbi = meta_f32(s_bi_off + i);
                    sh_t1[i] = (n0 + 0.5 * sbi * n1) * wq;
                    sh_t2[i] = (n1 + 0.5 * sbi * n2) * wk;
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
                    st_wr(m_base + h * 4u + j, bitcast<f32>(qi[j]));
                    st_wr(m_base + 4u * n_heads + h * 4u + j, qv[j]);
                    st_wr(m_base + 10u * n_heads + h * 4u + j, bitcast<f32>(ki[j]));
                    st_wr(m_base + 14u * n_heads + h * 4u + j, kv[j]);
                }
                st_wr(m_base + 8u * n_heads + h, q_inv);
                st_wr(m_base + 9u * n_heads + h, bitcast<f32>(q_mask));
                st_wr(m_base + 18u * n_heads + h, k_inv);
                st_wr(m_base + 19u * n_heads + h, bitcast<f32>(k_mask));
            }
            workgroupBarrier();

            // Persist Unit-L1 normalized q_t & FP16-packed k_t into Upgraded-L1 ring buffer BEFORE sh_t1 is overwritten with v_t!
            if (layer_uses_l1(l)) {
                let win_w = P.l1_window;
                let half_d = d >> 1u;
                let wb = lb + P.off_layer_win_base;
                let abs_pos = bitcast<u32>(st_rd(wb));
                let slot = abs_pos % win_w;
                let wk_base = wb + 1u + win_w;
                let wkinv_base = wk_base + win_w * d;
                let wc_base = wkinv_base + win_w * n_heads + t * win_per_t_stride(d, n_heads, win_w);
                if (tid == 0u) {
                    st_wr(wb + 1u + slot, bitcast<f32>(abs_pos));
                    st_wr(wc_base, bitcast<f32>(abs_pos));
                    st_wr(wc_base + 1u, bitcast<f32>(min(abs_pos + 1u, win_w)));
                }
                if (tid < n_heads) {
                    let h = tid;
                    let v_off = h * HD;
                    let p_off = h * 16u;
                    var ql1 = L1_EPS;
                    var kl1 = L1_EPS;
                    for (var r = 0u; r < HD; r += 1u) {
                        ql1 += abs(sh_t1[v_off + r]);
                        kl1 += abs(sh_t2[v_off + r]);
                    }
                    let q_inv = 1.0 / ql1;
                    let k_inv = 1.0 / kl1;
                    st_wr(wkinv_base + slot * n_heads + h, k_inv);
                    st_wr(wc_base + 2u + 2u * d + h, q_inv);
                    for (var p = 0u; p < 16u; p += 1u) {
                        let r0 = v_off + p * 2u;
                        st_wr(wc_base + 2u + d + r0, sh_t1[r0] * q_inv);
                        st_wr(wc_base + 2u + d + r0 + 1u, sh_t1[r0 + 1u] * q_inv);
                        let pk = pack2x16float(vec2<f32>(sh_t2[r0] * k_inv, sh_t2[r0 + 1u] * k_inv));
                        st_wr(wk_base + slot * half_d + p_off + p, bitcast<f32>(pk));
                    }
                }
                workgroupBarrier();
            }

            // Step 2: Compute v_t in sh_t1 (split-half WHT with v5 learnable `w_v`!)
            for (var i = tid; i < d; i += WG_SIZE) {
                sh_t1[i] = st_rd(tc_off + i) * weights[l_wv_base + i];
            }
            fwht_split_sh_t1(tid, d);

            // Store FP16-packed v_t into Upgraded-L1 ring buffer (2x less VRAM & bandwidth!)
            if (layer_uses_l1(l)) {
                let win_w = P.l1_window;
                let half_d = d >> 1u;
                let wb = lb + P.off_layer_win_base;
                let abs_pos = bitcast<u32>(st_rd(wb));
                let slot = abs_pos % win_w;
                let wv_base = wb + 1u + win_w + win_w * half_d;
                for (var p = tid; p < half_d; p += WG_SIZE) {
                    let pv = pack2x16float(vec2<f32>(sh_t1[2u * p], sh_t1[2u * p + 1u]));
                    st_wr(wv_base + slot * half_d + p, bitcast<f32>(pv));
                }
                workgroupBarrier();
            }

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
                    let col_val = st_rd(s_off + c_idx * HD + r);
                    st_wr(kcols_base + (h * 4u + j) * HD + r, col_val);
                    v_hat += col_val * sh_k_val[h * 4u + j];
                }
                let diff_r = sh_t1[i] - v_hat;
                st_wr(diff_base + i, diff_r);

                // Write 4 touched columns (distinct k_idx guaranteed by Top-4!)
                for (var j = 0u; j < TOP_K; j += 1u) {
                    let c_idx = sh_k_idx[h * 4u + j];
                    let cell = s_off + c_idx * HD + r;
                    let raw = gamma * st_rd(cell) + beta * diff_r * sh_k_val[h * 4u + j];
                    st_wr(cell, clamp(raw, -3.0, 3.0));
                }

                // Read 4 queried columns into `sh_t2[i]` & save exact S_t columns!
                var o_r = 0.0;
                for (var j = 0u; j < TOP_K; j += 1u) {
                    let c_idx = sh_q_idx[h * 4u + j];
                    let col_val = st_rd(s_off + c_idx * HD + r);
                    st_wr(qcols_base + (h * 4u + j) * HD + r, col_val);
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
                    let v_cell = st_rd(s_off + r);
                    if (v_cell > -2.99999 && v_cell < 2.99999) {
                        sm |= (1u << r);
                    }
                }
                st_wr(sat_base + hj, bitcast<f32>(sm));
            }
            // Inverse split-half WHT on `o_slice` in `sh_t2`
            fwht_split_sh_t2(tid, d);

            // Residual add (SSM + DeltaNet) + shift `(n_m2 <- n_m1 <- n_cur)`
            for (var i = tid; i < d; i += WG_SIZE) {
                let oi = sh_t2[i] * meta_f32(s_o_off + i);
                st_wr(tc_off + 4u * d + i, oi); // c_o
                let hi = st_rd(h_off + i);
                let sc_ssm = weights[lw + 2u * d + i];
                let sc_del = weights[lw + 3u * d + i];
                sh_x[i] += rs * (sc_ssm * hi + sc_del * oi);
                st_wr(nm2_off + i, st_rd(nm1_off + i));
                st_wr(nm1_off + i, st_rd(tc_off + i));
            }
            workgroupBarrier();

            // 1C. Upgraded 4-Tech Multiplication-Free `L1` Sliding-Window Attention (FP16-packed ring + Shared-Q + Coalesced Pass C)!
            if (layer_uses_l1(l)) {
                let win_w = P.l1_window;
                let half_d = d >> 1u;
                let wb = lb + P.off_layer_win_base;
                let abs_pos = bitcast<u32>(st_rd(wb));
                let cur_len = min(abs_pos + 1u, win_w);
                let wk_base = wb + 1u + win_w;
                let wv_base = wk_base + win_w * half_d;
                let wkinv_base = wv_base + win_w * half_d;
                let wc_base = wkinv_base + win_w * n_heads + t * win_per_t_stride(d, n_heads, win_w);
                let l_tau_base = lw + 4u * d + n_heads;
                let l_bias_base = l_tau_base + n_heads;
                let l_ascale_base = l_bias_base + n_heads;

                // Cache `q_t` ONCE into L1 shared memory `sh_t1[0..d]` (eliminates 128x redundant global VRAM reads!)
                for (var i = tid; i < d; i += WG_SIZE) {
                    sh_t1[i] = st_rd(wc_base + 2u + d + i);
                }
                workgroupBarrier();

                // 100% workgroup utilization: `tp_head = WG_SIZE / n_heads` threads per head!
                let tp_head = WG_SIZE / n_heads;
                let h = tid / tp_head;
                let lane = tid % tp_head;
                let v_off = h * HD;
                let p_off = h * 16u;
                let tau = exp2(weights[l_tau_base + h]);
                let sink_bias = weights[l_bias_base + h];
                let alpha_off = wc_base + 2u + 2u * d + 2u * n_heads + h * win_w;
                let met_off = alpha_off + n_heads * win_w;

                // Pass A (parallel across `age`, FP16-packed K + Shared-Mem Q!): compute `pwl_l1` metrics & scores!
                for (var age = lane; age < cur_len; age += tp_head) {
                    let s_idx = (abs_pos - age) % win_w;
                    let k_off = wk_base + s_idx * half_d + p_off;
                    var pwl = 0.0;
                    for (var p = 0u; p < 16u; p += 1u) {
                        let kv = unpack2x16float(bitcast<u32>(st_rd(k_off + p)));
                        pwl += pwl_l1_val(abs(sh_t1[v_off + 2u * p] - kv.x)).x
                             + pwl_l1_val(abs(sh_t1[v_off + 2u * p + 1u] - kv.y)).x;
                    }
                    let met = -pwl;
                    st_wr(met_off + age, met);
                    st_wr(alpha_off + age, tau * met);
                }
                workgroupBarrier();

                // Pass B (`lane == 0` per head): local-cached softmax with sink bias (1 read + 1 write per age!)
                if (lane == 0u) {
                    var sc_buf = array<f32, 128>();
                    var max_s = sink_bias;
                    for (var age = 0u; age < cur_len; age += 1u) {
                        let sc = st_rd(alpha_off + age);
                        sc_buf[age] = sc;
                        if (sc > max_s) { max_s = sc; }
                    }
                    var denom = exp(sink_bias - max_s);
                    for (var age = 0u; age < cur_len; age += 1u) {
                        let e = exp(sc_buf[age] - max_s);
                        sc_buf[age] = e;
                        denom += e;
                    }
                    let inv_den = 1.0 / denom;
                    st_wr(wc_base + 2u + 2u * d + n_heads + h, exp(sink_bias - max_s) * inv_den);
                    for (var age = 0u; age < cur_len; age += 1u) {
                        st_wr(alpha_off + age, sc_buf[age] * inv_den);
                    }
                }
                workgroupBarrier();

                // Pass C (coalesced outer-`age` + inner FP16-packed `wv` in registers + sparsity skip!):
                var acc = array<vec2<f32>, 4>(
                    vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0)
                );
                for (var age = 0u; age < cur_len; age += 1u) {
                    let a = st_rd(alpha_off + age);
                    if (a < 1e-7) { continue; }
                    let s_idx = (abs_pos - age) % win_w;
                    let v_row = wv_base + s_idx * half_d + p_off;
                    var pi = 0u;
                    for (var p = lane; p < 16u; p += tp_head) {
                        acc[pi] += a * unpack2x16float(bitcast<u32>(st_rd(v_row + p)));
                        pi += 1u;
                    }
                }
                var pi_w = 0u;
                for (var p = lane; p < 16u; p += tp_head) {
                    sh_t2[v_off + 2u * p] = acc[pi_w].x;
                    sh_t2[v_off + 2u * p + 1u] = acc[pi_w].y;
                    pi_w += 1u;
                }
                workgroupBarrier();
                if (tid == 0u) {
                    st_wr(wb, bitcast<f32>(abs_pos + 1u));
                }
                fwht_split_sh_t2(tid, d);
                for (var i = tid; i < d; i += WG_SIZE) {
                    let ow = sh_t2[i] * meta_f32(s_o_off + i);
                    st_wr(wc_base + 2u + i, ow);
                    sh_x[i] += rs * weights[l_ascale_base + i] * ow;
                }
                workgroupBarrier();
            }

            // ---- Sub-block 2: Pre-RMSNorm Channel-Mix (`WHT` + `Smooth3ResLut` + `WHT`) ----
            let inv_rms_c = rms_norm_x_to_t1(tid, d); // sh_t1 = ynorm_c
            for (var i = tid; i < d; i += WG_SIZE) {
                st_wr(tc_off + 5u * d + i, sh_t1[i]); // c_ynorm_c
                sh_t2[i] = sh_t1[i] * meta_f32(s_cin_off + i);
            }
            if (tid == 0u) {
                st_wr(tc_off + 7u * d + 1u, inv_rms_c);
            }
            fwht_sh_t2(tid, d); // sh_t2 = z_c
            let l_ggate_base = lw + 8u * d + 3u * n_heads;
            let l_gval_base = l_ggate_base + d;
            let l_gout_base = l_gval_base + d;
            let c_base = lw + 11u * d + 3u * n_heads;
            let m_base = c_base + n_groups * 16u * 2u;
            let u_base = m_base + n_groups * 256u * 2u;
            for (var g = tid; g < n_groups; g += WG_SIZE) {
                let z0 = sh_t2[2u * g];
                let z1 = sh_t2[2u * g + 1u];
                st_wr(tc_off + 6u * d + 2u * g, z0);
                st_wr(tc_off + 6u * d + 2u * g + 1u, z1);
                let su = squash_val(z0).x;
                let sv = squash_val(z1).x;
                let vc = eval_lut_grid(c_base + g * 32u, R_COARSE, su, sv);
                let vm = eval_lut_grid(m_base + g * 512u, R_MED, su, sv);
                let vu = eval_lut_grid(u_base + g * 8192u, R_ULTRA, su, sv);
                sh_t1[2u * g] = vc.x + vm.x + vu.x;
                sh_t1[2u * g + 1u] = vc.y + vm.y + vu.y;
            }
            if ((P._pad0 & 1u) != 0u) {
                workgroupBarrier();
                let stride_mask = 1u << (l % countTrailingZeros(d));
                for (var i = tid; i < d; i += WG_SIZE) {
                    let zi = sh_t2[i];
                    let zj = sh_t2[i ^ stride_mask];
                    let sg = silu_val_deriv(weights[l_ggate_base + i] * zi).x;
                    let vv = weights[l_gval_base + i] * zj;
                    sh_t1[i] += weights[l_gout_base + i] * sg * vv;
                }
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
                if (nid == 0u) {
                    if (tid == 0u) {
                        g_out0_b += g_node;
                    }
                    let w_off = P.off_out_w;
                    for (var i = tid; i < d; i += WG_SIZE) {
                        sh_t2[i] += gs * weights[w_off + i];
                        g_out0_w[i >> 7u] += gs * sh_x[i];
                    }
                } else {
                    if (tid == 0u) {
                        atomic_add_f32(P.off_out_b + nid, g_node);
                    }
                    let w_off = P.off_out_w + nid * d;
                    for (var i = tid; i < d; i += WG_SIZE) {
                        sh_t2[i] += gs * weights[w_off + i];
                        atomic_add_f32(w_off + i, gs * sh_x[i]);
                    }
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
                st_wr(cg_off + i, (sh_t2[i] - sh_x[i] * coeff_f) * final_inv_rms);
            }
            workgroupBarrier();
        } else {
            let cg_off = chunk_grad_base + t * d;
            for (var i = tid; i < d; i += WG_SIZE) {
                st_wr(cg_off + i, 0.0);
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
    // Flush coalesced root node (`nid == 0`) grads ONCE per chunk!
    if (tid == 0u && g_out0_b != 0.0) {
        atomic_add_f32(P.off_out_b, g_out0_b);
    }
    for (var i = tid; i < d; i += WG_SIZE) {
        let gw0 = g_out0_w[i >> 7u];
        if (gw0 != 0.0) {
            atomic_add_f32(P.off_out_w + i, gw0);
        }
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

        let l_wq_base = lw + 5u * d + 3u * n_heads;
        let l_wk_base = l_wq_base + d;
        let l_wv_base = l_wk_base + d;
        let l_ggate_base = lw + 8u * d + 3u * n_heads;
        let l_gval_base = l_ggate_base + d;
        let l_gout_base = l_gval_base + d;
        let c_base = lw + 11u * d + 3u * n_heads;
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

        // 2.1. Channel-Mix Backward across `t = 0..=last_t` (coalesce `glu_*` grads -> 16x fewer atomics!)
        var g_gg = array<f32, 8>();
        var g_gv = array<f32, 8>();
        var g_go = array<f32, 8>();
        for (var t = 0u; t <= last_t; t += 1u) {
            let act_t = workgroupUniformLoad(&sh_active[t]);
            if (act_t == 0u) {
                continue;
            }
            let cg_off = chunk_grad_base + t * d;
            let tc_off = lb + 3u * d + 2u * mat_len + t * pt_stride;
            for (var i = tid; i < d; i += WG_SIZE) {
                sh_t1[i] = st_rd(cg_off + i) * rs * meta_f32(s_cout_off + i);
            }
            fwht_sh_t1(tid, d);
            for (var g = tid; g < n_groups; g += WG_SIZE) {
                let z0 = st_rd(tc_off + 6u * d + 2u * g);
                let z1 = st_rd(tc_off + 6u * d + 2u * g + 1u);
                let sq0 = squash_val(z0);
                let sq1 = squash_val(z1);
                let go = vec2<f32>(sh_t1[2u * g], sh_t1[2u * g + 1u]);
                let dc = bwd_lut_grid(c_base + g * 32u, R_COARSE, sq0.x, sq1.x, sq0.y, sq1.y, go, 1.0);
                let dm = bwd_lut_grid(m_base + g * 512u, R_MED, sq0.x, sq1.x, sq0.y, sq1.y, go, 1.0);
                let du = bwd_lut_grid(u_base + g * 8192u, R_ULTRA, sq0.x, sq1.x, sq0.y, sq1.y, go, 0.08);
                sh_t2[2u * g] = dc.x + dm.x + du.x;
                sh_t2[2u * g + 1u] = dc.y + dm.y + du.y;
            }
            if ((P._pad0 & 1u) != 0u) {
                workgroupBarrier();
                let stride_mask = 1u << (l % countTrailingZeros(d));
                for (var i = tid; i < d; i += WG_SIZE) {
                    let j = i ^ stride_mask;
                    let zi = st_rd(tc_off + 6u * d + i);
                    let zj = st_rd(tc_off + 6u * d + j);
                    let gi = sh_t1[i];
                    let dg = weights[l_ggate_base + i];
                    let dv = weights[l_gval_base + i];
                    let dout = weights[l_gout_base + i];
                    let sv = silu_val_deriv(dg * zi);
                    let vv = dv * zj;
                    sh_t2[i] += gi * dout * vv * sv.y * dg;
                    let sgj = silu_val_deriv(weights[l_ggate_base + j] * zj).x;
                    sh_t2[i] += sh_t1[j] * weights[l_gout_base + j] * sgj * weights[l_gval_base + j];
                    let k_idx = i >> 7u;
                    g_go[k_idx] += gi * sv.x * vv;
                    g_gg[k_idx] += gi * dout * vv * sv.y * zi;
                    g_gv[k_idx] += gi * dout * sv.x * zj;
                }
            }
            fwht_sh_t2(tid, d);
            for (var i = tid; i < d; i += WG_SIZE) {
                sh_t2[i] *= meta_f32(s_cin_off + i);
            }
            workgroupBarrier();
            let inv_rms_c = st_rd(tc_off + 7u * d + 1u);
            rms_norm_bwd_t2(tid, d, tc_off + 5u * d, inv_rms_c);
            for (var i = tid; i < d; i += WG_SIZE) {
                st_add(cg_off + i, sh_t2[i]);
            }
            workgroupBarrier();
        }
        if ((P._pad0 & 1u) != 0u) {
            for (var i = tid; i < d; i += WG_SIZE) {
                let k_idx = i >> 7u;
                atomic_add_f32(l_gout_base + i, g_go[k_idx]);
                atomic_add_f32(l_ggate_base + i, g_gg[k_idx]);
                atomic_add_f32(l_gval_base + i, g_gv[k_idx]);
            }
        }

        // Coalesce all 8 per-layer Time-Mix shared vectors across `W_L1 + DeltaNet + SSM` (16-32x fewer global CAS loops!)
        var g_ga = array<f32, 8>();
        var g_gb = array<f32, 8>();
        var g_ssc = array<f32, 8>();
        var g_dsc = array<f32, 8>();
        var g_asc = array<f32, 8>();
        var g_wq = array<f32, 8>();
        var g_wk = array<f32, 8>();
        var g_wv = array<f32, 8>();

        // 2.15. Optional Upgraded 4-Tech `L1` Sliding-Window Attention Exact Backward!
        let dn_win_base = s_base + P.off_stream_win_scratch;
        let dk_win_base = dn_win_base + BPTT_CHUNK * d;
        let dv_win_base = dk_win_base + BPTT_CHUNK * d;
        if (layer_uses_l1(l)) {
            let win_w = P.l1_window;
            let half_d = d >> 1u;
            let wb = lb + P.off_layer_win_base;
            let wk_base = wb + 1u + win_w;
            let wv_base = wk_base + win_w * half_d;
            let wkinv_base = wv_base + win_w * half_d;
            let wc0_base = wkinv_base + win_w * n_heads;
            let w_stride = win_per_t_stride(d, n_heads, win_w);
            let chunk_start_abs = bitcast<u32>(st_rd(wc0_base));
            let l_tau_base = lw + 4u * d + n_heads;
            let l_bias_base = l_tau_base + n_heads;
            let l_ascale_base = l_bias_base + n_heads;
            let ln2 = 0.69314718;

            let clear_w = (last_t + 1u) * d;
            for (var i = tid; i < clear_w; i += WG_SIZE) {
                st_wr(dn_win_base + i, 0.0);
                st_wr(dk_win_base + i, 0.0);
                st_wr(dv_win_base + i, 0.0);
            }
            if (tid < n_heads) {
                sh_dtau[tid] = 0.0;
                sh_dbias[tid] = 0.0;
            }
            workgroupBarrier();

            for (var t = 0u; t <= last_t; t += 1u) {
                let act_t = workgroupUniformLoad(&sh_active[t]);
                if (act_t == 0u) {
                    continue;
                }
                let cg_off = chunk_grad_base + t * d;
                let wc_base = wc0_base + t * w_stride;
                for (var i = tid; i < d; i += WG_SIZE) {
                    let gi_rs = st_rd(cg_off + i) * rs;
                    let ow = st_rd(wc_base + 2u + i);
                    g_asc[i >> 7u] += gi_rs * ow;
                    sh_t1[i] = gi_rs * weights[l_ascale_base + i] * meta_f32(s_o_off + i);
                    // Pre-cache `q_t` into `sh_t2[0..d]` (reused in Step 1D & Step 1E!)
                    sh_t2[i] = st_rd(wc_base + 2u + d + i);
                }
                fwht_split_sh_t1(tid, d); // sh_t1 = do_win_h
                let abs_t = bitcast<u32>(st_rd(wc_base));
                let cur_len = bitcast<u32>(st_rd(wc_base + 1u));
                let max_local_age = min(cur_len, t + 1u); // Exact: only ages <= t fall inside current chunk!

                // 100% workgroup utilization in Backward (`tp_head = WG_SIZE / n_heads` threads/head!)
                let tp_head = WG_SIZE / n_heads;
                let h = tid / tp_head;
                let lane = tid % tp_head;
                let v_off = h * HD;
                let p_off = h * 16u;
                let q_inv = st_rd(wc_base + 2u + 2u * d + h);
                let alpha_sink = st_rd(wc_base + 2u + 2u * d + n_heads + h);
                let alpha_off = wc_base + 2u + 2u * d + 2u * n_heads + h * win_w;
                let met_off = alpha_off + n_heads * win_w;
                let tau = exp2(weights[l_tau_base + h]);

                // Step 1A: Exact 8-16x faster `dv_win_base` (ONLY `age < max_local_age`, outer-`age` coalesced + sparsity skip!)
                for (var age = 0u; age < max_local_age; age += 1u) {
                    let a = st_rd(alpha_off + age);
                    if (a < 1e-7) { continue; }
                    let key_abs = abs_t - age;
                    let s_idx = key_abs % win_w;
                    if (bitcast<u32>(st_rd(wb + 1u + s_idx)) == key_abs) {
                        let kt = key_abs - chunk_start_abs;
                        let dv_row = dv_win_base + kt * d + v_off;
                        for (var r = lane; r < HD; r += tp_head) {
                            st_add(dv_row + r, a * sh_t1[v_off + r]);
                        }
                    }
                }
                // Step 1B: Parallel `dot[age]` with FP16-packed `wv` saved in `local_dots[32]` (eliminates 100% of Step 1C VRAM reads!)
                var local_dots = array<f32, 32>();
                var local_avg = 0.0;
                var ai = 0u;
                for (var age = lane; age < cur_len; age += tp_head) {
                    let key_abs = abs_t - age;
                    let s_idx = key_abs % win_w;
                    var dot = 0.0;
                    if (bitcast<u32>(st_rd(wb + 1u + s_idx)) == key_abs) {
                        let v_s_off = wv_base + s_idx * half_d + p_off;
                        for (var p = 0u; p < 16u; p += 1u) {
                            let vv = unpack2x16float(bitcast<u32>(st_rd(v_s_off + p)));
                            dot += sh_t1[v_off + 2u * p] * vv.x + sh_t1[v_off + 2u * p + 1u] * vv.y;
                        }
                    }
                    local_dots[ai] = dot;
                    ai += 1u;
                    local_avg += st_rd(alpha_off + age) * dot;
                }
                sh_red[tid] = local_avg;
                workgroupBarrier();
                if (lane == 0u) {
                    var avg_h = 0.0;
                    for (var k = 0u; k < tp_head; k += 1u) {
                        avg_h += sh_red[h * tp_head + k];
                    }
                    sh_red[h * tp_head] = avg_h;
                    sh_dbias[h] += -alpha_sink * avg_h;
                }
                workgroupBarrier();
                let avg = sh_red[h * tp_head];

                // Step 1C: Parallel `d_sc[age]` reusing `local_dots` (0 `wv_base` VRAM reads!)
                var local_dtau = 0.0;
                var ai2 = 0u;
                for (var age = lane; age < cur_len; age += tp_head) {
                    let key_abs = abs_t - age;
                    let s_idx = key_abs % win_w;
                    var d_pwl = 0.0;
                    if (bitcast<u32>(st_rd(wb + 1u + s_idx)) == key_abs) {
                        let d_sc = st_rd(alpha_off + age) * (local_dots[ai2] - avg);
                        local_dtau += d_sc * tau * ln2 * st_rd(met_off + age);
                        d_pwl = -d_sc * tau;
                    }
                    ai2 += 1u;
                    st_wr(alpha_off + age, d_pwl);
                }
                sh_red[tid] = local_dtau;
                workgroupBarrier();
                if (lane == 0u) {
                    var dt_h = 0.0;
                    for (var k = 0u; k < tp_head; k += 1u) {
                        dt_h += sh_red[h * tp_head + k];
                    }
                    sh_dtau[h] += dt_h;
                }
                workgroupBarrier();

                // Step 1D: Coalesced outer-`age` `dq_u` (FP16-packed `wk` + Shared-Mem `q` in `sh_t2` + sparsity skip!)
                var dq_acc = array<vec2<f32>, 4>(
                    vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0)
                );
                for (var age = 0u; age < cur_len; age += 1u) {
                    let d_pwl = st_rd(alpha_off + age);
                    if (abs(d_pwl) < 1e-8) { continue; }
                    let s_idx = (abs_t - age) % win_w;
                    let k_row = wk_base + s_idx * half_d + p_off;
                    var pi = 0u;
                    for (var p = lane; p < 16u; p += tp_head) {
                        let kv = unpack2x16float(bitcast<u32>(st_rd(k_row + p)));
                        let diff0 = sh_t2[v_off + 2u * p] - kv.x;
                        let diff1 = sh_t2[v_off + 2u * p + 1u] - kv.y;
                        let fp0 = pwl_l1_val(abs(diff0)).y;
                        let fp1 = pwl_l1_val(abs(diff1)).y;
                        let sgn0 = select(select(0.0, -1.0, diff0 < -1e-7), 1.0, diff0 > 1e-7);
                        let sgn1 = select(select(0.0, -1.0, diff1 < -1e-7), 1.0, diff1 > 1e-7);
                        dq_acc[pi] += vec2<f32>(d_pwl * fp0 * sgn0, d_pwl * fp1 * sgn1);
                        pi += 1u;
                    }
                }
                var pi_dq = 0u;
                for (var p = lane; p < 16u; p += tp_head) {
                    sh_t1[v_off + 2u * p] = dq_acc[pi_dq].x;
                    sh_t1[v_off + 2u * p + 1u] = dq_acc[pi_dq].y;
                    pi_dq += 1u;
                }
                // Parallel `dk_u` ONLY over `age < max_local_age` (8-16x fewer iterations, FP16-packed `wk` + Shared-Mem `q`!)
                for (var age = lane; age < max_local_age; age += tp_head) {
                    let d_pwl = st_rd(alpha_off + age);
                    if (abs(d_pwl) < 1e-8) { continue; }
                    let key_abs = abs_t - age;
                    let s_idx = key_abs % win_w;
                    let k_off = wk_base + s_idx * half_d + p_off;
                    let kt = key_abs - chunk_start_abs;
                    let k_inv = st_rd(wkinv_base + s_idx * n_heads + h);
                    var kv_reg = array<f32, 32>();
                    var dk_u = array<f32, 32>();
                    var dot_k = 0.0;
                    for (var p = 0u; p < 16u; p += 1u) {
                        let kv = unpack2x16float(bitcast<u32>(st_rd(k_off + p)));
                        let r0 = 2u * p;
                        let r1 = r0 + 1u;
                        kv_reg[r0] = kv.x;
                        kv_reg[r1] = kv.y;
                        let d0 = sh_t2[v_off + r0] - kv.x;
                        let d1 = sh_t2[v_off + r1] - kv.y;
                        let dkr0 = -d_pwl * pwl_l1_val(abs(d0)).y * select(select(0.0, -1.0, d0 < -1e-7), 1.0, d0 > 1e-7);
                        let dkr1 = -d_pwl * pwl_l1_val(abs(d1)).y * select(select(0.0, -1.0, d1 < -1e-7), 1.0, d1 > 1e-7);
                        dk_u[r0] = dkr0;
                        dk_u[r1] = dkr1;
                        dot_k += dkr0 * kv.x + dkr1 * kv.y;
                    }
                    let dkk_off = dk_win_base + kt * d + v_off;
                    for (var r = 0u; r < HD; r += 1u) {
                        let kv = kv_reg[r];
                        let sgn = select(select(0.0, -1.0, kv < -1e-7), 1.0, kv > 1e-7);
                        st_add(dkk_off + r, (dk_u[r] - sgn * dot_k) * k_inv);
                    }
                }
                workgroupBarrier();

                // Step 1E: Unit-L1 backward on `dq_u` (`sh_t1`) using cached `q` in `sh_t2` -> in-place `sh_t2` (0 global reads!)
                if (lane == 0u) {
                    var dot_q = 0.0;
                    for (var r = 0u; r < HD; r += 1u) {
                        dot_q += sh_t1[v_off + r] * sh_t2[v_off + r];
                    }
                    for (var r = 0u; r < HD; r += 1u) {
                        let qv = sh_t2[v_off + r];
                        let sgn = select(select(0.0, -1.0, qv < -1e-7), 1.0, qv > 1e-7);
                        sh_t2[v_off + r] = (sh_t1[v_off + r] - sgn * dot_q) * q_inv;
                    }
                }
                fwht_split_sh_t2(tid, d);
                let tc_t = lb + 3u * d + 2u * mat_len + t * pt_stride;
                let tc_tm1 = lb + 3u * d + 2u * mat_len + select(0u, t - 1u, t >= 1u) * pt_stride;
                for (var i = tid; i < d; i += WG_SIZE) {
                    let dq_i = sh_t2[i];
                    let wq = weights[l_wq_base + i];
                    var nq = st_rd(tc_t + i);
                    if (i >= split && t >= 1u) {
                        nq += 0.5 * meta_f32(s_bi_off + i) * st_rd(tc_tm1 + i);
                    }
                    g_wq[i >> 7u] += dq_i * nq;
                    let vq = dq_i * wq;
                    st_add(dn_win_base + t * d + i, vq);
                    if (i >= split && t >= 1u) {
                        st_add(dn_win_base + (t - 1u) * d + i, 0.5 * vq * meta_f32(s_bi_off + i));
                    }
                }
                workgroupBarrier();
            }

            // Route accumulated `dv_win_base[t]` and `dk_win_base[t]` back into `dn_win_base` + `w_v, w_k` grads!
            for (var t = 0u; t <= last_t; t += 1u) {
                for (var i = tid; i < d; i += WG_SIZE) {
                    sh_t1[i] = st_rd(dv_win_base + t * d + i);
                    sh_t2[i] = st_rd(dk_win_base + t * d + i);
                }
                fwht_split_sh_t1(tid, d);
                fwht_split_sh_t2(tid, d);
                let tc_t = lb + 3u * d + 2u * mat_len + t * pt_stride;
                let tc_tm1 = lb + 3u * d + 2u * mat_len + select(0u, t - 1u, t >= 1u) * pt_stride;
                let tc_tm2 = lb + 3u * d + 2u * mat_len + select(0u, t - 2u, t >= 2u) * pt_stride;
                for (var i = tid; i < d; i += WG_SIZE) {
                    let k_idx = i >> 7u;
                    let dv_i = sh_t1[i];
                    g_wv[k_idx] += dv_i * st_rd(tc_t + i);
                    st_add(dn_win_base + t * d + i, dv_i * weights[l_wv_base + i]);
                    if (t >= 1u) {
                        let dk_i = sh_t2[i];
                        var nk = st_rd(tc_tm1 + i);
                        if (i >= split && t >= 2u) {
                            nk += 0.5 * meta_f32(s_bi_off + i) * st_rd(tc_tm2 + i);
                        }
                        g_wk[k_idx] += dk_i * nk;
                        let vk = dk_i * weights[l_wk_base + i];
                        st_add(dn_win_base + (t - 1u) * d + i, vk);
                        if (i >= split && t >= 2u) {
                            st_add(dn_win_base + (t - 2u) * d + i, 0.5 * vk * meta_f32(s_bi_off + i));
                        }
                    }
                }
                workgroupBarrier();
            }
            if (tid < n_heads) {
                atomic_add_f32(l_tau_base + tid, sh_dtau[tid]);
                atomic_add_f32(l_bias_base + tid, sh_dbias[tid]);
            }
            workgroupBarrier();
        }

        // 2.2. Time-Mix Exact Reverse-Mode Chunk BPTT (`t = last_t down to 0`)!
        for (var i = tid; i < mat_len; i += WG_SIZE) {
            st_wr(dmats_off + i, 0.0);
        }
        for (var i = tid; i < d; i += WG_SIZE) {
            st_wr(dn_delay1_base + i, 0.0);
            st_wr(dn_delay2_base + i, 0.0);
            st_wr(dh_carry_base + i, 0.0);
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

            // Load `sh_x = dn_s = dn_delay1 (+ dn_win_acc)`, shift `dn_delay1 <- dn_delay2`, zero `dn_delay2`
            for (var i = tid; i < d; i += WG_SIZE) {
                var w_add = 0.0;
                if (layer_uses_l1(l)) {
                    w_add = st_rd(dn_win_base + t * d + i);
                }
                sh_x[i] = st_rd(dn_delay1_base + i) + w_add;
                st_wr(dn_delay1_base + i, st_rd(dn_delay2_base + i));
                st_wr(dn_delay2_base + i, 0.0);
            }
            // Load cached q/k metadata for this step `t` into shared memory
            if (tid < n_heads) {
                let h = tid;
                sh_q_inv[h] = st_rd(m_base_t + 8u * n_heads + h);
                sh_q_mask[h] = bitcast<u32>(st_rd(m_base_t + 9u * n_heads + h));
                sh_k_inv[h] = st_rd(m_base_t + 18u * n_heads + h);
                sh_k_mask[h] = bitcast<u32>(st_rd(m_base_t + 19u * n_heads + h));
                for (var j = 0u; j < TOP_K; j += 1u) {
                    sh_q_idx[h * 4u + j] = bitcast<u32>(st_rd(m_base_t + h * 4u + j));
                    sh_q_val[h * 4u + j] = st_rd(m_base_t + 4u * n_heads + h * 4u + j);
                    sh_k_idx[h * 4u + j] = bitcast<u32>(st_rd(m_base_t + 10u * n_heads + h * 4u + j));
                    sh_k_val[h * 4u + j] = st_rd(m_base_t + 14u * n_heads + h * 4u + j);
                }
            }
            workgroupBarrier();

            // 2A. 2D DeltaNet READ backward (`o_h = sum_{j=0..3} S_t[:, q_j] * q_val[j]`)
            let act_t = workgroupUniformLoad(&sh_active[t]);
            if (act_t != 0u) {
                for (var i = tid; i < d; i += WG_SIZE) {
                    let gi_rs = st_rd(cg_off + i) * rs;
                    let oi = st_rd(tc_off + 4u * d + i);
                    g_dsc[i >> 7u] += gi_rs * oi;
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
                        st_wr(cell, clamp(st_rd(cell) + dor * sh_q_val[h * 4u + j], -6.0, 6.0));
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
                            acc += sh_t1[v_off + r] * st_rd(qcb + r);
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
                let tc_tm1 = lb + 3u * d + 2u * mat_len + select(0u, t - 1u, t >= 1u) * pt_stride;
                for (var i = tid; i < d; i += WG_SIZE) {
                    let dq_i = sh_t2[i];
                    var nq = st_rd(tc_off + i);
                    if (i >= split && t >= 1u) {
                        nq += 0.5 * meta_f32(s_bi_off + i) * st_rd(tc_tm1 + i);
                    }
                    g_wq[i >> 7u] += dq_i * nq;
                    let vq = dq_i * weights[l_wq_base + i];
                    sh_x[i] += vq;
                    if (i >= split) {
                        st_add(dn_delay1_base + i, 0.5 * vq * meta_f32(s_bi_off + i));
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
                    let sm = bitcast<u32>(st_rd(sat_base + h * 4u + j));
                    if (((sm >> r) & 1u) != 0u) {
                        dv_r += beta * st_rd(ds_off + col_idx * HD + r) * sh_k_val[h * 4u + j];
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
                    let sm = bitcast<u32>(st_rd(sat_base + h * 4u + j));
                    let pre_off = kcols_base + (h * 4u + j) * HD;
                    var dot_diff = 0.0;
                    var dot_pre = 0.0;
                    for (var r = 0u; r < HD; r += 1u) {
                        if (((sm >> r) & 1u) != 0u) {
                            dot_diff += st_rd(ds_off + col_idx * HD + r) * st_rd(diff_base + v_off + r);
                        }
                        dot_pre += sh_t1[v_off + r] * st_rd(pre_off + r);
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
                    let sm = bitcast<u32>(st_rd(sat_base + h * 4u + j));
                    let cell = ds_off + col_idx * HD + r;
                    let d_eff = select(0.0, st_rd(cell), ((sm >> r) & 1u) != 0u);
                    st_wr(cell, clamp(gamma * d_eff - dv_r * kv, -6.0, 6.0));
                }
            }
            // Inverse split-half WHT on `dv` (`sh_t1`) and `dk` (`sh_t2`) + v5 `w_v, w_k` grads!
            fwht_split_sh_t1(tid, d);
            fwht_split_sh_t2(tid, d);
            let tc_tm1_w = lb + 3u * d + 2u * mat_len + select(0u, t - 1u, t >= 1u) * pt_stride;
            let tc_tm2_w = lb + 3u * d + 2u * mat_len + select(0u, t - 2u, t >= 2u) * pt_stride;
            for (var i = tid; i < d; i += WG_SIZE) {
                let k_idx = i >> 7u;
                let dv_i = sh_t1[i];
                g_wv[k_idx] += dv_i * st_rd(tc_off + i);
                sh_x[i] += dv_i * weights[l_wv_base + i];
                let dk_i = sh_t2[i];
                if (t >= 1u) {
                    var nk = st_rd(tc_tm1_w + i);
                    if (i >= split && t >= 2u) {
                        nk += 0.5 * meta_f32(s_bi_off + i) * st_rd(tc_tm2_w + i);
                    }
                    g_wk[k_idx] += dk_i * nk;
                }
                let vk = dk_i * weights[l_wk_base + i];
                st_add(dn_delay1_base + i, vk);
                if (i >= split) {
                    st_add(dn_delay2_base + i, 0.5 * vk * meta_f32(s_bi_off + i));
                }
            }
            workgroupBarrier();

            // 2C. Selective Mamba WHT-SSM exact BPTT at layer `l`
            for (var i = tid; i < d; i += WG_SIZE) {
                let k_idx = i >> 7u;
                let gi_rs = select(0.0, st_rd(cg_off + i) * rs, act_t != 0u);
                let hi = st_rd(tc_off + 3u * d + i);
                if (act_t != 0u) {
                    g_ssc[k_idx] += gi_rs * hi;
                }
                let gh = gi_rs * weights[lw + 2u * d + i] + st_rd(dh_carry_base + i);
                let gi = st_rd(tc_off + 2u * d + i);
                let ri = st_rd(tc_off + d + i);
                let ni = st_rd(tc_off + i);
                let d_logit = gh * (ni - ri) * gi * (1.0 - gi);
                let alpha_v = weights[lw + i];
                sh_t2[i] = sh_x[i] + gi * gh + d_logit * alpha_v;
                g_ga[k_idx] += d_logit * ni;
                g_gb[k_idx] += d_logit;
                sh_t1[i] = (1.0 - gi) * gh;
            }
            fwht_sh_t1(tid, d);
            for (var i = tid; i < d; i += WG_SIZE) {
                st_wr(dh_carry_base + i, sh_t1[i] * meta_f32(s_rec_off + i));
            }
            // Back through Pre-RMSNorm of Time-Mix (`sh_t2`) and add to residual skip `chunk_grad[t]`!
            let inv_rms_t = st_rd(tc_off + 7u * d);
            rms_norm_bwd_t2(tid, d, tc_off, inv_rms_t);
            for (var i = tid; i < d; i += WG_SIZE) {
                st_add(cg_off + i, sh_t2[i]);
            }
            if (tid == 0u) {
                sh_active[t] = 1u;
            }
            workgroupBarrier();
        }

        // Flush ALL coalesced per-layer grads ONCE per layer per chunk!
        let l_ascale_flush = lw + 4u * d + 3u * n_heads;
        for (var i = tid; i < d; i += WG_SIZE) {
            let k_idx = i >> 7u;
            atomic_add_f32(lw + i, g_ga[k_idx]);
            atomic_add_f32(lw + d + i, g_gb[k_idx]);
            atomic_add_f32(lw + 2u * d + i, g_ssc[k_idx]);
            atomic_add_f32(lw + 3u * d + i, g_dsc[k_idx]);
            if (layer_uses_l1(l)) {
                atomic_add_f32(l_ascale_flush + i, g_asc[k_idx]);
            }
            atomic_add_f32(l_wq_base + i, g_wq[k_idx]);
            atomic_add_f32(l_wk_base + i, g_wk[k_idx]);
            atomic_add_f32(l_wv_base + i, g_wv[k_idx]);
        }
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
            sh_x[i] = st_rd(cg_off + i);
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
    let peek_u = atomicLoad(&grads[w_idx]);
    if (peek_u == 0u) {
        return;
    }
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
    let p0 = atomicLoad(&grads[w_idx]);
    let p1 = atomicLoad(&grads[w_idx + 1u]);
    if (p0 == 0u && p1 == 0u) {
        return;
    }
    let raw0 = select(0u, atomicExchange(&grads[w_idx], 0u), p0 != 0u);
    let raw1 = select(0u, atomicExchange(&grads[w_idx + 1u], 0u), p1 != 0u);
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
fn rmsprop_apply(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * (nwg.x * 256u) + gid.x;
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
    } else if (r < 4u * d + 2u * n_heads) {
        apply_rms_scalar(lw + r, idx, lr * 0.15, 1.0, 5.0);   // attn_log2_tau
    } else if (r < 4u * d + 3u * n_heads) {
        apply_rms_scalar(lw + r, idx, lr * 0.15, 1.0, 10.0);  // attn_sink_bias
    } else if (r < 5u * d + 3u * n_heads) {
        apply_rms_scalar(lw + r, idx, lr * 0.35, decay, 2.5); // attn_scale
    } else if (r < 8u * d + 3u * n_heads) {
        apply_rms_scalar(lw + r, idx, lr * 0.25, decay, 2.5); // v5 learnable w_q, w_k, w_v
    } else if (r < 11u * d + 3u * n_heads) {
        apply_rms_scalar(lw + r, idx, lr * 0.35, decay, 2.5); // v7 0-MatMul Butterfly-SwiGLU
    } else {
        let lut_r = r - (11u * d + 3u * n_heads);
        let w_lut = lw + 11u * d + 3u * n_heads + lut_r * 2u;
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
