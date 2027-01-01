// __SUBGROUP_HEADER__
// BitLM v7 Pure 2-Bit W2A8/W1.58A8 GPU Compute Shaders (Metal / Vulkan / DX12 via wgpu WGSL).
//
// Full-layer GPU-resident token decoding (ZERO CPU<->GPU sync across all layers):
//   - Supports 1.58-bit Ternary (`{-1,0,+1}`), ParetoQ 2.0-bit (`{-3,-1,+1,+3}`), AND
//     Combo Vang (`Block-128 FWHT` + `Group-128 FP16 Scale` + `Non-Uniform 4-Level LUT`)!
//   - Fused Block-128 FWHT inside quantizers (0 extra kernel launches, 0 mutation of MoE router input!)
//   - 32 lanes x 1 u32 = 128-byte coalesced cache-line bursts, 4 rows/thread, 1-cycle `subgroupAdd`!

struct DispatchParams {
    // 16 x u32 = 64 bytes (padded to 256-byte dynamic uniform slot on host)
    out_dim: u32,       // e.g. output rows, d_model, vocab_size, or n_heads
    in_dim: u32,        // e.g. input cols, ffn_dim, or head_dim
    w_off: u32,         // u32 word offset into `w_packed`
    gamma_off: u32,     // f32 offset into `w_meta` (or norm_w / group_scales_f16 packed offset)
    bias_off: u32,      // f32 offset into `w_meta` (0xFFFFFFFFu = no bias)
    in_off: u32,        // f32 offset into `act_buf` (source vector / gate)
    in2_off: u32,       // f32 offset into `act_buf` (up / k / xscale_slot)
    out_off: u32,       // f32 offset into `act_buf` (destination vector)
    aux0: u32,          // n_kv_heads / lut_off (for Group-128) / rot_off (for FWHT quantizers)
    aux1: u32,          // top_k / expert_slot / max_seq_len / row_gs_words (for Group-128)
    aux2: u32,          // q_norm_off / expert_w_stride_u32
    aux3: u32,          // k_norm_off / expert_meta_stride (or expert_lut_stride in low16 + expert_gs_stride)
    f0: f32,            // eps / inv_sqrt_hd / scalar_gamma
    f1: f32,            // reserved
    flags: u32,         // bit0=res, bit1=per_row_g, bit2=swiglu, bit3=moe, bit4=f32_emb, bit5=use_aux, bit6=exp_scale, bit7=symm2, bit8=fwht128
    row_words: u32,     // u32 words per row of `w_packed` (ceil(in_dim / 16) for 2-bit, ceil(in_dim / 4) for i8)
};

@group(0) @binding(0) var<uniform> p: DispatchParams;

// Group 1: Global step state + GPU-resident activations + FP32 KV cache + logits
@group(1) @binding(0) var<storage, read> step_info: array<u32>; // [0]=token_id, [1]=pos
@group(1) @binding(1) var<storage, read_write> act_buf: array<f32>;
@group(1) @binding(2) var<storage, read_write> xq_buf: array<vec4<u32>>; // 16 x i8 per vec4<u32> (L1-resident!)
@group(1) @binding(3) var<storage, read_write> kv_cache: array<f32>;     // Exact FP32 KV-cache (matches CPU!)
@group(1) @binding(4) var<storage, read> aux_buf: array<f32>;            // rope_cos, rope_sin, final_norm
@group(1) @binding(5) var<storage, read_write> logits_buf: array<f32>;

// Group 2: Per-layer (or Emb/LM-Head) coalesced u32 weight buffers + MoE selected expert indices
@group(2) @binding(0) var<storage, read> w_packed: array<u32>;
@group(2) @binding(1) var<storage, read> w_meta: array<f32>;
@group(2) @binding(2) var<storage, read_write> top_idx_buf: array<u32>;

var<workgroup> sh_f32: array<f32, 256>;
var<workgroup> sh_u32: array<u32, 256>;
var<workgroup> sh_vec4: array<vec4<f32>, 128>; // 4 SIMD-groups x 32 lanes x 4 rows = 2 KB

const INV_SQRT_128: f32 = 0.08838834764831845;

// Matches Rust `f32::round()` (round-half-away-from-zero) bit-for-bit!
fn round_half_away(v: f32) -> f32 {
    return select(ceil(v - 0.5), floor(v + 0.5), v >= 0.0);
}

// Pack 4 exact integer floats in [-127.0, 127.0] into 4 signed bytes of a `u32`.
fn pack_4xi8(q0: f32, q1: f32, q2: f32, q3: f32) -> u32 {
    let b0 = bitcast<u32>(i32(q0)) & 0xFFu;
    let b1 = (bitcast<u32>(i32(q1)) & 0xFFu) << 8u;
    let b2 = (bitcast<u32>(i32(q2)) & 0xFFu) << 16u;
    let b3 = (bitcast<u32>(i32(q3)) & 0xFFu) << 24u;
    return b0 | b1 | b2 | b3;
}

// Decode FP16 group scale at `(row_gs_base, g)` stored as 2 x f16 packed in `w_meta`.
fn load_group_scale_f16(row_gs_base: u32, g: u32) -> f32 {
    let pair = unpack2x16float(bitcast<u32>(w_meta[row_gs_base + (g >> 1u)]));
    return select(pair.x, pair.y, (g & 1u) != 0u);
}

// ------------------------------------------------------------------------------
// 1. Token Embedding Lookup (`INT8 per-row` in `u32` or `F32` -> `act_buf[out_off..]`)
// ------------------------------------------------------------------------------
@compute @workgroup_size(256)
fn embed_lookup(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    let d = p.in_dim;
    if (j >= d) {
        return;
    }
    let tid = min(step_info[0], p.out_dim - 1u);
    if ((p.flags & 16u) != 0u) {
        act_buf[p.out_off + j] = w_meta[tid * d + j];
    } else {
        let scale = w_meta[tid];
        let word_idx = tid * p.row_words + (j >> 2u);
        let shift = (j & 3u) * 8u;
        let qv = extractBits(bitcast<i32>(w_packed[word_idx]), shift, 8u);
        act_buf[p.out_off + j] = f32(qv) * scale;
    }
}

// ------------------------------------------------------------------------------
// 2. Fused RMSNorm + Optional Block-128 FWHT + Per-Token Absmax INT8 Quantize
//    - Keeps `act_buf[out_off..]` UNROTATED (safe for MoE router!)
//    - When `flags & 256 != 0`, writes rotated vector to `act_buf[aux0..]` and quantizes that!
// ------------------------------------------------------------------------------
@compute @workgroup_size(256)
fn rms_norm_quant_i8(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let d = p.in_dim;
    let use_aux = (p.flags & 32u) != 0u;
    let use_fwht = (p.flags & 256u) != 0u;

    var ss: f32 = 0.0;
    for (var i = lid; i < d; i += 256u) {
        let v = act_buf[p.in_off + i];
        ss += v * v;
    }
    sh_f32[lid] = ss;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            sh_f32[lid] += sh_f32[lid + s];
        }
        workgroupBarrier();
    }
    let inv_rms = 1.0 / sqrt(sh_f32[0] / f32(d) + p.f0);

    var amax: f32 = 0.0;
    for (var i = lid; i < d; i += 256u) {
        let sc = select(w_meta[p.gamma_off + i], aux_buf[p.gamma_off + i], use_aux);
        let nv = act_buf[p.in_off + i] * inv_rms * sc;
        act_buf[p.out_off + i] = nv;
        if (!use_fwht) {
            amax = max(amax, abs(nv));
        }
    }
    storageBarrier();

    var q_src = p.out_off;
    if (use_fwht) {
        q_src = p.aux0;
        let full_blks = d >> 7u;
        let half_id = lid >> 7u;
        let loc = lid & 127u;
        for (var blk = 0u; blk < full_blks; blk += 2u) {
            let b_id = blk + half_id;
            if (b_id < full_blks) {
                sh_f32[lid] = act_buf[p.out_off + b_id * 128u + loc];
            } else {
                sh_f32[lid] = 0.0;
            }
            // __SG_FWHT_128__
            workgroupBarrier();
            for (var h = 1u; h < 128u; h <<= 1u) {
                let a = sh_f32[lid];
                let b = sh_f32[lid ^ h];
                workgroupBarrier();
                sh_f32[lid] = select(a + b, b - a, (lid & h) != 0u);
                workgroupBarrier();
            }
            // __SG_FWHT_END__
            if (b_id < full_blks) {
                let rv = sh_f32[lid] * INV_SQRT_128;
                act_buf[q_src + b_id * 128u + loc] = rv;
                amax = max(amax, abs(rv));
            }
        }
        let tail_start = full_blks * 128u;
        for (var i = tail_start + lid; i < d; i += 256u) {
            let tv = act_buf[p.out_off + i];
            act_buf[q_src + i] = tv;
            amax = max(amax, abs(tv));
        }
        storageBarrier();
    }

    sh_f32[lid] = amax;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            sh_f32[lid] = max(sh_f32[lid], sh_f32[lid + s]);
        }
        workgroupBarrier();
    }
    let max_abs = sh_f32[0];
    let scale = select(0.0, max_abs / 127.0, max_abs >= 1e-12);
    let inv_scale = select(0.0, 127.0 / max_abs, max_abs >= 1e-12);

    let n_vec4 = (d + 15u) >> 4u;
    var qsum: f32 = 0.0;
    for (var v = lid; v < n_vec4; v += 256u) {
        let b0 = v * 16u;
        var words = vec4<u32>(0u, 0u, 0u, 0u);
        for (var k = 0u; k < 4u; k += 1u) {
            let base = b0 + k * 4u;
            let q0 = select(0.0, clamp(round_half_away(act_buf[q_src + base] * inv_scale), -127.0, 127.0), base < d);
            let q1 = select(0.0, clamp(round_half_away(act_buf[q_src + base + 1u] * inv_scale), -127.0, 127.0), base + 1u < d);
            let q2 = select(0.0, clamp(round_half_away(act_buf[q_src + base + 2u] * inv_scale), -127.0, 127.0), base + 2u < d);
            let q3 = select(0.0, clamp(round_half_away(act_buf[q_src + base + 3u] * inv_scale), -127.0, 127.0), base + 3u < d);
            qsum += q0 + q1 + q2 + q3;
            words[k] = pack_4xi8(q0, q1, q2, q3);
        }
        xq_buf[v] = words;
    }
    sh_f32[lid] = qsum;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            sh_f32[lid] += sh_f32[lid + s];
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        act_buf[p.in2_off] = scale;
        act_buf[p.in2_off + 1u] = sh_f32[0];
    }
}

// ------------------------------------------------------------------------------
// 3. Standalone Absmax INT8 Quantizer (+ Optional Block-128 FWHT into `act_buf[aux0..]`)
// ------------------------------------------------------------------------------
@compute @workgroup_size(256)
fn quant_i8_vec(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let n = p.in_dim;
    let use_fwht = (p.flags & 256u) != 0u;

    var amax: f32 = 0.0;
    var q_src = p.in_off;
    if (use_fwht) {
        q_src = p.aux0;
        let full_blks = n >> 7u;
        let half_id = lid >> 7u;
        let loc = lid & 127u;
        for (var blk = 0u; blk < full_blks; blk += 2u) {
            let b_id = blk + half_id;
            if (b_id < full_blks) {
                sh_f32[lid] = act_buf[p.in_off + b_id * 128u + loc];
            } else {
                sh_f32[lid] = 0.0;
            }
            // __SG_FWHT_128__
            workgroupBarrier();
            for (var h = 1u; h < 128u; h <<= 1u) {
                let a = sh_f32[lid];
                let b = sh_f32[lid ^ h];
                workgroupBarrier();
                sh_f32[lid] = select(a + b, b - a, (lid & h) != 0u);
                workgroupBarrier();
            }
            // __SG_FWHT_END__
            if (b_id < full_blks) {
                let rv = sh_f32[lid] * INV_SQRT_128;
                act_buf[q_src + b_id * 128u + loc] = rv;
                amax = max(amax, abs(rv));
            }
        }
        let tail_start = full_blks * 128u;
        for (var i = tail_start + lid; i < n; i += 256u) {
            let tv = act_buf[p.in_off + i];
            act_buf[q_src + i] = tv;
            amax = max(amax, abs(tv));
        }
        storageBarrier();
    } else {
        for (var i = lid; i < n; i += 256u) {
            amax = max(amax, abs(act_buf[p.in_off + i]));
        }
    }

    sh_f32[lid] = amax;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            sh_f32[lid] = max(sh_f32[lid], sh_f32[lid + s]);
        }
        workgroupBarrier();
    }
    let max_abs = sh_f32[0];
    let scale = select(0.0, max_abs / 127.0, max_abs >= 1e-12);
    let inv_scale = select(0.0, 127.0 / max_abs, max_abs >= 1e-12);

    let n_vec4 = (n + 15u) >> 4u;
    var qsum: f32 = 0.0;
    for (var v = lid; v < n_vec4; v += 256u) {
        let b0 = v * 16u;
        var words = vec4<u32>(0u, 0u, 0u, 0u);
        for (var k = 0u; k < 4u; k += 1u) {
            let base = b0 + k * 4u;
            let q0 = select(0.0, clamp(round_half_away(act_buf[q_src + base] * inv_scale), -127.0, 127.0), base < n);
            let q1 = select(0.0, clamp(round_half_away(act_buf[q_src + base + 1u] * inv_scale), -127.0, 127.0), base + 1u < n);
            let q2 = select(0.0, clamp(round_half_away(act_buf[q_src + base + 2u] * inv_scale), -127.0, 127.0), base + 2u < n);
            let q3 = select(0.0, clamp(round_half_away(act_buf[q_src + base + 3u] * inv_scale), -127.0, 127.0), base + 3u < n);
            qsum += q0 + q1 + q2 + q3;
            words[k] = pack_4xi8(q0, q1, q2, q3);
        }
        xq_buf[v] = words;
    }
    sh_f32[lid] = qsum;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            sh_f32[lid] += sh_f32[lid + s];
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        act_buf[p.in2_off] = scale;
        act_buf[p.in2_off + 1u] = sh_f32[0];
    }
}

// ------------------------------------------------------------------------------
// 4a. Coalesced 128-Byte Cache-Line 2-Bit Ternary & ParetoQ 2.0-bit GEMV (`W1.58A8` / `W2A8`)
// ------------------------------------------------------------------------------
@compute @workgroup_size(128)
fn ternary_gemv_w158a8(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let sg = lid >> 5u;    // 0..3 (4 SIMD-groups per WG)
    let lane = lid & 31u;  // 0..31 (32 lanes = 128-byte coalesced burst!)
    let row0 = wgid.x * 16u + sg * 4u;
    let out_dim = p.out_dim;

    var w_base = p.w_off;
    var g_base = p.gamma_off;
    var expert_scale: f32 = 1.0;

    if ((p.flags & 8u) != 0u) {
        let e_idx = top_idx_buf[p.aux1];
        w_base += e_idx * p.aux2;
        g_base += e_idx * p.aux3;
        if ((p.flags & 64u) != 0u) {
            expert_scale = act_buf[p.in_off + p.aux1];
        }
    }

    let r0 = min(row0, out_dim - 1u);
    let r1 = min(row0 + 1u, out_dim - 1u);
    let r2 = min(row0 + 2u, out_dim - 1u);
    let r3 = min(row0 + 3u, out_dim - 1u);

    let row_w = p.row_words; // u32 words per row (`ceil(in_dim / 16)`)
    let rb0 = w_base + r0 * row_w;
    let rb1 = w_base + r1 * row_w;
    let rb2 = w_base + r2 * row_w;
    let rb3 = w_base + r3 * row_w;

    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    let m = 0x03030303u;

    if (row0 < out_dim) {
        for (var wi = lane; wi < row_w; wi += 32u) {
            let xq = xq_buf[wi]; // 16 x i8 (128-bit L1-cached load)
            let w0 = w_packed[rb0 + wi];
            let w1 = w_packed[rb1 + wi];
            let w2 = w_packed[rb2 + wi];
            let w3 = w_packed[rb3 + wi];

            var xv = unpack4x8snorm(xq.x);
            acc.x += dot(unpack4x8unorm(w0 & m), xv);
            acc.y += dot(unpack4x8unorm(w1 & m), xv);
            acc.z += dot(unpack4x8unorm(w2 & m), xv);
            acc.w += dot(unpack4x8unorm(w3 & m), xv);

            xv = unpack4x8snorm(xq.y);
            acc.x += dot(unpack4x8unorm((w0 >> 2u) & m), xv);
            acc.y += dot(unpack4x8unorm((w1 >> 2u) & m), xv);
            acc.z += dot(unpack4x8unorm((w2 >> 2u) & m), xv);
            acc.w += dot(unpack4x8unorm((w3 >> 2u) & m), xv);

            xv = unpack4x8snorm(xq.z);
            acc.x += dot(unpack4x8unorm((w0 >> 4u) & m), xv);
            acc.y += dot(unpack4x8unorm((w1 >> 4u) & m), xv);
            acc.z += dot(unpack4x8unorm((w2 >> 4u) & m), xv);
            acc.w += dot(unpack4x8unorm((w3 >> 4u) & m), xv);

            xv = unpack4x8snorm(xq.w);
            acc.x += dot(unpack4x8unorm((w0 >> 6u) & m), xv);
            acc.y += dot(unpack4x8unorm((w1 >> 6u) & m), xv);
            acc.z += dot(unpack4x8unorm((w2 >> 6u) & m), xv);
            acc.w += dot(unpack4x8unorm((w3 >> 6u) & m), xv);
        }
    }

    // __SG_REDUCE_1__
    sh_vec4[lid] = acc;
    workgroupBarrier();
    if (lane < 16u) { sh_vec4[lid] += sh_vec4[lid + 16u]; } workgroupBarrier();
    if (lane < 8u)  { sh_vec4[lid] += sh_vec4[lid + 8u];  } workgroupBarrier();
    if (lane < 4u)  { sh_vec4[lid] += sh_vec4[lid + 4u];  } workgroupBarrier();
    if (lane < 2u)  { sh_vec4[lid] += sh_vec4[lid + 2u];  } workgroupBarrier();
    let total = sh_vec4[lid] + sh_vec4[lid + 1u];
    // __SG_REDUCE_END__

    if (lane == 0u && row0 < out_dim) {
        let x_scale = act_buf[p.in2_off];
        let q_sum = act_buf[p.in2_off + 1u];
        let per_row = (p.flags & 2u) != 0u;
        let has_bias = p.bias_off != 0xFFFFFFFFu;
        let add_res = (p.flags & 1u) != 0u;
        let is_symm2 = (p.flags & 128u) != 0u;

        for (var k = 0u; k < 4u; k += 1u) {
            let r = row0 + k;
            if (r < out_dim) {
                let raw_dot = select(
                    total[k] * 32385.0 - q_sum,
                    total[k] * 64770.0 - 3.0 * q_sum,
                    is_symm2,
                );
                let g = select(p.f0, w_meta[g_base + r], per_row);
                var val = raw_dot * (g * x_scale);
                if (has_bias) {
                    val += w_meta[p.bias_off + r];
                }
                val *= expert_scale;
                if (add_res) {
                    act_buf[p.out_off + r] += val;
                } else {
                    act_buf[p.out_off + r] = val;
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------
// 4b. Combo Vang: Group-128 FP16 Scale + Symmetric Non-Uniform 4-Level LUT GEMV (`W2g128A8`)
//     Exact bilinear-free identity for ANY symmetric LUT `[-c_hi, -c_lo, +c_lo, +c_hi]`:
//       `w(b1, b0) = (c_hi - c_lo) * b0 + (c_hi + c_lo) * b1 - c_hi`!
//     - `@workgroup_size(128)`: 4 SIMD-groups x 32 lanes x 4 rows = 16 rows/WG
//     - 128-byte coalesced reads + 1-cycle `unpack4x8unorm` + 1-cycle `subgroupAdd`!
//     - `p.gamma_off` = packed FP16 group scales base (`p.aux1` words/row), `p.aux0` = per-row `(c_lo | c_hi<<8)` base!
// ------------------------------------------------------------------------------
@compute @workgroup_size(128)
fn group128_lut_gemv(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let sg = lid >> 5u;
    let lane = lid & 31u;
    let row0 = wgid.x * 16u + sg * 4u;
    let out_dim = p.out_dim;

    var w_base = p.w_off;
    var g_base = p.gamma_off;
    var lut_base = p.aux0;
    let row_gs_w = p.aux1 & 0xFFFFu;
    var expert_scale: f32 = 1.0;

    if ((p.flags & 8u) != 0u) {
        let k_slot = p.aux1 >> 16u;
        let e_idx = top_idx_buf[k_slot];
        w_base += e_idx * p.aux2;
        g_base += e_idx * p.aux3;
        lut_base += e_idx * out_dim;
        if ((p.flags & 64u) != 0u) {
            expert_scale = act_buf[p.in_off + k_slot];
        }
    }

    let r0 = min(row0, out_dim - 1u);
    let r1 = min(row0 + 1u, out_dim - 1u);
    let r2 = min(row0 + 2u, out_dim - 1u);
    let r3 = min(row0 + 3u, out_dim - 1u);

    // Load symmetric non-uniform LUT `(c_lo, c_hi)` ONCE outside the hot loop!
    // Since every projection (Q, K, V, O, Gate, Up, Down) has `out_dim % 4 == 0` and `row0` is
    // 4-aligned, all 4 rows `r0..r3` share identical `(c_lo, c_hi)`!
    // 4-way SWAR integer LUT decode (ZERO carries since `2 * c_hi <= 60 < 255`):
    //   `byte(b1, b0) = b0 * (c_hi - c_lo) + b1 * (c_hi + c_lo) = w_lut + c_hi`
    // Cuts `unpack4x8unorm` + `dot` in HALF (32 -> 16) and eliminates all register spilling!
    let lp0 = bitcast<u32>(w_meta[lut_base + r0]);
    let clo_u = lp0 & 0xFFu;
    let chi_u = (lp0 >> 8u) & 0xFFu;
    let d0_u = chi_u - clo_u;
    let d1_u = chi_u + clo_u;
    let chi_255 = f32(chi_u) * (1.0 / 255.0);

    let row_w = p.row_words; // ceil(in_dim / 16)
    let rb0 = w_base + r0 * row_w;
    let rb1 = w_base + r1 * row_w;
    let rb2 = w_base + r2 * row_w;
    let rb3 = w_base + r3 * row_w;

    let gb0 = g_base + r0 * row_gs_w;
    let gb1 = g_base + r1 * row_gs_w;
    let gb2 = g_base + r2 * row_gs_w;
    let gb3 = g_base + r3 * row_gs_w;

    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    let m1 = 0x01010101u;

    if (row0 < out_dim) {
        for (var wi = lane; wi < row_w; wi += 32u) {
            let g_idx = wi >> 3u; // 8 u32 words = 128 weights = 1 Group-128!
            let xq = xq_buf[wi];
            let w0 = w_packed[rb0 + wi];
            let w1 = w_packed[rb1 + wi];
            let w2 = w_packed[rb2 + wi];
            let w3 = w_packed[rb3 + wi];

            var gd = vec4<f32>(0.0);
            var xsum4 = vec4<f32>(0.0);

            // Sub-chunk 0
            var xv = unpack4x8snorm(xq.x);
            xsum4 += xv;
            gd.x += dot(unpack4x8unorm((w0 & m1) * d0_u + ((w0 >> 1u) & m1) * d1_u), xv);
            gd.y += dot(unpack4x8unorm((w1 & m1) * d0_u + ((w1 >> 1u) & m1) * d1_u), xv);
            gd.z += dot(unpack4x8unorm((w2 & m1) * d0_u + ((w2 >> 1u) & m1) * d1_u), xv);
            gd.w += dot(unpack4x8unorm((w3 & m1) * d0_u + ((w3 >> 1u) & m1) * d1_u), xv);

            // Sub-chunk 1
            xv = unpack4x8snorm(xq.y);
            xsum4 += xv;
            gd.x += dot(unpack4x8unorm(((w0 >> 2u) & m1) * d0_u + ((w0 >> 3u) & m1) * d1_u), xv);
            gd.y += dot(unpack4x8unorm(((w1 >> 2u) & m1) * d0_u + ((w1 >> 3u) & m1) * d1_u), xv);
            gd.z += dot(unpack4x8unorm(((w2 >> 2u) & m1) * d0_u + ((w2 >> 3u) & m1) * d1_u), xv);
            gd.w += dot(unpack4x8unorm(((w3 >> 2u) & m1) * d0_u + ((w3 >> 3u) & m1) * d1_u), xv);

            // Sub-chunk 2
            xv = unpack4x8snorm(xq.z);
            xsum4 += xv;
            gd.x += dot(unpack4x8unorm(((w0 >> 4u) & m1) * d0_u + ((w0 >> 5u) & m1) * d1_u), xv);
            gd.y += dot(unpack4x8unorm(((w1 >> 4u) & m1) * d0_u + ((w1 >> 5u) & m1) * d1_u), xv);
            gd.z += dot(unpack4x8unorm(((w2 >> 4u) & m1) * d0_u + ((w2 >> 5u) & m1) * d1_u), xv);
            gd.w += dot(unpack4x8unorm(((w3 >> 4u) & m1) * d0_u + ((w3 >> 5u) & m1) * d1_u), xv);

            // Sub-chunk 3
            xv = unpack4x8snorm(xq.w);
            xsum4 += xv;
            gd.x += dot(unpack4x8unorm(((w0 >> 6u) & m1) * d0_u + ((w0 >> 7u) & m1) * d1_u), xv);
            gd.y += dot(unpack4x8unorm(((w1 >> 6u) & m1) * d0_u + ((w1 >> 7u) & m1) * d1_u), xv);
            gd.z += dot(unpack4x8unorm(((w2 >> 6u) & m1) * d0_u + ((w2 >> 7u) & m1) * d1_u), xv);
            gd.w += dot(unpack4x8unorm(((w3 >> 6u) & m1) * d0_u + ((w3 >> 7u) & m1) * d1_u), xv);

            let bias_c = chi_255 * (xsum4.x + xsum4.y + xsum4.z + xsum4.w);
            let gs = vec4<f32>(
                load_group_scale_f16(gb0, g_idx),
                load_group_scale_f16(gb1, g_idx),
                load_group_scale_f16(gb2, g_idx),
                load_group_scale_f16(gb3, g_idx),
            );
            acc += gs * (gd - vec4<f32>(bias_c));
        }
    }

    // __SG_REDUCE_1__
    sh_vec4[lid] = acc;
    workgroupBarrier();
    if (lane < 16u) { sh_vec4[lid] += sh_vec4[lid + 16u]; } workgroupBarrier();
    if (lane < 8u)  { sh_vec4[lid] += sh_vec4[lid + 8u];  } workgroupBarrier();
    if (lane < 4u)  { sh_vec4[lid] += sh_vec4[lid + 4u];  } workgroupBarrier();
    if (lane < 2u)  { sh_vec4[lid] += sh_vec4[lid + 2u];  } workgroupBarrier();
    let total = sh_vec4[lid] + sh_vec4[lid + 1u];
    // __SG_REDUCE_END__

    if (lane == 0u && row0 < out_dim) {
        let x_scale = act_buf[p.in2_off] * 32385.0;
        let has_bias = p.bias_off != 0xFFFFFFFFu;
        let add_res = (p.flags & 1u) != 0u;
        for (var k = 0u; k < 4u; k += 1u) {
            let r = row0 + k;
            if (r < out_dim) {
                var val = total[k] * x_scale;
                if (has_bias) {
                    val += w_meta[p.bias_off + r];
                }
                val *= expert_scale;
                if (add_res) {
                    act_buf[p.out_off + r] += val;
                } else {
                    act_buf[p.out_off + r] = val;
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------
// 5. Fused QK-RMSNorm (optional, Qwen3) + Interleaved RoPE + Exact FP32 KV-Cache Write
// ------------------------------------------------------------------------------
@compute @workgroup_size(64)
fn qk_norm_rope_kv_write(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let h_global = wgid.x;
    let n_heads = p.out_dim;
    let n_kv_heads = p.aux0;
    let hd = p.in_dim;
    let half_hd = hd >> 1u;
    let pos = step_info[1];

    let is_q = h_global < n_heads;
    let h = select(h_global - n_heads, h_global, is_q);
    let vec_base = select(p.in2_off + h * hd, p.in_off + h * hd, is_q);
    let norm_off = select(p.aux3, p.aux2, is_q);

    if (norm_off != 0xFFFFFFFFu) {
        var ss: f32 = 0.0;
        for (var i = lid; i < hd; i += 64u) {
            let v = act_buf[vec_base + i];
            ss += v * v;
        }
        sh_f32[lid] = ss;
        workgroupBarrier();
        for (var s = 32u; s > 0u; s >>= 1u) {
            if (lid < s) { sh_f32[lid] += sh_f32[lid + s]; }
            workgroupBarrier();
        }
        let inv_rms = 1.0 / sqrt(sh_f32[0] / f32(hd) + p.f0);
        for (var i = lid; i < hd; i += 64u) {
            act_buf[vec_base + i] = act_buf[vec_base + i] * inv_rms * w_meta[norm_off + i];
        }
        storageBarrier();
    }

    let rope_base = pos * half_hd;
    let kv_dim = n_kv_heads * hd;
    let layer_idx = p.flags;
    let max_seq = p.aux1;
    let kv_layer_elems = max_seq * kv_dim;
    let k_cache_base = layer_idx * 2u * kv_layer_elems + pos * kv_dim + h * hd;
    let v_cache_base = (layer_idx * 2u + 1u) * kv_layer_elems + pos * kv_dim + h * hd;

    for (var j = lid; j < half_hd; j += 64u) {
        let c = aux_buf[p.w_off + rope_base + j];
        let s = aux_buf[p.gamma_off + rope_base + j];
        let x0 = act_buf[vec_base + 2u * j];
        let x1 = act_buf[vec_base + 2u * j + 1u];
        let r0 = x0 * c - x1 * s;
        let r1 = x0 * s + x1 * c;
        act_buf[vec_base + 2u * j] = r0;
        act_buf[vec_base + 2u * j + 1u] = r1;

        if (!is_q) {
            kv_cache[k_cache_base + 2u * j] = r0;
            kv_cache[k_cache_base + 2u * j + 1u] = r1;
            kv_cache[v_cache_base + 2u * j] = act_buf[p.out_off + h * hd + 2u * j];
            kv_cache[v_cache_base + 2u * j + 1u] = act_buf[p.out_off + h * hd + 2u * j + 1u];
        }
    }
}

// ------------------------------------------------------------------------------
// 6. GQA Flash-Decode Attention (1 workgroup per query head, 128 threads/WG)
// ------------------------------------------------------------------------------
@compute @workgroup_size(128)
fn gqa_attn(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let h = wgid.x;
    let lid = lid_v.x;
    let n_heads = p.out_dim;
    let n_kv_heads = p.aux0;
    let hd = p.in_dim;
    let half_hd = hd >> 1u;
    let kv_group = n_heads / n_kv_heads;
    let kvh = h / kv_group;
    let kv_dim = n_kv_heads * hd;
    let pos = step_info[1];
    let layer_idx = p.flags;
    let max_seq = p.aux1;
    let kv_layer_elems = max_seq * kv_dim;
    let k_layer_base = layer_idx * 2u * kv_layer_elems + kvh * hd;
    let v_layer_base = (layer_idx * 2u + 1u) * kv_layer_elems + kvh * hd;
    let q_base = p.in_off + h * hd;
    let out_base = p.out_off + h * hd;

    for (var i = lid; i < hd; i += 128u) {
        sh_f32[i] = act_buf[q_base + i];
    }
    workgroupBarrier();

    var run_m: f32 = -1e30;
    var run_l: f32 = 0.0;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;

    for (var s = 0u; s <= pos; s += 1u) {
        let k_off = k_layer_base + s * kv_dim;
        var part: f32 = 0.0;
        if (lid < half_hd) {
            let k0 = kv_cache[k_off + 2u * lid];
            let k1 = kv_cache[k_off + 2u * lid + 1u];
            part = sh_f32[2u * lid] * k0 + sh_f32[2u * lid + 1u] * k1;
        }
        sh_f32[128u + lid] = part;
        workgroupBarrier();
        for (var r = 64u; r > 0u; r >>= 1u) {
            if (lid < r) {
                sh_f32[128u + lid] += sh_f32[128u + lid + r];
            }
            workgroupBarrier();
        }
        let score = sh_f32[128u] * p.f0;
        let new_m = max(run_m, score);
        let alpha = exp(run_m - new_m);
        let w = exp(score - new_m);
        run_l = run_l * alpha + w;
        run_m = new_m;

        if (lid < half_hd) {
            let v_off = v_layer_base + s * kv_dim;
            acc0 = acc0 * alpha + w * kv_cache[v_off + 2u * lid];
            acc1 = acc1 * alpha + w * kv_cache[v_off + 2u * lid + 1u];
        }
        workgroupBarrier();
    }

    if (lid < half_hd) {
        let inv_l = 1.0 / max(run_l, 1e-30);
        act_buf[out_base + 2u * lid] = acc0 * inv_l;
        act_buf[out_base + 2u * lid + 1u] = acc1 * inv_l;
    }
}

// ------------------------------------------------------------------------------
// 7. Fused FFN Activation (SwiGLU or ReLU²) + Optional Block-128 FWHT + INT8 Quantize
// ------------------------------------------------------------------------------
@compute @workgroup_size(256)
fn ffn_act_quant_i8(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let f = p.in_dim;
    let use_swiglu = (p.flags & 4u) != 0u;
    let use_fwht = (p.flags & 256u) != 0u;

    var amax: f32 = 0.0;
    for (var i = lid; i < f; i += 256u) {
        var u = act_buf[p.in2_off + i];
        if (use_swiglu) {
            let g = act_buf[p.in_off + i];
            let silu = g / (1.0 + exp(-g));
            u = u * silu;
        } else {
            let r = max(u, 0.0);
            u = r * r;
        }
        act_buf[p.in2_off + i] = u;
        if (!use_fwht) {
            amax = max(amax, abs(u));
        }
    }
    storageBarrier();

    var q_src = p.in2_off;
    if (use_fwht) {
        q_src = p.aux0;
        let full_blks = f >> 7u;
        let half_id = lid >> 7u;
        let loc = lid & 127u;
        for (var blk = 0u; blk < full_blks; blk += 2u) {
            let b_id = blk + half_id;
            if (b_id < full_blks) {
                sh_f32[lid] = act_buf[p.in2_off + b_id * 128u + loc];
            } else {
                sh_f32[lid] = 0.0;
            }
            // __SG_FWHT_128__
            workgroupBarrier();
            for (var h = 1u; h < 128u; h <<= 1u) {
                let a = sh_f32[lid];
                let b = sh_f32[lid ^ h];
                workgroupBarrier();
                sh_f32[lid] = select(a + b, b - a, (lid & h) != 0u);
                workgroupBarrier();
            }
            // __SG_FWHT_END__
            if (b_id < full_blks) {
                let rv = sh_f32[lid] * INV_SQRT_128;
                act_buf[q_src + b_id * 128u + loc] = rv;
                amax = max(amax, abs(rv));
            }
        }
        let tail_start = full_blks * 128u;
        for (var i = tail_start + lid; i < f; i += 256u) {
            let tv = act_buf[p.in2_off + i];
            act_buf[q_src + i] = tv;
            amax = max(amax, abs(tv));
        }
        storageBarrier();
    }

    sh_f32[lid] = amax;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            sh_f32[lid] = max(sh_f32[lid], sh_f32[lid + s]);
        }
        workgroupBarrier();
    }
    let max_abs = sh_f32[0];
    let scale = select(0.0, max_abs / 127.0, max_abs >= 1e-12);
    let inv_scale = select(0.0, 127.0 / max_abs, max_abs >= 1e-12);

    let n_vec4 = (f + 15u) >> 4u;
    var qsum: f32 = 0.0;
    for (var v = lid; v < n_vec4; v += 256u) {
        let b0 = v * 16u;
        var words = vec4<u32>(0u, 0u, 0u, 0u);
        for (var k = 0u; k < 4u; k += 1u) {
            let base = b0 + k * 4u;
            let q0 = select(0.0, clamp(round_half_away(act_buf[q_src + base] * inv_scale), -127.0, 127.0), base < f);
            let q1 = select(0.0, clamp(round_half_away(act_buf[q_src + base + 1u] * inv_scale), -127.0, 127.0), base + 1u < f);
            let q2 = select(0.0, clamp(round_half_away(act_buf[q_src + base + 2u] * inv_scale), -127.0, 127.0), base + 2u < f);
            let q3 = select(0.0, clamp(round_half_away(act_buf[q_src + base + 3u] * inv_scale), -127.0, 127.0), base + 3u < f);
            qsum += q0 + q1 + q2 + q3;
            words[k] = pack_4xi8(q0, q1, q2, q3);
        }
        xq_buf[v] = words;
    }
    sh_f32[lid] = qsum;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            sh_f32[lid] += sh_f32[lid + s];
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        act_buf[p.out_off] = scale;
        act_buf[p.out_off + 1u] = sh_f32[0];
    }
}

// ------------------------------------------------------------------------------
// 8. Sparse MoE Router Top-K Softmax (up to 256 experts)
// ------------------------------------------------------------------------------
@compute @workgroup_size(256)
fn moe_router_topk(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let n_exp = p.out_dim;
    let d = p.in_dim;
    let top_k = p.aux1;

    var logit: f32 = -1e30;
    if (lid < n_exp) {
        var s: f32 = 0.0;
        let rbase = p.gamma_off + lid * d;
        for (var j = 0u; j < d; j += 1u) {
            s += w_meta[rbase + j] * act_buf[p.in_off + j];
        }
        logit = s;
    }
    sh_f32[lid] = logit;
    workgroupBarrier();

    if (lid == 0u) {
        var max_v: f32 = -1e30;
        for (var k = 0u; k < top_k; k += 1u) {
            var best_e: u32 = 0u;
            var best_v: f32 = -1e30;
            for (var e = 0u; e < n_exp; e += 1u) {
                let v = sh_f32[e];
                if (v > best_v) {
                    best_v = v;
                    best_e = e;
                }
            }
            top_idx_buf[k] = best_e;
            act_buf[p.out_off + k] = best_v;
            sh_f32[best_e] = -1e30;
            max_v = max(max_v, best_v);
        }
        var sum_e: f32 = 0.0;
        for (var k = 0u; k < top_k; k += 1u) {
            let ev = exp(act_buf[p.out_off + k] - max_v);
            act_buf[p.out_off + k] = ev;
            sum_e += ev;
        }
        let inv_e = 1.0 / max(sum_e, 1e-30);
        for (var k = 0u; k < top_k; k += 1u) {
            act_buf[p.out_off + k] *= inv_e;
        }
    }
}

// ------------------------------------------------------------------------------
// 9. Coalesced 128-Byte Cache-Line 4-Row/Thread LM Head (`INT8 per-row` or `F32`)
// ------------------------------------------------------------------------------
@compute @workgroup_size(128)
fn lm_head_proj(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let sg = lid >> 5u;
    let lane = lid & 31u;
    let row0 = wgid.x * 16u + sg * 4u;
    let v_size = p.out_dim;

    let r0 = min(row0, v_size - 1u);
    let r1 = min(row0 + 1u, v_size - 1u);
    let r2 = min(row0 + 2u, v_size - 1u);
    let r3 = min(row0 + 3u, v_size - 1u);

    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);

    if ((p.flags & 16u) != 0u) {
        let d = p.in_dim;
        if (row0 < v_size) {
            let rb0 = r0 * d;
            let rb1 = r1 * d;
            let rb2 = r2 * d;
            let rb3 = r3 * d;
            for (var j = lane; j < d; j += 32u) {
                let x = act_buf[p.in_off + j];
                acc.x += w_meta[rb0 + j] * x;
                acc.y += w_meta[rb1 + j] * x;
                acc.z += w_meta[rb2 + j] * x;
                acc.w += w_meta[rb3 + j] * x;
            }
        }
        // __SG_REDUCE_1__
        sh_vec4[lid] = acc;
        workgroupBarrier();
        if (lane < 16u) { sh_vec4[lid] += sh_vec4[lid + 16u]; } workgroupBarrier();
        if (lane < 8u)  { sh_vec4[lid] += sh_vec4[lid + 8u];  } workgroupBarrier();
        if (lane < 4u)  { sh_vec4[lid] += sh_vec4[lid + 4u];  } workgroupBarrier();
        if (lane < 2u)  { sh_vec4[lid] += sh_vec4[lid + 2u];  } workgroupBarrier();
        let total = sh_vec4[lid] + sh_vec4[lid + 1u];
        // __SG_REDUCE_END__
        if (lane == 0u && row0 < v_size) {
            for (var k = 0u; k < 4u; k += 1u) {
                if (row0 + k < v_size) {
                    logits_buf[row0 + k] = total[k];
                }
            }
        }
        return;
    }

    if (row0 < v_size) {
        let rw = p.row_words; // u32 words per row (`ceil(d / 4)`)
        let rb0 = r0 * rw;
        let rb1 = r1 * rw;
        let rb2 = r2 * rw;
        let rb3 = r3 * rw;
        for (var wi = lane; wi < rw; wi += 32u) {
            let xv = unpack4x8snorm(xq_buf[wi >> 2u][wi & 3u]);
            acc.x += dot(unpack4x8snorm(w_packed[rb0 + wi]), xv);
            acc.y += dot(unpack4x8snorm(w_packed[rb1 + wi]), xv);
            acc.z += dot(unpack4x8snorm(w_packed[rb2 + wi]), xv);
            acc.w += dot(unpack4x8snorm(w_packed[rb3 + wi]), xv);
        }
    }

    // __SG_REDUCE_1__
    sh_vec4[lid] = acc;
    workgroupBarrier();
    if (lane < 16u) { sh_vec4[lid] += sh_vec4[lid + 16u]; } workgroupBarrier();
    if (lane < 8u)  { sh_vec4[lid] += sh_vec4[lid + 8u];  } workgroupBarrier();
    if (lane < 4u)  { sh_vec4[lid] += sh_vec4[lid + 4u];  } workgroupBarrier();
    if (lane < 2u)  { sh_vec4[lid] += sh_vec4[lid + 2u];  } workgroupBarrier();
    let total = sh_vec4[lid] + sh_vec4[lid + 1u];
    // __SG_REDUCE_END__

    if (lane == 0u && row0 < v_size) {
        let h_scale = act_buf[p.in2_off];
        let s_mul = 16129.0 * h_scale; // 127.0 * 127.0 = 16129.0
        for (var k = 0u; k < 4u; k += 1u) {
            let r = row0 + k;
            if (r < v_size) {
                logits_buf[r] = total[k] * (w_meta[r] * s_mul);
            }
        }
    }
}

// ------------------------------------------------------------------------------
// 10. GPU Greedy Argmax (returns 4 bytes `u32` instead of copying 400KB+ logits!)
// ------------------------------------------------------------------------------
@compute @workgroup_size(256)
fn gpu_argmax(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let v_size = p.out_dim;
    var best_v: f32 = -1e30;
    var best_i: u32 = 0u;
    for (var i = lid; i < v_size; i += 256u) {
        let v = logits_buf[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    sh_f32[lid] = best_v;
    sh_u32[lid] = best_i;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            let rv = sh_f32[lid + s];
            let ri = sh_u32[lid + s];
            if (rv > sh_f32[lid] || (rv == sh_f32[lid] && ri < sh_u32[lid])) {
                sh_f32[lid] = rv;
                sh_u32[lid] = ri;
            }
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        top_idx_buf[0] = sh_u32[0];
    }
}
