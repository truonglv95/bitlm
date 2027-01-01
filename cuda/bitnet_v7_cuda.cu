// BitLM v7 Pure 1.58-bit W1.58A8 Native CUDA Inference Engine (`__dp4a` + `uint4` LDG.128 + Warp Shuffle).
//
// Zero external dependencies (compiled directly by `build.rs` via `nvcc` when `--features cuda` is enabled).
// Supports ALL `BITNV701/02/03/04` features:
//   - 2-bit packed ternary weights (`4 weights/byte`, 128-bit vectorized `uint4` loads = 64 weights/iter!)
//   - Hardware `__dp4a` INT8x4 dot products + warp-shuffle reduction (zero shared-mem bank conflicts)
//   - QK-RMSNorm (Qwen3), explicit `head_dim` (Qwen3-4B / 30B-A3B), QKV bias (Qwen2.5), SwiGLU & ReLU²
//   - FP16 KV-Cache (`__half`) + GQA Flash-Decode online softmax
//   - Sparse MoE Router Top-K up to 256 experts (e.g. Qwen3-30B-A3B 128E/top-8)
//   - Tied or Untied per-row INT8 LM Head (`__dp4a`) + GPU Greedy Argmax (4-byte readback!)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>

namespace {

__device__ __forceinline__ int32_t dp4a_i8(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    int32_t s = c;
    s += (int32_t)(int8_t)(a & 0xFF) * (int32_t)(int8_t)(b & 0xFF);
    s += (int32_t)(int8_t)((a >> 8) & 0xFF) * (int32_t)(int8_t)((b >> 8) & 0xFF);
    s += (int32_t)(int8_t)((a >> 16) & 0xFF) * (int32_t)(int8_t)((b >> 16) & 0xFF);
    s += (int32_t)(int8_t)((a >> 24) & 0xFF) * (int32_t)(int8_t)((b >> 24) & 0xFF);
    return s;
#endif
}

// Branchless unpack of 1 byte (4 x 2-bit ternary weights: 0->0, 1->+1, 2->-1) into packed 4 x int8_t.
__device__ __forceinline__ int32_t decode_4x2bit_to_4xi8(uint32_t b) {
    int32_t w0 = (int32_t)(b & 1u) - (int32_t)((b >> 1u) & 1u);
    int32_t w1 = (int32_t)((b >> 2u) & 1u) - (int32_t)((b >> 3u) & 1u);
    int32_t w2 = (int32_t)((b >> 4u) & 1u) - (int32_t)((b >> 5u) & 1u);
    int32_t w3 = (int32_t)((b >> 6u) & 1u) - (int32_t)((b >> 7u) & 1u);
    return (w0 & 0xFF) | ((w1 & 0xFF) << 8) | ((w2 & 0xFF) << 16) | ((w3 & 0xFF) << 24);
}

// Branchless unpack of 1 byte (4 x 2.0-bit ParetoQ weights: 0->-3, 1->-1, 2->+1, 3->+3, i.e. 2*c-3) -> 4 x int8_t.
__device__ __forceinline__ int32_t decode_4x2bit_to_4xi8_symm2(uint32_t b) {
    int32_t w0 = ((int32_t)(b & 3u) << 1) - 3;
    int32_t w1 = ((int32_t)((b >> 2u) & 3u) << 1) - 3;
    int32_t w2 = ((int32_t)((b >> 4u) & 3u) << 1) - 3;
    int32_t w3 = ((int32_t)((b >> 6u) & 3u) << 1) - 3;
    return (w0 & 0xFF) | ((w1 & 0xFF) << 8) | ((w2 & 0xFF) << 16) | ((w3 & 0xFF) << 24);
}

// Branchless unpack of 1 byte (4 x 2-bit codes) via arbitrary 4-entry `int8_t` LUT packed in `lut_packed`.
__device__ __forceinline__ int32_t decode_4x2bit_lut(uint32_t b, uint32_t lut_packed) {
    uint32_t b0 = (lut_packed >> ((b & 3u) << 3u)) & 0xFFu;
    uint32_t b1 = (lut_packed >> (((b >> 2u) & 3u) << 3u)) & 0xFFu;
    uint32_t b2 = (lut_packed >> (((b >> 4u) & 3u) << 3u)) & 0xFFu;
    uint32_t b3 = (lut_packed >> (((b >> 6u) & 3u) << 3u)) & 0xFFu;
    return (int32_t)(b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
}

__device__ __forceinline__ int32_t warp_reduce_sum_i32(int32_t v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

// Block-128 normalized FWHT (`H_128 / sqrt(128)`) on `src[0..n]` -> `dst[0..n]` + INT8 quantize!
// Uses 256 threads processing 2 x 128-blocks per iteration in `__shared__ float sh_fwht[256]`.
__global__ void k_fwht_block128_quant_i8(
    const float* __restrict__ src,
    float* __restrict__ dst_rot,
    int32_t* __restrict__ out_xq_packed,
    float* __restrict__ out_xscale,
    uint32_t n
) {
    __shared__ float sh_fwht[256];
    __shared__ float sh_max[8];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    const float inv_sqrt128 = 0.08838834764831845f;

    uint32_t full_blks = n >> 7u;
    uint32_t half_id = tid >> 7u;
    uint32_t loc = tid & 127u;
    float amax = 0.0f;

    for (uint32_t blk = 0u; blk < full_blks; blk += 2u) {
        uint32_t b_id = blk + half_id;
        sh_fwht[tid] = (b_id < full_blks) ? src[b_id * 128u + loc] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (uint32_t h = 1u; h < 128u; h <<= 1u) {
            float a = sh_fwht[tid];
            float b = sh_fwht[tid ^ h];
            __syncthreads();
            sh_fwht[tid] = ((tid & h) != 0u) ? (b - a) : (a + b);
            __syncthreads();
        }
        if (b_id < full_blks) {
            float rv = sh_fwht[tid] * inv_sqrt128;
            dst_rot[b_id * 128u + loc] = rv;
            amax = fmaxf(amax, fabsf(rv));
        }
    }
    uint32_t tail_start = full_blks * 128u;
    for (uint32_t i = tail_start + tid; i < n; i += 256u) {
        float tv = src[i];
        dst_rot[i] = tv;
        amax = fmaxf(amax, fabsf(tv));
    }

    amax = warp_reduce_max_f32(amax);
    if (lane == 0) sh_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8u) ? sh_max[lane] : 0.0f;
        m = warp_reduce_max_f32(m);
        if (lane == 0) {
            *out_xscale = (m < 1e-12f) ? 0.0f : (m / 127.0f);
            sh_max[0] = (m < 1e-12f) ? 0.0f : (127.0f / m);
        }
    }
    __syncthreads();
    float inv_sc = sh_max[0];

    uint32_t n_words = ((n + 127u) >> 7u) * 32u;
    for (uint32_t w = tid; w < n_words; w += 256u) {
        uint32_t base = w * 4u;
        uint32_t p = 0u;
        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            uint32_t idx = base + k;
            int32_t qi = 0;
            if (idx < n) {
                float qf = rintf(dst_rot[idx] * inv_sc);
                qf = fminf(127.0f, fmaxf(-127.0f, qf));
                qi = (int32_t)qf;
            }
            p |= ((uint32_t)(qi & 0xFF)) << (k * 8u);
        }
        out_xq_packed[w] = (int32_t)p;
    }
}

// Combo Vang: Group-128 FP16 Scale + Non-Uniform 4-Level LUT `__dp4a` GEMV (`2 x uint4` = 128 weights/group!)
__global__ void k_group128_lut_gemv_dp4a(
    const uint32_t* __restrict__ w_packed, // row_stride_u32 = ceil(in_dim / 128) * 8 (32-byte / 2-uint4 aligned!)
    const uint16_t* __restrict__ g_scales_f16,
    const uint32_t* __restrict__ lut_packed_per_exp, // 1 uint32_t per expert (or single entry for dense)
    const int32_t* __restrict__ xq_packed,
    const float* __restrict__ x_scale_ptr,
    const float* __restrict__ bias,
    float* __restrict__ out,
    uint32_t out_dim,
    uint32_t row_stride_u32,
    uint32_t n_groups,
    int add_residual,
    const uint32_t* __restrict__ top_idx_ptr,
    const float* __restrict__ top_w_ptr,
    uint32_t k_slot,
    size_t expert_w_stride_u32,
    size_t expert_g_stride
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    if (row >= out_dim) return;

    size_t w_base = 0;
    size_t g_base = 0;
    uint32_t lut_packed = lut_packed_per_exp[0];
    float exp_scale = 1.0f;
    if (top_idx_ptr != nullptr) {
        uint32_t e_idx = top_idx_ptr[k_slot];
        w_base = (size_t)e_idx * expert_w_stride_u32;
        g_base = (size_t)e_idx * expert_g_stride;
        lut_packed = lut_packed_per_exp[e_idx];
        if (top_w_ptr != nullptr) {
            exp_scale = top_w_ptr[k_slot];
        }
    }

    const uint4* w_row4 = reinterpret_cast<const uint4*>(w_packed + w_base + (size_t)row * row_stride_u32);
    const int4* x_vec4 = reinterpret_cast<const int4*>(xq_packed);
    const __half* gs_row = reinterpret_cast<const __half*>(g_scales_f16 + g_base + (size_t)row * n_groups);

    float acc = 0.0f;
    for (uint32_t g = lane; g < n_groups; g += 32u) {
        int32_t g_acc = 0;
        #pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            uint32_t vi = g * 2u + sub;
            uint4 wv = w_row4[vi];
            uint32_t xb = vi * 4u;
            int4 x0 = x_vec4[xb + 0u];
            g_acc = dp4a_i8(decode_4x2bit_lut(wv.x & 0xFFu, lut_packed), x0.x, g_acc);
            g_acc = dp4a_i8(decode_4x2bit_lut((wv.x >> 8u) & 0xFFu, lut_packed), x0.y, g_acc);
            g_acc = dp4a_i8(decode_4x2bit_lut((wv.x >> 16u) & 0xFFu, lut_packed), x0.z, g_acc);
            g_acc = dp4a_i8(decode_4x2bit_lut((wv.x >> 24u) & 0xFFu, lut_packed), x0.w, g_acc);

            int4 x1 = x_vec4[xb + 1u];
            g_acc = dp4a_i8(decode_4x2bit_lut(wv.y & 0xFFu, lut_packed), x1.x, g_acc);
            g_acc = dp4a_i8(decode_4x2bit_lut((wv.y >> 8u) & 0xFFu, lut_packed), x1.y, g_acc);
            g_acc = dp4a_i8(decode_4x2bit_lut((wv.y >> 16u) & 0xFFu, lut_packed), x1.z, g_acc);
            g_acc = dp4a_i8(decode_4x2bit_lut((wv.y >> 24u) & 0xFFu, lut_packed), x1.w, g_acc);

            int4 x2 = x_vec4[xb + 2u];
            g_acc = dp4a_i8(decode_4x2bit_lut(wv.z & 0xFFu, lut_packed), x2.x, g_acc);
            g_acc = dp4a_i8(decode_4x2bit_lut((wv.z >> 8u) & 0xFFu, lut_packed), x2.y, g_acc);
            g_acc = dp4a_i8(decode_4x2bit_lut((wv.z >> 16u) & 0xFFu, lut_packed), x2.z, g_acc);
            g_acc = dp4a_i8(decode_4x2bit_lut((wv.z >> 24u) & 0xFFu, lut_packed), x2.w, g_acc);

            int4 x3 = x_vec4[xb + 3u];
            g_acc = dp4a_i8(decode_4x2bit_lut(wv.w & 0xFFu, lut_packed), x3.x, g_acc);
            g_acc = dp4a_i8(decode_4x2bit_lut((wv.w >> 8u) & 0xFFu, lut_packed), x3.y, g_acc);
            g_acc = dp4a_i8(decode_4x2bit_lut((wv.w >> 16u) & 0xFFu, lut_packed), x3.z, g_acc);
            g_acc = dp4a_i8(decode_4x2bit_lut((wv.w >> 24u) & 0xFFu, lut_packed), x3.w, g_acc);
        }
        acc += (float)g_acc * __half2float(gs_row[g]);
    }

    acc = warp_reduce_sum_f32(acc);
    if (lane == 0) {
        float val = acc * (*x_scale_ptr);
        if (bias != nullptr) val += bias[row];
        val *= exp_scale;
        if (add_residual) {
            out[row] += val;
        } else {
            out[row] = val;
        }
    }
}

// ------------------------------------------------------------------------------
// 1. Embedding Lookup (`INT8 per-row` or `F32`)
// ------------------------------------------------------------------------------
__global__ void k_embed_lookup(
    uint32_t token_id,
    uint32_t vocab_size,
    uint32_t d_model,
    int is_f32,
    const int8_t* __restrict__ emb_q,
    const float* __restrict__ emb_scale_or_f32,
    float* __restrict__ out_x
) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= d_model) return;
    uint32_t tid = token_id < vocab_size ? token_id : (vocab_size - 1u);
    if (is_f32) {
        out_x[j] = emb_scale_or_f32[(size_t)tid * d_model + j];
    } else {
        float sc = emb_scale_or_f32[tid];
        out_x[j] = (float)emb_q[(size_t)tid * d_model + j] * sc;
    }
}

// ------------------------------------------------------------------------------
// 2. Fused RMSNorm + Per-Token Absmax INT8 Quantize (`int32_t` packed 4 x i8)
// ------------------------------------------------------------------------------
__global__ void k_rms_norm_quant_i8(
    const float* __restrict__ x,
    const float* __restrict__ norm_w,
    float* __restrict__ out_norm,
    int32_t* __restrict__ out_xq_packed,
    float* __restrict__ out_xscale,
    uint32_t d,
    float eps
) {
    __shared__ float sh[8];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;

    float ss = 0.0f;
    for (uint32_t i = tid; i < d; i += 256u) {
        float v = x[i];
        ss += v * v;
    }
    ss = warp_reduce_sum_f32(ss);
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8u) ? sh[lane] : 0.0f;
        s = warp_reduce_sum_f32(s);
        if (lane == 0) sh[0] = rsqrtf(s / (float)d + eps);
    }
    __syncthreads();
    float inv_rms = sh[0];

    float amax = 0.0f;
    for (uint32_t i = tid; i < d; i += 256u) {
        float nv = x[i] * inv_rms * norm_w[i];
        out_norm[i] = nv;
        amax = fmaxf(amax, fabsf(nv));
    }
    amax = warp_reduce_max_f32(amax);
    if (lane == 0) sh[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8u) ? sh[lane] : 0.0f;
        m = warp_reduce_max_f32(m);
        if (lane == 0) {
            float sc = (m < 1e-12f) ? 0.0f : (m / 127.0f);
            *out_xscale = sc;
            sh[0] = (m < 1e-12f) ? 0.0f : (127.0f / m);
        }
    }
    __syncthreads();
    float inv_sc = sh[0];

    uint32_t n_words = ((d + 127u) >> 7u) * 32u;
    for (uint32_t w = tid; w < n_words; w += 256u) {
        uint32_t base = w * 4u;
        uint32_t p = 0u;
        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            uint32_t idx = base + k;
            int32_t qi = 0;
            if (idx < d) {
                float qf = rintf(out_norm[idx] * inv_sc);
                qf = fminf(127.0f, fmaxf(-127.0f, qf));
                qi = (int32_t)qf;
            }
            p |= ((uint32_t)(qi & 0xFF)) << (k * 8u);
        }
        out_xq_packed[w] = (int32_t)p;
    }
}

// ------------------------------------------------------------------------------
// 3. Standalone Absmax INT8 Quantizer (`float[n]` -> packed `int32_t[n/4]`)
// ------------------------------------------------------------------------------
__global__ void k_quant_i8_vec(
    const float* __restrict__ x,
    int32_t* __restrict__ out_xq_packed,
    float* __restrict__ out_xscale,
    uint32_t n
) {
    __shared__ float sh[8];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;

    float amax = 0.0f;
    for (uint32_t i = tid; i < n; i += 256u) {
        amax = fmaxf(amax, fabsf(x[i]));
    }
    amax = warp_reduce_max_f32(amax);
    if (lane == 0) sh[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8u) ? sh[lane] : 0.0f;
        m = warp_reduce_max_f32(m);
        if (lane == 0) {
            *out_xscale = (m < 1e-8f) ? 1.0f : (m / 127.0f);
            sh[0] = (m < 1e-8f) ? 0.0f : (127.0f / m);
        }
    }
    __syncthreads();
    float inv_sc = sh[0];

    uint32_t n_words = ((n + 127u) >> 7u) * 32u;
    for (uint32_t w = tid; w < n_words; w += 256u) {
        uint32_t base = w * 4u;
        uint32_t p = 0u;
        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            uint32_t idx = base + k;
            int32_t qi = 0;
            if (idx < n) {
                float qf = rintf(x[idx] * inv_sc);
                qf = fminf(127.0f, fmaxf(-127.0f, qf));
                qi = (int32_t)qf;
            }
            p |= ((uint32_t)(qi & 0xFF)) << (k * 8u);
        }
        out_xq_packed[w] = (int32_t)p;
    }
}

// ------------------------------------------------------------------------------
// 4. Core 2-Bit Packed Ternary x INT8 GEMV (`__dp4a` + `uint4` LDG.128, 4 warps = 4 rows/block)
//    Row is padded to multiple of 16 bytes (64 weights = 1 `uint4` = 4 `uint32_t`).
//    Each lane processes 64 ternary weights per iteration via 16 hardware `__dp4a` instructions!
// ------------------------------------------------------------------------------
template <bool SYMM2>
__device__ __forceinline__ int32_t decode_4x2bit(uint32_t b) {
    return SYMM2 ? decode_4x2bit_to_4xi8_symm2(b) : decode_4x2bit_to_4xi8(b);
}

template <bool SYMM2>
__global__ void k_ternary_gemv_dp4a(
    const uint32_t* __restrict__ w_packed, // row_stride_u32 = ceil(in_dim / 64) * 4
    const int32_t* __restrict__ xq_packed, // ceil(in_dim / 4) int32_t words
    const float* __restrict__ x_scale_ptr,
    const float* __restrict__ gamma_row,   // nullptr if scalar gamma
    float scalar_gamma,
    const float* __restrict__ bias,        // nullptr if no bias
    float* __restrict__ out,
    uint32_t out_dim,
    uint32_t row_stride_u32,               // multiple of 4 (16-byte aligned for uint4!)
    int add_residual,
    // Optional MoE dynamic expert indexing:
    const uint32_t* __restrict__ top_idx_ptr,
    const float* __restrict__ top_w_ptr,
    uint32_t k_slot,
    size_t expert_w_stride_u32,
    size_t expert_g_stride
) {
    uint32_t warp = threadIdx.x >> 5; // 0..3 (4 rows per 128-thread block)
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    if (row >= out_dim) return;

    size_t w_base = 0;
    size_t g_base = 0;
    float exp_scale = 1.0f;
    if (top_idx_ptr != nullptr) {
        uint32_t e_idx = top_idx_ptr[k_slot];
        w_base = (size_t)e_idx * expert_w_stride_u32;
        g_base = (size_t)e_idx * expert_g_stride;
        if (top_w_ptr != nullptr) {
            exp_scale = top_w_ptr[k_slot];
        }
    }

    const uint4* w_row4 = reinterpret_cast<const uint4*>(w_packed + w_base + (size_t)row * row_stride_u32);
    const int4* x_vec4 = reinterpret_cast<const int4*>(xq_packed);
    uint32_t n_vec4 = row_stride_u32 >> 2u; // each uint4 = 16 bytes = 64 weights = 4 int4 of xq!

    int32_t acc = 0;
    for (uint32_t vi = lane; vi < n_vec4; vi += 32u) {
        uint4 wv = w_row4[vi];
        uint32_t xb = vi * 4u;

        // Word 0 (weights 0..15)
        int4 x0 = x_vec4[xb + 0u];
        acc = dp4a_i8(decode_4x2bit<SYMM2>(wv.x & 0xFFu), x0.x, acc);
        acc = dp4a_i8(decode_4x2bit<SYMM2>((wv.x >> 8u) & 0xFFu), x0.y, acc);
        acc = dp4a_i8(decode_4x2bit<SYMM2>((wv.x >> 16u) & 0xFFu), x0.z, acc);
        acc = dp4a_i8(decode_4x2bit<SYMM2>((wv.x >> 24u) & 0xFFu), x0.w, acc);

        // Word 1 (weights 16..31)
        int4 x1 = x_vec4[xb + 1u];
        acc = dp4a_i8(decode_4x2bit<SYMM2>(wv.y & 0xFFu), x1.x, acc);
        acc = dp4a_i8(decode_4x2bit<SYMM2>((wv.y >> 8u) & 0xFFu), x1.y, acc);
        acc = dp4a_i8(decode_4x2bit<SYMM2>((wv.y >> 16u) & 0xFFu), x1.z, acc);
        acc = dp4a_i8(decode_4x2bit<SYMM2>((wv.y >> 24u) & 0xFFu), x1.w, acc);

        // Word 2 (weights 32..47)
        int4 x2 = x_vec4[xb + 2u];
        acc = dp4a_i8(decode_4x2bit<SYMM2>(wv.z & 0xFFu), x2.x, acc);
        acc = dp4a_i8(decode_4x2bit<SYMM2>((wv.z >> 8u) & 0xFFu), x2.y, acc);
        acc = dp4a_i8(decode_4x2bit<SYMM2>((wv.z >> 16u) & 0xFFu), x2.z, acc);
        acc = dp4a_i8(decode_4x2bit<SYMM2>((wv.z >> 24u) & 0xFFu), x2.w, acc);

        // Word 3 (weights 48..63)
        int4 x3 = x_vec4[xb + 3u];
        acc = dp4a_i8(decode_4x2bit<SYMM2>(wv.w & 0xFFu), x3.x, acc);
        acc = dp4a_i8(decode_4x2bit<SYMM2>((wv.w >> 8u) & 0xFFu), x3.y, acc);
        acc = dp4a_i8(decode_4x2bit<SYMM2>((wv.w >> 16u) & 0xFFu), x3.z, acc);
        acc = dp4a_i8(decode_4x2bit<SYMM2>((wv.w >> 24u) & 0xFFu), x3.w, acc);
    }

    acc = warp_reduce_sum_i32(acc);
    if (lane == 0) {
        float g = (gamma_row != nullptr) ? gamma_row[g_base + row] : scalar_gamma;
        float val = (float)acc * (g * (*x_scale_ptr));
        if (bias != nullptr) val += bias[row];
        val *= exp_scale;
        if (add_residual) {
            out[row] += val;
        } else {
            out[row] = val;
        }
    }
}

// ------------------------------------------------------------------------------
// 5. Fused QK-RMSNorm + Interleaved RoPE + FP16 KV-Cache Write
// ------------------------------------------------------------------------------
__global__ void k_qk_norm_rope_kv_write(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm_w, // nullptr if !has_qk_norm
    const float* __restrict__ k_norm_w, // nullptr if !has_qk_norm
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    __half* __restrict__ kv_k_layer,
    __half* __restrict__ kv_v_layer,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t pos,
    float eps
) {
    __shared__ float sh_ss[4];
    uint32_t h_global = blockIdx.x;
    uint32_t tid = threadIdx.x; // 64 threads per head
    bool is_q = h_global < n_heads;
    uint32_t h = is_q ? h_global : (h_global - n_heads);
    float* vec = is_q ? (q + h * head_dim) : (k + h * head_dim);
    const float* nw = is_q ? q_norm_w : k_norm_w;

    if (nw != nullptr) {
        float ss = 0.0f;
        for (uint32_t i = tid; i < head_dim; i += 64u) {
            float x = vec[i];
            ss += x * x;
        }
        ss = warp_reduce_sum_f32(ss);
        if ((tid & 31u) == 0) sh_ss[tid >> 5] = ss;
        __syncthreads();
        float inv_rms = rsqrtf((sh_ss[0] + sh_ss[1]) / (float)head_dim + eps);
        for (uint32_t i = tid; i < head_dim; i += 64u) {
            vec[i] = vec[i] * inv_rms * nw[i];
        }
        __syncthreads();
    }

    uint32_t half_hd = head_dim >> 1u;
    uint32_t rope_off = pos * half_hd;
    uint32_t kv_dim = n_kv_heads * head_dim;
    size_t kv_off = (size_t)pos * kv_dim + (size_t)h * head_dim;

    for (uint32_t j = tid; j < half_hd; j += 64u) {
        float c = rope_cos[rope_off + j];
        float s = rope_sin[rope_off + j];
        float x0 = vec[2u * j];
        float x1 = vec[2u * j + 1u];
        float r0 = x0 * c - x1 * s;
        float r1 = x0 * s + x1 * c;
        vec[2u * j] = r0;
        vec[2u * j + 1u] = r1;
        if (!is_q) {
            kv_k_layer[kv_off + 2u * j] = __float2half(r0);
            kv_k_layer[kv_off + 2u * j + 1u] = __float2half(r1);
            kv_v_layer[kv_off + 2u * j] = __float2half(v[h * head_dim + 2u * j]);
            kv_v_layer[kv_off + 2u * j + 1u] = __float2half(v[h * head_dim + 2u * j + 1u]);
        }
    }
}

// ------------------------------------------------------------------------------
// 6. GQA Flash-Decode Attention (1 block = 128 threads per query head)
// ------------------------------------------------------------------------------
__global__ void k_gqa_attn(
    const float* __restrict__ q,
    const __half* __restrict__ kv_k_layer,
    const __half* __restrict__ kv_v_layer,
    float* __restrict__ attn_out,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t pos,
    float inv_sqrt_hd
) {
    __shared__ float sh_q[256];
    __shared__ float sh_red[4];
    uint32_t h = blockIdx.x;
    uint32_t tid = threadIdx.x; // 128 threads
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t half_hd = head_dim >> 1u;
    uint32_t kv_group = n_heads / n_kv_heads;
    uint32_t kvh = h / kv_group;
    uint32_t kv_dim = n_kv_heads * head_dim;

    for (uint32_t i = tid; i < head_dim; i += 128u) {
        sh_q[i] = q[h * head_dim + i];
    }
    __syncthreads();

    float run_m = -1e30f;
    float run_l = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint32_t s = 0; s <= pos; ++s) {
        size_t kv_off = (size_t)s * kv_dim + (size_t)kvh * head_dim;
        float part = 0.0f;
        if (tid < half_hd) {
            float k0 = __half2float(kv_k_layer[kv_off + 2u * tid]);
            float k1 = __half2float(kv_k_layer[kv_off + 2u * tid + 1u]);
            part = sh_q[2u * tid] * k0 + sh_q[2u * tid + 1u] * k1;
        }
        part = warp_reduce_sum_f32(part);
        if (lane == 0) sh_red[warp] = part;
        __syncthreads();
        float dot = (sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3]) * inv_sqrt_hd;

        float new_m = fmaxf(run_m, dot);
        float alpha = expf(run_m - new_m);
        float w = expf(dot - new_m);
        run_l = run_l * alpha + w;
        run_m = new_m;

        if (tid < half_hd) {
            float v0 = __half2float(kv_v_layer[kv_off + 2u * tid]);
            float v1 = __half2float(kv_v_layer[kv_off + 2u * tid + 1u]);
            acc0 = acc0 * alpha + w * v0;
            acc1 = acc1 * alpha + w * v1;
        }
        __syncthreads();
    }

    if (tid < half_hd) {
        float inv_l = 1.0f / fmaxf(run_l, 1e-30f);
        attn_out[h * head_dim + 2u * tid] = acc0 * inv_l;
        attn_out[h * head_dim + 2u * tid + 1u] = acc1 * inv_l;
    }
}

// ------------------------------------------------------------------------------
// 7. Fused SwiGLU / ReLU² + Per-Token Absmax INT8 Quantizer
// ------------------------------------------------------------------------------
__global__ void k_ffn_act_quant_i8(
    const float* __restrict__ gate,
    float* __restrict__ up,
    int32_t* __restrict__ out_xq_packed,
    float* __restrict__ out_xscale,
    uint32_t ffn_dim,
    int use_swiglu
) {
    __shared__ float sh[8];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;

    float amax = 0.0f;
    for (uint32_t i = tid; i < ffn_dim; i += 256u) {
        float u = up[i];
        if (use_swiglu) {
            float g = gate[i];
            u *= g / (1.0f + expf(-g));
        } else {
            float r = fmaxf(u, 0.0f);
            u = r * r;
        }
        up[i] = u;
        amax = fmaxf(amax, fabsf(u));
    }
    amax = warp_reduce_max_f32(amax);
    if (lane == 0) sh[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8u) ? sh[lane] : 0.0f;
        m = warp_reduce_max_f32(m);
        if (lane == 0) {
            *out_xscale = (m < 1e-8f) ? 1.0f : (m / 127.0f);
            sh[0] = (m < 1e-8f) ? 0.0f : (127.0f / m);
        }
    }
    __syncthreads();
    float inv_sc = sh[0];

    uint32_t n_words = ((ffn_dim + 127u) >> 7u) * 32u;
    for (uint32_t w = tid; w < n_words; w += 256u) {
        uint32_t base = w * 4u;
        uint32_t p = 0u;
        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            uint32_t idx = base + k;
            int32_t qi = 0;
            if (idx < ffn_dim) {
                float qf = rintf(up[idx] * inv_sc);
                qf = fminf(127.0f, fmaxf(-127.0f, qf));
                qi = (int32_t)qf;
            }
            p |= ((uint32_t)(qi & 0xFF)) << (k * 8u);
        }
        out_xq_packed[w] = (int32_t)p;
    }
}

// ------------------------------------------------------------------------------
// 8. Sparse MoE Router Top-K Softmax (up to 256 experts)
// ------------------------------------------------------------------------------
__global__ void k_moe_router_topk(
    const float* __restrict__ router_w,
    const float* __restrict__ n2,
    uint32_t* __restrict__ top_idx,
    float* __restrict__ top_w,
    uint32_t num_experts,
    uint32_t d_model,
    uint32_t top_k
) {
    __shared__ float sh_logits[256];
    uint32_t tid = threadIdx.x;
    float s = -1e30f;
    if (tid < num_experts) {
        float acc = 0.0f;
        const float* rw = router_w + (size_t)tid * d_model;
        for (uint32_t j = 0; j < d_model; ++j) {
            acc += rw[j] * n2[j];
        }
        s = acc;
    }
    sh_logits[tid] = s;
    __syncthreads();

    if (tid == 0) {
        float max_v = -1e30f;
        for (uint32_t k = 0; k < top_k; ++k) {
            uint32_t best_e = 0;
            float best_v = -1e30f;
            for (uint32_t e = 0; e < num_experts; ++e) {
                if (sh_logits[e] > best_v) {
                    best_v = sh_logits[e];
                    best_e = e;
                }
            }
            top_idx[k] = best_e;
            top_w[k] = best_v;
            sh_logits[best_e] = -1e30f;
            max_v = fmaxf(max_v, best_v);
        }
        float sum_e = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            top_w[k] = expf(top_w[k] - max_v);
            sum_e += top_w[k];
        }
        float inv_e = 1.0f / fmaxf(sum_e, 1e-30f);
        for (uint32_t k = 0; k < top_k; ++k) {
            top_w[k] *= inv_e;
        }
    }
}

// ------------------------------------------------------------------------------
// 9. LM Head (`INT8 x INT8` via `__dp4a` + `int4` LDG.128, or `F32`)
// ------------------------------------------------------------------------------
__global__ void k_lm_head_i8_dp4a(
    const int32_t* __restrict__ head_q_packed, // row_stride_i32 = ceil(d / 16) * 4
    const float* __restrict__ head_scale,
    const int32_t* __restrict__ hq_packed,
    const float* __restrict__ h_scale_ptr,
    float* __restrict__ logits,
    uint32_t vocab_size,
    uint32_t row_stride_i32
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    if (row >= vocab_size) return;

    const int4* w4 = reinterpret_cast<const int4*>(head_q_packed + (size_t)row * row_stride_i32);
    const int4* x4 = reinterpret_cast<const int4*>(hq_packed);
    uint32_t n_vec4 = row_stride_i32 >> 2u;

    int32_t acc = 0;
    for (uint32_t vi = lane; vi < n_vec4; vi += 32u) {
        int4 wv = w4[vi];
        int4 xv = x4[vi];
        acc = dp4a_i8(wv.x, xv.x, acc);
        acc = dp4a_i8(wv.y, xv.y, acc);
        acc = dp4a_i8(wv.z, xv.z, acc);
        acc = dp4a_i8(wv.w, xv.w, acc);
    }
    acc = warp_reduce_sum_i32(acc);
    if (lane == 0) {
        logits[row] = (float)acc * (head_scale[row] * (*h_scale_ptr));
    }
}

__global__ void k_lm_head_f32(
    const float* __restrict__ head_f32,
    const float* __restrict__ h_final,
    float* __restrict__ logits,
    uint32_t vocab_size,
    uint32_t d_model
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    if (row >= vocab_size) return;

    float acc = 0.0f;
    const float* r = head_f32 + (size_t)row * d_model;
    for (uint32_t j = lane; j < d_model; j += 32u) {
        acc += r[j] * h_final[j];
    }
    acc = warp_reduce_sum_f32(acc);
    if (lane == 0) logits[row] = acc;
}

// ------------------------------------------------------------------------------
// 10. GPU Greedy Argmax (single-block 256-thread reduction -> 4 bytes)
// ------------------------------------------------------------------------------
__global__ void k_gpu_argmax(
    const float* __restrict__ logits,
    uint32_t vocab_size,
    uint32_t* __restrict__ out_tok
) {
    __shared__ float sh_v[256];
    __shared__ uint32_t sh_i[256];
    uint32_t tid = threadIdx.x;
    float bv = -1e30f;
    uint32_t bi = 0u;
    for (uint32_t i = tid; i < vocab_size; i += 256u) {
        float v = logits[i];
        if (v > bv) {
            bv = v;
            bi = i;
        }
    }
    sh_v[tid] = bv;
    sh_i[tid] = bi;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float rv = sh_v[tid + s];
            uint32_t ri = sh_i[tid + s];
            if (rv > sh_v[tid] || (rv == sh_v[tid] && ri < sh_i[tid])) {
                sh_v[tid] = rv;
                sh_i[tid] = ri;
            }
        }
        __syncthreads();
    }
    if (tid == 0) *out_tok = sh_i[0];
}

// ------------------------------------------------------------------------------
// C++ Handle Managing GPU Buffers for One `BitNetV7` Model
// ------------------------------------------------------------------------------
struct LayerGpu {
    float* norm1 = nullptr;
    float* norm2 = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    float* router_w = nullptr;

    uint32_t* wq_p = nullptr; float* wq_g = nullptr; float* wq_b = nullptr; float wq_sg = 1.0f; uint32_t wq_rs = 0;
    uint32_t* wk_p = nullptr; float* wk_g = nullptr; float* wk_b = nullptr; float wk_sg = 1.0f; uint32_t wk_rs = 0;
    uint32_t* wv_p = nullptr; float* wv_g = nullptr; float* wv_b = nullptr; float wv_sg = 1.0f; uint32_t wv_rs = 0;
    uint32_t* wo_p = nullptr; float* wo_g = nullptr; float wo_sg = 1.0f; uint32_t wo_rs = 0;

    uint32_t* gate_p = nullptr; float* gate_g = nullptr; float gate_sg = 1.0f; uint32_t gate_rs = 0;
    size_t gate_w_stride = 0; size_t gate_g_stride = 0;

    uint32_t* up_p = nullptr; float* up_g = nullptr; float up_sg = 1.0f; uint32_t up_rs = 0;
    size_t up_w_stride = 0; size_t up_g_stride = 0;

    uint32_t* dn_p = nullptr; float* dn_g = nullptr; float dn_sg = 1.0f; uint32_t dn_rs = 0;
    size_t dn_w_stride = 0; size_t dn_g_stride = 0;

    // Optional Combo Vang Group-128 FP16 scales + packed `int8[4]` LUT per projection/expert
    uint16_t* wq_gs = nullptr; uint32_t* wq_lut = nullptr; uint32_t wq_ng = 0;
    uint16_t* wk_gs = nullptr; uint32_t* wk_lut = nullptr; uint32_t wk_ng = 0;
    uint16_t* wv_gs = nullptr; uint32_t* wv_lut = nullptr; uint32_t wv_ng = 0;
    uint16_t* wo_gs = nullptr; uint32_t* wo_lut = nullptr; uint32_t wo_ng = 0;
    uint16_t* gate_gs = nullptr; uint32_t* gate_lut = nullptr; uint32_t gate_ng = 0; size_t gate_gs_stride = 0;
    uint16_t* up_gs = nullptr; uint32_t* up_lut = nullptr; uint32_t up_ng = 0; size_t up_gs_stride = 0;
    uint16_t* dn_gs = nullptr; uint32_t* dn_lut = nullptr; uint32_t dn_ng = 0; size_t dn_gs_stride = 0;
};

struct BitNetV7CudaCtx {
    uint32_t vocab_size = 0;
    uint32_t d_model = 0;
    uint32_t q_dim = 0;
    uint32_t kv_dim = 0;
    uint32_t head_dim = 0;
    uint32_t n_layers = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t ffn_dim = 0;
    uint32_t num_experts = 1;
    uint32_t top_k = 1;
    uint32_t max_seq_len = 0;
    float rms_eps = 1e-5f;
    int use_swiglu = 0;
    int has_qk_norm = 0;
    int emb_is_f32 = 0;
    int untied_head = 0;
    int symm_2bit = 0;
    int group128_lut = 0;
    int hadamard_128 = 0;
    uint32_t head_rs_i32 = 0;
    uint32_t pos = 0;
    uint64_t vram_bytes = 0;

    cudaStream_t stream = nullptr;

    // Embeddings & LM head
    int8_t* d_emb_q = nullptr;
    float* d_emb_scale_or_f32 = nullptr;
    int32_t* d_head_q_packed = nullptr;
    float* d_head_scale = nullptr;
    float* d_final_norm = nullptr;
    float* d_rope_cos = nullptr;
    float* d_rope_sin = nullptr;

    // Activations & KV cache
    float* d_x = nullptr;
    float* d_n1 = nullptr;
    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    float* d_attn_out = nullptr;
    float* d_gate = nullptr;
    float* d_up = nullptr;
    float* d_hfinal = nullptr;
    float* d_rot = nullptr;
    float* d_xscale = nullptr;
    int32_t* d_xq = nullptr;
    __half* d_kv_k = nullptr;
    __half* d_kv_v = nullptr;
    uint32_t* d_top_idx = nullptr;
    float* d_top_w = nullptr;
    float* d_logits = nullptr;
    uint32_t* d_argmax = nullptr;

    std::vector<LayerGpu> layers;
    std::vector<void*> allocs;

    template <typename T>
    T* gpu_alloc(size_t count) {
        if (count == 0) return nullptr;
        T* p = nullptr;
        size_t bytes = count * sizeof(T);
        if (cudaMalloc(reinterpret_cast<void**>(&p), bytes) != cudaSuccess) return nullptr;
        allocs.push_back(p);
        vram_bytes += (uint64_t)bytes;
        return p;
    }

    template <typename T>
    T* gpu_upload(const T* host, size_t count) {
        if (host == nullptr || count == 0) return nullptr;
        T* p = gpu_alloc<T>(count);
        if (!p) return nullptr;
        cudaMemcpy(p, host, count * sizeof(T), cudaMemcpyHostToDevice);
        return p;
    }

    ~BitNetV7CudaCtx() {
        if (stream) cudaStreamDestroy(stream);
        for (void* p : allocs) {
            cudaFree(p);
        }
    }
};

inline void launch_gemv_dp4a(
    int symm_2bit,
    cudaStream_t st,
    const uint32_t* w_packed,
    const int32_t* xq_packed,
    const float* x_scale_ptr,
    const float* gamma_row,
    float scalar_gamma,
    const float* bias,
    float* out,
    uint32_t out_dim,
    uint32_t row_stride_u32,
    int add_residual,
    const uint32_t* top_idx_ptr,
    const float* top_w_ptr,
    uint32_t k_slot,
    size_t expert_w_stride_u32,
    size_t expert_g_stride,
    const uint16_t* g_scales_f16 = nullptr,
    const uint32_t* lut_per_exp = nullptr,
    uint32_t n_groups = 0,
    size_t expert_gs_stride = 0
) {
    uint32_t blocks = (out_dim + 3u) / 4u;
    if (g_scales_f16 != nullptr) {
        k_group128_lut_gemv_dp4a<<<blocks, 128u, 0, st>>>(
            w_packed, g_scales_f16, lut_per_exp, xq_packed, x_scale_ptr, bias, out,
            out_dim, row_stride_u32, n_groups, add_residual, top_idx_ptr, top_w_ptr, k_slot,
            expert_w_stride_u32, expert_gs_stride
        );
    } else if (symm_2bit) {
        k_ternary_gemv_dp4a<true><<<blocks, 128u, 0, st>>>(
            w_packed, xq_packed, x_scale_ptr, gamma_row, scalar_gamma, bias, out,
            out_dim, row_stride_u32, add_residual, top_idx_ptr, top_w_ptr, k_slot,
            expert_w_stride_u32, expert_g_stride
        );
    } else {
        k_ternary_gemv_dp4a<false><<<blocks, 128u, 0, st>>>(
            w_packed, xq_packed, x_scale_ptr, gamma_row, scalar_gamma, bias, out,
            out_dim, row_stride_u32, add_residual, top_idx_ptr, top_w_ptr, k_slot,
            expert_w_stride_u32, expert_g_stride
        );
    }
}

void run_body_layers(BitNetV7CudaCtx* c, uint32_t token_id, uint32_t cur_pos) {
    cudaStream_t st = c->stream;
    k_embed_lookup<<<(c->d_model + 255u) / 256u, 256u, 0, st>>>(
        token_id, c->vocab_size, c->d_model, c->emb_is_f32,
        c->d_emb_q, c->d_emb_scale_or_f32, c->d_x
    );

    float inv_sqrt_hd = 1.0f / sqrtf((float)c->head_dim);
    size_t kv_layer_elems = (size_t)c->max_seq_len * c->kv_dim;

    for (uint32_t l = 0; l < c->n_layers; ++l) {
        const LayerGpu& L = c->layers[l];

        // 1. Pre-Attn RMSNorm + optional Block-128 FWHT + Quant INT8
        k_rms_norm_quant_i8<<<1, 256, 0, st>>>(c->d_x, L.norm1, c->d_n1, c->d_xq, c->d_xscale, c->d_model, c->rms_eps);
        if (c->hadamard_128) {
            k_fwht_block128_quant_i8<<<1, 256, 0, st>>>(c->d_n1, c->d_rot, c->d_xq, c->d_xscale, c->d_model);
        }

        // 2. Q / K / V 2-bit __dp4a GEMVs
        launch_gemv_dp4a(
            c->symm_2bit, st, L.wq_p, c->d_xq, c->d_xscale, L.wq_g, L.wq_sg, L.wq_b,
            c->d_q, c->q_dim, L.wq_rs, 0, nullptr, nullptr, 0, 0, 0, L.wq_gs, L.wq_lut, L.wq_ng, 0
        );
        launch_gemv_dp4a(
            c->symm_2bit, st, L.wk_p, c->d_xq, c->d_xscale, L.wk_g, L.wk_sg, L.wk_b,
            c->d_k, c->kv_dim, L.wk_rs, 0, nullptr, nullptr, 0, 0, 0, L.wk_gs, L.wk_lut, L.wk_ng, 0
        );
        launch_gemv_dp4a(
            c->symm_2bit, st, L.wv_p, c->d_xq, c->d_xscale, L.wv_g, L.wv_sg, L.wv_b,
            c->d_v, c->kv_dim, L.wv_rs, 0, nullptr, nullptr, 0, 0, 0, L.wv_gs, L.wv_lut, L.wv_ng, 0
        );

        // 3. Fused QK-RMSNorm + Interleaved RoPE + FP16 KV-Cache Write
        __half* kv_k_l = c->d_kv_k + (size_t)l * kv_layer_elems;
        __half* kv_v_l = c->d_kv_v + (size_t)l * kv_layer_elems;
        k_qk_norm_rope_kv_write<<<c->n_heads + c->n_kv_heads, 64, 0, st>>>(
            c->d_q, c->d_k, c->d_v, L.q_norm, L.k_norm, c->d_rope_cos, c->d_rope_sin,
            kv_k_l, kv_v_l, c->n_heads, c->n_kv_heads, c->head_dim, cur_pos, c->rms_eps
        );

        // 4. GQA Flash-Decode Attention
        k_gqa_attn<<<c->n_heads, 128, 0, st>>>(
            c->d_q, kv_k_l, kv_v_l, c->d_attn_out, c->n_heads, c->n_kv_heads, c->head_dim, cur_pos, inv_sqrt_hd
        );

        // 5. Quantize attn_out (+ optional Block-128 FWHT) -> O-proj (+ residual into d_x)
        if (c->hadamard_128) {
            k_fwht_block128_quant_i8<<<1, 256, 0, st>>>(c->d_attn_out, c->d_rot, c->d_xq, c->d_xscale, c->q_dim);
        } else {
            k_quant_i8_vec<<<1, 256, 0, st>>>(c->d_attn_out, c->d_xq, c->d_xscale, c->q_dim);
        }
        launch_gemv_dp4a(
            c->symm_2bit, st, L.wo_p, c->d_xq, c->d_xscale, L.wo_g, L.wo_sg, nullptr,
            c->d_x, c->d_model, L.wo_rs, 1, nullptr, nullptr, 0, 0, 0, L.wo_gs, L.wo_lut, L.wo_ng, 0
        );

        // 6. Pre-FFN RMSNorm + optional Block-128 FWHT (leaves d_n1 unrotated for MoE router!)
        k_rms_norm_quant_i8<<<1, 256, 0, st>>>(c->d_x, L.norm2, c->d_n1, c->d_xq, c->d_xscale, c->d_model, c->rms_eps);
        if (c->hadamard_128) {
            k_fwht_block128_quant_i8<<<1, 256, 0, st>>>(c->d_n1, c->d_rot, c->d_xq, c->d_xscale, c->d_model);
        }

        // 7. Dense or Sparse MoE FFN
        if (c->num_experts == 1u) {
            if (c->use_swiglu && L.gate_p != nullptr) {
                launch_gemv_dp4a(
                    c->symm_2bit, st, L.gate_p, c->d_xq, c->d_xscale, L.gate_g, L.gate_sg, nullptr,
                    c->d_gate, c->ffn_dim, L.gate_rs, 0, nullptr, nullptr, 0, 0, 0, L.gate_gs, L.gate_lut, L.gate_ng, 0
                );
            }
            launch_gemv_dp4a(
                c->symm_2bit, st, L.up_p, c->d_xq, c->d_xscale, L.up_g, L.up_sg, nullptr,
                c->d_up, c->ffn_dim, L.up_rs, 0, nullptr, nullptr, 0, 0, 0, L.up_gs, L.up_lut, L.up_ng, 0
            );
            k_ffn_act_quant_i8<<<1, 256, 0, st>>>(c->d_gate, c->d_up, c->d_xq, c->d_xscale, c->ffn_dim, c->use_swiglu);
            if (c->hadamard_128) {
                k_fwht_block128_quant_i8<<<1, 256, 0, st>>>(c->d_up, c->d_rot, c->d_xq, c->d_xscale, c->ffn_dim);
            }
            launch_gemv_dp4a(
                c->symm_2bit, st, L.dn_p, c->d_xq, c->d_xscale, L.dn_g, L.dn_sg, nullptr,
                c->d_x, c->d_model, L.dn_rs, 1, nullptr, nullptr, 0, 0, 0, L.dn_gs, L.dn_lut, L.dn_ng, 0
            );
        } else {
            k_moe_router_topk<<<1, 256, 0, st>>>(
                L.router_w, c->d_n1, c->d_top_idx, c->d_top_w, c->num_experts, c->d_model, c->top_k
            );
            for (uint32_t ki = 0; ki < c->top_k; ++ki) {
                if (ki > 0) {
                    if (c->hadamard_128) {
                        k_fwht_block128_quant_i8<<<1, 256, 0, st>>>(c->d_n1, c->d_rot, c->d_xq, c->d_xscale, c->d_model);
                    } else {
                        k_quant_i8_vec<<<1, 256, 0, st>>>(c->d_n1, c->d_xq, c->d_xscale, c->d_model);
                    }
                }
                if (c->use_swiglu && L.gate_p != nullptr) {
                    launch_gemv_dp4a(
                        c->symm_2bit, st, L.gate_p, c->d_xq, c->d_xscale, L.gate_g, L.gate_sg, nullptr,
                        c->d_gate, c->ffn_dim, L.gate_rs, 0, c->d_top_idx, nullptr, ki, L.gate_w_stride, L.gate_g_stride,
                        L.gate_gs, L.gate_lut, L.gate_ng, L.gate_gs_stride
                    );
                }
                launch_gemv_dp4a(
                    c->symm_2bit, st, L.up_p, c->d_xq, c->d_xscale, L.up_g, L.up_sg, nullptr,
                    c->d_up, c->ffn_dim, L.up_rs, 0, c->d_top_idx, nullptr, ki, L.up_w_stride, L.up_g_stride,
                    L.up_gs, L.up_lut, L.up_ng, L.up_gs_stride
                );
                k_ffn_act_quant_i8<<<1, 256, 0, st>>>(c->d_gate, c->d_up, c->d_xq, c->d_xscale, c->ffn_dim, c->use_swiglu);
                if (c->hadamard_128) {
                    k_fwht_block128_quant_i8<<<1, 256, 0, st>>>(c->d_up, c->d_rot, c->d_xq, c->d_xscale, c->ffn_dim);
                }
                launch_gemv_dp4a(
                    c->symm_2bit, st, L.dn_p, c->d_xq, c->d_xscale, L.dn_g, L.dn_sg, nullptr,
                    c->d_x, c->d_model, L.dn_rs, 1, c->d_top_idx, c->d_top_w, ki, L.dn_w_stride, L.dn_g_stride,
                    L.dn_gs, L.dn_lut, L.dn_ng, L.dn_gs_stride
                );
            }
        }
    }
}

void run_lm_head(BitNetV7CudaCtx* c) {
    cudaStream_t st = c->stream;
    k_rms_norm_quant_i8<<<1, 256, 0, st>>>(
        c->d_x, c->d_final_norm, c->d_hfinal, c->d_xq, c->d_xscale, c->d_model, c->rms_eps
    );
    if (c->emb_is_f32 && !c->untied_head) {
        k_lm_head_f32<<<(c->vocab_size + 3u) / 4u, 128u, 0, st>>>(
            c->d_emb_scale_or_f32, c->d_hfinal, c->d_logits, c->vocab_size, c->d_model
        );
    } else {
        k_lm_head_i8_dp4a<<<(c->vocab_size + 3u) / 4u, 128u, 0, st>>>(
            c->d_head_q_packed, c->d_head_scale, c->d_xq, c->d_xscale, c->d_logits,
            c->vocab_size, c->head_rs_i32
        );
    }
}

} // namespace

extern "C" {

void* bitnet_v7_cuda_create(
    uint32_t vocab_size,
    uint32_t d_model,
    uint32_t n_layers,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t ffn_dim,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t max_seq_len,
    float rms_eps,
    int use_swiglu,
    int has_qk_norm,
    int emb_is_f32,
    int untied_head,
    int symm_2bit,
    int group128_lut,
    int hadamard_128,
    const int8_t* emb_q,
    const float* emb_scale_or_f32,
    const int32_t* head_q_packed,
    const float* head_scale,
    uint32_t head_rs_i32,
    const float* final_norm,
    const float* rope_cos,
    const float* rope_sin,
    uint64_t* out_vram_bytes
) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return nullptr;
    }
    cudaSetDevice(0);

    auto* c = new BitNetV7CudaCtx();
    c->vocab_size = vocab_size;
    c->d_model = d_model;
    c->head_dim = head_dim;
    c->q_dim = n_heads * head_dim;
    c->kv_dim = n_kv_heads * head_dim;
    c->n_layers = n_layers;
    c->n_heads = n_heads;
    c->n_kv_heads = n_kv_heads;
    c->ffn_dim = ffn_dim;
    c->num_experts = num_experts;
    c->top_k = top_k;
    c->max_seq_len = max_seq_len;
    c->rms_eps = rms_eps;
    c->use_swiglu = use_swiglu;
    c->has_qk_norm = has_qk_norm;
    c->emb_is_f32 = emb_is_f32;
    c->untied_head = untied_head;
    c->symm_2bit = symm_2bit;
    c->group128_lut = group128_lut;
    c->hadamard_128 = hadamard_128;
    c->head_rs_i32 = head_rs_i32;
    c->layers.resize(n_layers);

    cudaStreamCreate(&c->stream);

    if (emb_is_f32) {
        c->d_emb_scale_or_f32 = c->gpu_upload(emb_scale_or_f32, (size_t)vocab_size * d_model);
    } else {
        c->d_emb_q = c->gpu_upload(emb_q, (size_t)vocab_size * d_model);
        c->d_emb_scale_or_f32 = c->gpu_upload(emb_scale_or_f32, vocab_size);
    }
    if (!emb_is_f32 || untied_head) {
        c->d_head_q_packed = c->gpu_upload(head_q_packed, (size_t)vocab_size * head_rs_i32);
        c->d_head_scale = c->gpu_upload(head_scale, vocab_size);
    }

    c->d_final_norm = c->gpu_upload(final_norm, d_model);
    size_t rope_n = (size_t)max_seq_len * (head_dim / 2u);
    c->d_rope_cos = c->gpu_upload(rope_cos, rope_n);
    c->d_rope_sin = c->gpu_upload(rope_sin, rope_n);

    uint32_t max_dim = d_model;
    if (c->q_dim > max_dim) max_dim = c->q_dim;
    if (ffn_dim > max_dim) max_dim = ffn_dim;
    uint32_t xq_i32_words = ((max_dim + 127u) / 128u) * 32u + 16u;

    c->d_x = c->gpu_alloc<float>(d_model);
    c->d_n1 = c->gpu_alloc<float>(d_model);
    c->d_q = c->gpu_alloc<float>(c->q_dim);
    c->d_k = c->gpu_alloc<float>(c->kv_dim);
    c->d_v = c->gpu_alloc<float>(c->kv_dim);
    c->d_attn_out = c->gpu_alloc<float>(c->q_dim);
    c->d_gate = c->gpu_alloc<float>(ffn_dim);
    c->d_up = c->gpu_alloc<float>(ffn_dim);
    c->d_hfinal = c->gpu_alloc<float>(d_model);
    c->d_rot = c->gpu_alloc<float>(max_dim);
    c->d_xscale = c->gpu_alloc<float>(4);
    c->d_xq = c->gpu_alloc<int32_t>(xq_i32_words);
    cudaMemset(c->d_xq, 0, xq_i32_words * sizeof(int32_t));

    size_t kv_total = (size_t)n_layers * max_seq_len * c->kv_dim;
    c->d_kv_k = c->gpu_alloc<__half>(kv_total);
    c->d_kv_v = c->gpu_alloc<__half>(kv_total);
    c->d_top_idx = c->gpu_alloc<uint32_t>(top_k > 4 ? top_k : 4);
    c->d_top_w = c->gpu_alloc<float>(top_k > 4 ? top_k : 4);
    c->d_logits = c->gpu_alloc<float>(vocab_size);
    c->d_argmax = c->gpu_alloc<uint32_t>(1);

    if (out_vram_bytes) *out_vram_bytes = c->vram_bytes;
    return c;
}

int bitnet_v7_cuda_upload_layer(
    void* handle,
    uint32_t l_idx,
    const float* norm1,
    const float* norm2,
    const float* q_norm,
    const float* k_norm,
    const float* router_w,
    const uint32_t* wq_p, const float* wq_g, const float* wq_b, float wq_sg, uint32_t wq_rs,
    const uint32_t* wk_p, const float* wk_g, const float* wk_b, float wk_sg, uint32_t wk_rs,
    const uint32_t* wv_p, const float* wv_g, const float* wv_b, float wv_sg, uint32_t wv_rs,
    const uint32_t* wo_p, const float* wo_g, float wo_sg, uint32_t wo_rs,
    const uint32_t* gate_p, const float* gate_g, float gate_sg, uint32_t gate_rs, size_t gate_ws, size_t gate_gs,
    const uint32_t* up_p, const float* up_g, float up_sg, uint32_t up_rs, size_t up_ws, size_t up_gs,
    const uint32_t* dn_p, const float* dn_g, float dn_sg, uint32_t dn_rs, size_t dn_ws, size_t dn_gs,
    uint64_t* out_vram_bytes
) {
    auto* c = reinterpret_cast<BitNetV7CudaCtx*>(handle);
    if (!c || l_idx >= c->n_layers) return -1;
    LayerGpu& L = c->layers[l_idx];

    L.norm1 = c->gpu_upload(norm1, c->d_model);
    L.norm2 = c->gpu_upload(norm2, c->d_model);
    if (q_norm) L.q_norm = c->gpu_upload(q_norm, c->head_dim);
    if (k_norm) L.k_norm = c->gpu_upload(k_norm, c->head_dim);
    if (router_w && c->num_experts > 1u) {
        L.router_w = c->gpu_upload(router_w, (size_t)c->num_experts * c->d_model);
    }

    L.wq_p = c->gpu_upload(wq_p, (size_t)c->q_dim * wq_rs);
    L.wq_g = c->gpu_upload(wq_g, wq_g ? c->q_dim : 0);
    L.wq_b = c->gpu_upload(wq_b, wq_b ? c->q_dim : 0);
    L.wq_sg = wq_sg; L.wq_rs = wq_rs;

    L.wk_p = c->gpu_upload(wk_p, (size_t)c->kv_dim * wk_rs);
    L.wk_g = c->gpu_upload(wk_g, wk_g ? c->kv_dim : 0);
    L.wk_b = c->gpu_upload(wk_b, wk_b ? c->kv_dim : 0);
    L.wk_sg = wk_sg; L.wk_rs = wk_rs;

    L.wv_p = c->gpu_upload(wv_p, (size_t)c->kv_dim * wv_rs);
    L.wv_g = c->gpu_upload(wv_g, wv_g ? c->kv_dim : 0);
    L.wv_b = c->gpu_upload(wv_b, wv_b ? c->kv_dim : 0);
    L.wv_sg = wv_sg; L.wv_rs = wv_rs;

    L.wo_p = c->gpu_upload(wo_p, (size_t)c->d_model * wo_rs);
    L.wo_g = c->gpu_upload(wo_g, wo_g ? c->d_model : 0);
    L.wo_sg = wo_sg; L.wo_rs = wo_rs;

    if (gate_p) {
        L.gate_p = c->gpu_upload(gate_p, (size_t)c->num_experts * gate_ws);
        L.gate_g = c->gpu_upload(gate_g, gate_g ? (size_t)c->num_experts * gate_gs : 0);
        L.gate_sg = gate_sg; L.gate_rs = gate_rs;
        L.gate_w_stride = gate_ws; L.gate_g_stride = gate_gs;
    }

    L.up_p = c->gpu_upload(up_p, (size_t)c->num_experts * up_ws);
    L.up_g = c->gpu_upload(up_g, up_g ? (size_t)c->num_experts * up_gs : 0);
    L.up_sg = up_sg; L.up_rs = up_rs;
    L.up_w_stride = up_ws; L.up_g_stride = up_gs;

    L.dn_p = c->gpu_upload(dn_p, (size_t)c->num_experts * dn_ws);
    L.dn_g = c->gpu_upload(dn_g, dn_g ? (size_t)c->num_experts * dn_gs : 0);
    L.dn_sg = dn_sg; L.dn_rs = dn_rs;
    L.dn_w_stride = dn_ws; L.dn_g_stride = dn_gs;

    if (out_vram_bytes) *out_vram_bytes = c->vram_bytes;
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int bitnet_v7_cuda_upload_layer_group128(
    void* handle,
    uint32_t l_idx,
    const uint16_t* wq_gs, uint32_t wq_lut, uint32_t wq_ng,
    const uint16_t* wk_gs, uint32_t wk_lut, uint32_t wk_ng,
    const uint16_t* wv_gs, uint32_t wv_lut, uint32_t wv_ng,
    const uint16_t* wo_gs, uint32_t wo_lut, uint32_t wo_ng,
    const uint16_t* gate_gs, const uint32_t* gate_luts, uint32_t gate_ng, size_t gate_gs_stride,
    const uint16_t* up_gs, const uint32_t* up_luts, uint32_t up_ng, size_t up_gs_stride,
    const uint16_t* dn_gs, const uint32_t* dn_luts, uint32_t dn_ng, size_t dn_gs_stride,
    uint64_t* out_vram_bytes
) {
    auto* c = reinterpret_cast<BitNetV7CudaCtx*>(handle);
    if (!c || l_idx >= c->n_layers) return -1;
    LayerGpu& L = c->layers[l_idx];

    L.wq_gs = c->gpu_upload(wq_gs, (size_t)c->q_dim * wq_ng);
    L.wq_lut = c->gpu_upload(&wq_lut, 1); L.wq_ng = wq_ng;

    L.wk_gs = c->gpu_upload(wk_gs, (size_t)c->kv_dim * wk_ng);
    L.wk_lut = c->gpu_upload(&wk_lut, 1); L.wk_ng = wk_ng;

    L.wv_gs = c->gpu_upload(wv_gs, (size_t)c->kv_dim * wv_ng);
    L.wv_lut = c->gpu_upload(&wv_lut, 1); L.wv_ng = wv_ng;

    L.wo_gs = c->gpu_upload(wo_gs, (size_t)c->d_model * wo_ng);
    L.wo_lut = c->gpu_upload(&wo_lut, 1); L.wo_ng = wo_ng;

    if (gate_gs) {
        L.gate_gs = c->gpu_upload(gate_gs, (size_t)c->num_experts * gate_gs_stride);
        L.gate_lut = c->gpu_upload(gate_luts, c->num_experts);
        L.gate_ng = gate_ng; L.gate_gs_stride = gate_gs_stride;
    }
    L.up_gs = c->gpu_upload(up_gs, (size_t)c->num_experts * up_gs_stride);
    L.up_lut = c->gpu_upload(up_luts, c->num_experts);
    L.up_ng = up_ng; L.up_gs_stride = up_gs_stride;

    L.dn_gs = c->gpu_upload(dn_gs, (size_t)c->num_experts * dn_gs_stride);
    L.dn_lut = c->gpu_upload(dn_luts, c->num_experts);
    L.dn_ng = dn_ng; L.dn_gs_stride = dn_gs_stride;

    if (out_vram_bytes) *out_vram_bytes = c->vram_bytes;
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

void bitnet_v7_cuda_clear_kv(void* handle) {
    auto* c = reinterpret_cast<BitNetV7CudaCtx*>(handle);
    if (c) c->pos = 0;
}

void bitnet_v7_cuda_prefill_prefix(void* handle, const uint32_t* tokens, uint32_t n_tokens) {
    auto* c = reinterpret_cast<BitNetV7CudaCtx*>(handle);
    if (!c || n_tokens == 0) return;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        if (c->pos >= c->max_seq_len) c->pos = 0;
        run_body_layers(c, tokens[i], c->pos++);
    }
}

uint32_t bitnet_v7_cuda_step_greedy(void* handle, uint32_t token_id) {
    auto* c = reinterpret_cast<BitNetV7CudaCtx*>(handle);
    if (!c) return 0;
    if (c->pos >= c->max_seq_len) c->pos = 0;
    run_body_layers(c, token_id, c->pos++);
    run_lm_head(c);
    k_gpu_argmax<<<1, 256, 0, c->stream>>>(c->d_logits, c->vocab_size, c->d_argmax);
    uint32_t out_tok = 0;
    cudaMemcpyAsync(&out_tok, c->d_argmax, sizeof(uint32_t), cudaMemcpyDeviceToHost, c->stream);
    cudaStreamSynchronize(c->stream);
    return out_tok;
}

void bitnet_v7_cuda_step_logits(void* handle, uint32_t token_id, float* host_logits) {
    auto* c = reinterpret_cast<BitNetV7CudaCtx*>(handle);
    if (!c) return;
    if (c->pos >= c->max_seq_len) c->pos = 0;
    run_body_layers(c, token_id, c->pos++);
    run_lm_head(c);
    cudaMemcpyAsync(host_logits, c->d_logits, (size_t)c->vocab_size * sizeof(float), cudaMemcpyDeviceToHost, c->stream);
    cudaStreamSynchronize(c->stream);
}

void bitnet_v7_cuda_destroy(void* handle) {
    auto* c = reinterpret_cast<BitNetV7CudaCtx*>(handle);
    delete c;
}

} // extern "C"
