// BitLM-Unified — Native NVIDIA CUDA Engine (`--features cuda`)
// Zero External Rust Crates | Flat 64-bit VRAM (Full 24GB–80GB, NO 2 GiB Vulkan cap!)
// Warp-Shuffle FWHT (`__shfl_xor_sync`) | Hardware `atomicAdd(float*)` | `__half2` FP16 L1 Window Ring
// 100% Bit-Compatible `.unified` (`BLMUNIF1`) BufferLayout with Safe Rust CPU & Universal WebGPU!

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <algorithm>
#include <chrono>

static constexpr int WG_SIZE    = 128;
static constexpr int MAX_D      = 1024;
static constexpr int HD         = 32;
static constexpr int HD2        = 16;
static constexpr int TOP_K      = 4;
static constexpr int BPTT_CHUNK = 16;
static constexpr int MAX_L1_WIN = 128;
static constexpr float L1_T1    = 0.03125f; // 1/32
static constexpr float L1_T2    = 0.06250f; // 1/16
static constexpr float L1_EPS   = 1e-4f;
static constexpr int R_COARSE   = 4;
static constexpr int R_MED      = 16;
static constexpr int R_ULTRA    = 64;

struct CudaParams {
    uint32_t dim;
    uint32_t n_layers;
    uint32_t vocab_size;
    uint32_t n_heads;

    uint32_t batch_size;
    uint32_t seq_len;
    uint32_t chunk_pos;
    uint32_t c_len;

    float lr;
    float wd;
    float skip_thr;
    float res_scale;

    uint32_t off_in_emb;
    uint32_t off_layers_base;
    uint32_t layer_stride_w;
    uint32_t off_out_w;

    uint32_t off_out_b;
    uint32_t total_weights;
    uint32_t off_sq_layers_base;
    uint32_t layer_stride_sq;

    uint32_t off_sq_out_w;
    uint32_t off_sq_out_b;
    uint32_t total_sq;
    float grad_scale;

    uint32_t off_s_m1;
    uint32_t off_s_m2;
    uint32_t off_layer_signs_base;
    uint32_t layer_signs_stride;

    uint32_t off_path_offsets;
    uint32_t off_path_lens;
    uint32_t off_path_entries;
    uint32_t stream_stride;

    uint32_t layer_state_stride;
    uint32_t off_stream_chunk_base;
    uint32_t reset_state;
    uint32_t apply_updates;

    uint32_t l1_window;
    uint32_t off_layer_win_base;
    uint32_t off_stream_win_scratch;
    uint32_t flags; // bit 0: use_glu_wht, bit 1: hybrid_l1
};

// ============================================================================
// Device Math & Warp-Shuffle Primitives
// ============================================================================

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ float sigmoid_f(float x) {
    float c = clampf(x, -12.0f, 12.0f);
    return 1.0f / (1.0f + __expf(-c));
}

__device__ __forceinline__ float2 silu_val_deriv(float x) {
    float c = clampf(x, -12.0f, 12.0f);
    float s = 1.0f / (1.0f + __expf(-c));
    return make_float2(x * s, s * (1.0f + c * (1.0f - s)));
}

__device__ __forceinline__ float2 squash_val(float x) {
    float t = tanhf(0.55f * x);
    float s = 0.5f * (t + 1.0f);
    float ds = 0.275f * (1.0f - t * t);
    return make_float2(s, ds);
}

__device__ __forceinline__ float2 pwl_l1_val(float d) {
    if (d < L1_T1) {
        return make_float2(0.5f * d, 0.5f);
    } else if (d < L1_T2) {
        return make_float2(d - 0.5f * L1_T1, 1.0f);
    } else {
        return make_float2(2.0f * d - L1_T2 - 0.5f * L1_T1, 2.0f);
    }
}

__device__ __forceinline__ float meta_f32(const uint32_t* __restrict__ meta_u32, uint32_t idx) {
    return __uint_as_float(meta_u32[idx]);
}

__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
    __half2 h2 = __float22half2_rn(make_float2(a, b));
    return *reinterpret_cast<uint32_t*>(&h2);
}

__device__ __forceinline__ float2 unpack_f16x2(uint32_t u) {
    __half2 h2 = *reinterpret_cast<__half2*>(&u);
    return __half22float2(h2);
}

__device__ __forceinline__ void atomic_add_nz(float* __restrict__ grads, uint32_t idx, float delta) {
    if (delta != 0.0f) {
        atomicAdd(&grads[idx], delta);
    }
}

__device__ __forceinline__ uint32_t layer_per_t_stride(uint32_t d, uint32_t n_heads) {
    return 16u * d + 2u + 24u * n_heads;
}

__device__ __forceinline__ uint32_t win_per_t_stride(uint32_t d, uint32_t n_heads, uint32_t w) {
    return 2u + 2u * d + 2u * n_heads + 2u * n_heads * w;
}

__device__ __forceinline__ bool layer_uses_l1(const CudaParams& P, uint32_t l) {
    if (P.l1_window == 0u) return false;
    if ((P.flags & 2u) != 0u) return (l & 1u) == 1u;
    return true;
}

// Fast 4-warp reduction (only 1 __syncthreads() instead of 7!)
__device__ __forceinline__ float wg_reduce_sum(int tid, float val, float* sh_red) {
    int lane = tid & 31;
    int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
    }
    if (lane == 0) {
        sh_red[warp] = val;
    }
    __syncthreads();
    if (tid == 0) {
        sh_red[0] = sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3];
    }
    __syncthreads();
    return sh_red[0];
}

// Inner 5 stages (step = 1, 2, 4, 8, 16) of FWHT 100% in warp registers via __shfl_xor_sync (0 barriers!)
__device__ __forceinline__ void warp_fwht_32(float& v, int lane) {
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        float o = __shfl_xor_sync(0xFFFFFFFFu, v, step);
        v = ((lane & step) == 0) ? (v + o) : (o - v);
    }
}

__device__ __forceinline__ void fwht_inplace(float* sh, int tid, uint32_t d) {
    __syncthreads();
    int lane = tid & 31;
    int warp = tid >> 5;
    // Stages 1..16 inside registers (0 shared-mem bank conflicts, 0 barriers!)
    for (uint32_t base = (uint32_t)(warp * 32); base < d; base += (uint32_t)WG_SIZE) {
        float v = sh[base + (uint32_t)lane];
        warp_fwht_32(v, lane);
        sh[base + (uint32_t)lane] = v;
    }
    __syncthreads();
    // Outer stages (step >= 32) in shared memory
    uint32_t half_d = d >> 1u;
    for (uint32_t step = 32u; step < d; step <<= 1u) {
        uint32_t mask = step - 1u;
        for (uint32_t k = (uint32_t)tid; k < half_d; k += (uint32_t)WG_SIZE) {
            uint32_t i0 = ((k & ~mask) << 1u) | (k & mask);
            uint32_t i1 = i0 + step;
            float a = sh[i0];
            float b = sh[i1];
            sh[i0] = a + b;
            sh[i1] = a - b;
        }
        __syncthreads();
    }
    float inv = rsqrtf((float)d);
    for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
        sh[i] *= inv;
    }
    __syncthreads();
}

__device__ __forceinline__ void fwht_split_inplace(float* sh, int tid, uint32_t d) {
    __syncthreads();
    uint32_t split = d >> 1u;
    int lane = tid & 31;
    int warp = tid >> 5;
    // Since d >= 64, split >= 32 -> every 32-element tile stays strictly inside one half!
    for (uint32_t base = (uint32_t)(warp * 32); base < d; base += (uint32_t)WG_SIZE) {
        float v = sh[base + (uint32_t)lane];
        warp_fwht_32(v, lane);
        sh[base + (uint32_t)lane] = v;
    }
    __syncthreads();
    uint32_t half_s = split >> 1u;
    for (uint32_t step = 32u; step < split; step <<= 1u) {
        uint32_t mask = step - 1u;
        for (uint32_t k = (uint32_t)tid; k < half_s; k += (uint32_t)WG_SIZE) {
            uint32_t i0 = ((k & ~mask) << 1u) | (k & mask);
            uint32_t i1 = i0 + step;
            float a0 = sh[i0];
            float b0 = sh[i1];
            sh[i0] = a0 + b0;
            sh[i1] = a0 - b0;
            float a1 = sh[split + i0];
            float b1 = sh[split + i1];
            sh[split + i0] = a1 + b1;
            sh[split + i1] = a1 - b1;
        }
        __syncthreads();
    }
    float inv = rsqrtf((float)split);
    for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
        sh[i] *= inv;
    }
    __syncthreads();
}

__device__ __forceinline__ float rms_norm_x_to_t1(int tid, uint32_t d, const float* sh_x, float* sh_t1, float* sh_red) {
    float acc = 0.0f;
    for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
        float v = sh_x[i];
        acc += v * v;
    }
    float tot = wg_reduce_sum(tid, acc, sh_red);
    float inv_rms = rsqrtf(tot / (float)d + 1e-4f);
    for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
        sh_t1[i] = sh_x[i] * inv_rms;
    }
    __syncthreads();
    return inv_rms;
}

__device__ __forceinline__ float rms_norm_x_inplace(int tid, uint32_t d, float* sh_x, float* sh_red) {
    float acc = 0.0f;
    for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
        float v = sh_x[i];
        acc += v * v;
    }
    float tot = wg_reduce_sum(tid, acc, sh_red);
    float inv_rms = rsqrtf(tot / (float)d + 1e-4f);
    for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
        sh_x[i] *= inv_rms;
    }
    __syncthreads();
    return inv_rms;
}

__device__ __forceinline__ void rms_norm_bwd_t2(
    int tid, uint32_t d, const float* __restrict__ ynorm_ptr, float inv_rms, float* sh_t2, float* sh_red
) {
    float dot = 0.0f;
    for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
        dot += sh_t2[i] * ynorm_ptr[i];
    }
    float coeff = wg_reduce_sum(tid, dot, sh_red) / (float)d;
    for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
        sh_t2[i] = (sh_t2[i] - ynorm_ptr[i] * coeff) * inv_rms;
    }
    __syncthreads();
}

// Smooth3ResLut Helpers (C^1 Smoothstep, exact parity with CPU/WGSL)
__device__ __forceinline__ float2 eval_lut_grid(
    const float* __restrict__ weights, uint32_t w_base, uint32_t r, float su, float sv
) {
    float rf = (float)(r - 1u);
    float px = clampf(su * rf, 0.0f, rf - 1e-5f);
    float py = clampf(sv * rf, 0.0f, rf - 1e-5f);
    uint32_t ix = (uint32_t)px;
    uint32_t iy = (uint32_t)py;
    float fx = px - (float)ix;
    float fy = py - (float)iy;
    float sx = fx * fx * (3.0f - 2.0f * fx);
    float sy = fy * fy * (3.0f - 2.0f * fy);
    float w00 = (1.0f - sx) * (1.0f - sy);
    float w10 = sx * (1.0f - sy);
    float w01 = (1.0f - sx) * sy;
    float w11 = sx * sy;
    uint32_t i00 = w_base + (iy * r + ix) * 2u;
    uint32_t i10 = w_base + (iy * r + ix + 1u) * 2u;
    uint32_t i01 = w_base + ((iy + 1u) * r + ix) * 2u;
    uint32_t i11 = w_base + ((iy + 1u) * r + ix + 1u) * 2u;
    float o0 = w00 * weights[i00] + w10 * weights[i10] + w01 * weights[i01] + w11 * weights[i11];
    float o1 = w00 * weights[i00 + 1u] + w10 * weights[i10 + 1u] + w01 * weights[i01 + 1u] + w11 * weights[i11 + 1u];
    return make_float2(o0, o1);
}

__device__ __forceinline__ float2 bwd_lut_grid(
    const float* __restrict__ weights,
    float* __restrict__ grads,
    uint32_t w_base,
    uint32_t r,
    float su,
    float sv,
    float dsu,
    float dsv,
    float2 go,
    float input_scale
) {
    float rf = (float)(r - 1u);
    float px = clampf(su * rf, 0.0f, rf - 1e-5f);
    float py = clampf(sv * rf, 0.0f, rf - 1e-5f);
    uint32_t ix = (uint32_t)px;
    uint32_t iy = (uint32_t)py;
    float fx = px - (float)ix;
    float fy = py - (float)iy;
    float sx = fx * fx * (3.0f - 2.0f * fx);
    float sy = fy * fy * (3.0f - 2.0f * fy);
    float dsx = 6.0f * fx * (1.0f - fx);
    float dsy = 6.0f * fy * (1.0f - fy);
    float w00 = (1.0f - sx) * (1.0f - sy);
    float w10 = sx * (1.0f - sy);
    float w01 = (1.0f - sx) * sy;
    float w11 = sx * sy;
    uint32_t i00 = w_base + (iy * r + ix) * 2u;
    uint32_t i10 = w_base + (iy * r + ix + 1u) * 2u;
    uint32_t i01 = w_base + ((iy + 1u) * r + ix) * 2u;
    uint32_t i11 = w_base + ((iy + 1u) * r + ix + 1u) * 2u;

    float v00_0 = weights[i00], v00_1 = weights[i00 + 1u];
    float v10_0 = weights[i10], v10_1 = weights[i10 + 1u];
    float v01_0 = weights[i01], v01_1 = weights[i01 + 1u];
    float v11_0 = weights[i11], v11_1 = weights[i11 + 1u];

    float do0_dfx = ((v10_0 - v00_0) * (1.0f - sy) + (v11_0 - v01_0) * sy) * dsx;
    float do1_dfx = ((v10_1 - v00_1) * (1.0f - sy) + (v11_1 - v01_1) * sy) * dsx;
    float do0_dfy = ((v01_0 - v00_0) * (1.0f - sx) + (v11_0 - v10_0) * sx) * dsy;
    float do1_dfy = ((v01_1 - v00_1) * (1.0f - sx) + (v11_1 - v10_1) * sx) * dsy;

    float g_z0 = clampf((go.x * do0_dfx + go.y * do1_dfx) * rf * dsu * input_scale, -2.0f, 2.0f);
    float g_z1 = clampf((go.x * do0_dfy + go.y * do1_dfy) * rf * dsv * input_scale, -2.0f, 2.0f);

    atomic_add_nz(grads, i00, w00 * go.x);
    atomic_add_nz(grads, i00 + 1u, w00 * go.y);
    atomic_add_nz(grads, i10, w10 * go.x);
    atomic_add_nz(grads, i10 + 1u, w10 * go.y);
    atomic_add_nz(grads, i01, w01 * go.x);
    atomic_add_nz(grads, i01 + 1u, w01 * go.y);
    atomic_add_nz(grads, i11, w11 * go.x);
    atomic_add_nz(grads, i11 + 1u, w11 * go.y);

    return make_float2(g_z0, g_z1);
}

// ============================================================================
// KERNEL 1: `train_chunk_kernel` — 1 Block per Stream (`b = blockIdx.x`, 128 threads)
// ============================================================================

__global__ void __launch_bounds__(128, 4) train_chunk_kernel(
    CudaParams P,
    const float* __restrict__ weights,
    float* __restrict__ grads,
    const uint32_t* __restrict__ meta_u32,
    const uint32_t* __restrict__ tokens,
    float* __restrict__ states
) {
    const uint32_t b = blockIdx.x;
    if (b >= P.batch_size) return;
    const int tid = (int)threadIdx.x;

    // Shared memory: strictly ~13.5 KB -> allows 6+ resident blocks/SM on RTX 4090 (100 KB SRAM/SM)!
    __shared__ float sh_x[1024];
    __shared__ float sh_t1[1024];
    __shared__ float sh_t2[1024];
    __shared__ float sh_red[128];
    __shared__ uint32_t sh_flag;
    __shared__ uint32_t sh_active[16];
    __shared__ float sh_dbeta[32];
    __shared__ float sh_dtau[32];
    __shared__ float sh_dbias[32];
    __shared__ uint32_t sh_q_idx[128];
    __shared__ float sh_q_val[128];
    __shared__ uint32_t sh_k_idx[128];
    __shared__ float sh_k_val[128];
    __shared__ float sh_q_inv[32];
    __shared__ uint32_t sh_q_mask[32];
    __shared__ float sh_k_inv[32];
    __shared__ uint32_t sh_k_mask[32];

    const uint32_t d = P.dim;
    const uint32_t split = d >> 1u;
    const uint32_t n_heads = P.n_heads;
    const uint32_t n_groups = d >> 1u;
    const float rs = P.res_scale;
    const uint32_t c_len = P.c_len;
    float* __restrict__ st = states + (size_t)b * (size_t)P.stream_stride;
    const uint32_t tok_base = b * P.seq_len;
    const uint32_t pt_stride = layer_per_t_stride(d, n_heads);
    const uint32_t mat_len = n_heads * 1024u;
    const bool use_glu = (P.flags & 1u) != 0u;

    if (P.reset_state != 0u) {
        for (uint32_t l = 0u; l < P.n_layers; l++) {
            uint32_t lb = l * P.layer_state_stride;
            uint32_t clear_len = 3u * d + mat_len;
            for (uint32_t i = (uint32_t)tid; i < clear_len; i += (uint32_t)WG_SIZE) {
                st[lb + i] = 0.0f;
            }
            if (layer_uses_l1(P, l)) {
                uint32_t wb = lb + P.off_layer_win_base;
                if (tid == 0) st[wb] = __uint_as_float(0u);
                for (uint32_t s = (uint32_t)tid; s < P.l1_window; s += (uint32_t)WG_SIZE) {
                    st[wb + 1u + s] = __uint_as_float(0xFFFFFFFFu);
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) sh_flag = 0u;
    if (tid < BPTT_CHUNK) sh_active[tid] = 0u;
    __syncthreads();

    const uint32_t chunk_grad_base = P.off_stream_chunk_base;
    const uint32_t dn_delay1_base = chunk_grad_base + BPTT_CHUNK * d;
    const uint32_t dn_delay2_base = dn_delay1_base + d;
    const uint32_t dh_carry_base = dn_delay2_base + d;

    // ========================================================================
    // PHASE 1: FORWARD (`t = 0 .. c_len`) + SEMANTIC TREE SOFTMAX BACKWARD
    // ========================================================================
    float g_out0_w[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float g_out0_b = 0.0f;

    for (uint32_t t = 0u; t < c_len; t++) {
        uint32_t idx = P.chunk_pos + t;
        uint32_t cur = tokens[tok_base + idx];
        uint32_t nxt = tokens[tok_base + idx + 1u];
        uint32_t t_m1 = (idx >= 1u) ? tokens[tok_base + idx - 1u] : cur;
        uint32_t t_m2 = (idx >= 2u) ? tokens[tok_base + idx - 2u] : t_m1;

        uint32_t e0 = P.off_in_emb + cur * d;
        uint32_t e1 = P.off_in_emb + t_m1 * d;
        uint32_t e2 = P.off_in_emb + t_m2 * d;
        for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
            sh_x[i] = weights[e0 + i]
                + 0.45f * meta_f32(meta_u32, P.off_s_m1 + i) * weights[e1 + i]
                + 0.22f * meta_f32(meta_u32, P.off_s_m2 + i) * weights[e2 + i];
        }
        fwht_inplace(sh_x, tid, d);

        for (uint32_t l = 0u; l < P.n_layers; l++) {
            uint32_t lb = l * P.layer_state_stride;
            uint32_t h_off = lb;
            uint32_t nm1_off = lb + d;
            uint32_t nm2_off = lb + 2u * d;
            uint32_t mats_off = lb + 3u * d;
            uint32_t tc_off = lb + 3u * d + 2u * mat_len + t * pt_stride;

            uint32_t lw = P.off_layers_base + l * P.layer_stride_w;
            uint32_t ls = P.off_layer_signs_base + l * P.layer_signs_stride;
            uint32_t s_rec_off = ls;
            uint32_t s_bi_off = ls + 2u * d;
            uint32_t s_o_off = ls + 4u * d;
            uint32_t s_cin_off = ls + 5u * d;
            uint32_t s_cout_off = ls + 6u * d;
            uint32_t gamma_off = ls + 7u * d;

            // ---- Sub-block 1: Pre-RMSNorm Time-Mix ----
            float inv_rms_t = rms_norm_x_to_t1(tid, d, sh_x, sh_t1, sh_red);
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                st[tc_off + i] = sh_t1[i];
                sh_t2[i] = st[h_off + i] * meta_f32(meta_u32, s_rec_off + i);
            }
            if (tid == 0) st[tc_off + 7u * d] = inv_rms_t;

            // 1A. Selective Mamba WHT-SSM
            fwht_inplace(sh_t2, tid, d);
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                float ni = sh_t1[i];
                float ri = sh_t2[i];
                float ga = weights[lw + i];
                float gb = weights[lw + d + i];
                float gi = sigmoid_f(ga * ni + gb);
                float hi = (1.0f - gi) * ri + gi * ni;
                st[h_off + i] = hi;
                st[tc_off + d + i] = ri;
                st[tc_off + 2u * d + i] = gi;
                st[tc_off + 3u * d + i] = hi;
            }
            __syncthreads();

            // 1B. 2D WHT-DeltaNet (v5 learnable w_q, w_k, w_v)
            uint32_t l_wq_base = lw + 5u * d + 3u * n_heads;
            uint32_t l_wk_base = l_wq_base + d;
            uint32_t l_wv_base = l_wk_base + d;
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                float n0 = st[tc_off + i];
                float n1 = st[nm1_off + i];
                float n2 = st[nm2_off + i];
                float wq = weights[l_wq_base + i];
                float wk = weights[l_wk_base + i];
                if (i < split) {
                    sh_t1[i] = n0 * wq;
                    sh_t2[i] = n1 * wk;
                } else {
                    float sb = meta_f32(meta_u32, s_bi_off + i);
                    sh_t1[i] = (n0 + 0.5f * sb * n1) * wq;
                    sh_t2[i] = (n1 + 0.5f * sb * n2) * wk;
                }
            }
            fwht_split_inplace(sh_t1, tid, d);
            fwht_split_inplace(sh_t2, tid, d);

            // Top-4 per head
            if ((uint32_t)tid < n_heads) {
                uint32_t h = (uint32_t)tid;
                uint32_t v_off = h * HD;
                uint32_t qi[4] = {0, 0, 0, 0};
                float qv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                for (uint32_t r = 0u; r < HD; r++) {
                    float val = sh_t1[v_off + r];
                    if (val > qv[3]) {
                        int pos = 3;
                        while (pos > 0 && val > qv[pos - 1]) {
                            qv[pos] = qv[pos - 1];
                            qi[pos] = qi[pos - 1];
                            pos--;
                        }
                        qv[pos] = val;
                        qi[pos] = r;
                    }
                }
                float q_ssq = 0.0f;
                uint32_t q_mask = 0u;
                #pragma unroll
                for (int j = 0; j < TOP_K; j++) {
                    if (qv[j] > 0.05f) q_mask |= (1u << j); else qv[j] = 0.05f;
                    q_ssq += qv[j] * qv[j];
                }
                float q_inv = rsqrtf(q_ssq);
                sh_q_inv[h] = q_inv;
                sh_q_mask[h] = q_mask;
                #pragma unroll
                for (int j = 0; j < TOP_K; j++) {
                    qv[j] *= q_inv;
                    sh_q_idx[h * 4u + j] = qi[j];
                    sh_q_val[h * 4u + j] = qv[j];
                }

                uint32_t ki[4] = {0, 0, 0, 0};
                float kv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                for (uint32_t r = 0u; r < HD; r++) {
                    float val = sh_t2[v_off + r];
                    if (val > kv[3]) {
                        int pos = 3;
                        while (pos > 0 && val > kv[pos - 1]) {
                            kv[pos] = kv[pos - 1];
                            ki[pos] = ki[pos - 1];
                            pos--;
                        }
                        kv[pos] = val;
                        ki[pos] = r;
                    }
                }
                float k_ssq = 0.0f;
                uint32_t k_mask = 0u;
                #pragma unroll
                for (int j = 0; j < TOP_K; j++) {
                    if (kv[j] > 0.05f) k_mask |= (1u << j); else kv[j] = 0.05f;
                    k_ssq += kv[j] * kv[j];
                }
                float k_inv = rsqrtf(k_ssq);
                sh_k_inv[h] = k_inv;
                sh_k_mask[h] = k_mask;
                #pragma unroll
                for (int j = 0; j < TOP_K; j++) {
                    kv[j] *= k_inv;
                    sh_k_idx[h * 4u + j] = ki[j];
                    sh_k_val[h * 4u + j] = kv[j];
                }

                uint32_t m_base = tc_off + 7u * d + 2u;
                #pragma unroll
                for (int j = 0; j < TOP_K; j++) {
                    st[m_base + h * 4u + j] = __uint_as_float(qi[j]);
                    st[m_base + 4u * n_heads + h * 4u + j] = qv[j];
                    st[m_base + 10u * n_heads + h * 4u + j] = __uint_as_float(ki[j]);
                    st[m_base + 14u * n_heads + h * 4u + j] = kv[j];
                }
                st[m_base + 8u * n_heads + h] = q_inv;
                st[m_base + 9u * n_heads + h] = __uint_as_float(q_mask);
                st[m_base + 18u * n_heads + h] = k_inv;
                st[m_base + 19u * n_heads + h] = __uint_as_float(k_mask);
            }
            __syncthreads();

            const bool has_l1 = layer_uses_l1(P, l);
            if (has_l1) {
                uint32_t win_w = P.l1_window;
                uint32_t half_d = d >> 1u;
                uint32_t wb = lb + P.off_layer_win_base;
                uint32_t abs_pos = __float_as_uint(st[wb]);
                uint32_t slot = abs_pos % win_w;
                uint32_t wk_base = wb + 1u + win_w;
                uint32_t wkinv_base = wk_base + win_w * d;
                uint32_t wc_base = wkinv_base + win_w * n_heads + t * win_per_t_stride(d, n_heads, win_w);
                if (tid == 0) {
                    st[wb + 1u + slot] = __uint_as_float(abs_pos);
                    st[wc_base] = __uint_as_float(abs_pos);
                    st[wc_base + 1u] = __uint_as_float(min(abs_pos + 1u, win_w));
                }
                if ((uint32_t)tid < n_heads) {
                    uint32_t h = (uint32_t)tid;
                    uint32_t v_off = h * HD;
                    uint32_t p_off = h * 16u;
                    float ql1 = L1_EPS, kl1 = L1_EPS;
                    for (uint32_t r = 0u; r < HD; r++) {
                        ql1 += fabsf(sh_t1[v_off + r]);
                        kl1 += fabsf(sh_t2[v_off + r]);
                    }
                    float q_inv = 1.0f / ql1;
                    float k_inv = 1.0f / kl1;
                    st[wkinv_base + slot * n_heads + h] = k_inv;
                    st[wc_base + 2u + 2u * d + h] = q_inv;
                    #pragma unroll
                    for (uint32_t p = 0u; p < 16u; p++) {
                        uint32_t r0 = v_off + p * 2u;
                        st[wc_base + 2u + d + r0] = sh_t1[r0] * q_inv;
                        st[wc_base + 2u + d + r0 + 1u] = sh_t1[r0 + 1u] * q_inv;
                        uint32_t pk = pack_f16x2(sh_t2[r0] * k_inv, sh_t2[r0 + 1u] * k_inv);
                        st[wk_base + slot * half_d + p_off + p] = __uint_as_float(pk);
                    }
                }
                __syncthreads();
            }

            // Step 2: v_t
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                sh_t1[i] = st[tc_off + i] * weights[l_wv_base + i];
            }
            fwht_split_inplace(sh_t1, tid, d);

            if (has_l1) {
                uint32_t win_w = P.l1_window;
                uint32_t half_d = d >> 1u;
                uint32_t wb = lb + P.off_layer_win_base;
                uint32_t abs_pos = __float_as_uint(st[wb]);
                uint32_t slot = abs_pos % win_w;
                uint32_t wv_base = wb + 1u + win_w + win_w * half_d;
                for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
                    uint32_t pv = pack_f16x2(sh_t1[2u * p], sh_t1[2u * p + 1u]);
                    st[wv_base + slot * half_d + p] = __uint_as_float(pv);
                }
                __syncthreads();
            }

            // Step 3: Parallel Delta-Rule Write + Read
            uint32_t diff_base = tc_off + 7u * d + 2u + 24u * n_heads;
            uint32_t qcols_base = diff_base + d;
            uint32_t kcols_base = qcols_base + 4u * d;
            uint32_t sat_base = tc_off + 7u * d + 2u + 20u * n_heads;

            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                uint32_t h = i >> 5u;
                uint32_t r = i & 31u;
                uint32_t s_off = mats_off + h * 1024u;
                float gamma = meta_f32(meta_u32, gamma_off + h);
                float beta = sigmoid_f(weights[lw + 4u * d + h]);

                float v_hat = 0.0f;
                #pragma unroll
                for (int j = 0; j < TOP_K; j++) {
                    uint32_t c_idx = sh_k_idx[h * 4u + j];
                    float col_val = st[s_off + c_idx * HD + r];
                    st[kcols_base + (h * 4u + j) * HD + r] = col_val;
                    v_hat += col_val * sh_k_val[h * 4u + j];
                }
                float diff_r = sh_t1[i] - v_hat;
                st[diff_base + i] = diff_r;

                #pragma unroll
                for (int j = 0; j < TOP_K; j++) {
                    uint32_t c_idx = sh_k_idx[h * 4u + j];
                    uint32_t cell = s_off + c_idx * HD + r;
                    float raw = gamma * st[cell] + beta * diff_r * sh_k_val[h * 4u + j];
                    st[cell] = clampf(raw, -3.0f, 3.0f);
                }

                float o_r = 0.0f;
                #pragma unroll
                for (int j = 0; j < TOP_K; j++) {
                    uint32_t c_idx = sh_q_idx[h * 4u + j];
                    float col_val = st[s_off + c_idx * HD + r];
                    st[qcols_base + (h * 4u + j) * HD + r] = col_val;
                    o_r += col_val * sh_q_val[h * 4u + j];
                }
                sh_t2[i] = o_r;
            }
            __syncthreads();

            for (uint32_t hj = (uint32_t)tid; hj < n_heads * 4u; hj += (uint32_t)WG_SIZE) {
                uint32_t h = hj >> 2u;
                uint32_t c_idx = sh_k_idx[hj];
                uint32_t s_off = mats_off + h * 1024u + c_idx * HD;
                uint32_t sm = 0u;
                for (uint32_t r = 0u; r < HD; r++) {
                    float vc = st[s_off + r];
                    if (vc > -2.99999f && vc < 2.99999f) sm |= (1u << r);
                }
                st[sat_base + hj] = __uint_as_float(sm);
            }
            fwht_split_inplace(sh_t2, tid, d);

            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                float oi = sh_t2[i] * meta_f32(meta_u32, s_o_off + i);
                st[tc_off + 4u * d + i] = oi;
                float hi = st[h_off + i];
                sh_x[i] += rs * (weights[lw + 2u * d + i] * hi + weights[lw + 3u * d + i] * oi);
                st[nm2_off + i] = st[nm1_off + i];
                st[nm1_off + i] = st[tc_off + i];
            }
            __syncthreads();

            // 1C. Upgraded 4-Tech L1 Sliding-Window Attention
            if (has_l1) {
                uint32_t win_w = P.l1_window;
                uint32_t half_d = d >> 1u;
                uint32_t wb = lb + P.off_layer_win_base;
                uint32_t abs_pos = __float_as_uint(st[wb]);
                uint32_t cur_len = min(abs_pos + 1u, win_w);
                uint32_t wk_base = wb + 1u + win_w;
                uint32_t wv_base = wk_base + win_w * half_d;
                uint32_t wkinv_base = wv_base + win_w * half_d;
                uint32_t wc_base = wkinv_base + win_w * n_heads + t * win_per_t_stride(d, n_heads, win_w);
                uint32_t l_tau_base = lw + 4u * d + n_heads;
                uint32_t l_bias_base = l_tau_base + n_heads;
                uint32_t l_ascale_base = l_bias_base + n_heads;

                for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                    sh_t1[i] = st[wc_base + 2u + d + i];
                }
                __syncthreads();

                uint32_t tp_head = (uint32_t)WG_SIZE / n_heads;
                uint32_t h = (uint32_t)tid / tp_head;
                uint32_t lane = (uint32_t)tid % tp_head;
                uint32_t v_off = h * HD;
                uint32_t p_off = h * 16u;
                float tau = exp2f(weights[l_tau_base + h]);
                float sink_bias = weights[l_bias_base + h];
                uint32_t alpha_off = wc_base + 2u + 2u * d + 2u * n_heads + h * win_w;
                uint32_t met_off = alpha_off + n_heads * win_w;

                for (uint32_t age = lane; age < cur_len; age += tp_head) {
                    uint32_t s_idx = (abs_pos - age) % win_w;
                    uint32_t k_off = wk_base + s_idx * half_d + p_off;
                    float pwl = 0.0f;
                    #pragma unroll
                    for (uint32_t p = 0u; p < 16u; p++) {
                        float2 kv = unpack_f16x2(__float_as_uint(st[k_off + p]));
                        pwl += pwl_l1_val(fabsf(sh_t1[v_off + 2u * p] - kv.x)).x
                             + pwl_l1_val(fabsf(sh_t1[v_off + 2u * p + 1u] - kv.y)).x;
                    }
                    float met = -pwl;
                    st[met_off + age] = met;
                    st[alpha_off + age] = tau * met;
                }
                __syncthreads();

                if (lane == 0u) {
                    float sc_buf[128];
                    float max_s = sink_bias;
                    for (uint32_t age = 0u; age < cur_len; age++) {
                        float sc = st[alpha_off + age];
                        sc_buf[age] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    float denom = __expf(sink_bias - max_s);
                    for (uint32_t age = 0u; age < cur_len; age++) {
                        float e = __expf(sc_buf[age] - max_s);
                        sc_buf[age] = e;
                        denom += e;
                    }
                    float inv_den = 1.0f / denom;
                    st[wc_base + 2u + 2u * d + n_heads + h] = __expf(sink_bias - max_s) * inv_den;
                    for (uint32_t age = 0u; age < cur_len; age++) {
                        st[alpha_off + age] = sc_buf[age] * inv_den;
                    }
                }
                __syncthreads();

                float2 acc[4] = {
                    make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f),
                    make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)
                };
                for (uint32_t age = 0u; age < cur_len; age++) {
                    float a = st[alpha_off + age];
                    if (a < 1e-7f) continue;
                    uint32_t s_idx = (abs_pos - age) % win_w;
                    uint32_t v_row = wv_base + s_idx * half_d + p_off;
                    int pi = 0;
                    for (uint32_t p = lane; p < 16u; p += tp_head) {
                        float2 vv = unpack_f16x2(__float_as_uint(st[v_row + p]));
                        acc[pi].x += a * vv.x;
                        acc[pi].y += a * vv.y;
                        pi++;
                    }
                }
                int pi_w = 0;
                for (uint32_t p = lane; p < 16u; p += tp_head) {
                    sh_t2[v_off + 2u * p] = acc[pi_w].x;
                    sh_t2[v_off + 2u * p + 1u] = acc[pi_w].y;
                    pi_w++;
                }
                __syncthreads();
                if (tid == 0) st[wb] = __uint_as_float(abs_pos + 1u);
                fwht_split_inplace(sh_t2, tid, d);
                for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                    float ow = sh_t2[i] * meta_f32(meta_u32, s_o_off + i);
                    st[wc_base + 2u + i] = ow;
                    sh_x[i] += rs * weights[l_ascale_base + i] * ow;
                }
                __syncthreads();
            }

            // ---- Sub-block 2: Pre-RMSNorm Channel-Mix (`WHT` + `Smooth3ResLut` + `Butterfly-SwiGLU` + `WHT`) ----
            float inv_rms_c = rms_norm_x_to_t1(tid, d, sh_x, sh_t1, sh_red);
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                st[tc_off + 5u * d + i] = sh_t1[i];
                sh_t2[i] = sh_t1[i] * meta_f32(meta_u32, s_cin_off + i);
            }
            if (tid == 0) st[tc_off + 7u * d + 1u] = inv_rms_c;
            fwht_inplace(sh_t2, tid, d);

            uint32_t l_ggate_base = lw + 8u * d + 3u * n_heads;
            uint32_t l_gval_base = l_ggate_base + d;
            uint32_t l_gout_base = l_gval_base + d;
            uint32_t c_base = lw + 11u * d + 3u * n_heads;
            uint32_t m_base = c_base + n_groups * 16u * 2u;
            uint32_t u_base = m_base + n_groups * 256u * 2u;

            for (uint32_t g = (uint32_t)tid; g < n_groups; g += (uint32_t)WG_SIZE) {
                float z0 = sh_t2[2u * g];
                float z1 = sh_t2[2u * g + 1u];
                st[tc_off + 6u * d + 2u * g] = z0;
                st[tc_off + 6u * d + 2u * g + 1u] = z1;
                float su = squash_val(z0).x;
                float sv = squash_val(z1).x;
                float2 vc = eval_lut_grid(weights, c_base + g * 32u, R_COARSE, su, sv);
                float2 vm = eval_lut_grid(weights, m_base + g * 512u, R_MED, su, sv);
                float2 vu = eval_lut_grid(weights, u_base + g * 8192u, R_ULTRA, su, sv);
                sh_t1[2u * g] = vc.x + vm.x + vu.x;
                sh_t1[2u * g + 1u] = vc.y + vm.y + vu.y;
            }
            if (use_glu) {
                __syncthreads();
                uint32_t log2_d = (uint32_t)__ffs((int)d) - 1u;
                uint32_t stride_mask = 1u << (l % log2_d);
                for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                    float zi = sh_t2[i];
                    float zj = sh_t2[i ^ stride_mask];
                    float sg = silu_val_deriv(weights[l_ggate_base + i] * zi).x;
                    float vv = weights[l_gval_base + i] * zj;
                    sh_t1[i] += weights[l_gout_base + i] * sg * vv;
                }
            }
            fwht_inplace(sh_t1, tid, d);
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                sh_x[i] += rs * meta_f32(meta_u32, s_cout_off + i) * sh_t1[i];
            }
            __syncthreads();
        }

        // ---- Final RMSNorm + Semantic Tree Softmax Forward & Backward ----
        float final_inv_rms = rms_norm_x_inplace(tid, d, sh_x, sh_red);
        uint32_t p_off = meta_u32[P.off_path_offsets + nxt];
        uint32_t p_len = meta_u32[P.off_path_lens + nxt];
        float inv_sd = rsqrtf((float)d);

        float lp_acc = 0.0f;
        for (uint32_t j = 0u; j < p_len; j++) {
            uint32_t packed = meta_u32[P.off_path_entries + p_off + j];
            uint32_t nid = packed >> 1u;
            uint32_t bit = packed & 1u;
            uint32_t w_off = P.off_out_w + nid * d;
            float dot = 0.0f;
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                dot += sh_x[i] * weights[w_off + i];
            }
            float tot_dot = wg_reduce_sum(tid, dot, sh_red);
            if (tid == 0) {
                float p1 = sigmoid_f(tot_dot * inv_sd + weights[P.off_out_b + nid]);
                sh_t1[j] = p1;
                float pb = (bit == 1u) ? p1 : (1.0f - p1);
                lp_acc += logf(fmaxf(pb, 1e-7f));
            }
            __syncthreads();
        }
        if (tid == 0) {
            if (__expf(lp_acc) < P.skip_thr) {
                sh_active[t] = 1u;
                sh_flag = 1u;
            }
        }
        __syncthreads();

        if (sh_active[t] != 0u) {
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                sh_t2[i] = 0.0f;
            }
            __syncthreads();
            for (uint32_t j = 0u; j < p_len; j++) {
                uint32_t packed = meta_u32[P.off_path_entries + p_off + j];
                uint32_t nid = packed >> 1u;
                uint32_t bit = packed & 1u;
                float g_node = sh_t1[j] - (float)bit;
                float gs = g_node * inv_sd;
                if (nid == 0u) {
                    if (tid == 0) g_out0_b += g_node;
                    uint32_t w_off = P.off_out_w;
                    for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                        sh_t2[i] += gs * weights[w_off + i];
                        g_out0_w[i >> 7u] += gs * sh_x[i];
                    }
                } else {
                    if (tid == 0) atomic_add_nz(grads, P.off_out_b + nid, g_node);
                    uint32_t w_off = P.off_out_w + nid * d;
                    for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                        sh_t2[i] += gs * weights[w_off + i];
                        atomic_add_nz(grads, w_off + i, gs * sh_x[i]);
                    }
                }
                __syncthreads();
            }
            float dot_f = 0.0f;
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                dot_f += sh_t2[i] * sh_x[i];
            }
            float coeff_f = wg_reduce_sum(tid, dot_f, sh_red) / (float)d;
            uint32_t cg_off = chunk_grad_base + t * d;
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                st[cg_off + i] = (sh_t2[i] - sh_x[i] * coeff_f) * final_inv_rms;
            }
            __syncthreads();
        } else {
            uint32_t cg_off = chunk_grad_base + t * d;
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                st[cg_off + i] = 0.0f;
            }
            __syncthreads();
        }
    }

    // ========================================================================
    // PHASE 2: EXACT MULTI-LAYER CHUNK BPTT BACKWARD (`l = L-1 down to 0`)
    // ========================================================================
    if (sh_flag == 0u) return;

    if (tid == 0) atomic_add_nz(grads, P.off_out_b, g_out0_b);
    for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
        atomic_add_nz(grads, P.off_out_w + i, g_out0_w[i >> 7u]);
    }

    for (uint32_t l_rev = 0u; l_rev < P.n_layers; l_rev++) {
        uint32_t l = P.n_layers - 1u - l_rev;
        uint32_t lb = l * P.layer_state_stride;
        uint32_t dmats_off = lb + 3u * d + mat_len;
        uint32_t lw = P.off_layers_base + l * P.layer_stride_w;
        uint32_t ls = P.off_layer_signs_base + l * P.layer_signs_stride;
        uint32_t s_rec_off = ls;
        uint32_t s_bi_off = ls + 2u * d;
        uint32_t s_o_off = ls + 4u * d;
        uint32_t s_cin_off = ls + 5u * d;
        uint32_t s_cout_off = ls + 6u * d;
        uint32_t gamma_off = ls + 7u * d;

        uint32_t l_wq_base = lw + 5u * d + 3u * n_heads;
        uint32_t l_wk_base = l_wq_base + d;
        uint32_t l_wv_base = l_wk_base + d;
        uint32_t l_ggate_base = lw + 8u * d + 3u * n_heads;
        uint32_t l_gval_base = l_ggate_base + d;
        uint32_t l_gout_base = l_gval_base + d;
        uint32_t c_base = lw + 11u * d + 3u * n_heads;
        uint32_t m_base = c_base + n_groups * 16u * 2u;
        uint32_t u_base = m_base + n_groups * 256u * 2u;

        if (tid == 0) {
            uint32_t lt = 0u;
            for (uint32_t tt = 0u; tt < c_len; tt++) {
                if (sh_active[tt] != 0u) lt = tt;
            }
            sh_flag = lt;
        }
        __syncthreads();
        uint32_t last_t = sh_flag;

        // 2.1. Channel-Mix Backward
        float g_gg[8] = {0,0,0,0,0,0,0,0};
        float g_gv[8] = {0,0,0,0,0,0,0,0};
        float g_go[8] = {0,0,0,0,0,0,0,0};
        uint32_t log2_d = (uint32_t)__ffs((int)d) - 1u;
        uint32_t stride_mask = 1u << (l % log2_d);

        for (uint32_t t = 0u; t <= last_t; t++) {
            if (sh_active[t] == 0u) continue;
            uint32_t cg_off = chunk_grad_base + t * d;
            uint32_t tc_off = lb + 3u * d + 2u * mat_len + t * pt_stride;
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                sh_t1[i] = st[cg_off + i] * rs * meta_f32(meta_u32, s_cout_off + i);
            }
            fwht_inplace(sh_t1, tid, d);
            for (uint32_t g = (uint32_t)tid; g < n_groups; g += (uint32_t)WG_SIZE) {
                float z0 = st[tc_off + 6u * d + 2u * g];
                float z1 = st[tc_off + 6u * d + 2u * g + 1u];
                float2 sq0 = squash_val(z0);
                float2 sq1 = squash_val(z1);
                float2 go = make_float2(sh_t1[2u * g], sh_t1[2u * g + 1u]);
                float2 dc = bwd_lut_grid(weights, grads, c_base + g * 32u, R_COARSE, sq0.x, sq1.x, sq0.y, sq1.y, go, 1.0f);
                float2 dm = bwd_lut_grid(weights, grads, m_base + g * 512u, R_MED, sq0.x, sq1.x, sq0.y, sq1.y, go, 1.0f);
                float2 du = bwd_lut_grid(weights, grads, u_base + g * 8192u, R_ULTRA, sq0.x, sq1.x, sq0.y, sq1.y, go, 0.08f);
                sh_t2[2u * g] = dc.x + dm.x + du.x;
                sh_t2[2u * g + 1u] = dc.y + dm.y + du.y;
            }
            if (use_glu) {
                __syncthreads();
                for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                    uint32_t j = i ^ stride_mask;
                    float zi = st[tc_off + 6u * d + i];
                    float zj = st[tc_off + 6u * d + j];
                    float gi = sh_t1[i];
                    float dg = weights[l_ggate_base + i];
                    float dv = weights[l_gval_base + i];
                    float dout = weights[l_gout_base + i];
                    float2 sv = silu_val_deriv(dg * zi);
                    float vv = dv * zj;
                    sh_t2[i] += gi * dout * vv * sv.y * dg;
                    float sgj = silu_val_deriv(weights[l_ggate_base + j] * zj).x;
                    sh_t2[i] += sh_t1[j] * weights[l_gout_base + j] * sgj * weights[l_gval_base + j];
                    uint32_t k_idx = i >> 7u;
                    g_go[k_idx] += gi * sv.x * vv;
                    g_gg[k_idx] += gi * dout * vv * sv.y * zi;
                    g_gv[k_idx] += gi * dout * sv.x * zj;
                }
            }
            fwht_inplace(sh_t2, tid, d);
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                sh_t2[i] *= meta_f32(meta_u32, s_cin_off + i);
            }
            __syncthreads();
            float inv_rms_c = st[tc_off + 7u * d + 1u];
            rms_norm_bwd_t2(tid, d, &st[tc_off + 5u * d], inv_rms_c, sh_t2, sh_red);
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                st[cg_off + i] += sh_t2[i];
            }
            __syncthreads();
        }
        if (use_glu) {
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                uint32_t k_idx = i >> 7u;
                atomic_add_nz(grads, l_gout_base + i, g_go[k_idx]);
                atomic_add_nz(grads, l_ggate_base + i, g_gg[k_idx]);
                atomic_add_nz(grads, l_gval_base + i, g_gv[k_idx]);
            }
        }

        // Coalesce all 8 per-layer Time-Mix shared vectors
        float g_ga[8]  = {0,0,0,0,0,0,0,0};
        float g_gb[8]  = {0,0,0,0,0,0,0,0};
        float g_ssc[8] = {0,0,0,0,0,0,0,0};
        float g_dsc[8] = {0,0,0,0,0,0,0,0};
        float g_asc[8] = {0,0,0,0,0,0,0,0};
        float g_wq[8]  = {0,0,0,0,0,0,0,0};
        float g_wk[8]  = {0,0,0,0,0,0,0,0};
        float g_wv[8]  = {0,0,0,0,0,0,0,0};

        // 2.15. Optional L1 Sliding-Window Attention Exact Backward
        const uint32_t dn_win_base = P.off_stream_win_scratch;
        const uint32_t dk_win_base = dn_win_base + BPTT_CHUNK * d;
        const uint32_t dv_win_base = dk_win_base + BPTT_CHUNK * d;
        const bool has_l1 = layer_uses_l1(P, l);
        if (has_l1) {
            uint32_t win_w = P.l1_window;
            uint32_t half_d = d >> 1u;
            uint32_t wb = lb + P.off_layer_win_base;
            uint32_t wk_base = wb + 1u + win_w;
            uint32_t wv_base = wk_base + win_w * half_d;
            uint32_t wkinv_base = wv_base + win_w * half_d;
            uint32_t wc0_base = wkinv_base + win_w * n_heads;
            uint32_t w_stride = win_per_t_stride(d, n_heads, win_w);
            uint32_t chunk_start_abs = __float_as_uint(st[wc0_base]);
            uint32_t l_tau_base = lw + 4u * d + n_heads;
            uint32_t l_bias_base = l_tau_base + n_heads;
            uint32_t l_ascale_base = l_bias_base + n_heads;
            const float ln2 = 0.69314718f;

            uint32_t clear_w = (last_t + 1u) * d;
            for (uint32_t i = (uint32_t)tid; i < clear_w; i += (uint32_t)WG_SIZE) {
                st[dn_win_base + i] = 0.0f;
                st[dk_win_base + i] = 0.0f;
                st[dv_win_base + i] = 0.0f;
            }
            if ((uint32_t)tid < n_heads) {
                sh_dtau[tid] = 0.0f;
                sh_dbias[tid] = 0.0f;
            }
            __syncthreads();

            for (uint32_t t = 0u; t <= last_t; t++) {
                if (sh_active[t] == 0u) continue;
                uint32_t cg_off = chunk_grad_base + t * d;
                uint32_t wc_base = wc0_base + t * w_stride;
                for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                    float gi_rs = st[cg_off + i] * rs;
                    float ow = st[wc_base + 2u + i];
                    g_asc[i >> 7u] += gi_rs * ow;
                    sh_t1[i] = gi_rs * weights[l_ascale_base + i] * meta_f32(meta_u32, s_o_off + i);
                    sh_t2[i] = st[wc_base + 2u + d + i]; // cached q_t
                }
                fwht_split_inplace(sh_t1, tid, d);
                uint32_t abs_t = __float_as_uint(st[wc_base]);
                uint32_t cur_len = __float_as_uint(st[wc_base + 1u]);
                uint32_t max_local_age = min(cur_len, t + 1u);

                uint32_t tp_head = (uint32_t)WG_SIZE / n_heads;
                uint32_t h = (uint32_t)tid / tp_head;
                uint32_t lane = (uint32_t)tid % tp_head;
                uint32_t v_off = h * HD;
                uint32_t p_off = h * 16u;
                float q_inv = st[wc_base + 2u + 2u * d + h];
                float alpha_sink = st[wc_base + 2u + 2u * d + n_heads + h];
                uint32_t alpha_off = wc_base + 2u + 2u * d + 2u * n_heads + h * win_w;
                uint32_t met_off = alpha_off + n_heads * win_w;
                float tau = exp2f(weights[l_tau_base + h]);

                // Step 1A: Exact 8-16x shorter dv_win
                for (uint32_t age = 0u; age < max_local_age; age++) {
                    float a = st[alpha_off + age];
                    if (a < 1e-7f) continue;
                    uint32_t key_abs = abs_t - age;
                    uint32_t s_idx = key_abs % win_w;
                    if (__float_as_uint(st[wb + 1u + s_idx]) == key_abs) {
                        uint32_t kt = key_abs - chunk_start_abs;
                        uint32_t dv_row = dv_win_base + kt * d + v_off;
                        for (uint32_t r = lane; r < HD; r += tp_head) {
                            st[dv_row + r] += a * sh_t1[v_off + r];
                        }
                    }
                }
                // Step 1B: local_dots + avg
                float local_dots[32];
                float local_avg = 0.0f;
                int ai = 0;
                for (uint32_t age = lane; age < cur_len; age += tp_head) {
                    uint32_t key_abs = abs_t - age;
                    uint32_t s_idx = key_abs % win_w;
                    float dot = 0.0f;
                    if (__float_as_uint(st[wb + 1u + s_idx]) == key_abs) {
                        uint32_t v_s_off = wv_base + s_idx * half_d + p_off;
                        #pragma unroll
                        for (uint32_t p = 0u; p < 16u; p++) {
                            float2 vv = unpack_f16x2(__float_as_uint(st[v_s_off + p]));
                            dot += sh_t1[v_off + 2u * p] * vv.x + sh_t1[v_off + 2u * p + 1u] * vv.y;
                        }
                    }
                    local_dots[ai++] = dot;
                    local_avg += st[alpha_off + age] * dot;
                }
                sh_red[tid] = local_avg;
                __syncthreads();
                if (lane == 0u) {
                    float avg_h = 0.0f;
                    for (uint32_t k = 0u; k < tp_head; k++) avg_h += sh_red[h * tp_head + k];
                    sh_red[h * tp_head] = avg_h;
                    sh_dbias[h] += -alpha_sink * avg_h;
                }
                __syncthreads();
                float avg = sh_red[h * tp_head];

                // Step 1C: reuse local_dots (0 wv VRAM reads!)
                float local_dtau = 0.0f;
                int ai2 = 0;
                for (uint32_t age = lane; age < cur_len; age += tp_head) {
                    uint32_t key_abs = abs_t - age;
                    uint32_t s_idx = key_abs % win_w;
                    float d_pwl = 0.0f;
                    if (__float_as_uint(st[wb + 1u + s_idx]) == key_abs) {
                        float d_sc = st[alpha_off + age] * (local_dots[ai2] - avg);
                        local_dtau += d_sc * tau * ln2 * st[met_off + age];
                        d_pwl = -d_sc * tau;
                    }
                    ai2++;
                    st[alpha_off + age] = d_pwl;
                }
                sh_red[tid] = local_dtau;
                __syncthreads();
                if (lane == 0u) {
                    float dt_h = 0.0f;
                    for (uint32_t k = 0u; k < tp_head; k++) dt_h += sh_red[h * tp_head + k];
                    sh_dtau[h] += dt_h;
                }
                __syncthreads();

                // Step 1D: Coalesced dq_u + 8-16x shorter dk_u
                float2 dq_acc[4] = {
                    make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f),
                    make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)
                };
                for (uint32_t age = 0u; age < cur_len; age++) {
                    float d_pwl = st[alpha_off + age];
                    if (fabsf(d_pwl) < 1e-8f) continue;
                    uint32_t s_idx = (abs_t - age) % win_w;
                    uint32_t k_row = wk_base + s_idx * half_d + p_off;
                    int pi = 0;
                    for (uint32_t p = lane; p < 16u; p += tp_head) {
                        float2 kv = unpack_f16x2(__float_as_uint(st[k_row + p]));
                        float d0 = sh_t2[v_off + 2u * p] - kv.x;
                        float d1 = sh_t2[v_off + 2u * p + 1u] - kv.y;
                        float sgn0 = (d0 > 1e-7f) ? 1.0f : ((d0 < -1e-7f) ? -1.0f : 0.0f);
                        float sgn1 = (d1 > 1e-7f) ? 1.0f : ((d1 < -1e-7f) ? -1.0f : 0.0f);
                        dq_acc[pi].x += d_pwl * pwl_l1_val(fabsf(d0)).y * sgn0;
                        dq_acc[pi].y += d_pwl * pwl_l1_val(fabsf(d1)).y * sgn1;
                        pi++;
                    }
                }
                int pi_dq = 0;
                for (uint32_t p = lane; p < 16u; p += tp_head) {
                    sh_t1[v_off + 2u * p] = dq_acc[pi_dq].x;
                    sh_t1[v_off + 2u * p + 1u] = dq_acc[pi_dq].y;
                    pi_dq++;
                }
                for (uint32_t age = lane; age < max_local_age; age += tp_head) {
                    float d_pwl = st[alpha_off + age];
                    if (fabsf(d_pwl) < 1e-8f) continue;
                    uint32_t key_abs = abs_t - age;
                    uint32_t s_idx = key_abs % win_w;
                    uint32_t k_off = wk_base + s_idx * half_d + p_off;
                    uint32_t kt = key_abs - chunk_start_abs;
                    float k_inv = st[wkinv_base + s_idx * n_heads + h];
                    float kv_reg[32], dk_u[32];
                    float dot_k = 0.0f;
                    #pragma unroll
                    for (uint32_t p = 0u; p < 16u; p++) {
                        float2 kv = unpack_f16x2(__float_as_uint(st[k_off + p]));
                        uint32_t r0 = 2u * p, r1 = r0 + 1u;
                        kv_reg[r0] = kv.x; kv_reg[r1] = kv.y;
                        float d0 = sh_t2[v_off + r0] - kv.x;
                        float d1 = sh_t2[v_off + r1] - kv.y;
                        float s0 = (d0 > 1e-7f) ? 1.0f : ((d0 < -1e-7f) ? -1.0f : 0.0f);
                        float s1 = (d1 > 1e-7f) ? 1.0f : ((d1 < -1e-7f) ? -1.0f : 0.0f);
                        float dkr0 = -d_pwl * pwl_l1_val(fabsf(d0)).y * s0;
                        float dkr1 = -d_pwl * pwl_l1_val(fabsf(d1)).y * s1;
                        dk_u[r0] = dkr0; dk_u[r1] = dkr1;
                        dot_k += dkr0 * kv.x + dkr1 * kv.y;
                    }
                    uint32_t dkk_off = dk_win_base + kt * d + v_off;
                    for (uint32_t r = 0u; r < HD; r++) {
                        float kv = kv_reg[r];
                        float sgn = (kv > 1e-7f) ? 1.0f : ((kv < -1e-7f) ? -1.0f : 0.0f);
                        st[dkk_off + r] += (dk_u[r] - sgn * dot_k) * k_inv;
                    }
                }
                __syncthreads();

                // Step 1E: Unit-L1 backward in-place using cached q in sh_t2
                if (lane == 0u) {
                    float dot_q = 0.0f;
                    for (uint32_t r = 0u; r < HD; r++) dot_q += sh_t1[v_off + r] * sh_t2[v_off + r];
                    for (uint32_t r = 0u; r < HD; r++) {
                        float qv = sh_t2[v_off + r];
                        float sgn = (qv > 1e-7f) ? 1.0f : ((qv < -1e-7f) ? -1.0f : 0.0f);
                        sh_t2[v_off + r] = (sh_t1[v_off + r] - sgn * dot_q) * q_inv;
                    }
                }
                fwht_split_inplace(sh_t2, tid, d);
                uint32_t tc_t = lb + 3u * d + 2u * mat_len + t * pt_stride;
                uint32_t tc_tm1 = lb + 3u * d + 2u * mat_len + ((t >= 1u) ? (t - 1u) : 0u) * pt_stride;
                for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                    float dq_i = sh_t2[i];
                    float wq = weights[l_wq_base + i];
                    float nq = st[tc_t + i];
                    if (i >= split && t >= 1u) nq += 0.5f * meta_f32(meta_u32, s_bi_off + i) * st[tc_tm1 + i];
                    g_wq[i >> 7u] += dq_i * nq;
                    float vq = dq_i * wq;
                    st[dn_win_base + t * d + i] += vq;
                    if (i >= split && t >= 1u) {
                        st[dn_win_base + (t - 1u) * d + i] += 0.5f * vq * meta_f32(meta_u32, s_bi_off + i);
                    }
                }
                __syncthreads();
            }

            for (uint32_t t = 0u; t <= last_t; t++) {
                for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                    sh_t1[i] = st[dv_win_base + t * d + i];
                    sh_t2[i] = st[dk_win_base + t * d + i];
                }
                fwht_split_inplace(sh_t1, tid, d);
                fwht_split_inplace(sh_t2, tid, d);
                uint32_t tc_t = lb + 3u * d + 2u * mat_len + t * pt_stride;
                uint32_t tc_tm1 = lb + 3u * d + 2u * mat_len + ((t >= 1u) ? (t - 1u) : 0u) * pt_stride;
                uint32_t tc_tm2 = lb + 3u * d + 2u * mat_len + ((t >= 2u) ? (t - 2u) : 0u) * pt_stride;
                for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                    uint32_t k_idx = i >> 7u;
                    float dv_i = sh_t1[i];
                    g_wv[k_idx] += dv_i * st[tc_t + i];
                    st[dn_win_base + t * d + i] += dv_i * weights[l_wv_base + i];
                    if (t >= 1u) {
                        float dk_i = sh_t2[i];
                        float nk = st[tc_tm1 + i];
                        if (i >= split && t >= 2u) nk += 0.5f * meta_f32(meta_u32, s_bi_off + i) * st[tc_tm2 + i];
                        g_wk[k_idx] += dk_i * nk;
                        float vk = dk_i * weights[l_wk_base + i];
                        st[dn_win_base + (t - 1u) * d + i] += vk;
                        if (i >= split && t >= 2u) {
                            st[dn_win_base + (t - 2u) * d + i] += 0.5f * vk * meta_f32(meta_u32, s_bi_off + i);
                        }
                    }
                }
                __syncthreads();
            }
            if ((uint32_t)tid < n_heads) {
                atomic_add_nz(grads, l_tau_base + (uint32_t)tid, sh_dtau[tid]);
                atomic_add_nz(grads, l_bias_base + (uint32_t)tid, sh_dbias[tid]);
            }
            __syncthreads();
        }

        // 2.2. Time-Mix Exact Reverse-Mode Chunk BPTT (`t = last_t down to 0`)
        for (uint32_t i = (uint32_t)tid; i < mat_len; i += (uint32_t)WG_SIZE) st[dmats_off + i] = 0.0f;
        for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
            st[dn_delay1_base + i] = 0.0f;
            st[dn_delay2_base + i] = 0.0f;
            st[dh_carry_base + i] = 0.0f;
        }
        if ((uint32_t)tid < n_heads) sh_dbeta[tid] = 0.0f;
        __syncthreads();

        for (uint32_t t_rev = 0u; t_rev <= last_t; t_rev++) {
            uint32_t t = last_t - t_rev;
            uint32_t cg_off = chunk_grad_base + t * d;
            uint32_t tc_off = lb + 3u * d + 2u * mat_len + t * pt_stride;
            uint32_t m_base_t = tc_off + 7u * d + 2u;
            uint32_t sat_base = m_base_t + 20u * n_heads;
            uint32_t diff_base = m_base_t + 24u * n_heads;
            uint32_t qcols_base = diff_base + d;
            uint32_t kcols_base = qcols_base + 4u * d;

            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                float w_add = has_l1 ? st[dn_win_base + t * d + i] : 0.0f;
                sh_x[i] = st[dn_delay1_base + i] + w_add;
                st[dn_delay1_base + i] = st[dn_delay2_base + i];
                st[dn_delay2_base + i] = 0.0f;
            }
            if ((uint32_t)tid < n_heads) {
                uint32_t h = (uint32_t)tid;
                sh_q_inv[h] = st[m_base_t + 8u * n_heads + h];
                sh_q_mask[h] = __float_as_uint(st[m_base_t + 9u * n_heads + h]);
                sh_k_inv[h] = st[m_base_t + 18u * n_heads + h];
                sh_k_mask[h] = __float_as_uint(st[m_base_t + 19u * n_heads + h]);
                #pragma unroll
                for (int j = 0; j < TOP_K; j++) {
                    sh_q_idx[h * 4u + j] = __float_as_uint(st[m_base_t + h * 4u + j]);
                    sh_q_val[h * 4u + j] = st[m_base_t + 4u * n_heads + h * 4u + j];
                    sh_k_idx[h * 4u + j] = __float_as_uint(st[m_base_t + 10u * n_heads + h * 4u + j]);
                    sh_k_val[h * 4u + j] = st[m_base_t + 14u * n_heads + h * 4u + j];
                }
            }
            __syncthreads();

            uint32_t act_t = sh_active[t];
            if (act_t != 0u) {
                for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                    float gi_rs = st[cg_off + i] * rs;
                    float oi = st[tc_off + 4u * d + i];
                    g_dsc[i >> 7u] += gi_rs * oi;
                    sh_t1[i] = gi_rs * weights[lw + 3u * d + i] * meta_f32(meta_u32, s_o_off + i);
                    sh_t2[i] = 0.0f;
                }
                fwht_split_inplace(sh_t1, tid, d);

                for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                    uint32_t h = i >> 5u;
                    uint32_t r = i & 31u;
                    float dor = sh_t1[i];
                    uint32_t ds_off = dmats_off + h * 1024u;
                    #pragma unroll
                    for (int j = 0; j < TOP_K; j++) {
                        uint32_t cell = ds_off + sh_q_idx[h * 4u + j] * HD + r;
                        st[cell] = clampf(st[cell] + dor * sh_q_val[h * 4u + j], -6.0f, 6.0f);
                    }
                }
                if ((uint32_t)tid < n_heads) {
                    uint32_t h = (uint32_t)tid;
                    uint32_t v_off = h * HD;
                    float dq_raw[4] = {0, 0, 0, 0};
                    float dot_q = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < TOP_K; j++) {
                        uint32_t qcb = qcols_base + (h * 4u + j) * HD;
                        float acc = 0.0f;
                        for (uint32_t r = 0u; r < HD; r++) acc += sh_t1[v_off + r] * st[qcb + r];
                        dq_raw[j] = acc;
                        dot_q += acc * sh_q_val[h * 4u + j];
                    }
                    float q_inv = sh_q_inv[h];
                    uint32_t q_mask = sh_q_mask[h];
                    #pragma unroll
                    for (int j = 0; j < TOP_K; j++) {
                        if (((q_mask >> j) & 1u) != 0u) {
                            sh_t2[v_off + sh_q_idx[h * 4u + j]] = clampf((dq_raw[j] - sh_q_val[h * 4u + j] * dot_q) * q_inv, -4.0f, 4.0f);
                        }
                    }
                }
                fwht_split_inplace(sh_t2, tid, d);
                uint32_t tc_tm1 = lb + 3u * d + 2u * mat_len + ((t >= 1u) ? (t - 1u) : 0u) * pt_stride;
                for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                    float dq_i = sh_t2[i];
                    float nq = st[tc_off + i];
                    if (i >= split && t >= 1u) nq += 0.5f * meta_f32(meta_u32, s_bi_off + i) * st[tc_tm1 + i];
                    g_wq[i >> 7u] += dq_i * nq;
                    float vq = dq_i * weights[l_wq_base + i];
                    sh_x[i] += vq;
                    if (i >= split) st[dn_delay1_base + i] += 0.5f * vq * meta_f32(meta_u32, s_bi_off + i);
                }
                __syncthreads();
            }

            // 2B. 2D DeltaNet WRITE backward
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                uint32_t h = i >> 5u;
                uint32_t r = i & 31u;
                float beta = sigmoid_f(weights[lw + 4u * d + h]);
                uint32_t ds_off = dmats_off + h * 1024u;
                float dv_r = 0.0f;
                #pragma unroll
                for (int j = 0; j < TOP_K; j++) {
                    uint32_t col_idx = sh_k_idx[h * 4u + j];
                    uint32_t sm = __float_as_uint(st[sat_base + h * 4u + j]);
                    if (((sm >> r) & 1u) != 0u) {
                        dv_r += beta * st[ds_off + col_idx * HD + r] * sh_k_val[h * 4u + j];
                    }
                }
                sh_t1[i] = dv_r;
                sh_t2[i] = 0.0f;
            }
            __syncthreads();

            if ((uint32_t)tid < n_heads) {
                uint32_t h = (uint32_t)tid;
                uint32_t v_off = h * HD;
                float beta = sigmoid_f(weights[lw + 4u * d + h]);
                uint32_t ds_off = dmats_off + h * 1024u;
                float dk_raw[4] = {0, 0, 0, 0};
                float d_beta_h = 0.0f, dot_k = 0.0f;
                #pragma unroll
                for (int j = 0; j < TOP_K; j++) {
                    uint32_t col_idx = sh_k_idx[h * 4u + j];
                    float kv = sh_k_val[h * 4u + j];
                    uint32_t sm = __float_as_uint(st[sat_base + h * 4u + j]);
                    uint32_t pre_off = kcols_base + (h * 4u + j) * HD;
                    float dot_diff = 0.0f, dot_pre = 0.0f;
                    for (uint32_t r = 0u; r < HD; r++) {
                        if (((sm >> r) & 1u) != 0u) dot_diff += st[ds_off + col_idx * HD + r] * st[diff_base + v_off + r];
                        dot_pre += sh_t1[v_off + r] * st[pre_off + r];
                    }
                    dk_raw[j] = beta * dot_diff - dot_pre;
                    d_beta_h += dot_diff * kv;
                    dot_k += dk_raw[j] * kv;
                }
                sh_dbeta[h] += d_beta_h * beta * (1.0f - beta);
                float k_inv = sh_k_inv[h];
                uint32_t k_mask = sh_k_mask[h];
                #pragma unroll
                for (int j = 0; j < TOP_K; j++) {
                    if (((k_mask >> j) & 1u) != 0u) {
                        sh_t2[v_off + sh_k_idx[h * 4u + j]] = clampf((dk_raw[j] - sh_k_val[h * 4u + j] * dot_k) * k_inv, -4.0f, 4.0f);
                    }
                }
            }
            __syncthreads();

            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                uint32_t h = i >> 5u;
                uint32_t r = i & 31u;
                float gamma = meta_f32(meta_u32, gamma_off + h);
                float dv_r = sh_t1[i];
                uint32_t ds_off = dmats_off + h * 1024u;
                #pragma unroll
                for (int j = 0; j < TOP_K; j++) {
                    uint32_t col_idx = sh_k_idx[h * 4u + j];
                    float kv = sh_k_val[h * 4u + j];
                    uint32_t sm = __float_as_uint(st[sat_base + h * 4u + j]);
                    uint32_t cell = ds_off + col_idx * HD + r;
                    float d_eff = (((sm >> r) & 1u) != 0u) ? st[cell] : 0.0f;
                    st[cell] = clampf(gamma * d_eff - dv_r * kv, -6.0f, 6.0f);
                }
            }
            fwht_split_inplace(sh_t1, tid, d);
            fwht_split_inplace(sh_t2, tid, d);
            uint32_t tc_tm1_w = lb + 3u * d + 2u * mat_len + ((t >= 1u) ? (t - 1u) : 0u) * pt_stride;
            uint32_t tc_tm2_w = lb + 3u * d + 2u * mat_len + ((t >= 2u) ? (t - 2u) : 0u) * pt_stride;
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                uint32_t k_idx = i >> 7u;
                float dv_i = sh_t1[i];
                g_wv[k_idx] += dv_i * st[tc_off + i];
                sh_x[i] += dv_i * weights[l_wv_base + i];
                float dk_i = sh_t2[i];
                if (t >= 1u) {
                    float nk = st[tc_tm1_w + i];
                    if (i >= split && t >= 2u) nk += 0.5f * meta_f32(meta_u32, s_bi_off + i) * st[tc_tm2_w + i];
                    g_wk[k_idx] += dk_i * nk;
                }
                float vk = dk_i * weights[l_wk_base + i];
                st[dn_delay1_base + i] += vk;
                if (i >= split) st[dn_delay2_base + i] += 0.5f * vk * meta_f32(meta_u32, s_bi_off + i);
            }
            __syncthreads();

            // 2C. Selective Mamba WHT-SSM exact BPTT
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                uint32_t k_idx = i >> 7u;
                float gi_rs = (act_t != 0u) ? (st[cg_off + i] * rs) : 0.0f;
                float hi = st[tc_off + 3u * d + i];
                if (act_t != 0u) g_ssc[k_idx] += gi_rs * hi;
                float gh = gi_rs * weights[lw + 2u * d + i] + st[dh_carry_base + i];
                float gi = st[tc_off + 2u * d + i];
                float ri = st[tc_off + d + i];
                float ni = st[tc_off + i];
                float d_logit = gh * (ni - ri) * gi * (1.0f - gi);
                sh_t2[i] = sh_x[i] + gi * gh + d_logit * weights[lw + i];
                g_ga[k_idx] += d_logit * ni;
                g_gb[k_idx] += d_logit;
                sh_t1[i] = (1.0f - gi) * gh;
            }
            fwht_inplace(sh_t1, tid, d);
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                st[dh_carry_base + i] = sh_t1[i] * meta_f32(meta_u32, s_rec_off + i);
            }
            float inv_rms_t = st[tc_off + 7u * d];
            rms_norm_bwd_t2(tid, d, &st[tc_off], inv_rms_t, sh_t2, sh_red);
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                st[cg_off + i] += sh_t2[i];
            }
            if (tid == 0) sh_active[t] = 1u;
            __syncthreads();
        }

        // Flush ALL 8 coalesced Time-Mix vectors ONCE per layer!
        uint32_t l_ascale_flush = lw + 4u * d + 3u * n_heads;
        for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
            uint32_t k_idx = i >> 7u;
            atomic_add_nz(grads, lw + i, g_ga[k_idx]);
            atomic_add_nz(grads, lw + d + i, g_gb[k_idx]);
            atomic_add_nz(grads, lw + 2u * d + i, g_ssc[k_idx]);
            atomic_add_nz(grads, lw + 3u * d + i, g_dsc[k_idx]);
            if (has_l1) atomic_add_nz(grads, l_ascale_flush + i, g_asc[k_idx]);
            atomic_add_nz(grads, l_wq_base + i, g_wq[k_idx]);
            atomic_add_nz(grads, l_wk_base + i, g_wk[k_idx]);
            atomic_add_nz(grads, l_wv_base + i, g_wv[k_idx]);
        }
        if ((uint32_t)tid < n_heads) {
            atomic_add_nz(grads, lw + 4u * d + (uint32_t)tid, sh_dbeta[tid]);
        }
        __syncthreads();
    }

    // ========================================================================
    // PHASE 3: INPUT EMBEDDING BACKWARD
    // ========================================================================
    for (uint32_t t = 0u; t < c_len; t++) {
        if (sh_active[t] == 0u) continue;
        uint32_t cg_off = chunk_grad_base + t * d;
        for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
            sh_x[i] = st[cg_off + i];
        }
        fwht_inplace(sh_x, tid, d);
        uint32_t idx = P.chunk_pos + t;
        uint32_t cur = tokens[tok_base + idx];
        uint32_t t_m1 = (idx >= 1u) ? tokens[tok_base + idx - 1u] : cur;
        uint32_t t_m2 = (idx >= 2u) ? tokens[tok_base + idx - 2u] : t_m1;
        uint32_t e0 = P.off_in_emb + cur * d;
        uint32_t e1 = P.off_in_emb + t_m1 * d;
        uint32_t e2 = P.off_in_emb + t_m2 * d;
        for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
            float g = sh_x[i];
            atomic_add_nz(grads, e0 + i, g);
            atomic_add_nz(grads, e1 + i, 0.45f * meta_f32(meta_u32, P.off_s_m1 + i) * g);
            atomic_add_nz(grads, e2 + i, 0.22f * meta_f32(meta_u32, P.off_s_m2 + i) * g);
        }
        __syncthreads();
    }
}

// ============================================================================
// KERNEL 2: `rmsprop_apply_kernel` — Zero-Atomic Fast Sparse-Skip RMSProp!
// ============================================================================

__device__ __forceinline__ void apply_rms_scalar(
    float* __restrict__ weights, float* __restrict__ grads, float* __restrict__ sq,
    const CudaParams& P, uint32_t w_idx, uint32_t sq_idx, float lr, float decay, float clip
) {
    float raw = grads[w_idx];
    if (raw == 0.0f) return;
    grads[w_idx] = 0.0f;
    if (P.apply_updates == 0u) return;
    float g = clampf(raw * P.grad_scale, -3.0f, 3.0f);
    float b2 = (P.batch_size >= 16u) ? 0.980f : 0.998f;
    float new_s = clampf(b2 * sq[sq_idx] + (1.0f - b2) * g * g, 1e-4f, 1e4f);
    sq[sq_idx] = new_s;
    float step = clampf(lr * g / (sqrtf(new_s) + 1e-2f), -0.10f, 0.10f);
    weights[w_idx] = clampf(weights[w_idx] * decay - step, -clip, clip);
}

__device__ __forceinline__ void apply_rms_pair(
    float* __restrict__ weights, float* __restrict__ grads, float* __restrict__ sq,
    const CudaParams& P, uint32_t w_idx, uint32_t sq_idx, float lr, float decay, float clip
) {
    float r0 = grads[w_idx];
    float r1 = grads[w_idx + 1u];
    if (r0 == 0.0f && r1 == 0.0f) return;
    if (r0 != 0.0f) grads[w_idx] = 0.0f;
    if (r1 != 0.0f) grads[w_idx + 1u] = 0.0f;
    if (P.apply_updates == 0u) return;
    float c0 = clampf(r0 * P.grad_scale, -3.0f, 3.0f);
    float c1 = clampf(r1 * P.grad_scale, -3.0f, 3.0f);
    float g2 = 0.5f * (c0 * c0 + c1 * c1);
    float b2 = (P.batch_size >= 16u) ? 0.980f : 0.998f;
    float new_s = clampf(b2 * sq[sq_idx] + (1.0f - b2) * g2, 1e-4f, 1e4f);
    sq[sq_idx] = new_s;
    float sc = lr / (sqrtf(new_s) + 1e-2f);
    weights[w_idx] = clampf(weights[w_idx] * decay - clampf(c0 * sc, -0.10f, 0.10f), -clip, clip);
    weights[w_idx + 1u] = clampf(weights[w_idx + 1u] * decay - clampf(c1 * sc, -0.10f, 0.10f), -clip, clip);
}

__global__ void rmsprop_apply_kernel(
    CudaParams P,
    float* __restrict__ weights,
    float* __restrict__ grads,
    float* __restrict__ sq
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P.total_sq) return;

    uint32_t d = P.dim;
    float lr = P.lr;
    float decay = 1.0f - P.wd;

    if (idx < P.off_sq_layers_base) {
        apply_rms_scalar(weights, grads, sq, P, P.off_in_emb + idx, idx, lr * 1.15f, decay, 3.5f);
        return;
    }
    if (idx >= P.off_sq_out_w) {
        if (idx < P.off_sq_out_b) {
            apply_rms_scalar(weights, grads, sq, P, P.off_out_w + (idx - P.off_sq_out_w), idx, lr, decay, 4.0f);
        } else {
            apply_rms_scalar(weights, grads, sq, P, P.off_out_b + (idx - P.off_sq_out_b), idx, lr * 0.5f, 1.0f, 8.0f);
        }
        return;
    }
    uint32_t rel_all = idx - P.off_sq_layers_base;
    uint32_t l = rel_all / P.layer_stride_sq;
    uint32_t r = rel_all % P.layer_stride_sq;
    uint32_t lw = P.off_layers_base + l * P.layer_stride_w;
    uint32_t n_heads = P.n_heads;
    uint32_t n_groups = d >> 1u;
    uint32_t c_len = n_groups * 16u;
    uint32_t m_len = n_groups * 256u;

    if (r < d) {
        apply_rms_scalar(weights, grads, sq, P, lw + r, idx, lr * 0.12f, decay, 1.5f);
    } else if (r < 2u * d) {
        apply_rms_scalar(weights, grads, sq, P, lw + r, idx, lr * 0.12f, 1.0f, 3.0f);
    } else if (r < 3u * d) {
        apply_rms_scalar(weights, grads, sq, P, lw + r, idx, lr * 0.35f, decay, 2.5f);
    } else if (r < 4u * d) {
        apply_rms_scalar(weights, grads, sq, P, lw + r, idx, lr * 0.35f, decay, 2.5f);
    } else if (r < 4u * d + n_heads) {
        apply_rms_scalar(weights, grads, sq, P, lw + r, idx, lr * 0.15f, 1.0f, 2.5f);
    } else if (r < 4u * d + 2u * n_heads) {
        apply_rms_scalar(weights, grads, sq, P, lw + r, idx, lr * 0.15f, 1.0f, 5.0f);
    } else if (r < 4u * d + 3u * n_heads) {
        apply_rms_scalar(weights, grads, sq, P, lw + r, idx, lr * 0.15f, 1.0f, 10.0f);
    } else if (r < 5u * d + 3u * n_heads) {
        apply_rms_scalar(weights, grads, sq, P, lw + r, idx, lr * 0.35f, decay, 2.5f);
    } else if (r < 8u * d + 3u * n_heads) {
        apply_rms_scalar(weights, grads, sq, P, lw + r, idx, lr * 0.25f, decay, 2.5f);
    } else if (r < 11u * d + 3u * n_heads) {
        apply_rms_scalar(weights, grads, sq, P, lw + r, idx, lr * 0.35f, decay, 2.5f);
    } else {
        uint32_t lut_r = r - (11u * d + 3u * n_heads);
        uint32_t w_lut = lw + 11u * d + 3u * n_heads + lut_r * 2u;
        float lr_lut = lr * 1.4f;
        if (lut_r < c_len) {
            apply_rms_pair(weights, grads, sq, P, w_lut, idx, lr_lut, 1.0f - P.wd, 3.0f);
        } else if (lut_r < c_len + m_len) {
            apply_rms_pair(weights, grads, sq, P, w_lut, idx, lr_lut * 0.85f, 1.0f - P.wd * 1.3f, 3.0f);
        } else {
            apply_rms_pair(weights, grads, sq, P, w_lut, idx, lr_lut * 0.90f, 1.0f - P.wd * 2.0f, 3.0f);
        }
    }
}

// ============================================================================
// C FFI Bridge (`extern "C"`) for Safe Rust `src/zero_wht_cuda.rs`
// ============================================================================

struct CudaTrainerHandle {
    CudaParams base_p;
    uint32_t batch_size;
    uint32_t gpu_accum;
    uint32_t tokens_cap;
    char dev_name[256];
    float* d_weights;
    float* d_grads;
    float* d_sq;
    uint32_t* d_meta;
    uint32_t* d_tokens;
    float* d_states;
    cudaStream_t stream;
};

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[FATAL CUDA] %s failed at %s:%d: %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return nullptr; \
    } \
} while (0)

#define CUDA_CHECK_I32(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[FATAL CUDA] %s failed at %s:%d: %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return -1; \
    } \
} while (0)

extern "C" {

int32_t bitlm_cuda_print_devices() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        printf("  [CUDA] None detected (%s)\n", cudaGetErrorString(err));
        return 0;
    }
    for (int i = 0; i < count; i++) {
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, i);
        size_t free_b = 0, total_b = 0;
        cudaSetDevice(i);
        cudaMemGetInfo(&free_b, &total_b);
        printf("  [CUDA #%d] %s | sm_%d%d | %d SMs | VRAM=%.1f/%.1f GB | shm=%zu KB/SM | FLAT-VRAM READY!\n",
            i, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
            (double)free_b / (1024.0 * 1024.0 * 1024.0),
            (double)total_b / (1024.0 * 1024.0 * 1024.0),
            prop.sharedMemPerMultiprocessor / 1024);
    }
    return count;
}

CudaTrainerHandle* bitlm_cuda_init(
    const CudaParams* base_params,
    const float* weights,
    const float* sq,
    const uint32_t* meta,
    uint32_t meta_len,
    uint32_t requested_batch,
    uint32_t requested_accum,
    uint32_t* out_batch,
    char* out_name_buf,
    uint32_t out_name_cap
) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return nullptr;
    }
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));

    size_t w_bytes = (size_t)base_params->total_weights * sizeof(float);
    size_t sq_bytes = (size_t)base_params->total_sq * sizeof(float);
    size_t meta_bytes = (size_t)meta_len * sizeof(uint32_t);
    size_t tok_cap = 2u * 1024u * 1024u;
    size_t tok_bytes = tok_cap * sizeof(uint32_t);
    size_t fixed_bytes = 2u * w_bytes + sq_bytes + meta_bytes + tok_bytes + (size_t)(512u * 1024u * 1024u);

    size_t bytes_per_stream = (size_t)base_params->stream_stride * sizeof(float);
    size_t avail_for_states = (free_b > fixed_bytes) ? ((free_b - fixed_bytes) * 90u / 100u) : (256u * 1024u * 1024u);
    uint32_t max_safe_batch = (uint32_t)fmax(1.0, (double)(avail_for_states / (bytes_per_stream > 0 ? bytes_per_stream : 1)));
    uint32_t batch = requested_batch < 1u ? 1u : (requested_batch > max_safe_batch ? max_safe_batch : requested_batch);
    uint32_t accum = requested_accum < 1u ? 1u : (requested_accum > 16u ? 16u : requested_accum);

    auto* h = new CudaTrainerHandle{};
    h->base_p = *base_params;
    h->batch_size = batch;
    h->gpu_accum = accum;
    h->tokens_cap = (uint32_t)tok_cap;
    snprintf(h->dev_name, sizeof(h->dev_name), "%s (CUDA sm_%d%d, %d SMs)",
        prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    CUDA_CHECK(cudaStreamCreate(&h->stream));
    CUDA_CHECK(cudaMalloc(&h->d_weights, w_bytes));
    CUDA_CHECK(cudaMalloc(&h->d_grads, w_bytes));
    CUDA_CHECK(cudaMalloc(&h->d_sq, sq_bytes));
    CUDA_CHECK(cudaMalloc(&h->d_meta, meta_bytes));
    CUDA_CHECK(cudaMalloc(&h->d_tokens, tok_bytes));
    size_t states_bytes = (size_t)batch * bytes_per_stream;
    CUDA_CHECK(cudaMalloc(&h->d_states, states_bytes));

    CUDA_CHECK(cudaMemcpyAsync(h->d_weights, weights, w_bytes, cudaMemcpyHostToDevice, h->stream));
    CUDA_CHECK(cudaMemsetAsync(h->d_grads, 0, w_bytes, h->stream));
    CUDA_CHECK(cudaMemcpyAsync(h->d_sq, sq, sq_bytes, cudaMemcpyHostToDevice, h->stream));
    CUDA_CHECK(cudaMemcpyAsync(h->d_meta, meta, meta_bytes, cudaMemcpyHostToDevice, h->stream));
    CUDA_CHECK(cudaStreamSynchronize(h->stream));

    double est_vram_gb = (double)(2u * w_bytes + sq_bytes + meta_bytes + states_bytes) / (1024.0 * 1024.0 * 1024.0);
    double states_gb = (double)states_bytes / (1024.0 * 1024.0 * 1024.0);
    printf("  [CUDA Init] %s | batch=%u streams (FLAT VRAM, accum=%ux, warp-FWHT, fp16-ring%s) | VRAM=%.2f/%.1f GB (states=%.2f GB, max_batch=%u)\n",
        h->dev_name, batch, accum, ((base_params->flags & 2u) != 0u) ? ", hybrid-L1" : "",
        est_vram_gb, (double)total_b / (1024.0 * 1024.0 * 1024.0), states_gb, max_safe_batch);
    fflush(stdout);

    if (out_batch) *out_batch = batch;
    if (out_name_buf && out_name_cap > 0) {
        strncpy(out_name_buf, h->dev_name, out_name_cap - 1);
        out_name_buf[out_name_cap - 1] = '\0';
    }
    return h;
}

int32_t bitlm_cuda_train_segment(
    CudaTrainerHandle* h,
    const uint16_t* tokens_u16,
    uint32_t n_tokens,
    float lr_start,
    float lr_end,
    float wd,
    float skip_thr,
    double* out_dt_sec,
    double* out_tps
) {
    if (!h || n_tokens < 64u) return -1;
    auto t0 = std::chrono::steady_clock::now();
    auto last_log = t0;

    uint32_t b = h->batch_size;
    if (n_tokens / 32u < b) b = std::max(1u, n_tokens / 32u);
    uint32_t seq_len = n_tokens / b;
    if (seq_len < 5u) return -1;
    uint32_t n_steps = seq_len - 1u;
    uint32_t usable = b * seq_len;

    if (usable > h->tokens_cap) {
        cudaFree(h->d_tokens);
        uint32_t new_cap = h->tokens_cap;
        while (new_cap < usable) new_cap *= 2u;
        CUDA_CHECK_I32(cudaMalloc(&h->d_tokens, (size_t)new_cap * sizeof(uint32_t)));
        h->tokens_cap = new_cap;
    }

    uint32_t* h_toks = (uint32_t*)malloc((size_t)usable * sizeof(uint32_t));
    if (!h_toks) return -1;
    for (uint32_t i = 0u; i < usable; i++) h_toks[i] = (uint32_t)tokens_u16[i];
    CUDA_CHECK_I32(cudaMemcpyAsync(h->d_tokens, h_toks, (size_t)usable * sizeof(uint32_t), cudaMemcpyHostToDevice, h->stream));
    CUDA_CHECK_I32(cudaStreamSynchronize(h->stream));
    free(h_toks);

    uint32_t accum = h->gpu_accum;
    float grad_scale = 1.0f / sqrtf((float)(b * accum));
    uint32_t rms_blocks = (h->base_p.total_sq + 255u) / 256u;
    uint32_t total_chunks = (n_steps + BPTT_CHUNK - 1u) / BPTT_CHUNK;
    uint64_t total_stage_toks = (uint64_t)b * (uint64_t)n_steps;

    uint32_t pos = 0u;
    uint32_t chunk_counter = 0u;
    const uint32_t SYNC_STRIDE = 32u;

    while (pos < n_steps) {
        uint32_t launched = 0u;
        float last_lr = lr_start;
        while (launched < SYNC_STRIDE && pos < n_steps) {
            float frac = (float)pos / (float)n_steps;
            float cos_f = 0.5f * (1.0f + cosf(3.1415926535f * frac));
            float lr = lr_end + (lr_start - lr_end) * cos_f;
            last_lr = lr;
            uint32_t c_len = std::min((uint32_t)BPTT_CHUNK, n_steps - pos);
            uint32_t next_pos = pos + c_len;
            chunk_counter++;

            CudaParams gp = h->base_p;
            gp.batch_size = b;
            gp.seq_len = seq_len;
            gp.chunk_pos = pos;
            gp.c_len = c_len;
            gp.lr = lr;
            gp.wd = wd;
            gp.skip_thr = skip_thr;
            gp.grad_scale = grad_scale;
            gp.reset_state = (pos == 0u) ? 1u : 0u;
            gp.apply_updates = 1u;

            train_chunk_kernel<<<b, WG_SIZE, 0, h->stream>>>(
                gp, h->d_weights, h->d_grads, h->d_meta, h->d_tokens, h->d_states
            );
            if ((chunk_counter % accum == 0u) || (next_pos >= n_steps)) {
                rmsprop_apply_kernel<<<rms_blocks, 256, 0, h->stream>>>(
                    gp, h->d_weights, h->d_grads, h->d_sq
                );
            }
            pos = next_pos;
            launched++;
        }
        CUDA_CHECK_I32(cudaStreamSynchronize(h->stream));
        CUDA_CHECK_I32(cudaGetLastError());

        auto now = std::chrono::steady_clock::now();
        double since_log = std::chrono::duration<double>(now - last_log).count();
        if (pos < n_steps && since_log >= 10.0) {
            double elapsed = fmax(1e-6, std::chrono::duration<double>(now - t0).count());
            uint64_t done_toks = (uint64_t)b * (uint64_t)pos;
            double tps_now = (double)done_toks / elapsed;
            double pct = ((double)done_toks / (double)std::max((uint64_t)1, total_stage_toks)) * 100.0;
            double eta = (double)(total_stage_toks > done_toks ? (total_stage_toks - done_toks) : 0) / fmax(1.0, tps_now);
            printf("    [CUDA Step %4u/%-4u] %5.2fM / %.2fM tok (%5.1f%%) | lr=%.5f | %6.0f tok/s | elapsed=%.0fs | ETA=%.0fs\n",
                chunk_counter, total_chunks,
                (double)done_toks / 1e6, (double)total_stage_toks / 1e6,
                pct, last_lr, tps_now, elapsed, eta);
            fflush(stdout);
            last_log = now;
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double dt = fmax(1e-6, std::chrono::duration<double>(t1 - t0).count());
    double tps = (double)total_stage_toks / dt;
    if (out_dt_sec) *out_dt_sec = dt;
    if (out_tps) *out_tps = tps;
    return 0;
}

int32_t bitlm_cuda_sync_to_cpu(CudaTrainerHandle* h, float* weights_out, float* sq_out) {
    if (!h) return -1;
    size_t w_bytes = (size_t)h->base_p.total_weights * sizeof(float);
    size_t sq_bytes = (size_t)h->base_p.total_sq * sizeof(float);
    CUDA_CHECK_I32(cudaMemcpyAsync(weights_out, h->d_weights, w_bytes, cudaMemcpyDeviceToHost, h->stream));
    CUDA_CHECK_I32(cudaMemcpyAsync(sq_out, h->d_sq, sq_bytes, cudaMemcpyDeviceToHost, h->stream));
    CUDA_CHECK_I32(cudaStreamSynchronize(h->stream));
    return 0;
}

void bitlm_cuda_free(CudaTrainerHandle* h) {
    if (!h) return;
    cudaStreamSynchronize(h->stream);
    cudaFree(h->d_weights);
    cudaFree(h->d_grads);
    cudaFree(h->d_sq);
    cudaFree(h->d_meta);
    cudaFree(h->d_tokens);
    cudaFree(h->d_states);
    cudaStreamDestroy(h->stream);
    delete h;
}

} // extern "C"
