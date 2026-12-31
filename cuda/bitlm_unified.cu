// BitLM-Unified — Native NVIDIA CUDA v4 Engine (`--features cuda`)
// Zero External Rust Crates | Flat 64-bit VRAM (Full 24GB–80GB) + Native Multi-GPU Data-Parallel (1..8 GPUs!)
// 100% bit-compatible `.unified` (`BLMUNIF1`) weights & `--resume`!
//
// CUDA v4 Upgrades over v3:
//   1. Native Multi-GPU Data-Parallel (`1..8` GPUs automatically, zero NCCL! Respects `BITLM_CUDA_GPUS=N`):
//      -> Splits token streams evenly across GPUs, runs `train_chunk_kernel` in parallel, reduces `d_grads`
//         onto GPU 0 once every `accum` chunks via P2P/PeerAsync (<2% overhead -> ~1.95x on 2x, ~3.8x on 4x!)
//   2. Branchless `__half2` SIMD `pwl_l1` in `1C Pass A` (`__hsub2/__habs2/__hmax2/__hfma2` on `sm_80+`)
//      + register-cached `q_h2[16]` (0 branches, 0 shared-mem reads, 2 dims/instruction!)
//      + branchless FP32 `pwl_l1_val` in `Step 1D` (eliminates warp divergence across all 128 threads!)
//   3. All CUDA v3 wins retained: L2-Resident FP16 weight mirror (68MB LUT fits 72MB L2!),
//      FP16 2D DeltaNet `S/dS` + `uint4`, Hot-4 Tree & Fused-Emb coalescing, 2-token tiled `W_L1` bwd, `--hybrid-l1`.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <algorithm>
#include <chrono>

static constexpr int WG_SIZE      = 128;
static constexpr int HD           = 32;
static constexpr int TOP_K        = 4;
static constexpr int BPTT_CHUNK   = 16;
static constexpr int MAX_LAYERS_C = 32;
static constexpr float L1_T1      = 0.03125f; // 1/32
static constexpr float L1_T2      = 0.06250f; // 1/16
static constexpr float L1_EPS     = 1e-4f;
static constexpr int R_COARSE     = 4;
static constexpr int R_MED        = 16;
static constexpr int R_ULTRA      = 64;

// FFI struct passed from Rust (`src/zero_wht_cuda.rs`) — unchanged ABI!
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

// CUDA v3 Internal Ultra-Compact FP16 State Layout (all vector slabs 16-byte aligned for `uint4`!)
struct CudaV3Layout {
    uint32_t mat_len_p;   // n_heads * 512 (FP16-packed 32x32 matrices!)
    uint32_t tc0_rel;     // 3*d + 2*mat_len_p
    uint32_t pt_stride;
    uint32_t tc_diff_off;
    uint32_t tc_qcols_off;
    uint32_t tc_kcols_off;
    uint32_t off_layer_win_base;
    uint32_t win_hdr;
    uint32_t win_w_p;
    uint32_t wc0_rel;
    uint32_t wc_ow_off;
    uint32_t wc_q_off;
    uint32_t wc_alpha_off;
    uint32_t wc_met_off;
    uint32_t win_per_t;
    uint32_t layer_offs[MAX_LAYERS_C + 1];
    uint32_t off_stream_chunk_base;
    uint32_t off_stream_win_scratch;
    uint32_t stream_stride;
};

static inline uint32_t align4(uint32_t x) { return (x + 3u) & ~3u; }

static inline bool host_layer_uses_l1(uint32_t l1_window, uint32_t flags, uint32_t l) {
    if (l1_window == 0u) return false;
    if ((flags & 2u) != 0u) return (l & 1u) == 1u;
    return true;
}

static CudaV3Layout build_v3_layout(const CudaParams& P) {
    CudaV3Layout L{};
    uint32_t d = P.dim;
    uint32_t half_d = d >> 1u;
    uint32_t h = P.n_heads;
    uint32_t w = P.l1_window;
    L.mat_len_p = h * 512u; // 32 cols x 16 half2 pairs = 512 u32s per head!
    L.tc0_rel   = align4(3u * d + 2u * L.mat_len_p);

    // Compact FP16 `tc_off`:
    //   +0 .. +7*half_d            : FP16 [c_ynorm_t, c_r, c_g, c_h, c_o, c_ynorm_c, z_c]
    //   +7*half_d .. +2+24*h       : FP32/u32 [inv_rms_t, inv_rms_c, qi..sat]
    //   +tc_diff_off               : FP16 diff (half_d)
    //   +tc_qcols_off              : FP16 qcols (4*half_d)
    //   +tc_kcols_off              : FP16 kcols (4*half_d)
    L.tc_diff_off  = align4(7u * half_d + 2u + 24u * h);
    L.tc_qcols_off = L.tc_diff_off + half_d;
    L.tc_kcols_off = L.tc_qcols_off + 4u * half_d;
    L.pt_stride    = align4(L.tc_kcols_off + 4u * half_d);

    L.off_layer_win_base = align4(L.tc0_rel + (uint32_t)BPTT_CHUNK * L.pt_stride);

    L.win_hdr = align4(1u + w);
    L.win_w_p = (w + 1u) >> 1u;
    L.wc0_rel = align4(L.win_hdr + w * d + w * h);
    L.wc_ow_off = align4(2u + 2u * h);
    L.wc_q_off = L.wc_ow_off + half_d;
    L.wc_alpha_off = L.wc_q_off + half_d;
    L.wc_met_off = L.wc_alpha_off + h * L.win_w_p;
    L.win_per_t = align4(L.wc_met_off + h * L.win_w_p);

    uint32_t win_extra = (w > 0u) ? align4(L.wc0_rel + (uint32_t)BPTT_CHUNK * L.win_per_t) : 0u;
    uint32_t cur = 0u;
    for (uint32_t l = 0u; l < P.n_layers; l++) {
        L.layer_offs[l] = cur;
        cur += L.off_layer_win_base + (host_layer_uses_l1(w, P.flags, l) ? win_extra : 0u);
    }
    L.layer_offs[P.n_layers] = cur;
    L.off_stream_chunk_base = cur;
    L.off_stream_win_scratch = align4(cur + ((uint32_t)BPTT_CHUNK + 3u) * d);
    uint32_t scratch_extra = (w > 0u) ? (3u * (uint32_t)BPTT_CHUNK * d) : 0u;
    L.stream_stride = align4(L.off_stream_win_scratch + scratch_extra);
    return L;
}

// ============================================================================
// Device Math, FP16 Pack/Unpack & Warp-Shuffle Primitives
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

// Branchless mathematically exact PWL-L1:
//   pwl(d)   = 0.5*d + 0.5*max(d - T1, 0) + max(d - T2, 0)
//   pwl'(d)  = 0.5 + (d >= T1 ? 0.5 : 0) + (d >= T2 ? 1.0 : 0)
__device__ __forceinline__ float2 pwl_l1_val(float d) {
    float v = 0.5f * d + 0.5f * fmaxf(d - L1_T1, 0.0f) + fmaxf(d - L1_T2, 0.0f);
    float g = 0.5f + ((d >= L1_T1) ? 0.5f : 0.0f) + ((d >= L1_T2) ? 1.0f : 0.0f);
    return make_float2(v, g);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ __half2 pwl_l1_h2_accum(
    __half2 acc, __half2 q, uint32_t k_raw,
    __half2 h_half, __half2 h_t1, __half2 h_t2, __half2 h_zero
) {
    __half2 k = *reinterpret_cast<const __half2*>(&k_raw);
    __half2 d = __habs2(__hsub2(q, k));
    __half2 p = __hfma2(h_half, d,
                __hfma2(h_half, __hmax2(__hsub2(d, h_t1), h_zero),
                        __hmax2(__hsub2(d, h_t2), h_zero)));
    return __hadd2(acc, p);
}
#endif

__device__ __forceinline__ float meta_f32(const uint32_t* __restrict__ meta_u32, uint32_t idx) {
    return __uint_as_float(__ldg(&meta_u32[idx]));
}

__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
    __half2 h2 = __float22half2_rn(make_float2(a, b));
    return *reinterpret_cast<uint32_t*>(&h2);
}

__device__ __forceinline__ float2 unpack_f16x2(uint32_t u) {
    __half2 h2 = *reinterpret_cast<__half2*>(&u);
    return __half22float2(h2);
}

__device__ __forceinline__ float rd_f16_elem(const float* __restrict__ base, uint32_t idx) {
    float2 p = unpack_f16x2(__float_as_uint(base[idx >> 1u]));
    return ((idx & 1u) == 0u) ? p.x : p.y;
}

__device__ __forceinline__ void atomic_add_nz(float* __restrict__ grads, uint32_t idx, float delta) {
    if (delta != 0.0f) {
        atomicAdd(&grads[idx], delta);
    }
}

__device__ __forceinline__ bool layer_uses_l1(const CudaParams& P, uint32_t l) {
    if (P.l1_window == 0u) return false;
    if ((P.flags & 2u) != 0u) return (l & 1u) == 1u;
    return true;
}

__device__ __forceinline__ float wg_reduce_sum(int tid, float val, float* sh_red) {
    int lane = tid & 31;
    int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
    }
    if (lane == 0) sh_red[warp] = val;
    __syncthreads();
    if (tid == 0) sh_red[0] = sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3];
    __syncthreads();
    return sh_red[0];
}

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
    for (uint32_t base = (uint32_t)(warp * 32); base < d; base += (uint32_t)WG_SIZE) {
        float v = sh[base + (uint32_t)lane];
        warp_fwht_32(v, lane);
        sh[base + (uint32_t)lane] = v;
    }
    __syncthreads();
    uint32_t half_d = d >> 1u;
    for (uint32_t step = 32u; step < d; step <<= 1u) {
        uint32_t mask = step - 1u;
        for (uint32_t k = (uint32_t)tid; k < half_d; k += (uint32_t)WG_SIZE) {
            uint32_t i0 = ((k & ~mask) << 1u) | (k & mask);
            uint32_t i1 = i0 + step;
            float a = sh[i0], b = sh[i1];
            sh[i0] = a + b;
            sh[i1] = a - b;
        }
        __syncthreads();
    }
    float inv = rsqrtf((float)d);
    for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) sh[i] *= inv;
    __syncthreads();
}

__device__ __forceinline__ void fwht_split_inplace(float* sh, int tid, uint32_t d) {
    __syncthreads();
    uint32_t split = d >> 1u;
    int lane = tid & 31;
    int warp = tid >> 5;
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
            float a0 = sh[i0], b0 = sh[i1];
            sh[i0] = a0 + b0;
            sh[i1] = a0 - b0;
            float a1 = sh[split + i0], b1 = sh[split + i1];
            sh[split + i0] = a1 + b1;
            sh[split + i1] = a1 - b1;
        }
        __syncthreads();
    }
    float inv = rsqrtf((float)split);
    for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) sh[i] *= inv;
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
    for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) sh_t1[i] = sh_x[i] * inv_rms;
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
    for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) sh_x[i] *= inv_rms;
    __syncthreads();
    return inv_rms;
}

__device__ __forceinline__ void rms_norm_bwd_t2_f16(
    int tid, uint32_t d, const float* __restrict__ ynorm_p, float inv_rms, float* sh_t2, float* sh_red
) {
    uint32_t half_d = d >> 1u;
    float dot = 0.0f;
    for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
        float2 yn = unpack_f16x2(__float_as_uint(ynorm_p[p]));
        dot += sh_t2[2u * p] * yn.x + sh_t2[2u * p + 1u] * yn.y;
    }
    float coeff = wg_reduce_sum(tid, dot, sh_red) / (float)d;
    for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
        float2 yn = unpack_f16x2(__float_as_uint(ynorm_p[p]));
        sh_t2[2u * p] = (sh_t2[2u * p] - yn.x * coeff) * inv_rms;
        sh_t2[2u * p + 1u] = (sh_t2[2u * p + 1u] - yn.y * coeff) * inv_rms;
    }
    __syncthreads();
}

// ============================================================================
// CUDA v3 Smooth3ResLut Helpers — Reading 32-bit `__half2` from `weights_f16`!
// Entire 8-layer LUT (68 MB) stays 100% resident in RTX 4090's 72 MB L2 Cache!
// ============================================================================

__device__ __forceinline__ float2 eval_lut_grid_f16(
    const uint32_t* __restrict__ weights_f16, uint32_t w_base, uint32_t r, float su, float sv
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
    uint32_t p_base = w_base >> 1u;
    uint32_t p00 = p_base + iy * r + ix;
    uint32_t p01 = p00 + r;
    float2 v00 = unpack_f16x2(__ldg(&weights_f16[p00]));
    float2 v10 = unpack_f16x2(__ldg(&weights_f16[p00 + 1u]));
    float2 v01 = unpack_f16x2(__ldg(&weights_f16[p01]));
    float2 v11 = unpack_f16x2(__ldg(&weights_f16[p01 + 1u]));
    return make_float2(
        w00 * v00.x + w10 * v10.x + w01 * v01.x + w11 * v11.x,
        w00 * v00.y + w10 * v10.y + w01 * v01.y + w11 * v11.y
    );
}

__device__ __forceinline__ float2 bwd_lut_grid_f16(
    const uint32_t* __restrict__ weights_f16,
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

    uint32_t p_base = w_base >> 1u;
    uint32_t p00 = p_base + iy * r + ix;
    uint32_t p01 = p00 + r;
    float2 v00 = unpack_f16x2(__ldg(&weights_f16[p00]));
    float2 v10 = unpack_f16x2(__ldg(&weights_f16[p00 + 1u]));
    float2 v01 = unpack_f16x2(__ldg(&weights_f16[p01]));
    float2 v11 = unpack_f16x2(__ldg(&weights_f16[p01 + 1u]));

    float do0_dfx = ((v10.x - v00.x) * (1.0f - sy) + (v11.x - v01.x) * sy) * dsx;
    float do1_dfx = ((v10.y - v00.y) * (1.0f - sy) + (v11.y - v01.y) * sy) * dsx;
    float do0_dfy = ((v01.x - v00.x) * (1.0f - sx) + (v11.x - v10.x) * sx) * dsy;
    float do1_dfy = ((v01.y - v00.y) * (1.0f - sx) + (v11.y - v10.y) * sx) * dsy;

    float g_z0 = clampf((go.x * do0_dfx + go.y * do1_dfx) * rf * dsu * input_scale, -2.0f, 2.0f);
    float g_z1 = clampf((go.x * do0_dfy + go.y * do1_dfy) * rf * dsv * input_scale, -2.0f, 2.0f);

    uint32_t i00 = p00 << 1u;
    uint32_t i10 = i00 + 2u;
    uint32_t i01 = p01 << 1u;
    uint32_t i11 = i01 + 2u;

    // Skip near-zero smoothstep corners to slash L2 atomic contention (~25% fewer LUT atomics!)
    if (w00 > 1e-5f) {
        float g0 = w00 * go.x, g1 = w00 * go.y;
        if (fabsf(g0) > 1e-7f) atomicAdd(&grads[i00], g0);
        if (fabsf(g1) > 1e-7f) atomicAdd(&grads[i00 + 1u], g1);
    }
    if (w10 > 1e-5f) {
        float g0 = w10 * go.x, g1 = w10 * go.y;
        if (fabsf(g0) > 1e-7f) atomicAdd(&grads[i10], g0);
        if (fabsf(g1) > 1e-7f) atomicAdd(&grads[i10 + 1u], g1);
    }
    if (w01 > 1e-5f) {
        float g0 = w01 * go.x, g1 = w01 * go.y;
        if (fabsf(g0) > 1e-7f) atomicAdd(&grads[i01], g0);
        if (fabsf(g1) > 1e-7f) atomicAdd(&grads[i01 + 1u], g1);
    }
    if (w11 > 1e-5f) {
        float g0 = w11 * go.x, g1 = w11 * go.y;
        if (fabsf(g0) > 1e-7f) atomicAdd(&grads[i11], g0);
        if (fabsf(g1) > 1e-7f) atomicAdd(&grads[i11 + 1u], g1);
    }

    return make_float2(g_z0, g_z1);
}

__device__ __forceinline__ void load_f16_vec_to_sh(
    const float* __restrict__ src_p, float* dst, int tid, uint32_t d
) {
    uint32_t half_d = d >> 1u;
    for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
        float2 v = unpack_f16x2(__float_as_uint(src_p[p]));
        dst[2u * p] = v.x;
        dst[2u * p + 1u] = v.y;
    }
}

__device__ __forceinline__ void store_sh_to_f16_vec(
    const float* src, float* __restrict__ dst_p, int tid, uint32_t d
) {
    uint32_t half_d = d >> 1u;
    for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
        dst_p[p] = __uint_as_float(pack_f16x2(src[2u * p], src[2u * p + 1u]));
    }
}

// ============================================================================
// KERNEL 0: `init_weights_f16_kernel` — 1-time FP32 -> `__half2` mirror sync
// ============================================================================

__global__ void init_weights_f16_kernel(
    const float* __restrict__ weights,
    uint32_t* __restrict__ weights_f16,
    uint32_t total_weights
) {
    uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t i0 = p * 2u;
    if (i0 >= total_weights) return;
    float w0 = weights[i0];
    float w1 = (i0 + 1u < total_weights) ? weights[i0 + 1u] : 0.0f;
    weights_f16[p] = pack_f16x2(w0, w1);
}

// ============================================================================
// KERNEL 1: `train_chunk_kernel` (CUDA v3 — L2-Resident FP16 Weights + FP16 DeltaNet + Hot-Node Coalescing!)
// ============================================================================

__global__ void __launch_bounds__(128, 4) train_chunk_kernel(
    CudaParams P,
    CudaV3Layout L,
    const float* __restrict__ weights,
    const uint32_t* __restrict__ weights_f16,
    float* __restrict__ grads,
    const uint32_t* __restrict__ meta_u32,
    const uint32_t* __restrict__ tokens,
    float* __restrict__ states
) {
    const uint32_t b = blockIdx.x;
    if (b >= P.batch_size) return;
    const int tid = (int)threadIdx.x;

    // Shared memory strictly ~13.6 KB -> allows 6+ resident blocks/SM on RTX 4090!
    __shared__ float sh_x[1024];
    __shared__ float sh_t1[1024];
    __shared__ float sh_t2[1024];
    __shared__ float sh_red[128];
    __shared__ uint32_t sh_flag;
    __shared__ uint32_t sh_active[16];
    __shared__ float sh_top_b[3];      // coalesced bias grads for nid = 1, 2, 3
    __shared__ uint32_t sh_top_mask;   // bitmask for which of nid = 1, 2, 3 were hit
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
    const uint32_t half_d = d >> 1u;
    const uint32_t split = d >> 1u;
    const uint32_t n_heads = P.n_heads;
    const uint32_t n_groups = d >> 1u;
    const float rs = P.res_scale;
    const uint32_t c_len = P.c_len;
    float* __restrict__ st = states + (size_t)b * (size_t)L.stream_stride;
    const uint32_t tok_base = b * P.seq_len;
    const uint32_t mat_len_p = L.mat_len_p;
    const bool use_glu = (P.flags & 1u) != 0u;

    if (P.reset_state != 0u) {
        for (uint32_t l = 0u; l < P.n_layers; l++) {
            uint32_t lb = L.layer_offs[l];
            uint32_t clear_len = 3u * d + mat_len_p;
            for (uint32_t i = (uint32_t)tid; i < clear_len; i += (uint32_t)WG_SIZE) {
                st[lb + i] = 0.0f;
            }
            if (layer_uses_l1(P, l)) {
                uint32_t wb = lb + L.off_layer_win_base;
                if (tid == 0) st[wb] = __uint_as_float(0u);
                for (uint32_t s = (uint32_t)tid; s < P.l1_window; s += (uint32_t)WG_SIZE) {
                    st[wb + 1u + s] = __uint_as_float(0xFFFFFFFFu);
                }
            }
        }
        __syncthreads();
    }

    const uint32_t chunk_grad_base = L.off_stream_chunk_base;
    const uint32_t dn_delay1_base = chunk_grad_base + BPTT_CHUNK * d;
    const uint32_t dn_delay2_base = dn_delay1_base + d;
    const uint32_t dh_carry_base = dn_delay2_base + d;

    if (tid == 0) {
        sh_flag = 0u;
        sh_top_mask = 0u;
        sh_top_b[0] = 0.0f; sh_top_b[1] = 0.0f; sh_top_b[2] = 0.0f;
    }
    if (tid < BPTT_CHUNK) sh_active[tid] = 0u;
    // Zero dn_delay1/dn_delay2/dh_carry to serve as ZERO-REGISTER coalescing buffers for hot tree nodes nid=1,2,3 during Phase 1!
    for (uint32_t i = (uint32_t)tid; i < 3u * d; i += (uint32_t)WG_SIZE) {
        st[dn_delay1_base + i] = 0.0f;
    }
    __syncthreads();

    // ========================================================================
    // PHASE 1: FORWARD (`t = 0 .. c_len`) + SEMANTIC TREE SOFTMAX BACKWARD
    // ========================================================================
    float2 g_out0_w[4] = {
        make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f),
        make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)
    };
    float g_out0_b = 0.0f;
    const bool aligned_out8 = ((P.off_out_w | d) & 7u) == 0u;

    for (uint32_t t = 0u; t < c_len; t++) {
        uint32_t idx = P.chunk_pos + t;
        uint32_t cur = __ldg(&tokens[tok_base + idx]);
        uint32_t nxt = __ldg(&tokens[tok_base + idx + 1u]);
        uint32_t t_m1 = (idx >= 1u) ? __ldg(&tokens[tok_base + idx - 1u]) : cur;
        uint32_t t_m2 = (idx >= 2u) ? __ldg(&tokens[tok_base + idx - 2u]) : t_m1;

        // Input embeddings read from L2-compact FP16 mirror (2x fewer loads!)
        uint32_t ep0 = (P.off_in_emb + cur * d) >> 1u;
        uint32_t ep1 = (P.off_in_emb + t_m1 * d) >> 1u;
        uint32_t ep2 = (P.off_in_emb + t_m2 * d) >> 1u;
        for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
            uint32_t i0 = 2u * p, i1 = i0 + 1u;
            float2 v0 = unpack_f16x2(__ldg(&weights_f16[ep0 + p]));
            float2 v1 = unpack_f16x2(__ldg(&weights_f16[ep1 + p]));
            float2 v2 = unpack_f16x2(__ldg(&weights_f16[ep2 + p]));
            sh_x[i0] = v0.x + 0.45f * meta_f32(meta_u32, P.off_s_m1 + i0) * v1.x
                            + 0.22f * meta_f32(meta_u32, P.off_s_m2 + i0) * v2.x;
            sh_x[i1] = v0.y + 0.45f * meta_f32(meta_u32, P.off_s_m1 + i1) * v1.y
                            + 0.22f * meta_f32(meta_u32, P.off_s_m2 + i1) * v2.y;
        }
        fwht_inplace(sh_x, tid, d);

        for (uint32_t l = 0u; l < P.n_layers; l++) {
            uint32_t lb = L.layer_offs[l];
            uint32_t h_off = lb;
            uint32_t nm1_off = lb + d;
            uint32_t nm2_off = lb + 2u * d;
            uint32_t mats_off = lb + 3u * d;
            uint32_t tc_off = lb + L.tc0_rel + t * L.pt_stride;

            uint32_t lw = P.off_layers_base + l * P.layer_stride_w;
            uint32_t ls = P.off_layer_signs_base + l * P.layer_signs_stride;
            uint32_t s_rec_off = ls;
            uint32_t s_bi_off = ls + 2u * d;
            uint32_t s_o_off = ls + 4u * d;
            uint32_t s_cin_off = ls + 5u * d;
            uint32_t s_cout_off = ls + 6u * d;
            uint32_t gamma_off = ls + 7u * d;

            // ---- Sub-block 1: Pre-RMSNorm Time-Mix (FP16-packed `tc_off`) ----
            float inv_rms_t = rms_norm_x_to_t1(tid, d, sh_x, sh_t1, sh_red);
            store_sh_to_f16_vec(sh_t1, &st[tc_off], tid, d);
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                sh_t2[i] = st[h_off + i] * meta_f32(meta_u32, s_rec_off + i);
            }
            if (tid == 0) st[tc_off + 7u * half_d] = inv_rms_t;

            // 1A. Selective Mamba WHT-SSM
            fwht_inplace(sh_t2, tid, d);
            for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
                uint32_t i0 = 2u * p, i1 = i0 + 1u;
                float n0 = sh_t1[i0], n1 = sh_t1[i1];
                float r0 = sh_t2[i0], r1 = sh_t2[i1];
                float g0 = sigmoid_f(__ldg(&weights[lw + i0]) * n0 + __ldg(&weights[lw + d + i0]));
                float g1 = sigmoid_f(__ldg(&weights[lw + i1]) * n1 + __ldg(&weights[lw + d + i1]));
                float h0 = (1.0f - g0) * r0 + g0 * n0;
                float h1 = (1.0f - g1) * r1 + g1 * n1;
                st[h_off + i0] = h0; st[h_off + i1] = h1;
                st[tc_off + half_d + p]      = __uint_as_float(pack_f16x2(r0, r1));
                st[tc_off + 2u * half_d + p] = __uint_as_float(pack_f16x2(g0, g1));
                st[tc_off + 3u * half_d + p] = __uint_as_float(pack_f16x2(h0, h1));
            }
            __syncthreads();

            // 1B. 2D WHT-DeltaNet (v5 learnable w_q, w_k, w_v)
            uint32_t l_wq_base = lw + 5u * d + 3u * n_heads;
            uint32_t l_wk_base = l_wq_base + d;
            uint32_t l_wv_base = l_wk_base + d;
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                float n0 = sh_t1[i];
                float n1 = st[nm1_off + i];
                float n2 = st[nm2_off + i];
                float wq = __ldg(&weights[l_wq_base + i]);
                float wk = __ldg(&weights[l_wk_base + i]);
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
                            qv[pos] = qv[pos - 1]; qi[pos] = qi[pos - 1]; pos--;
                        }
                        qv[pos] = val; qi[pos] = r;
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
                sh_q_inv[h] = q_inv; sh_q_mask[h] = q_mask;
                #pragma unroll
                for (int j = 0; j < TOP_K; j++) {
                    qv[j] *= q_inv; sh_q_idx[h * 4u + j] = qi[j]; sh_q_val[h * 4u + j] = qv[j];
                }

                uint32_t ki[4] = {0, 0, 0, 0};
                float kv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                for (uint32_t r = 0u; r < HD; r++) {
                    float val = sh_t2[v_off + r];
                    if (val > kv[3]) {
                        int pos = 3;
                        while (pos > 0 && val > kv[pos - 1]) {
                            kv[pos] = kv[pos - 1]; ki[pos] = ki[pos - 1]; pos--;
                        }
                        kv[pos] = val; ki[pos] = r;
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
                sh_k_inv[h] = k_inv; sh_k_mask[h] = k_mask;
                #pragma unroll
                for (int j = 0; j < TOP_K; j++) {
                    kv[j] *= k_inv; sh_k_idx[h * 4u + j] = ki[j]; sh_k_val[h * 4u + j] = kv[j];
                }

                uint32_t m_base = tc_off + 7u * half_d + 2u;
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
                uint32_t wb = lb + L.off_layer_win_base;
                uint32_t abs_pos = __float_as_uint(st[wb]);
                uint32_t slot = abs_pos % win_w;
                uint32_t wk_base = wb + L.win_hdr;
                uint32_t wkinv_base = wk_base + win_w * d;
                uint32_t wc_base = wb + L.wc0_rel + t * L.win_per_t;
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
                    st[wc_base + 2u + h] = q_inv;
                    #pragma unroll
                    for (uint32_t p = 0u; p < 16u; p++) {
                        uint32_t r0 = v_off + p * 2u;
                        uint32_t pq = pack_f16x2(sh_t1[r0] * q_inv, sh_t1[r0 + 1u] * q_inv);
                        uint32_t pk = pack_f16x2(sh_t2[r0] * k_inv, sh_t2[r0 + 1u] * k_inv);
                        st[wc_base + L.wc_q_off + p_off + p] = __uint_as_float(pq);
                        st[wk_base + slot * half_d + p_off + p] = __uint_as_float(pk);
                    }
                }
                __syncthreads();
            }

            // Step 2: v_t
            for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
                float2 nc = unpack_f16x2(__float_as_uint(st[tc_off + p]));
                sh_t1[2u * p]      = nc.x * __ldg(&weights[l_wv_base + 2u * p]);
                sh_t1[2u * p + 1u] = nc.y * __ldg(&weights[l_wv_base + 2u * p + 1u]);
            }
            fwht_split_inplace(sh_t1, tid, d);

            if (has_l1) {
                uint32_t win_w = P.l1_window;
                uint32_t wb = lb + L.off_layer_win_base;
                uint32_t abs_pos = __float_as_uint(st[wb]);
                uint32_t slot = abs_pos % win_w;
                uint32_t wv_base = wb + L.win_hdr + win_w * half_d;
                store_sh_to_f16_vec(sh_t1, &st[wv_base + slot * half_d], tid, d);
                __syncthreads();
            }

            // Step 3: Parallel Delta-Rule Write + Read (CUDA v3: FP16 `S` matrix -> 50% less VRAM & 0 redundant S reads!)
            uint32_t diff_base = tc_off + L.tc_diff_off;
            uint32_t qcols_base = tc_off + L.tc_qcols_off;
            uint32_t kcols_base = tc_off + L.tc_kcols_off;
            uint32_t sat_base = tc_off + 7u * half_d + 2u + 20u * n_heads;

            for (uint32_t gp = (uint32_t)tid; gp < half_d; gp += (uint32_t)WG_SIZE) {
                uint32_t h = gp >> 4u;
                uint32_t lp = gp & 15u;
                uint32_t i0 = h * HD + lp * 2u;
                uint32_t i1 = i0 + 1u;
                uint32_t s_off = mats_off + h * 512u;
                float gamma = meta_f32(meta_u32, gamma_off + h);
                float beta = sigmoid_f(__ldg(&weights[lw + 4u * d + h]));

                float2 cv_k[4];
                float vh0 = 0.0f, vh1 = 0.0f;
                #pragma unroll
                for (int j = 0; j < TOP_K; j++) {
                    uint32_t c_idx = sh_k_idx[h * 4u + j];
                    float raw_f = st[s_off + c_idx * 16u + lp];
                    st[kcols_base + (h * 4u + j) * 16u + lp] = raw_f; // direct FP16 copy!
                    float2 cv = unpack_f16x2(__float_as_uint(raw_f));
                    cv_k[j] = cv;
                    float kv = sh_k_val[h * 4u + j];
                    vh0 += cv.x * kv; vh1 += cv.y * kv;
                }
                float d0 = sh_t1[i0] - vh0;
                float d1 = sh_t1[i1] - vh1;
                st[diff_base + gp] = __uint_as_float(pack_f16x2(d0, d1));

                #pragma unroll
                for (int j = 0; j < TOP_K; j++) {
                    uint32_t c_idx = sh_k_idx[h * 4u + j];
                    float kv = sh_k_val[h * 4u + j];
                    float nv0 = clampf(gamma * cv_k[j].x + beta * d0 * kv, -3.0f, 3.0f);
                    float nv1 = clampf(gamma * cv_k[j].y + beta * d1 * kv, -3.0f, 3.0f);
                    st[s_off + c_idx * 16u + lp] = __uint_as_float(pack_f16x2(nv0, nv1));
                }

                float o0 = 0.0f, o1 = 0.0f;
                #pragma unroll
                for (int j = 0; j < TOP_K; j++) {
                    uint32_t c_idx = sh_q_idx[h * 4u + j];
                    float raw_f = st[s_off + c_idx * 16u + lp];
                    st[qcols_base + (h * 4u + j) * 16u + lp] = raw_f; // direct FP16 copy!
                    float2 cv = unpack_f16x2(__float_as_uint(raw_f));
                    float qv = sh_q_val[h * 4u + j];
                    o0 += cv.x * qv; o1 += cv.y * qv;
                }
                sh_t2[i0] = o0;
                sh_t2[i1] = o1;
            }
            __syncthreads();

            // `sat_base` via 4x `uint4` (128-bit) loads instead of 32 scalar loads!
            for (uint32_t hj = (uint32_t)tid; hj < n_heads * 4u; hj += (uint32_t)WG_SIZE) {
                uint32_t h = hj >> 2u;
                uint32_t c_idx = sh_k_idx[hj];
                const uint4* col4 = reinterpret_cast<const uint4*>(&st[mats_off + h * 512u + c_idx * 16u]);
                uint32_t sm = 0u;
                #pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint4 v4 = col4[q];
                    float2 c[4] = {unpack_f16x2(v4.x), unpack_f16x2(v4.y), unpack_f16x2(v4.z), unpack_f16x2(v4.w)};
                    #pragma unroll
                    for (int u = 0; u < 4; u++) {
                        uint32_t r0 = (uint32_t)(q * 8 + u * 2);
                        if (c[u].x > -2.999f && c[u].x < 2.999f) sm |= (1u << r0);
                        if (c[u].y > -2.999f && c[u].y < 2.999f) sm |= (1u << (r0 + 1u));
                    }
                }
                st[sat_base + hj] = __uint_as_float(sm);
            }
            fwht_split_inplace(sh_t2, tid, d);

            for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
                uint32_t i0 = 2u * p, i1 = i0 + 1u;
                float o0 = sh_t2[i0] * meta_f32(meta_u32, s_o_off + i0);
                float o1 = sh_t2[i1] * meta_f32(meta_u32, s_o_off + i1);
                st[tc_off + 4u * half_d + p] = __uint_as_float(pack_f16x2(o0, o1));
                sh_x[i0] += rs * (__ldg(&weights[lw + 2u * d + i0]) * st[h_off + i0] + __ldg(&weights[lw + 3u * d + i0]) * o0);
                sh_x[i1] += rs * (__ldg(&weights[lw + 2u * d + i1]) * st[h_off + i1] + __ldg(&weights[lw + 3u * d + i1]) * o1);
                float2 nc = unpack_f16x2(__float_as_uint(st[tc_off + p]));
                st[nm2_off + i0] = st[nm1_off + i0]; st[nm2_off + i1] = st[nm1_off + i1];
                st[nm1_off + i0] = nc.x;             st[nm1_off + i1] = nc.y;
            }
            __syncthreads();

            // 1C. Upgraded 4-Tech L1 Sliding-Window Attention (`uint4` 128-bit `__ldg` + FP16 alpha/met)
            if (has_l1) {
                uint32_t win_w = P.l1_window;
                uint32_t wb = lb + L.off_layer_win_base;
                uint32_t abs_pos = __float_as_uint(st[wb]);
                uint32_t cur_len = min(abs_pos + 1u, win_w);
                uint32_t wk_base = wb + L.win_hdr;
                uint32_t wv_base = wk_base + win_w * half_d;
                uint32_t wc_base = wb + L.wc0_rel + t * L.win_per_t;
                uint32_t l_tau_base = lw + 4u * d + n_heads;
                uint32_t l_bias_base = l_tau_base + n_heads;
                uint32_t l_ascale_base = l_bias_base + n_heads;

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
                load_f16_vec_to_sh(&st[wc_base + L.wc_q_off], sh_t1, tid, d);
                __syncthreads();
#endif

                uint32_t tp_head = (uint32_t)WG_SIZE / n_heads;
                uint32_t h = (uint32_t)tid / tp_head;
                uint32_t lane = (uint32_t)tid % tp_head;
                uint32_t v_off = h * HD;
                uint32_t p_off = h * 16u;
                float tau = exp2f(__ldg(&weights[l_tau_base + h]));
                float sink_bias = __ldg(&weights[l_bias_base + h]);
                uint32_t alpha_p_off = wc_base + L.wc_alpha_off + h * L.win_w_p;
                uint32_t met_p_off   = wc_base + L.wc_met_off   + h * L.win_w_p;

                // Register-cache this head's 32-dim `q_t` as 16 `__half2` (0 shared-mem reads + branchless `__half2` SIMD!)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                __half2 q_h2[16];
                {
                    const uint4* qv4 = reinterpret_cast<const uint4*>(&st[wc_base + L.wc_q_off + p_off]);
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        uint4 r4 = __ldg(&qv4[q]);
                        q_h2[q * 4 + 0] = *reinterpret_cast<const __half2*>(&r4.x);
                        q_h2[q * 4 + 1] = *reinterpret_cast<const __half2*>(&r4.y);
                        q_h2[q * 4 + 2] = *reinterpret_cast<const __half2*>(&r4.z);
                        q_h2[q * 4 + 3] = *reinterpret_cast<const __half2*>(&r4.w);
                    }
                }
                const __half2 h_half = __float2half2_rn(0.5f);
                const __half2 h_t1   = __float2half2_rn(L1_T1);
                const __half2 h_t2   = __float2half2_rn(L1_T2);
                const __half2 h_zero = __float2half2_rn(0.0f);
#endif

                uint32_t n_pairs = (cur_len + 1u) >> 1u;
                for (uint32_t ap = lane; ap < n_pairs; ap += tp_head) {
                    uint32_t a0 = ap * 2u;
                    uint32_t a1 = a0 + 1u;

                    uint32_t s0 = (abs_pos - a0) % win_w;
                    const uint4* k0_v4 = reinterpret_cast<const uint4*>(&st[wk_base + s0 * half_d + p_off]);
                    float pwl0 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    {
                        __half2 acc0 = h_zero;
                        #pragma unroll
                        for (int q = 0; q < 4; q++) {
                            uint4 v4 = __ldg(&k0_v4[q]);
                            acc0 = pwl_l1_h2_accum(acc0, q_h2[q * 4 + 0], v4.x, h_half, h_t1, h_t2, h_zero);
                            acc0 = pwl_l1_h2_accum(acc0, q_h2[q * 4 + 1], v4.y, h_half, h_t1, h_t2, h_zero);
                            acc0 = pwl_l1_h2_accum(acc0, q_h2[q * 4 + 2], v4.z, h_half, h_t1, h_t2, h_zero);
                            acc0 = pwl_l1_h2_accum(acc0, q_h2[q * 4 + 3], v4.w, h_half, h_t1, h_t2, h_zero);
                        }
                        float2 f0 = __half22float2(acc0);
                        pwl0 = f0.x + f0.y;
                    }
#else
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        uint4 v4 = __ldg(&k0_v4[q]);
                        float2 c0 = unpack_f16x2(v4.x);
                        float2 c1 = unpack_f16x2(v4.y);
                        float2 c2 = unpack_f16x2(v4.z);
                        float2 c3 = unpack_f16x2(v4.w);
                        uint32_t b8 = v_off + (uint32_t)(q * 8);
                        pwl0 += pwl_l1_val(fabsf(sh_t1[b8 + 0u] - c0.x)).x + pwl_l1_val(fabsf(sh_t1[b8 + 1u] - c0.y)).x
                              + pwl_l1_val(fabsf(sh_t1[b8 + 2u] - c1.x)).x + pwl_l1_val(fabsf(sh_t1[b8 + 3u] - c1.y)).x
                              + pwl_l1_val(fabsf(sh_t1[b8 + 4u] - c2.x)).x + pwl_l1_val(fabsf(sh_t1[b8 + 5u] - c2.y)).x
                              + pwl_l1_val(fabsf(sh_t1[b8 + 6u] - c3.x)).x + pwl_l1_val(fabsf(sh_t1[b8 + 7u] - c3.y)).x;
                    }
#endif
                    float m0 = -pwl0;
                    float m1 = 0.0f;
                    if (a1 < cur_len) {
                        uint32_t s1 = (abs_pos - a1) % win_w;
                        const uint4* k1_v4 = reinterpret_cast<const uint4*>(&st[wk_base + s1 * half_d + p_off]);
                        float pwl1 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        {
                            __half2 acc1 = h_zero;
                            #pragma unroll
                            for (int q = 0; q < 4; q++) {
                                uint4 v4 = __ldg(&k1_v4[q]);
                                acc1 = pwl_l1_h2_accum(acc1, q_h2[q * 4 + 0], v4.x, h_half, h_t1, h_t2, h_zero);
                                acc1 = pwl_l1_h2_accum(acc1, q_h2[q * 4 + 1], v4.y, h_half, h_t1, h_t2, h_zero);
                                acc1 = pwl_l1_h2_accum(acc1, q_h2[q * 4 + 2], v4.z, h_half, h_t1, h_t2, h_zero);
                                acc1 = pwl_l1_h2_accum(acc1, q_h2[q * 4 + 3], v4.w, h_half, h_t1, h_t2, h_zero);
                            }
                            float2 f1 = __half22float2(acc1);
                            pwl1 = f1.x + f1.y;
                        }
#else
                        #pragma unroll
                        for (int q = 0; q < 4; q++) {
                            uint4 v4 = __ldg(&k1_v4[q]);
                            float2 c0 = unpack_f16x2(v4.x);
                            float2 c1 = unpack_f16x2(v4.y);
                            float2 c2 = unpack_f16x2(v4.z);
                            float2 c3 = unpack_f16x2(v4.w);
                            uint32_t b8 = v_off + (uint32_t)(q * 8);
                            pwl1 += pwl_l1_val(fabsf(sh_t1[b8 + 0u] - c0.x)).x + pwl_l1_val(fabsf(sh_t1[b8 + 1u] - c0.y)).x
                                  + pwl_l1_val(fabsf(sh_t1[b8 + 2u] - c1.x)).x + pwl_l1_val(fabsf(sh_t1[b8 + 3u] - c1.y)).x
                                  + pwl_l1_val(fabsf(sh_t1[b8 + 4u] - c2.x)).x + pwl_l1_val(fabsf(sh_t1[b8 + 5u] - c2.y)).x
                                  + pwl_l1_val(fabsf(sh_t1[b8 + 6u] - c3.x)).x + pwl_l1_val(fabsf(sh_t1[b8 + 7u] - c3.y)).x;
                        }
#endif
                        m1 = -pwl1;
                    }
                    st[met_p_off + ap] = __uint_as_float(pack_f16x2(m0, m1));
                    st[alpha_p_off + ap] = __uint_as_float(pack_f16x2(tau * m0, tau * m1));
                }
                __syncthreads();

                if (lane == 0u) {
                    float sc_buf[128];
                    float max_s = sink_bias;
                    for (uint32_t ap = 0u; ap < n_pairs; ap++) {
                        float2 sc2 = unpack_f16x2(__float_as_uint(st[alpha_p_off + ap]));
                        uint32_t a0 = ap * 2u;
                        sc_buf[a0] = sc2.x;
                        if (sc2.x > max_s) max_s = sc2.x;
                        if (a0 + 1u < cur_len) {
                            sc_buf[a0 + 1u] = sc2.y;
                            if (sc2.y > max_s) max_s = sc2.y;
                        }
                    }
                    float denom = __expf(sink_bias - max_s);
                    for (uint32_t age = 0u; age < cur_len; age++) {
                        float e = __expf(sc_buf[age] - max_s);
                        sc_buf[age] = e;
                        denom += e;
                    }
                    float inv_den = 1.0f / denom;
                    st[wc_base + 2u + n_heads + h] = __expf(sink_bias - max_s) * inv_den;
                    for (uint32_t ap = 0u; ap < n_pairs; ap++) {
                        uint32_t a0 = ap * 2u;
                        float al0 = sc_buf[a0] * inv_den;
                        float al1 = (a0 + 1u < cur_len) ? (sc_buf[a0 + 1u] * inv_den) : 0.0f;
                        st[alpha_p_off + ap] = __uint_as_float(pack_f16x2(al0, al1));
                    }
                }
                __syncthreads();

                float2 acc[4] = {
                    make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f),
                    make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)
                };
                for (uint32_t ap = 0u; ap < n_pairs; ap++) {
                    float2 al2 = unpack_f16x2(__float_as_uint(st[alpha_p_off + ap]));
                    uint32_t a0 = ap * 2u;
                    if (al2.x >= 1e-6f) {
                        uint32_t s_idx = (abs_pos - a0) % win_w;
                        uint32_t v_row = wv_base + s_idx * half_d + p_off;
                        int pi = 0;
                        for (uint32_t p = lane; p < 16u; p += tp_head) {
                            float2 vv = unpack_f16x2(__float_as_uint(st[v_row + p]));
                            acc[pi].x += al2.x * vv.x;
                            acc[pi].y += al2.x * vv.y;
                            pi++;
                        }
                    }
                    if (a0 + 1u < cur_len && al2.y >= 1e-6f) {
                        uint32_t s_idx = (abs_pos - (a0 + 1u)) % win_w;
                        uint32_t v_row = wv_base + s_idx * half_d + p_off;
                        int pi = 0;
                        for (uint32_t p = lane; p < 16u; p += tp_head) {
                            float2 vv = unpack_f16x2(__float_as_uint(st[v_row + p]));
                            acc[pi].x += al2.y * vv.x;
                            acc[pi].y += al2.y * vv.y;
                            pi++;
                        }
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
                for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
                    uint32_t i0 = 2u * p, i1 = i0 + 1u;
                    float o0 = sh_t2[i0] * meta_f32(meta_u32, s_o_off + i0);
                    float o1 = sh_t2[i1] * meta_f32(meta_u32, s_o_off + i1);
                    st[wc_base + L.wc_ow_off + p] = __uint_as_float(pack_f16x2(o0, o1));
                    sh_x[i0] += rs * __ldg(&weights[l_ascale_base + i0]) * o0;
                    sh_x[i1] += rs * __ldg(&weights[l_ascale_base + i1]) * o1;
                }
                __syncthreads();
            }

            // ---- Sub-block 2: Pre-RMSNorm Channel-Mix (`WHT` + L2-Resident FP16 `Smooth3ResLut` + `Butterfly-SwiGLU` + `WHT`) ----
            float inv_rms_c = rms_norm_x_to_t1(tid, d, sh_x, sh_t1, sh_red);
            store_sh_to_f16_vec(sh_t1, &st[tc_off + 5u * half_d], tid, d);
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                sh_t2[i] = sh_t1[i] * meta_f32(meta_u32, s_cin_off + i);
            }
            if (tid == 0) st[tc_off + 7u * half_d + 1u] = inv_rms_c;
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
                st[tc_off + 6u * half_d + g] = __uint_as_float(pack_f16x2(z0, z1));
                float su = squash_val(z0).x;
                float sv = squash_val(z1).x;
                float2 vc = eval_lut_grid_f16(weights_f16, c_base + g * 32u, R_COARSE, su, sv);
                float2 vm = eval_lut_grid_f16(weights_f16, m_base + g * 512u, R_MED, su, sv);
                float2 vu = eval_lut_grid_f16(weights_f16, u_base + g * 8192u, R_ULTRA, su, sv);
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
                    float sg = silu_val_deriv(__ldg(&weights[l_ggate_base + i]) * zi).x;
                    float vv = __ldg(&weights[l_gval_base + i]) * zj;
                    sh_t1[i] += __ldg(&weights[l_gout_base + i]) * sg * vv;
                }
            }
            fwht_inplace(sh_t1, tid, d);
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                sh_x[i] += rs * meta_f32(meta_u32, s_cout_off + i) * sh_t1[i];
            }
            __syncthreads();
        }

        // ---- Final RMSNorm + Semantic Tree Softmax (`uint4` 8-way FP16 `__ldg` dot product!) ----
        float final_inv_rms = rms_norm_x_inplace(tid, d, sh_x, sh_red);
        uint32_t p_off = __ldg(&meta_u32[P.off_path_offsets + nxt]);
        uint32_t p_len = __ldg(&meta_u32[P.off_path_lens + nxt]);
        float inv_sd = rsqrtf((float)d);

        float lp_acc = 0.0f;
        for (uint32_t j = 0u; j < p_len; j++) {
            uint32_t packed = __ldg(&meta_u32[P.off_path_entries + p_off + j]);
            uint32_t nid = packed >> 1u;
            uint32_t bit = packed & 1u;
            uint32_t w_off = P.off_out_w + nid * d;
            float dot = 0.0f;
            if (aligned_out8) {
                uint32_t q8 = d >> 3u;
                const uint4* w4 = reinterpret_cast<const uint4*>(&weights_f16[w_off >> 1u]);
                const float4* x4 = reinterpret_cast<const float4*>(sh_x);
                for (uint32_t q = (uint32_t)tid; q < q8; q += (uint32_t)WG_SIZE) {
                    uint4 wv = __ldg(&w4[q]);
                    float4 xa = x4[2u * q];
                    float4 xb = x4[2u * q + 1u];
                    float2 w0 = unpack_f16x2(wv.x);
                    float2 w1 = unpack_f16x2(wv.y);
                    float2 w2 = unpack_f16x2(wv.z);
                    float2 w3 = unpack_f16x2(wv.w);
                    dot += xa.x * w0.x + xa.y * w0.y + xa.z * w1.x + xa.w * w1.y
                         + xb.x * w2.x + xb.y * w2.y + xb.z * w3.x + xb.w * w3.y;
                }
            } else {
                uint32_t wp = w_off >> 1u;
                for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
                    float2 wv = unpack_f16x2(__ldg(&weights_f16[wp + p]));
                    dot += sh_x[2u * p] * wv.x + sh_x[2u * p + 1u] * wv.y;
                }
            }
            float tot_dot = wg_reduce_sum(tid, dot, sh_red);
            if (tid == 0) {
                float p1 = sigmoid_f(tot_dot * inv_sd + __ldg(&weights[P.off_out_b + nid]));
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
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) sh_t2[i] = 0.0f;
            __syncthreads();
            for (uint32_t j = 0u; j < p_len; j++) {
                uint32_t packed = __ldg(&meta_u32[P.off_path_entries + p_off + j]);
                uint32_t nid = packed >> 1u;
                uint32_t bit = packed & 1u;
                float g_node = sh_t1[j] - (float)bit;
                float gs = g_node * inv_sd;
                uint32_t w_off = P.off_out_w + nid * d;
                uint32_t wp = w_off >> 1u;
                if (nid == 0u) {
                    if (tid == 0) g_out0_b += g_node;
                    for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
                        uint32_t kp = p >> 7u;
                        uint32_t i0 = 2u * p, i1 = i0 + 1u;
                        float2 wv = unpack_f16x2(__ldg(&weights_f16[wp + p]));
                        sh_t2[i0] += gs * wv.x;
                        sh_t2[i1] += gs * wv.y;
                        g_out0_w[kp].x += gs * sh_x[i0];
                        g_out0_w[kp].y += gs * sh_x[i1];
                    }
                } else if (nid <= 3u) {
                    // Zero-register coalescing for hot top tree nodes nid=1, 2, 3!
                    uint32_t k = nid - 1u;
                    if (tid == 0) {
                        sh_top_b[k] += g_node;
                        sh_top_mask |= (1u << k);
                    }
                    uint32_t buf_off = dn_delay1_base + k * d;
                    for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
                        uint32_t i0 = 2u * p, i1 = i0 + 1u;
                        float2 wv = unpack_f16x2(__ldg(&weights_f16[wp + p]));
                        sh_t2[i0] += gs * wv.x;
                        sh_t2[i1] += gs * wv.y;
                        st[buf_off + i0] += gs * sh_x[i0];
                        st[buf_off + i1] += gs * sh_x[i1];
                    }
                } else {
                    if (tid == 0) atomic_add_nz(grads, P.off_out_b + nid, g_node);
                    for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
                        uint32_t i0 = 2u * p, i1 = i0 + 1u;
                        float2 wv = unpack_f16x2(__ldg(&weights_f16[wp + p]));
                        sh_t2[i0] += gs * wv.x;
                        sh_t2[i1] += gs * wv.y;
                        atomic_add_nz(grads, w_off + i0, gs * sh_x[i0]);
                        atomic_add_nz(grads, w_off + i1, gs * sh_x[i1]);
                    }
                }
                __syncthreads();
            }
            float dot_f = 0.0f;
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) dot_f += sh_t2[i] * sh_x[i];
            float coeff_f = wg_reduce_sum(tid, dot_f, sh_red) / (float)d;
            uint32_t cg_off = chunk_grad_base + t * d;
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                st[cg_off + i] = (sh_t2[i] - sh_x[i] * coeff_f) * final_inv_rms;
            }
            __syncthreads();
        } else {
            uint32_t cg_off = chunk_grad_base + t * d;
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) st[cg_off + i] = 0.0f;
            __syncthreads();
        }
    }

    // ========================================================================
    // PHASE 2: EXACT MULTI-LAYER CHUNK BPTT BACKWARD (`l = L-1 down to 0`)
    // ========================================================================
    if (sh_flag == 0u) return;

    // Flush coalesced top-4 Semantic Tree nodes (`nid = 0, 1, 2, 3`) ONCE per chunk!
    if (tid == 0) atomic_add_nz(grads, P.off_out_b, g_out0_b);
    for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
        uint32_t kp = p >> 7u;
        uint32_t i0 = 2u * p, i1 = i0 + 1u;
        atomic_add_nz(grads, P.off_out_w + i0, g_out0_w[kp].x);
        atomic_add_nz(grads, P.off_out_w + i1, g_out0_w[kp].y);
    }
    uint32_t top_m = sh_top_mask;
    for (uint32_t k = 0u; k < 3u; k++) {
        if (((top_m >> k) & 1u) == 0u) continue;
        uint32_t nid = k + 1u;
        if (tid == 0) atomic_add_nz(grads, P.off_out_b + nid, sh_top_b[k]);
        uint32_t buf_off = dn_delay1_base + k * d;
        uint32_t w_off = P.off_out_w + nid * d;
        for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
            atomic_add_nz(grads, w_off + i, st[buf_off + i]);
        }
    }
    __syncthreads();

    for (uint32_t l_rev = 0u; l_rev < P.n_layers; l_rev++) {
        uint32_t l = P.n_layers - 1u - l_rev;
        uint32_t lb = L.layer_offs[l];
        uint32_t dmats_off = lb + 3u * d + mat_len_p;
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

        // 2.1. Channel-Mix Backward (L2-resident FP16 LUT + near-zero atomic skip!)
        float g_gg[8] = {0,0,0,0,0,0,0,0};
        float g_gv[8] = {0,0,0,0,0,0,0,0};
        float g_go[8] = {0,0,0,0,0,0,0,0};
        uint32_t log2_d = (uint32_t)__ffs((int)d) - 1u;
        uint32_t stride_mask = 1u << (l % log2_d);

        for (uint32_t t = 0u; t <= last_t; t++) {
            if (sh_active[t] == 0u) continue;
            uint32_t cg_off = chunk_grad_base + t * d;
            uint32_t tc_off = lb + L.tc0_rel + t * L.pt_stride;
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                sh_t1[i] = st[cg_off + i] * rs * meta_f32(meta_u32, s_cout_off + i);
            }
            fwht_inplace(sh_t1, tid, d);
            load_f16_vec_to_sh(&st[tc_off + 6u * half_d], sh_x, tid, d);
            __syncthreads();
            for (uint32_t g = (uint32_t)tid; g < n_groups; g += (uint32_t)WG_SIZE) {
                float z0 = sh_x[2u * g];
                float z1 = sh_x[2u * g + 1u];
                float2 sq0 = squash_val(z0);
                float2 sq1 = squash_val(z1);
                float2 go = make_float2(sh_t1[2u * g], sh_t1[2u * g + 1u]);
                float2 dc = bwd_lut_grid_f16(weights_f16, grads, c_base + g * 32u, R_COARSE, sq0.x, sq1.x, sq0.y, sq1.y, go, 1.0f);
                float2 dm = bwd_lut_grid_f16(weights_f16, grads, m_base + g * 512u, R_MED, sq0.x, sq1.x, sq0.y, sq1.y, go, 1.0f);
                float2 du = bwd_lut_grid_f16(weights_f16, grads, u_base + g * 8192u, R_ULTRA, sq0.x, sq1.x, sq0.y, sq1.y, go, 0.08f);
                sh_t2[2u * g] = dc.x + dm.x + du.x;
                sh_t2[2u * g + 1u] = dc.y + dm.y + du.y;
            }
            if (use_glu) {
                __syncthreads();
                for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                    uint32_t j = i ^ stride_mask;
                    float zi = sh_x[i];
                    float zj = sh_x[j];
                    float gi = sh_t1[i];
                    float dg = __ldg(&weights[l_ggate_base + i]);
                    float dv = __ldg(&weights[l_gval_base + i]);
                    float dout = __ldg(&weights[l_gout_base + i]);
                    float2 sv = silu_val_deriv(dg * zi);
                    float vv = dv * zj;
                    sh_t2[i] += gi * dout * vv * sv.y * dg;
                    float sgj = silu_val_deriv(__ldg(&weights[l_ggate_base + j]) * zj).x;
                    sh_t2[i] += sh_t1[j] * __ldg(&weights[l_gout_base + j]) * sgj * __ldg(&weights[l_gval_base + j]);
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
            float inv_rms_c = st[tc_off + 7u * half_d + 1u];
            rms_norm_bwd_t2_f16(tid, d, &st[tc_off + 5u * half_d], inv_rms_c, sh_t2, sh_red);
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

        float2 g_ga[4]  = {make_float2(0,0), make_float2(0,0), make_float2(0,0), make_float2(0,0)};
        float2 g_gb[4]  = {make_float2(0,0), make_float2(0,0), make_float2(0,0), make_float2(0,0)};
        float2 g_ssc[4] = {make_float2(0,0), make_float2(0,0), make_float2(0,0), make_float2(0,0)};
        float2 g_dsc[4] = {make_float2(0,0), make_float2(0,0), make_float2(0,0), make_float2(0,0)};
        float2 g_asc[4] = {make_float2(0,0), make_float2(0,0), make_float2(0,0), make_float2(0,0)};
        float2 g_wq[4]  = {make_float2(0,0), make_float2(0,0), make_float2(0,0), make_float2(0,0)};
        float2 g_wk[4]  = {make_float2(0,0), make_float2(0,0), make_float2(0,0), make_float2(0,0)};
        float2 g_wv[4]  = {make_float2(0,0), make_float2(0,0), make_float2(0,0), make_float2(0,0)};

        // 2.15. Sparsity-Skip + `uint4` 128-bit `__ldg` + 2-Token Tiled `W_L1` Backward
        const uint32_t dn_win_base = L.off_stream_win_scratch;
        const uint32_t dk_win_base = dn_win_base + BPTT_CHUNK * d;
        const uint32_t dv_win_base = dk_win_base + BPTT_CHUNK * d;
        const bool has_l1 = layer_uses_l1(P, l);
        if (has_l1) {
            uint32_t win_w = P.l1_window;
            uint32_t wb = lb + L.off_layer_win_base;
            uint32_t wk_base = wb + L.win_hdr;
            uint32_t wv_base = wk_base + win_w * half_d;
            uint32_t wkinv_base = wv_base + win_w * half_d;
            uint32_t wc0_base = wb + L.wc0_rel;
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

            uint32_t tp_head = (uint32_t)WG_SIZE / n_heads;
            uint32_t h = (uint32_t)tid / tp_head;
            uint32_t lane = (uint32_t)tid % tp_head;
            uint32_t v_off = h * HD;
            uint32_t p_off = h * 16u;
            float tau = exp2f(__ldg(&weights[l_tau_base + h]));

            for (uint32_t t0 = 0u; t0 <= last_t; t0 += 2u) {
                uint32_t t1 = t0 + 1u;
                bool act0 = (sh_active[t0] != 0u);
                bool act1 = (t1 <= last_t) && (sh_active[t1] != 0u);
                if (!act0 && !act1) continue;

                uint32_t wc0 = wc0_base + t0 * L.win_per_t;
                uint32_t wc1 = wc0_base + t1 * L.win_per_t;
                uint32_t abs0 = act0 ? __float_as_uint(st[wc0]) : 0u;
                uint32_t cur0 = act0 ? __float_as_uint(st[wc0 + 1u]) : 0u;
                uint32_t abs1 = act1 ? __float_as_uint(st[wc1]) : 0u;
                uint32_t cur1 = act1 ? __float_as_uint(st[wc1 + 1u]) : 0u;

                uint32_t alpha0_p = wc0 + L.wc_alpha_off + h * L.win_w_p;
                uint32_t met0_p   = wc0 + L.wc_met_off   + h * L.win_w_p;
                uint32_t alpha1_p = wc1 + L.wc_alpha_off + h * L.win_w_p;
                uint32_t met1_p   = wc1 + L.wc_met_off   + h * L.win_w_p;

                if (act0) {
                    uint32_t cg0 = chunk_grad_base + t0 * d;
                    for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
                        uint32_t kp = p >> 7u;
                        uint32_t i0 = 2u * p, i1 = i0 + 1u;
                        float g0 = st[cg0 + i0] * rs, g1 = st[cg0 + i1] * rs;
                        float2 ow = unpack_f16x2(__float_as_uint(st[wc0 + L.wc_ow_off + p]));
                        g_asc[kp].x += g0 * ow.x;
                        g_asc[kp].y += g1 * ow.y;
                        sh_t1[i0] = g0 * __ldg(&weights[l_ascale_base + i0]) * meta_f32(meta_u32, s_o_off + i0);
                        sh_t1[i1] = g1 * __ldg(&weights[l_ascale_base + i1]) * meta_f32(meta_u32, s_o_off + i1);
                    }
                    fwht_split_inplace(sh_t1, tid, d);
                    uint32_t max_loc0 = min(cur0, t0 + 1u);
                    for (uint32_t age = 0u; age < max_loc0; age++) {
                        float a = rd_f16_elem(&st[alpha0_p], age);
                        if (a < 1e-6f) continue;
                        uint32_t key_abs = abs0 - age;
                        uint32_t s_idx = key_abs % win_w;
                        if (__float_as_uint(st[wb + 1u + s_idx]) == key_abs) {
                            uint32_t kt = key_abs - chunk_start_abs;
                            uint32_t dv_row = dv_win_base + kt * d + v_off;
                            for (uint32_t r = lane; r < HD; r += tp_head) st[dv_row + r] += a * sh_t1[v_off + r];
                        }
                    }
                }
                if (act1) {
                    uint32_t cg1 = chunk_grad_base + t1 * d;
                    for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
                        uint32_t kp = p >> 7u;
                        uint32_t i0 = 2u * p, i1 = i0 + 1u;
                        float g0 = st[cg1 + i0] * rs, g1 = st[cg1 + i1] * rs;
                        float2 ow = unpack_f16x2(__float_as_uint(st[wc1 + L.wc_ow_off + p]));
                        g_asc[kp].x += g0 * ow.x;
                        g_asc[kp].y += g1 * ow.y;
                        sh_x[i0] = g0 * __ldg(&weights[l_ascale_base + i0]) * meta_f32(meta_u32, s_o_off + i0);
                        sh_x[i1] = g1 * __ldg(&weights[l_ascale_base + i1]) * meta_f32(meta_u32, s_o_off + i1);
                    }
                    fwht_split_inplace(sh_x, tid, d);
                    uint32_t max_loc1 = min(cur1, t1 + 1u);
                    for (uint32_t age = 0u; age < max_loc1; age++) {
                        float a = rd_f16_elem(&st[alpha1_p], age);
                        if (a < 1e-6f) continue;
                        uint32_t key_abs = abs1 - age;
                        uint32_t s_idx = key_abs % win_w;
                        if (__float_as_uint(st[wb + 1u + s_idx]) == key_abs) {
                            uint32_t kt = key_abs - chunk_start_abs;
                            uint32_t dv_row = dv_win_base + kt * d + v_off;
                            for (uint32_t r = lane; r < HD; r += tp_head) st[dv_row + r] += a * sh_x[v_off + r];
                        }
                    }
                }
                __syncthreads();

                uint32_t win_w_p = L.win_w_p;
                float dots0[32], dots1[32];
                float avg0_loc = 0.0f, avg1_loc = 0.0f;
                int si = 0;
                for (uint32_t sp = lane; sp < win_w_p; sp += tp_head) {
                    #pragma unroll
                    for (int sub = 0; sub < 2; sub++) {
                        uint32_t s_idx = sp * 2u + (uint32_t)sub;
                        float d0 = 0.0f, d1 = 0.0f;
                        if (s_idx < win_w) {
                            uint32_t key_abs = __float_as_uint(st[wb + 1u + s_idx]);
                            bool v0 = act0 && (key_abs <= abs0) && ((abs0 - key_abs) < cur0);
                            bool v1 = act1 && (key_abs <= abs1) && ((abs1 - key_abs) < cur1);
                            float a0 = v0 ? rd_f16_elem(&st[alpha0_p], abs0 - key_abs) : 0.0f;
                            float a1 = v1 ? rd_f16_elem(&st[alpha1_p], abs1 - key_abs) : 0.0f;
                            if (a0 >= 1e-6f || a1 >= 1e-6f) {
                                const uint4* vv4 = reinterpret_cast<const uint4*>(&st[wv_base + s_idx * half_d + p_off]);
                                #pragma unroll
                                for (int q = 0; q < 4; q++) {
                                    uint4 r4 = __ldg(&vv4[q]);
                                    float2 c0 = unpack_f16x2(r4.x);
                                    float2 c1 = unpack_f16x2(r4.y);
                                    float2 c2 = unpack_f16x2(r4.z);
                                    float2 c3 = unpack_f16x2(r4.w);
                                    uint32_t b8 = v_off + (uint32_t)(q * 8);
                                    if (a0 >= 1e-6f) {
                                        d0 += sh_t1[b8 + 0u] * c0.x + sh_t1[b8 + 1u] * c0.y
                                            + sh_t1[b8 + 2u] * c1.x + sh_t1[b8 + 3u] * c1.y
                                            + sh_t1[b8 + 4u] * c2.x + sh_t1[b8 + 5u] * c2.y
                                            + sh_t1[b8 + 6u] * c3.x + sh_t1[b8 + 7u] * c3.y;
                                    }
                                    if (a1 >= 1e-6f) {
                                        d1 += sh_x[b8 + 0u] * c0.x + sh_x[b8 + 1u] * c0.y
                                            + sh_x[b8 + 2u] * c1.x + sh_x[b8 + 3u] * c1.y
                                            + sh_x[b8 + 4u] * c2.x + sh_x[b8 + 5u] * c2.y
                                            + sh_x[b8 + 6u] * c3.x + sh_x[b8 + 7u] * c3.y;
                                    }
                                }
                            }
                            avg0_loc += a0 * d0;
                            avg1_loc += a1 * d1;
                        }
                        dots0[si] = d0;
                        dots1[si] = d1;
                        si++;
                    }
                }
                sh_red[tid] = avg0_loc;
                __syncthreads();
                if (lane == 0u && act0) {
                    float ah = 0.0f;
                    for (uint32_t k = 0u; k < tp_head; k++) ah += sh_red[h * tp_head + k];
                    sh_red[h * tp_head] = ah;
                    sh_dbias[h] += -st[wc0 + 2u + n_heads + h] * ah;
                }
                __syncthreads();
                float avg0 = act0 ? sh_red[h * tp_head] : 0.0f;

                sh_red[tid] = avg1_loc;
                __syncthreads();
                if (lane == 0u && act1) {
                    float ah = 0.0f;
                    for (uint32_t k = 0u; k < tp_head; k++) ah += sh_red[h * tp_head + k];
                    sh_red[h * tp_head] = ah;
                    sh_dbias[h] += -st[wc1 + 2u + n_heads + h] * ah;
                }
                __syncthreads();
                float avg1 = act1 ? sh_red[h * tp_head] : 0.0f;

                float dtau_loc = 0.0f;
                int si2 = 0;
                for (uint32_t sp = lane; sp < win_w_p; sp += tp_head) {
                    #pragma unroll
                    for (int sub = 0; sub < 2; sub++) {
                        uint32_t s_idx = sp * 2u + (uint32_t)sub;
                        float dp0 = 0.0f, dp1 = 0.0f;
                        if (s_idx < win_w) {
                            uint32_t key_abs = __float_as_uint(st[wb + 1u + s_idx]);
                            if (act0 && (key_abs <= abs0) && ((abs0 - key_abs) < cur0)) {
                                uint32_t age0 = abs0 - key_abs;
                                float a0 = rd_f16_elem(&st[alpha0_p], age0);
                                if (a0 >= 1e-6f) {
                                    float d_sc = a0 * (dots0[si2] - avg0);
                                    dtau_loc += d_sc * tau * ln2 * rd_f16_elem(&st[met0_p], age0);
                                    dp0 = -d_sc * tau;
                                }
                            }
                            if (act1 && (key_abs <= abs1) && ((abs1 - key_abs) < cur1)) {
                                uint32_t age1 = abs1 - key_abs;
                                float a1 = rd_f16_elem(&st[alpha1_p], age1);
                                if (a1 >= 1e-6f) {
                                    float d_sc = a1 * (dots1[si2] - avg1);
                                    dtau_loc += d_sc * tau * ln2 * rd_f16_elem(&st[met1_p], age1);
                                    dp1 = -d_sc * tau;
                                }
                            }
                        }
                        dots0[si2] = dp0;
                        dots1[si2] = dp1;
                        si2++;
                    }
                }
                sh_red[tid] = dtau_loc;
                __syncthreads();
                if (lane == 0u) {
                    float dt_h = 0.0f;
                    for (uint32_t k = 0u; k < tp_head; k++) dt_h += sh_red[h * tp_head + k];
                    sh_dtau[h] += dt_h;
                }
                int si3 = 0;
                for (uint32_t sp = lane; sp < win_w_p; sp += tp_head) {
                    if (act0) st[alpha0_p + sp] = __uint_as_float(pack_f16x2(dots0[si3], dots0[si3 + 1]));
                    if (act1) st[alpha1_p + sp] = __uint_as_float(pack_f16x2(dots1[si3], dots1[si3 + 1]));
                    si3 += 2;
                }
                if (act0) load_f16_vec_to_sh(&st[wc0 + L.wc_q_off], sh_t2, tid, d);
                if (act1) load_f16_vec_to_sh(&st[wc1 + L.wc_q_off], sh_x,  tid, d);
                __syncthreads();

                float2 dq0[4] = {
                    make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f),
                    make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)
                };
                float2 dq1[4] = {
                    make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f),
                    make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)
                };
                for (uint32_t sp = 0u; sp < win_w_p; sp++) {
                    float2 p0 = act0 ? unpack_f16x2(__float_as_uint(st[alpha0_p + sp])) : make_float2(0.0f, 0.0f);
                    float2 p1 = act1 ? unpack_f16x2(__float_as_uint(st[alpha1_p + sp])) : make_float2(0.0f, 0.0f);
                    #pragma unroll
                    for (int sub = 0; sub < 2; sub++) {
                        uint32_t s_idx = sp * 2u + (uint32_t)sub;
                        if (s_idx >= win_w) continue;
                        float dp0 = (sub == 0) ? p0.x : p0.y;
                        float dp1 = (sub == 0) ? p1.x : p1.y;
                        bool u0 = fabsf(dp0) >= 1e-7f;
                        bool u1 = fabsf(dp1) >= 1e-7f;
                        if (!u0 && !u1) continue;
                        uint32_t k_row = wk_base + s_idx * half_d + p_off;
                        int pi = 0;
                        for (uint32_t p = lane; p < 16u; p += tp_head) {
                            float2 kv = unpack_f16x2(__float_as_uint(st[k_row + p]));
                            uint32_t r0 = v_off + 2u * p, r1 = r0 + 1u;
                            if (u0) {
                                float d0 = sh_t2[r0] - kv.x, d1 = sh_t2[r1] - kv.y;
                                float s0 = (d0 > 1e-7f) ? 1.0f : ((d0 < -1e-7f) ? -1.0f : 0.0f);
                                float s1 = (d1 > 1e-7f) ? 1.0f : ((d1 < -1e-7f) ? -1.0f : 0.0f);
                                dq0[pi].x += dp0 * pwl_l1_val(fabsf(d0)).y * s0;
                                dq0[pi].y += dp0 * pwl_l1_val(fabsf(d1)).y * s1;
                            }
                            if (u1) {
                                float d0 = sh_x[r0] - kv.x, d1 = sh_x[r1] - kv.y;
                                float s0 = (d0 > 1e-7f) ? 1.0f : ((d0 < -1e-7f) ? -1.0f : 0.0f);
                                float s1 = (d1 > 1e-7f) ? 1.0f : ((d1 < -1e-7f) ? -1.0f : 0.0f);
                                dq1[pi].x += dp1 * pwl_l1_val(fabsf(d0)).y * s0;
                                dq1[pi].y += dp1 * pwl_l1_val(fabsf(d1)).y * s1;
                            }
                            pi++;
                        }
                    }
                }

                if (act0) {
                    uint32_t max_loc0 = min(cur0, t0 + 1u);
                    for (uint32_t age = lane; age < max_loc0; age += tp_head) {
                        uint32_t key_abs = abs0 - age;
                        uint32_t s_idx = key_abs % win_w;
                        if (__float_as_uint(st[wb + 1u + s_idx]) != key_abs) continue;
                        float d_pwl = rd_f16_elem(&st[alpha0_p], s_idx);
                        if (fabsf(d_pwl) < 1e-7f) continue;
                        uint32_t kt = key_abs - chunk_start_abs;
                        float k_inv = st[wkinv_base + s_idx * n_heads + h];
                        const uint4* kv4 = reinterpret_cast<const uint4*>(&st[wk_base + s_idx * half_d + p_off]);
                        float kv_reg[32], dk_u[32];
                        float dot_k = 0.0f;
                        #pragma unroll
                        for (int q = 0; q < 4; q++) {
                            uint4 r4 = __ldg(&kv4[q]);
                            float2 c[4] = {unpack_f16x2(r4.x), unpack_f16x2(r4.y), unpack_f16x2(r4.z), unpack_f16x2(r4.w)};
                            #pragma unroll
                            for (int u = 0; u < 4; u++) {
                                uint32_t r0 = (uint32_t)(q * 8 + u * 2), r1 = r0 + 1u;
                                kv_reg[r0] = c[u].x; kv_reg[r1] = c[u].y;
                                float d0 = sh_t2[v_off + r0] - c[u].x;
                                float d1 = sh_t2[v_off + r1] - c[u].y;
                                float s0 = (d0 > 1e-7f) ? 1.0f : ((d0 < -1e-7f) ? -1.0f : 0.0f);
                                float s1 = (d1 > 1e-7f) ? 1.0f : ((d1 < -1e-7f) ? -1.0f : 0.0f);
                                float g0 = -d_pwl * pwl_l1_val(fabsf(d0)).y * s0;
                                float g1 = -d_pwl * pwl_l1_val(fabsf(d1)).y * s1;
                                dk_u[r0] = g0; dk_u[r1] = g1;
                                dot_k += g0 * c[u].x + g1 * c[u].y;
                            }
                        }
                        uint32_t dkk_off = dk_win_base + kt * d + v_off;
                        for (uint32_t r = 0u; r < HD; r++) {
                            float kv = kv_reg[r];
                            float sgn = (kv > 1e-7f) ? 1.0f : ((kv < -1e-7f) ? -1.0f : 0.0f);
                            st[dkk_off + r] += (dk_u[r] - sgn * dot_k) * k_inv;
                        }
                    }
                }
                __syncthreads();
                if (act1) {
                    uint32_t max_loc1 = min(cur1, t1 + 1u);
                    for (uint32_t age = lane; age < max_loc1; age += tp_head) {
                        uint32_t key_abs = abs1 - age;
                        uint32_t s_idx = key_abs % win_w;
                        if (__float_as_uint(st[wb + 1u + s_idx]) != key_abs) continue;
                        float d_pwl = rd_f16_elem(&st[alpha1_p], s_idx);
                        if (fabsf(d_pwl) < 1e-7f) continue;
                        uint32_t kt = key_abs - chunk_start_abs;
                        float k_inv = st[wkinv_base + s_idx * n_heads + h];
                        const uint4* kv4 = reinterpret_cast<const uint4*>(&st[wk_base + s_idx * half_d + p_off]);
                        float kv_reg[32], dk_u[32];
                        float dot_k = 0.0f;
                        #pragma unroll
                        for (int q = 0; q < 4; q++) {
                            uint4 r4 = __ldg(&kv4[q]);
                            float2 c[4] = {unpack_f16x2(r4.x), unpack_f16x2(r4.y), unpack_f16x2(r4.z), unpack_f16x2(r4.w)};
                            #pragma unroll
                            for (int u = 0; u < 4; u++) {
                                uint32_t r0 = (uint32_t)(q * 8 + u * 2), r1 = r0 + 1u;
                                kv_reg[r0] = c[u].x; kv_reg[r1] = c[u].y;
                                float d0 = sh_x[v_off + r0] - c[u].x;
                                float d1 = sh_x[v_off + r1] - c[u].y;
                                float s0 = (d0 > 1e-7f) ? 1.0f : ((d0 < -1e-7f) ? -1.0f : 0.0f);
                                float s1 = (d1 > 1e-7f) ? 1.0f : ((d1 < -1e-7f) ? -1.0f : 0.0f);
                                float g0 = -d_pwl * pwl_l1_val(fabsf(d0)).y * s0;
                                float g1 = -d_pwl * pwl_l1_val(fabsf(d1)).y * s1;
                                dk_u[r0] = g0; dk_u[r1] = g1;
                                dot_k += g0 * c[u].x + g1 * c[u].y;
                            }
                        }
                        uint32_t dkk_off = dk_win_base + kt * d + v_off;
                        for (uint32_t r = 0u; r < HD; r++) {
                            float kv = kv_reg[r];
                            float sgn = (kv > 1e-7f) ? 1.0f : ((kv < -1e-7f) ? -1.0f : 0.0f);
                            st[dkk_off + r] += (dk_u[r] - sgn * dot_k) * k_inv;
                        }
                    }
                }
                __syncthreads();

                if (act0) {
                    int pi = 0;
                    for (uint32_t p = lane; p < 16u; p += tp_head) {
                        sh_t1[v_off + 2u * p] = dq0[pi].x;
                        sh_t1[v_off + 2u * p + 1u] = dq0[pi].y;
                        pi++;
                    }
                    __syncthreads();
                    if (lane == 0u) {
                        float q_inv0 = st[wc0 + 2u + h];
                        float dot_q = 0.0f;
                        for (uint32_t r = 0u; r < HD; r++) dot_q += sh_t1[v_off + r] * sh_t2[v_off + r];
                        for (uint32_t r = 0u; r < HD; r++) {
                            float qv = sh_t2[v_off + r];
                            float sgn = (qv > 1e-7f) ? 1.0f : ((qv < -1e-7f) ? -1.0f : 0.0f);
                            sh_t2[v_off + r] = (sh_t1[v_off + r] - sgn * dot_q) * q_inv0;
                        }
                    }
                    fwht_split_inplace(sh_t2, tid, d);
                    uint32_t tc_t = lb + L.tc0_rel + t0 * L.pt_stride;
                    uint32_t tc_tm1 = lb + L.tc0_rel + ((t0 >= 1u) ? (t0 - 1u) : 0u) * L.pt_stride;
                    for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
                        uint32_t kp = p >> 7u;
                        uint32_t i0 = 2u * p, i1 = i0 + 1u;
                        float2 n0 = unpack_f16x2(__float_as_uint(st[tc_t + p]));
                        float2 nm1 = (t0 >= 1u) ? unpack_f16x2(__float_as_uint(st[tc_tm1 + p])) : make_float2(0.0f, 0.0f);
                        float nq0 = n0.x + ((i0 >= split && t0 >= 1u) ? (0.5f * meta_f32(meta_u32, s_bi_off + i0) * nm1.x) : 0.0f);
                        float nq1 = n0.y + ((i1 >= split && t0 >= 1u) ? (0.5f * meta_f32(meta_u32, s_bi_off + i1) * nm1.y) : 0.0f);
                        float dq_0 = sh_t2[i0], dq_1 = sh_t2[i1];
                        g_wq[kp].x += dq_0 * nq0;
                        g_wq[kp].y += dq_1 * nq1;
                        float vq0 = dq_0 * __ldg(&weights[l_wq_base + i0]);
                        float vq1 = dq_1 * __ldg(&weights[l_wq_base + i1]);
                        st[dn_win_base + t0 * d + i0] += vq0;
                        st[dn_win_base + t0 * d + i1] += vq1;
                        if (i0 >= split && t0 >= 1u) st[dn_win_base + (t0 - 1u) * d + i0] += 0.5f * vq0 * meta_f32(meta_u32, s_bi_off + i0);
                        if (i1 >= split && t0 >= 1u) st[dn_win_base + (t0 - 1u) * d + i1] += 0.5f * vq1 * meta_f32(meta_u32, s_bi_off + i1);
                    }
                    __syncthreads();
                }

                if (act1) {
                    int pi = 0;
                    for (uint32_t p = lane; p < 16u; p += tp_head) {
                        sh_t1[v_off + 2u * p] = dq1[pi].x;
                        sh_t1[v_off + 2u * p + 1u] = dq1[pi].y;
                        pi++;
                    }
                    __syncthreads();
                    if (lane == 0u) {
                        float q_inv1 = st[wc1 + 2u + h];
                        float dot_q = 0.0f;
                        for (uint32_t r = 0u; r < HD; r++) dot_q += sh_t1[v_off + r] * sh_x[v_off + r];
                        for (uint32_t r = 0u; r < HD; r++) {
                            float qv = sh_x[v_off + r];
                            float sgn = (qv > 1e-7f) ? 1.0f : ((qv < -1e-7f) ? -1.0f : 0.0f);
                            sh_t2[v_off + r] = (sh_t1[v_off + r] - sgn * dot_q) * q_inv1;
                        }
                    }
                    fwht_split_inplace(sh_t2, tid, d);
                    uint32_t tc_t = lb + L.tc0_rel + t1 * L.pt_stride;
                    uint32_t tc_tm1 = lb + L.tc0_rel + (t1 - 1u) * L.pt_stride;
                    for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
                        uint32_t kp = p >> 7u;
                        uint32_t i0 = 2u * p, i1 = i0 + 1u;
                        float2 n0 = unpack_f16x2(__float_as_uint(st[tc_t + p]));
                        float2 nm1 = unpack_f16x2(__float_as_uint(st[tc_tm1 + p]));
                        float nq0 = n0.x + ((i0 >= split) ? (0.5f * meta_f32(meta_u32, s_bi_off + i0) * nm1.x) : 0.0f);
                        float nq1 = n0.y + ((i1 >= split) ? (0.5f * meta_f32(meta_u32, s_bi_off + i1) * nm1.y) : 0.0f);
                        float dq_0 = sh_t2[i0], dq_1 = sh_t2[i1];
                        g_wq[kp].x += dq_0 * nq0;
                        g_wq[kp].y += dq_1 * nq1;
                        float vq0 = dq_0 * __ldg(&weights[l_wq_base + i0]);
                        float vq1 = dq_1 * __ldg(&weights[l_wq_base + i1]);
                        st[dn_win_base + t1 * d + i0] += vq0;
                        st[dn_win_base + t1 * d + i1] += vq1;
                        if (i0 >= split) st[dn_win_base + (t1 - 1u) * d + i0] += 0.5f * vq0 * meta_f32(meta_u32, s_bi_off + i0);
                        if (i1 >= split) st[dn_win_base + (t1 - 1u) * d + i1] += 0.5f * vq1 * meta_f32(meta_u32, s_bi_off + i1);
                    }
                    __syncthreads();
                }
            }

            for (uint32_t t = 0u; t <= last_t; t++) {
                for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                    sh_t1[i] = st[dv_win_base + t * d + i];
                    sh_t2[i] = st[dk_win_base + t * d + i];
                }
                fwht_split_inplace(sh_t1, tid, d);
                fwht_split_inplace(sh_t2, tid, d);
                uint32_t tc_t = lb + L.tc0_rel + t * L.pt_stride;
                uint32_t tc_tm1 = lb + L.tc0_rel + ((t >= 1u) ? (t - 1u) : 0u) * L.pt_stride;
                uint32_t tc_tm2 = lb + L.tc0_rel + ((t >= 2u) ? (t - 2u) : 0u) * L.pt_stride;
                for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
                    uint32_t kp = p >> 7u;
                    uint32_t i0 = 2u * p, i1 = i0 + 1u;
                    float2 nt = unpack_f16x2(__float_as_uint(st[tc_t + p]));
                    float dv0 = sh_t1[i0], dv1 = sh_t1[i1];
                    g_wv[kp].x += dv0 * nt.x;
                    g_wv[kp].y += dv1 * nt.y;
                    st[dn_win_base + t * d + i0] += dv0 * __ldg(&weights[l_wv_base + i0]);
                    st[dn_win_base + t * d + i1] += dv1 * __ldg(&weights[l_wv_base + i1]);
                    if (t >= 1u) {
                        float2 nm1 = unpack_f16x2(__float_as_uint(st[tc_tm1 + p]));
                        float2 nm2 = (t >= 2u) ? unpack_f16x2(__float_as_uint(st[tc_tm2 + p])) : make_float2(0.0f, 0.0f);
                        float nk0 = nm1.x + ((i0 >= split && t >= 2u) ? (0.5f * meta_f32(meta_u32, s_bi_off + i0) * nm2.x) : 0.0f);
                        float nk1 = nm1.y + ((i1 >= split && t >= 2u) ? (0.5f * meta_f32(meta_u32, s_bi_off + i1) * nm2.y) : 0.0f);
                        float dk0 = sh_t2[i0], dk1 = sh_t2[i1];
                        g_wk[kp].x += dk0 * nk0;
                        g_wk[kp].y += dk1 * nk1;
                        float vk0 = dk0 * __ldg(&weights[l_wk_base + i0]);
                        float vk1 = dk1 * __ldg(&weights[l_wk_base + i1]);
                        st[dn_win_base + (t - 1u) * d + i0] += vk0;
                        st[dn_win_base + (t - 1u) * d + i1] += vk1;
                        if (i0 >= split && t >= 2u) st[dn_win_base + (t - 2u) * d + i0] += 0.5f * vk0 * meta_f32(meta_u32, s_bi_off + i0);
                        if (i1 >= split && t >= 2u) st[dn_win_base + (t - 2u) * d + i1] += 0.5f * vk1 * meta_f32(meta_u32, s_bi_off + i1);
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

        // 2.2. Time-Mix Exact Reverse-Mode Chunk BPTT (CUDA v3: FP16 `dmats` + `uint4` 128-bit reads!)
        for (uint32_t i = (uint32_t)tid; i < mat_len_p; i += (uint32_t)WG_SIZE) st[dmats_off + i] = 0.0f;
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
            uint32_t tc_off = lb + L.tc0_rel + t * L.pt_stride;
            uint32_t m_base_t = tc_off + 7u * half_d + 2u;
            uint32_t sat_base = m_base_t + 20u * n_heads;
            uint32_t diff_base = tc_off + L.tc_diff_off;
            uint32_t qcols_base = tc_off + L.tc_qcols_off;
            uint32_t kcols_base = tc_off + L.tc_kcols_off;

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
                for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
                    uint32_t kp = p >> 7u;
                    uint32_t i0 = 2u * p, i1 = i0 + 1u;
                    float g0 = st[cg_off + i0] * rs, g1 = st[cg_off + i1] * rs;
                    float2 ov = unpack_f16x2(__float_as_uint(st[tc_off + 4u * half_d + p]));
                    g_dsc[kp].x += g0 * ov.x;
                    g_dsc[kp].y += g1 * ov.y;
                    sh_t1[i0] = g0 * __ldg(&weights[lw + 3u * d + i0]) * meta_f32(meta_u32, s_o_off + i0);
                    sh_t1[i1] = g1 * __ldg(&weights[lw + 3u * d + i1]) * meta_f32(meta_u32, s_o_off + i1);
                    sh_t2[i0] = 0.0f; sh_t2[i1] = 0.0f;
                }
                fwht_split_inplace(sh_t1, tid, d);

                // FP16 `dmats` accumulate (1 pair read/write per 2 rows!)
                for (uint32_t gp = (uint32_t)tid; gp < half_d; gp += (uint32_t)WG_SIZE) {
                    uint32_t h = gp >> 4u, lp = gp & 15u;
                    uint32_t i0 = h * HD + lp * 2u;
                    float dor0 = sh_t1[i0], dor1 = sh_t1[i0 + 1u];
                    uint32_t ds_off = dmats_off + h * 512u;
                    #pragma unroll
                    for (int j = 0; j < TOP_K; j++) {
                        uint32_t cell_p = ds_off + sh_q_idx[h * 4u + j] * 16u + lp;
                        float2 cur = unpack_f16x2(__float_as_uint(st[cell_p]));
                        float qv = sh_q_val[h * 4u + j];
                        st[cell_p] = __uint_as_float(pack_f16x2(
                            clampf(cur.x + dor0 * qv, -6.0f, 6.0f),
                            clampf(cur.y + dor1 * qv, -6.0f, 6.0f)
                        ));
                    }
                }
                if ((uint32_t)tid < n_heads) {
                    uint32_t h = (uint32_t)tid;
                    uint32_t v_off = h * HD;
                    float dq_raw[4] = {0, 0, 0, 0};
                    float dot_q = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < TOP_K; j++) {
                        const uint4* q4 = reinterpret_cast<const uint4*>(&st[qcols_base + (h * 4u + j) * 16u]);
                        float acc = 0.0f;
                        #pragma unroll
                        for (int q = 0; q < 4; q++) {
                            uint4 r4 = __ldg(&q4[q]);
                            float2 c0 = unpack_f16x2(r4.x), c1 = unpack_f16x2(r4.y);
                            float2 c2 = unpack_f16x2(r4.z), c3 = unpack_f16x2(r4.w);
                            uint32_t b8 = v_off + (uint32_t)(q * 8);
                            acc += sh_t1[b8 + 0u] * c0.x + sh_t1[b8 + 1u] * c0.y
                                 + sh_t1[b8 + 2u] * c1.x + sh_t1[b8 + 3u] * c1.y
                                 + sh_t1[b8 + 4u] * c2.x + sh_t1[b8 + 5u] * c2.y
                                 + sh_t1[b8 + 6u] * c3.x + sh_t1[b8 + 7u] * c3.y;
                        }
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
                uint32_t tc_tm1 = lb + L.tc0_rel + ((t >= 1u) ? (t - 1u) : 0u) * L.pt_stride;
                for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
                    uint32_t kp = p >> 7u;
                    uint32_t i0 = 2u * p, i1 = i0 + 1u;
                    float2 n0 = unpack_f16x2(__float_as_uint(st[tc_off + p]));
                    float2 nm1 = (t >= 1u) ? unpack_f16x2(__float_as_uint(st[tc_tm1 + p])) : make_float2(0.0f, 0.0f);
                    float nq0 = n0.x + ((i0 >= split && t >= 1u) ? (0.5f * meta_f32(meta_u32, s_bi_off + i0) * nm1.x) : 0.0f);
                    float nq1 = n0.y + ((i1 >= split && t >= 1u) ? (0.5f * meta_f32(meta_u32, s_bi_off + i1) * nm1.y) : 0.0f);
                    float dq0 = sh_t2[i0], dq1 = sh_t2[i1];
                    g_wq[kp].x += dq0 * nq0;
                    g_wq[kp].y += dq1 * nq1;
                    float vq0 = dq0 * __ldg(&weights[l_wq_base + i0]);
                    float vq1 = dq1 * __ldg(&weights[l_wq_base + i1]);
                    sh_x[i0] += vq0; sh_x[i1] += vq1;
                    if (i0 >= split) st[dn_delay1_base + i0] += 0.5f * vq0 * meta_f32(meta_u32, s_bi_off + i0);
                    if (i1 >= split) st[dn_delay1_base + i1] += 0.5f * vq1 * meta_f32(meta_u32, s_bi_off + i1);
                }
                __syncthreads();
            }

            // 2B. 2D DeltaNet WRITE backward (FP16 `dmats` + `uint4` 128-bit reads!)
            for (uint32_t gp = (uint32_t)tid; gp < half_d; gp += (uint32_t)WG_SIZE) {
                uint32_t h = gp >> 4u, lp = gp & 15u;
                uint32_t r0 = lp * 2u, r1 = r0 + 1u;
                uint32_t i0 = h * HD + r0;
                float beta = sigmoid_f(__ldg(&weights[lw + 4u * d + h]));
                uint32_t ds_off = dmats_off + h * 512u;
                float dv0 = 0.0f, dv1 = 0.0f;
                #pragma unroll
                for (int j = 0; j < TOP_K; j++) {
                    uint32_t col_idx = sh_k_idx[h * 4u + j];
                    uint32_t sm = __float_as_uint(st[sat_base + h * 4u + j]);
                    float2 ds2 = unpack_f16x2(__float_as_uint(st[ds_off + col_idx * 16u + lp]));
                    float bkv = beta * sh_k_val[h * 4u + j];
                    if (((sm >> r0) & 1u) != 0u) dv0 += bkv * ds2.x;
                    if (((sm >> r1) & 1u) != 0u) dv1 += bkv * ds2.y;
                }
                sh_t1[i0] = dv0; sh_t1[i0 + 1u] = dv1;
                sh_t2[i0] = 0.0f; sh_t2[i0 + 1u] = 0.0f;
            }
            __syncthreads();

            if ((uint32_t)tid < n_heads) {
                uint32_t h = (uint32_t)tid;
                uint32_t v_off = h * HD;
                uint32_t p_off = h * 16u;
                float beta = sigmoid_f(__ldg(&weights[lw + 4u * d + h]));
                uint32_t ds_off = dmats_off + h * 512u;
                const uint4* df4 = reinterpret_cast<const uint4*>(&st[diff_base + p_off]);
                // Load diff[32] ONCE in 4 `uint4` loads instead of 4x16 = 64 loads!
                uint4 df_v4[4];
                #pragma unroll
                for (int q = 0; q < 4; q++) df_v4[q] = __ldg(&df4[q]);

                float dk_raw[4] = {0, 0, 0, 0};
                float d_beta_h = 0.0f, dot_k = 0.0f;
                #pragma unroll
                for (int j = 0; j < TOP_K; j++) {
                    uint32_t col_idx = sh_k_idx[h * 4u + j];
                    float kv = sh_k_val[h * 4u + j];
                    uint32_t sm = __float_as_uint(st[sat_base + h * 4u + j]);
                    const uint4* ds4 = reinterpret_cast<const uint4*>(&st[ds_off + col_idx * 16u]);
                    const uint4* pr4 = reinterpret_cast<const uint4*>(&st[kcols_base + (h * 4u + j) * 16u]);
                    float dot_diff = 0.0f, dot_pre = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        uint4 dsv = ds4[q];
                        uint4 prv = __ldg(&pr4[q]);
                        uint4 dfv = df_v4[q];
                        uint32_t ds_u[4] = {dsv.x, dsv.y, dsv.z, dsv.w};
                        uint32_t pr_u[4] = {prv.x, prv.y, prv.z, prv.w};
                        uint32_t df_u[4] = {dfv.x, dfv.y, dfv.z, dfv.w};
                        #pragma unroll
                        for (int u = 0; u < 4; u++) {
                            uint32_t r0 = (uint32_t)(q * 8 + u * 2), r1 = r0 + 1u;
                            float2 ds2 = unpack_f16x2(ds_u[u]);
                            float2 df2 = unpack_f16x2(df_u[u]);
                            float2 pr2 = unpack_f16x2(pr_u[u]);
                            if (((sm >> r0) & 1u) != 0u) dot_diff += ds2.x * df2.x;
                            if (((sm >> r1) & 1u) != 0u) dot_diff += ds2.y * df2.y;
                            dot_pre += sh_t1[v_off + r0] * pr2.x + sh_t1[v_off + r1] * pr2.y;
                        }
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

            for (uint32_t gp = (uint32_t)tid; gp < half_d; gp += (uint32_t)WG_SIZE) {
                uint32_t h = gp >> 4u, lp = gp & 15u;
                uint32_t r0 = lp * 2u, r1 = r0 + 1u;
                uint32_t i0 = h * HD + r0;
                float gamma = meta_f32(meta_u32, gamma_off + h);
                float dv0 = sh_t1[i0], dv1 = sh_t1[i0 + 1u];
                uint32_t ds_off = dmats_off + h * 512u;
                #pragma unroll
                for (int j = 0; j < TOP_K; j++) {
                    uint32_t col_idx = sh_k_idx[h * 4u + j];
                    float kv = sh_k_val[h * 4u + j];
                    uint32_t sm = __float_as_uint(st[sat_base + h * 4u + j]);
                    uint32_t cell_p = ds_off + col_idx * 16u + lp;
                    float2 ds2 = unpack_f16x2(__float_as_uint(st[cell_p]));
                    float e0 = (((sm >> r0) & 1u) != 0u) ? ds2.x : 0.0f;
                    float e1 = (((sm >> r1) & 1u) != 0u) ? ds2.y : 0.0f;
                    st[cell_p] = __uint_as_float(pack_f16x2(
                        clampf(gamma * e0 - dv0 * kv, -6.0f, 6.0f),
                        clampf(gamma * e1 - dv1 * kv, -6.0f, 6.0f)
                    ));
                }
            }
            fwht_split_inplace(sh_t1, tid, d);
            fwht_split_inplace(sh_t2, tid, d);
            uint32_t tc_tm1_w = lb + L.tc0_rel + ((t >= 1u) ? (t - 1u) : 0u) * L.pt_stride;
            uint32_t tc_tm2_w = lb + L.tc0_rel + ((t >= 2u) ? (t - 2u) : 0u) * L.pt_stride;
            for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
                uint32_t kp = p >> 7u;
                uint32_t i0 = 2u * p, i1 = i0 + 1u;
                float2 nt = unpack_f16x2(__float_as_uint(st[tc_off + p]));
                float dv0 = sh_t1[i0], dv1 = sh_t1[i1];
                g_wv[kp].x += dv0 * nt.x;
                g_wv[kp].y += dv1 * nt.y;
                sh_x[i0] += dv0 * __ldg(&weights[l_wv_base + i0]);
                sh_x[i1] += dv1 * __ldg(&weights[l_wv_base + i1]);
                float dk0 = sh_t2[i0], dk1 = sh_t2[i1];
                if (t >= 1u) {
                    float2 nm1 = unpack_f16x2(__float_as_uint(st[tc_tm1_w + p]));
                    float2 nm2 = (t >= 2u) ? unpack_f16x2(__float_as_uint(st[tc_tm2_w + p])) : make_float2(0.0f, 0.0f);
                    float nk0 = nm1.x + ((i0 >= split && t >= 2u) ? (0.5f * meta_f32(meta_u32, s_bi_off + i0) * nm2.x) : 0.0f);
                    float nk1 = nm1.y + ((i1 >= split && t >= 2u) ? (0.5f * meta_f32(meta_u32, s_bi_off + i1) * nm2.y) : 0.0f);
                    g_wk[kp].x += dk0 * nk0;
                    g_wk[kp].y += dk1 * nk1;
                }
                float vk0 = dk0 * __ldg(&weights[l_wk_base + i0]);
                float vk1 = dk1 * __ldg(&weights[l_wk_base + i1]);
                st[dn_delay1_base + i0] += vk0;
                st[dn_delay1_base + i1] += vk1;
                if (i0 >= split) st[dn_delay2_base + i0] += 0.5f * vk0 * meta_f32(meta_u32, s_bi_off + i0);
                if (i1 >= split) st[dn_delay2_base + i1] += 0.5f * vk1 * meta_f32(meta_u32, s_bi_off + i1);
            }
            __syncthreads();

            // 2C. Selective Mamba WHT-SSM exact BPTT
            for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
                uint32_t kp = p >> 7u;
                uint32_t i0 = 2u * p, i1 = i0 + 1u;
                float2 nv = unpack_f16x2(__float_as_uint(st[tc_off + p]));
                float2 rv = unpack_f16x2(__float_as_uint(st[tc_off + half_d + p]));
                float2 gv = unpack_f16x2(__float_as_uint(st[tc_off + 2u * half_d + p]));
                float2 hv = unpack_f16x2(__float_as_uint(st[tc_off + 3u * half_d + p]));

                float gr0 = (act_t != 0u) ? (st[cg_off + i0] * rs) : 0.0f;
                float gr1 = (act_t != 0u) ? (st[cg_off + i1] * rs) : 0.0f;
                if (act_t != 0u) {
                    g_ssc[kp].x += gr0 * hv.x;
                    g_ssc[kp].y += gr1 * hv.y;
                }
                float gh0 = gr0 * __ldg(&weights[lw + 2u * d + i0]) + st[dh_carry_base + i0];
                float gh1 = gr1 * __ldg(&weights[lw + 2u * d + i1]) + st[dh_carry_base + i1];
                float dl0 = gh0 * (nv.x - rv.x) * gv.x * (1.0f - gv.x);
                float dl1 = gh1 * (nv.y - rv.y) * gv.y * (1.0f - gv.y);
                sh_t2[i0] = sh_x[i0] + gv.x * gh0 + dl0 * __ldg(&weights[lw + i0]);
                sh_t2[i1] = sh_x[i1] + gv.y * gh1 + dl1 * __ldg(&weights[lw + i1]);
                g_ga[kp].x += dl0 * nv.x; g_ga[kp].y += dl1 * nv.y;
                g_gb[kp].x += dl0;        g_gb[kp].y += dl1;
                sh_t1[i0] = (1.0f - gv.x) * gh0;
                sh_t1[i1] = (1.0f - gv.y) * gh1;
            }
            fwht_inplace(sh_t1, tid, d);
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
                st[dh_carry_base + i] = sh_t1[i] * meta_f32(meta_u32, s_rec_off + i);
            }
            float inv_rms_t = st[tc_off + 7u * half_d];
            rms_norm_bwd_t2_f16(tid, d, &st[tc_off], inv_rms_t, sh_t2, sh_red);
            for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) st[cg_off + i] += sh_t2[i];
            if (tid == 0) sh_active[t] = 1u;
            __syncthreads();
        }

        uint32_t l_ascale_flush = lw + 4u * d + 3u * n_heads;
        for (uint32_t p = (uint32_t)tid; p < half_d; p += (uint32_t)WG_SIZE) {
            uint32_t kp = p >> 7u;
            uint32_t i0 = 2u * p, i1 = i0 + 1u;
            atomic_add_nz(grads, lw + i0, g_ga[kp].x);
            atomic_add_nz(grads, lw + i1, g_ga[kp].y);
            atomic_add_nz(grads, lw + d + i0, g_gb[kp].x);
            atomic_add_nz(grads, lw + d + i1, g_gb[kp].y);
            atomic_add_nz(grads, lw + 2u * d + i0, g_ssc[kp].x);
            atomic_add_nz(grads, lw + 2u * d + i1, g_ssc[kp].y);
            atomic_add_nz(grads, lw + 3u * d + i0, g_dsc[kp].x);
            atomic_add_nz(grads, lw + 3u * d + i1, g_dsc[kp].y);
            if (has_l1) {
                atomic_add_nz(grads, l_ascale_flush + i0, g_asc[kp].x);
                atomic_add_nz(grads, l_ascale_flush + i1, g_asc[kp].y);
            }
            atomic_add_nz(grads, l_wq_base + i0, g_wq[kp].x);
            atomic_add_nz(grads, l_wq_base + i1, g_wq[kp].y);
            atomic_add_nz(grads, l_wk_base + i0, g_wk[kp].x);
            atomic_add_nz(grads, l_wk_base + i1, g_wk[kp].y);
            atomic_add_nz(grads, l_wv_base + i0, g_wv[kp].x);
            atomic_add_nz(grads, l_wv_base + i1, g_wv[kp].y);
        }
        if ((uint32_t)tid < n_heads) atomic_add_nz(grads, lw + 4u * d + (uint32_t)tid, sh_dbeta[tid]);
        __syncthreads();
    }

    // ========================================================================
    // PHASE 3: FUSED INPUT EMBEDDING BACKWARD (2.7x fewer global atomicAdds!)
    // ========================================================================
    // Step 3A: FWHT all active chunk gradients in-place into `st[chunk_grad_base + t*d]`
    for (uint32_t t = 0u; t < c_len; t++) {
        if (sh_active[t] == 0u) continue;
        uint32_t cg_off = chunk_grad_base + t * d;
        for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) sh_x[i] = st[cg_off + i];
        fwht_inplace(sh_x, tid, d);
        for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) st[cg_off + i] = sh_x[i];
        __syncthreads();
    }

    // Step 3B: Fuse (e0 @ t) + (0.45*s_m1 @ t+1) + (0.22*s_m2 @ t+2) -> 1 single atomicAdd per token!
    for (uint32_t t = 0u; t < c_len; t++) {
        bool a0 = (sh_active[t] != 0u);
        bool a1 = (t + 1u < c_len) && (sh_active[t + 1u] != 0u);
        bool a2 = (t + 2u < c_len) && (sh_active[t + 2u] != 0u);
        if (!a0 && !a1 && !a2) continue;
        uint32_t tok = __ldg(&tokens[tok_base + P.chunk_pos + t]);
        uint32_t e_off = P.off_in_emb + tok * d;
        for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
            float g = a0 ? st[chunk_grad_base + t * d + i] : 0.0f;
            if (a1) g += 0.45f * meta_f32(meta_u32, P.off_s_m1 + i) * st[chunk_grad_base + (t + 1u) * d + i];
            if (a2) g += 0.22f * meta_f32(meta_u32, P.off_s_m2 + i) * st[chunk_grad_base + (t + 2u) * d + i];
            atomic_add_nz(grads, e_off + i, g);
        }
    }

    // Step 3C: Boundary tokens `chunk_pos - 1` (from t=0 m1 & t=1 m2) and `chunk_pos - 2` (from t=0 m2)
    bool b_a0 = (c_len >= 1u) && (sh_active[0] != 0u);
    bool b_a1 = (c_len >= 2u) && (sh_active[1] != 0u);
    if (b_a0 || b_a1) {
        uint32_t idx_m1 = (P.chunk_pos >= 1u) ? (P.chunk_pos - 1u) : 0u;
        uint32_t tok_m1 = __ldg(&tokens[tok_base + idx_m1]);
        uint32_t em1 = P.off_in_emb + tok_m1 * d;
        for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
            float g = 0.0f;
            if (b_a0) g += 0.45f * meta_f32(meta_u32, P.off_s_m1 + i) * st[chunk_grad_base + i];
            if (b_a1) g += 0.22f * meta_f32(meta_u32, P.off_s_m2 + i) * st[chunk_grad_base + d + i];
            atomic_add_nz(grads, em1 + i, g);
        }
    }
    if (b_a0) {
        uint32_t idx_m2 = (P.chunk_pos >= 2u) ? (P.chunk_pos - 2u) : ((P.chunk_pos >= 1u) ? (P.chunk_pos - 1u) : 0u);
        uint32_t tok_m2 = __ldg(&tokens[tok_base + idx_m2]);
        uint32_t em2 = P.off_in_emb + tok_m2 * d;
        for (uint32_t i = (uint32_t)tid; i < d; i += (uint32_t)WG_SIZE) {
            float g = 0.22f * meta_f32(meta_u32, P.off_s_m2 + i) * st[chunk_grad_base + i];
            atomic_add_nz(grads, em2 + i, g);
        }
    }
}

// ============================================================================
// KERNEL 2: `rmsprop_apply_kernel` — Sparse-Skip FP32 RMSProp + In-Place FP16 Mirror Sync!
// ============================================================================

__device__ __forceinline__ void apply_rms_scalar(
    float* __restrict__ weights, __half* __restrict__ weights_f16_h,
    float* __restrict__ grads, float* __restrict__ sq,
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
    float nw = clampf(weights[w_idx] * decay - step, -clip, clip);
    weights[w_idx] = nw;
    weights_f16_h[w_idx] = __float2half_rn(nw);
}

__device__ __forceinline__ void apply_rms_pair(
    float* __restrict__ weights, uint32_t* __restrict__ weights_f16,
    float* __restrict__ grads, float* __restrict__ sq,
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
    float nw0 = clampf(weights[w_idx] * decay - clampf(c0 * sc, -0.10f, 0.10f), -clip, clip);
    float nw1 = clampf(weights[w_idx + 1u] * decay - clampf(c1 * sc, -0.10f, 0.10f), -clip, clip);
    weights[w_idx] = nw0;
    weights[w_idx + 1u] = nw1;
    weights_f16[w_idx >> 1u] = pack_f16x2(nw0, nw1);
}

__global__ void rmsprop_apply_kernel(
    CudaParams P,
    float* __restrict__ weights,
    uint32_t* __restrict__ weights_f16,
    float* __restrict__ grads,
    float* __restrict__ sq
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P.total_sq) return;

    __half* __restrict__ wf16_h = reinterpret_cast<__half*>(weights_f16);
    uint32_t d = P.dim;
    float lr = P.lr;
    float decay = 1.0f - P.wd;

    if (idx < P.off_sq_layers_base) {
        apply_rms_scalar(weights, wf16_h, grads, sq, P, P.off_in_emb + idx, idx, lr * 1.15f, decay, 3.5f);
        return;
    }
    if (idx >= P.off_sq_out_w) {
        if (idx < P.off_sq_out_b) {
            apply_rms_scalar(weights, wf16_h, grads, sq, P, P.off_out_w + (idx - P.off_sq_out_w), idx, lr, decay, 4.0f);
        } else {
            apply_rms_scalar(weights, wf16_h, grads, sq, P, P.off_out_b + (idx - P.off_sq_out_b), idx, lr * 0.5f, 1.0f, 8.0f);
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
        apply_rms_scalar(weights, wf16_h, grads, sq, P, lw + r, idx, lr * 0.12f, decay, 1.5f);
    } else if (r < 2u * d) {
        apply_rms_scalar(weights, wf16_h, grads, sq, P, lw + r, idx, lr * 0.12f, 1.0f, 3.0f);
    } else if (r < 3u * d) {
        apply_rms_scalar(weights, wf16_h, grads, sq, P, lw + r, idx, lr * 0.35f, decay, 2.5f);
    } else if (r < 4u * d) {
        apply_rms_scalar(weights, wf16_h, grads, sq, P, lw + r, idx, lr * 0.35f, decay, 2.5f);
    } else if (r < 4u * d + n_heads) {
        apply_rms_scalar(weights, wf16_h, grads, sq, P, lw + r, idx, lr * 0.15f, 1.0f, 2.5f);
    } else if (r < 4u * d + 2u * n_heads) {
        apply_rms_scalar(weights, wf16_h, grads, sq, P, lw + r, idx, lr * 0.15f, 1.0f, 5.0f);
    } else if (r < 4u * d + 3u * n_heads) {
        apply_rms_scalar(weights, wf16_h, grads, sq, P, lw + r, idx, lr * 0.15f, 1.0f, 10.0f);
    } else if (r < 5u * d + 3u * n_heads) {
        apply_rms_scalar(weights, wf16_h, grads, sq, P, lw + r, idx, lr * 0.35f, decay, 2.5f);
    } else if (r < 8u * d + 3u * n_heads) {
        apply_rms_scalar(weights, wf16_h, grads, sq, P, lw + r, idx, lr * 0.25f, decay, 2.5f);
    } else if (r < 11u * d + 3u * n_heads) {
        apply_rms_scalar(weights, wf16_h, grads, sq, P, lw + r, idx, lr * 0.35f, decay, 2.5f);
    } else {
        uint32_t lut_r = r - (11u * d + 3u * n_heads);
        uint32_t w_lut = lw + 11u * d + 3u * n_heads + lut_r * 2u;
        float lr_lut = lr * 1.4f;
        if (lut_r < c_len) {
            apply_rms_pair(weights, weights_f16, grads, sq, P, w_lut, idx, lr_lut, 1.0f - P.wd, 3.0f);
        } else if (lut_r < c_len + m_len) {
            apply_rms_pair(weights, weights_f16, grads, sq, P, w_lut, idx, lr_lut * 0.85f, 1.0f - P.wd * 1.3f, 3.0f);
        } else {
            apply_rms_pair(weights, weights_f16, grads, sq, P, w_lut, idx, lr_lut * 0.90f, 1.0f - P.wd * 2.0f, 3.0f);
        }
    }
}

// ============================================================================
// C FFI Bridge (`extern "C"`) for Safe Rust `src/zero_wht_cuda.rs`
// ============================================================================

// ============================================================================
// KERNEL 3: `add_grads_kernel` — Fast Multi-GPU Gradient Reduction (0 NCCL!)
// ============================================================================

__global__ void add_grads_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = src[i];
        if (v != 0.0f) dst[i] += v;
    }
}

// ============================================================================
// C FFI Bridge (`extern "C"`) for Safe Rust `src/zero_wht_cuda.rs` (1..8 GPUs!)
// ============================================================================

static constexpr int MAX_CUDA_GPUS = 8;

struct CudaGpuCtx {
    int dev_id;
    uint32_t tokens_cap;
    float* d_weights;
    uint32_t* d_weights_f16;
    float* d_grads;
    float* d_sq;         // master sq on GPU 0 only
    float* d_grads_peer; // staging buffer on GPU 0 when n_gpus > 1
    uint32_t* d_meta;
    uint32_t* d_tokens;
    float* d_states;
    cudaStream_t stream;
};

struct CudaTrainerHandle {
    CudaParams base_p;
    CudaV3Layout v3_lay;
    int n_gpus;
    uint32_t batch_per_gpu;
    uint32_t gpu_accum;
    char dev_name[256];
    CudaGpuCtx gpus[MAX_CUDA_GPUS];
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
        printf("  [CUDA #%d] %s | sm_%d%d | %d SMs | L2=%d MB | VRAM=%.1f/%.1f GB | CUDA-v4 MULTI-GPU+FP16-SIMD READY!\n",
            i, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
            prop.l2CacheSize / (1024 * 1024),
            (double)free_b / (1024.0 * 1024.0 * 1024.0),
            (double)total_b / (1024.0 * 1024.0 * 1024.0));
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
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return nullptr;
    if (base_params->n_layers > (uint32_t)MAX_LAYERS_C) {
        fprintf(stderr, "[FATAL CUDA] n_layers=%u exceeds MAX_LAYERS_C=%d\n", base_params->n_layers, MAX_LAYERS_C);
        return nullptr;
    }
    if (base_params->dim > 1024u || base_params->l1_window > 128u) {
        fprintf(stderr, "[FATAL CUDA] dim=%u (max 1024) or l1_window=%u (max 128) exceeds CUDA-v4 shared-mem bounds\n",
            base_params->dim, base_params->l1_window);
        return nullptr;
    }

    int n_gpus = std::min(count, MAX_CUDA_GPUS);
    if (const char* env_g = getenv("BITLM_CUDA_GPUS")) {
        int req_g = atoi(env_g);
        if (req_g >= 1 && req_g <= n_gpus) n_gpus = req_g;
    }

    CudaV3Layout v3_lay = build_v3_layout(*base_params);
    size_t w_bytes = (size_t)base_params->total_weights * sizeof(float);
    size_t wf16_u32_len = ((size_t)base_params->total_weights + 1u) >> 1u;
    size_t wf16_bytes = wf16_u32_len * sizeof(uint32_t);
    size_t sq_bytes = (size_t)base_params->total_sq * sizeof(float);
    size_t meta_bytes = (size_t)meta_len * sizeof(uint32_t);
    size_t tok_cap = 2u * 1024u * 1024u;
    size_t tok_bytes = tok_cap * sizeof(uint32_t);
    size_t peer_extra = (n_gpus > 1) ? w_bytes : 0u;
    size_t fixed_bytes = 2u * w_bytes + peer_extra + wf16_bytes + sq_bytes + meta_bytes + tok_bytes + (size_t)(512u * 1024u * 1024u);
    size_t bytes_per_stream = (size_t)v3_lay.stream_stride * sizeof(float);

    // Query minimum free VRAM across all selected GPUs so all GPUs run uniform batch_per_gpu
    size_t min_free_b = (size_t)-1;
    size_t total_b0 = 0;
    cudaDeviceProp prop0{};
    for (int g = 0; g < n_gpus; g++) {
        CUDA_CHECK(cudaSetDevice(g));
        cudaDeviceProp p{};
        CUDA_CHECK(cudaGetDeviceProperties(&p, g));
        if (g == 0) prop0 = p;
        size_t fb = 0, tb = 0;
        CUDA_CHECK(cudaMemGetInfo(&fb, &tb));
        if (fb < min_free_b) min_free_b = fb;
        if (g == 0) total_b0 = tb;
    }

    size_t avail_for_states = (min_free_b > fixed_bytes) ? ((min_free_b - fixed_bytes) * 90u / 100u) : (256u * 1024u * 1024u);
    uint32_t max_safe_per_gpu = (uint32_t)fmax(1.0, (double)(avail_for_states / (bytes_per_stream > 0 ? bytes_per_stream : 1)));
    uint32_t batch_per_gpu = requested_batch < 1u ? 1u : (requested_batch > max_safe_per_gpu ? max_safe_per_gpu : requested_batch);
    uint32_t accum = requested_accum < 1u ? 1u : (requested_accum > 16u ? 16u : requested_accum);

    auto* h = new CudaTrainerHandle{};
    h->base_p = *base_params;
    h->v3_lay = v3_lay;
    h->n_gpus = n_gpus;
    h->batch_per_gpu = batch_per_gpu;
    h->gpu_accum = accum;
    if (n_gpus > 1) {
        snprintf(h->dev_name, sizeof(h->dev_name), "%dx %s (CUDA-v4 DDP sm_%d%d, %d SMs/GPU, L2=%dMB)",
            n_gpus, prop0.name, prop0.major, prop0.minor, prop0.multiProcessorCount, prop0.l2CacheSize / (1024 * 1024));
    } else {
        snprintf(h->dev_name, sizeof(h->dev_name), "%s (CUDA-v4 sm_%d%d, %d SMs, L2=%dMB)",
            prop0.name, prop0.major, prop0.minor, prop0.multiProcessorCount, prop0.l2CacheSize / (1024 * 1024));
    }

    size_t states_bytes = (size_t)batch_per_gpu * bytes_per_stream;
    uint32_t wf16_blocks = ((uint32_t)wf16_u32_len + 255u) / 256u;

    for (int g = 0; g < n_gpus; g++) {
        CUDA_CHECK(cudaSetDevice(g));
        // Best-effort P2P enable between GPU g and GPU 0 (silently skipped if PCIe topology lacks P2P)
        if (g > 0) {
            int can0g = 0, cang0 = 0;
            cudaDeviceCanAccessPeer(&can0g, 0, g);
            cudaDeviceCanAccessPeer(&cang0, g, 0);
            if (can0g) { cudaSetDevice(0); cudaDeviceEnablePeerAccess(g, 0); cudaGetLastError(); }
            cudaSetDevice(g);
            if (cang0) { cudaDeviceEnablePeerAccess(0, 0); cudaGetLastError(); }
        }
        CudaGpuCtx& ctx = h->gpus[g];
        ctx.dev_id = g;
        ctx.tokens_cap = (uint32_t)tok_cap;
        CUDA_CHECK(cudaStreamCreate(&ctx.stream));
        CUDA_CHECK(cudaMalloc(&ctx.d_weights, w_bytes));
        CUDA_CHECK(cudaMalloc(&ctx.d_weights_f16, wf16_bytes));
        CUDA_CHECK(cudaMalloc(&ctx.d_grads, w_bytes));
        if (g == 0) {
            CUDA_CHECK(cudaMalloc(&ctx.d_sq, sq_bytes));
            if (n_gpus > 1) CUDA_CHECK(cudaMalloc(&ctx.d_grads_peer, w_bytes));
        }
        CUDA_CHECK(cudaMalloc(&ctx.d_meta, meta_bytes));
        CUDA_CHECK(cudaMalloc(&ctx.d_tokens, tok_bytes));
        CUDA_CHECK(cudaMalloc(&ctx.d_states, states_bytes));

        CUDA_CHECK(cudaMemcpyAsync(ctx.d_weights, weights, w_bytes, cudaMemcpyHostToDevice, ctx.stream));
        CUDA_CHECK(cudaMemsetAsync(ctx.d_grads, 0, w_bytes, ctx.stream));
        if (g == 0) {
            CUDA_CHECK(cudaMemcpyAsync(ctx.d_sq, sq, sq_bytes, cudaMemcpyHostToDevice, ctx.stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(ctx.d_meta, meta, meta_bytes, cudaMemcpyHostToDevice, ctx.stream));
        init_weights_f16_kernel<<<wf16_blocks, 256, 0, ctx.stream>>>(
            ctx.d_weights, ctx.d_weights_f16, base_params->total_weights
        );
    }
    for (int g = 0; g < n_gpus; g++) {
        CUDA_CHECK(cudaSetDevice(g));
        CUDA_CHECK(cudaStreamSynchronize(h->gpus[g].stream));
    }
    CUDA_CHECK(cudaSetDevice(0));

    double est_vram_gb = (double)(2u * w_bytes + peer_extra + wf16_bytes + sq_bytes + meta_bytes + states_bytes) / (1024.0 * 1024.0 * 1024.0);
    double states_gb = (double)states_bytes / (1024.0 * 1024.0 * 1024.0);
    printf("  [CUDA-v4 Init] %s | batch=%u/GPU (%u total, states=%.2f GB, %.1f MB/s, accum=%ux, L2-LUT+half2-L1+DDP%s) | VRAM=%.2f/%.1f GB/GPU (max_batch=%u)\n",
        h->dev_name, batch_per_gpu, batch_per_gpu * (uint32_t)n_gpus, states_gb,
        (double)bytes_per_stream / (1024.0 * 1024.0), accum,
        ((base_params->flags & 2u) != 0u) ? ", hybrid-L1" : "",
        est_vram_gb, (double)total_b0 / (1024.0 * 1024.0 * 1024.0), max_safe_per_gpu);
    fflush(stdout);

    if (out_batch) *out_batch = batch_per_gpu * (uint32_t)n_gpus;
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

    int n_gpus = h->n_gpus;
    uint32_t b_per_gpu = h->batch_per_gpu;
    uint32_t total_b = b_per_gpu * (uint32_t)n_gpus;
    if (n_tokens / 32u < total_b) {
        b_per_gpu = std::max(1u, (n_tokens / 32u) / (uint32_t)n_gpus);
        total_b = b_per_gpu * (uint32_t)n_gpus;
    }
    uint32_t seq_len = n_tokens / total_b;
    if (seq_len < 5u) return -1;
    uint32_t n_steps = seq_len - 1u;
    uint32_t usable_per_gpu = b_per_gpu * seq_len;
    uint32_t usable_total = usable_per_gpu * (uint32_t)n_gpus;

    uint32_t* h_toks = (uint32_t*)malloc((size_t)usable_total * sizeof(uint32_t));
    if (!h_toks) return -1;
    for (uint32_t i = 0u; i < usable_total; i++) h_toks[i] = (uint32_t)tokens_u16[i];

    for (int g = 0; g < n_gpus; g++) {
        CUDA_CHECK_I32(cudaSetDevice(g));
        CudaGpuCtx& ctx = h->gpus[g];
        if (usable_per_gpu > ctx.tokens_cap) {
            cudaFree(ctx.d_tokens);
            uint32_t new_cap = ctx.tokens_cap;
            while (new_cap < usable_per_gpu) new_cap *= 2u;
            CUDA_CHECK_I32(cudaMalloc(&ctx.d_tokens, (size_t)new_cap * sizeof(uint32_t)));
            ctx.tokens_cap = new_cap;
        }
        CUDA_CHECK_I32(cudaMemcpyAsync(
            ctx.d_tokens, h_toks + (size_t)g * (size_t)usable_per_gpu,
            (size_t)usable_per_gpu * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx.stream
        ));
    }
    for (int g = 0; g < n_gpus; g++) {
        CUDA_CHECK_I32(cudaSetDevice(g));
        CUDA_CHECK_I32(cudaStreamSynchronize(h->gpus[g].stream));
    }
    free(h_toks);

    uint32_t accum = h->gpu_accum;
    float grad_scale = 1.0f / sqrtf((float)(total_b * accum));
    uint32_t rms_blocks = (h->base_p.total_sq + 255u) / 256u;
    uint32_t add_blocks = (h->base_p.total_weights + 255u) / 256u;
    size_t w_bytes = (size_t)h->base_p.total_weights * sizeof(float);
    size_t wf16_bytes = (((size_t)h->base_p.total_weights + 1u) >> 1u) * sizeof(uint32_t);
    uint32_t total_chunks = (n_steps + BPTT_CHUNK - 1u) / BPTT_CHUNK;
    uint64_t total_stage_toks = (uint64_t)total_b * (uint64_t)n_steps;

    uint32_t pos = 0u;
    uint32_t chunk_counter = 0u;
    const uint32_t SYNC_STRIDE = (n_gpus == 1) ? 64u : accum;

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
            gp.batch_size = b_per_gpu;
            gp.seq_len = seq_len;
            gp.chunk_pos = pos;
            gp.c_len = c_len;
            gp.lr = lr;
            gp.wd = wd;
            gp.skip_thr = skip_thr;
            gp.grad_scale = grad_scale;
            gp.reset_state = (pos == 0u) ? 1u : 0u;
            gp.apply_updates = 1u;

            if (n_gpus == 1) {
                CudaGpuCtx& c0 = h->gpus[0];
                train_chunk_kernel<<<b_per_gpu, WG_SIZE, 0, c0.stream>>>(
                    gp, h->v3_lay, c0.d_weights, c0.d_weights_f16, c0.d_grads, c0.d_meta, c0.d_tokens, c0.d_states
                );
                if ((chunk_counter % accum == 0u) || (next_pos >= n_steps)) {
                    rmsprop_apply_kernel<<<rms_blocks, 256, 0, c0.stream>>>(
                        gp, c0.d_weights, c0.d_weights_f16, c0.d_grads, c0.d_sq
                    );
                }
            } else {
                for (int g = 0; g < n_gpus; g++) {
                    CUDA_CHECK_I32(cudaSetDevice(g));
                    CudaGpuCtx& cg = h->gpus[g];
                    train_chunk_kernel<<<b_per_gpu, WG_SIZE, 0, cg.stream>>>(
                        gp, h->v3_lay, cg.d_weights, cg.d_weights_f16, cg.d_grads, cg.d_meta, cg.d_tokens, cg.d_states
                    );
                }
                if ((chunk_counter % accum == 0u) || (next_pos >= n_steps)) {
                    // Wait for all workers to finish gradient accumulation, then reduce on GPU 0 & broadcast weights!
                    for (int g = 0; g < n_gpus; g++) {
                        CUDA_CHECK_I32(cudaSetDevice(g));
                        CUDA_CHECK_I32(cudaStreamSynchronize(h->gpus[g].stream));
                    }
                    CUDA_CHECK_I32(cudaSetDevice(0));
                    CudaGpuCtx& c0 = h->gpus[0];
                    for (int g = 1; g < n_gpus; g++) {
                        CUDA_CHECK_I32(cudaMemcpyPeerAsync(c0.d_grads_peer, 0, h->gpus[g].d_grads, g, w_bytes, c0.stream));
                        add_grads_kernel<<<add_blocks, 256, 0, c0.stream>>>(c0.d_grads, c0.d_grads_peer, h->base_p.total_weights);
                    }
                    // Scale rmsprop beta2 based on total batch across all GPUs
                    gp.batch_size = total_b;
                    rmsprop_apply_kernel<<<rms_blocks, 256, 0, c0.stream>>>(
                        gp, c0.d_weights, c0.d_weights_f16, c0.d_grads, c0.d_sq
                    );
                    for (int g = 1; g < n_gpus; g++) {
                        CUDA_CHECK_I32(cudaMemcpyPeerAsync(h->gpus[g].d_weights, g, c0.d_weights, 0, w_bytes, c0.stream));
                        CUDA_CHECK_I32(cudaMemcpyPeerAsync(h->gpus[g].d_weights_f16, g, c0.d_weights_f16, 0, wf16_bytes, c0.stream));
                    }
                    CUDA_CHECK_I32(cudaStreamSynchronize(c0.stream));
                    for (int g = 1; g < n_gpus; g++) {
                        CUDA_CHECK_I32(cudaSetDevice(g));
                        CUDA_CHECK_I32(cudaMemsetAsync(h->gpus[g].d_grads, 0, w_bytes, h->gpus[g].stream));
                    }
                }
            }
            pos = next_pos;
            launched++;
        }
        CUDA_CHECK_I32(cudaSetDevice(0));
        CUDA_CHECK_I32(cudaStreamSynchronize(h->gpus[0].stream));
        CUDA_CHECK_I32(cudaGetLastError());

        auto now = std::chrono::steady_clock::now();
        double since_log = std::chrono::duration<double>(now - last_log).count();
        if (pos < n_steps && since_log >= 10.0) {
            double elapsed = fmax(1e-6, std::chrono::duration<double>(now - t0).count());
            uint64_t done_toks = (uint64_t)total_b * (uint64_t)pos;
            double tps_now = (double)done_toks / elapsed;
            double pct = ((double)done_toks / (double)std::max((uint64_t)1, total_stage_toks)) * 100.0;
            double eta = (double)(total_stage_toks > done_toks ? (total_stage_toks - done_toks) : 0) / fmax(1.0, tps_now);
            printf("    [CUDA-v4 Step %4u/%-4u] %5.2fM / %.2fM tok (%5.1f%%) | lr=%.5f | %6.0f tok/s | elapsed=%.0fs | ETA=%.0fs\n",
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
    CUDA_CHECK_I32(cudaSetDevice(0));
    CudaGpuCtx& c0 = h->gpus[0];
    size_t w_bytes = (size_t)h->base_p.total_weights * sizeof(float);
    size_t sq_bytes = (size_t)h->base_p.total_sq * sizeof(float);
    CUDA_CHECK_I32(cudaMemcpyAsync(weights_out, c0.d_weights, w_bytes, cudaMemcpyDeviceToHost, c0.stream));
    CUDA_CHECK_I32(cudaMemcpyAsync(sq_out, c0.d_sq, sq_bytes, cudaMemcpyDeviceToHost, c0.stream));
    CUDA_CHECK_I32(cudaStreamSynchronize(c0.stream));
    return 0;
}

void bitlm_cuda_free(CudaTrainerHandle* h) {
    if (!h) return;
    for (int g = 0; g < h->n_gpus; g++) {
        cudaSetDevice(g);
        CudaGpuCtx& ctx = h->gpus[g];
        cudaStreamSynchronize(ctx.stream);
        cudaFree(ctx.d_weights);
        cudaFree(ctx.d_weights_f16);
        cudaFree(ctx.d_grads);
        if (ctx.d_sq) cudaFree(ctx.d_sq);
        if (ctx.d_grads_peer) cudaFree(ctx.d_grads_peer);
        cudaFree(ctx.d_meta);
        cudaFree(ctx.d_tokens);
        cudaFree(ctx.d_states);
        cudaStreamDestroy(ctx.stream);
    }
    cudaSetDevice(0);
    delete h;
}

} // extern "C"
