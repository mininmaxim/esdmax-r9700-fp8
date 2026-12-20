// R9700 (gfx1201, RDNA4) fused FP8 MoE experts for decode-sized batches.
//
// For every (token, top-k slot) pair with expert e:
//   h   = W13[e] . xq            block-scaled FP8 GEMV, 128x128 weight blocks
//   a   = silu(h[:I]) * h[I:]
//   aq  = per-128-group dynamic FP8 quantisation of a
//   out[token] += weight[token, slot] * (W2[e] . aq)
//
// At decode every pair selects a different expert, so the work is a set of
// independent matrix-vector products and the cost is the DRAM stream of the
// selected expert weights (1.5 MB per pair for 2I=512, H=2048). Two launches
// replace the quantise / align / GEMM / activation / quantise / GEMM / sum
// sequence of the generic path:
//   gemm1: one workgroup per (pair, 16-row tile of W13), split-K over its waves;
//   gemm2: one workgroup per (token, 16-row tile of W2), one wave per top-k
//          slot. Each wave re-derives the activation and its FP8 codes for its
//          pair (I values), runs the GEMV and the waves reduce over top-k.
// The FP8 WMMA is used with a single live activation row; the other 15 rows of
// the 16x16x16 tile are zero. Weights stay in the checkpoint's row-major layout.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <hip/amd_detail/amd_hip_fp8.h>
#include <stdint.h>
#include <stdlib.h>

using moe_v2i = int __attribute__((ext_vector_type(2)));
using moe_v8f = float __attribute__((ext_vector_type(8)));

static constexpr int MOE_BLOCK = 128;     // scale block along both weight dims
static constexpr int MOE_SPLIT1 = 4;      // gemm1 waves per row tile (split-K)
static constexpr int MOE_MAX_TOPK = 16;   // gemm2 waves per workgroup
static constexpr int MOE_MAX_IGROUPS = 8;  // intermediate <= 1024

__device__ __forceinline__ int moe_expert_id(const void *ids, int ids64, int64_t p) {
    if (ids64) return static_cast<int>(reinterpret_cast<const int64_t *>(ids)[p]);
    return reinterpret_cast<const int *>(ids)[p];
}

__device__ __forceinline__ int moe_pack4_e4m3(float x0, float x1, float x2, float x3) {
    unsigned int b0 = __hip_cvt_float_to_fp8(x0, __HIP_SATFINITE, __HIP_E4M3);
    unsigned int b1 = __hip_cvt_float_to_fp8(x1, __HIP_SATFINITE, __HIP_E4M3);
    unsigned int b2 = __hip_cvt_float_to_fp8(x2, __HIP_SATFINITE, __HIP_E4M3);
    unsigned int b3 = __hip_cvt_float_to_fp8(x3, __HIP_SATFINITE, __HIP_E4M3);
    return static_cast<int>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

__device__ __forceinline__ moe_v2i moe_load8(const uint8_t *p) {
    return *reinterpret_cast<const moe_v2i *>(p);
}

// Hbuf[pair, n] = sum_kb As[m, kb] * S13[e, n/128, kb] * (W13q[e, n, kb] . Aq[m, kb])
// A workgroup owns `tpw` consecutive 16-row tiles of one pair.
__global__ __launch_bounds__(MOE_SPLIT1 * 32)
void moe_fp8_gemm1_kernel(const uint8_t *__restrict__ Aq, const float *__restrict__ As,
                          const uint8_t *__restrict__ W13, const float *__restrict__ S13,
                          const void *__restrict__ ids, int ids64, float *__restrict__ Hbuf,
                          int topk, int E, int N1, int K, int tpw) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    __shared__ float part[MOE_SPLIT1 - 1][16];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int hl = lane & 15;
    const int half = lane >> 4;
    const int n1tiles = N1 >> 4;
    const int wgs = (n1tiles + tpw - 1) / tpw;
    const int pair = blockIdx.x / wgs;
    const int t0 = (blockIdx.x - pair * wgs) * tpw;
    const int t1 = min(t0 + tpw, n1tiles);
    const int m = pair / topk;
    const int e = moe_expert_id(ids, ids64, pair);
    const bool valid = e >= 0 && e < E;
    const int kblocks = K / MOE_BLOCK;
    const int kb0 = (wave * kblocks) / MOE_SPLIT1;
    const int kb1 = ((wave + 1) * kblocks) / MOE_SPLIT1;
    const uint8_t *arow = Aq + static_cast<int64_t>(m) * K + half * 8;
    const float *as = As + static_cast<int64_t>(m) * kblocks;
    for (int t = t0; t < t1; ++t) {
        float f = 0.0f;
        if (valid) {
            const uint8_t *wrow = W13 + (static_cast<int64_t>(e) * N1 + t * 16 + hl) * K + half * 8;
            const float *s13 = S13 + (static_cast<int64_t>(e) * (N1 / MOE_BLOCK) + (t * 16) / MOE_BLOCK) * kblocks;
            for (int kb = kb0; kb < kb1; ++kb) {
                moe_v8f acc;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
#pragma unroll
                for (int c = 0; c < MOE_BLOCK / 16; ++c) {
                    const int k = kb * MOE_BLOCK + c * 16;
                    moe_v2i a;
                    a[0] = 0;
                    a[1] = 0;
                    if (hl == 0) a = moe_load8(arow + k);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, moe_load8(wrow + k), acc);
                }
                f += acc[0] * (as[kb] * s13[kb]);
            }
        }
        if (wave > 0 && lane < 16) part[wave - 1][lane] = f;
        __syncthreads();
        if (wave == 0 && lane < 16) {
#pragma unroll
            for (int s = 0; s < MOE_SPLIT1 - 1; ++s) f += part[s][lane];
            Hbuf[static_cast<int64_t>(pair) * N1 + t * 16 + lane] = f;
        }
        __syncthreads();
    }
#endif
}

// Out[m, n] = sum_slot weight[m, slot] * sum_g scale_g * S2[e, n/128, g] * (W2q[e, n, g] . aq_g)
// A workgroup owns `tpw` consecutive 16-row tiles of one token; wave = slot.
__global__ __launch_bounds__(MOE_MAX_TOPK * 32)
void moe_fp8_gemm2_kernel(const float *__restrict__ Hbuf, const uint8_t *__restrict__ W2,
                          const float *__restrict__ S2, const void *__restrict__ ids, int ids64,
                          const void *__restrict__ wts, int w_dtype,
                          void *__restrict__ Out, int out_dtype,
                          int topk, int E, int I, int N2, int tpw) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    __shared__ float part[MOE_MAX_TOPK][16];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int hl = lane & 15;
    const int half = lane >> 4;
    const int n2tiles = N2 >> 4;
    const int wgs = (n2tiles + tpw - 1) / tpw;
    const int m = blockIdx.x / wgs;
    const int t0 = (blockIdx.x - m * wgs) * tpw;
    const int t1 = min(t0 + tpw, n2tiles);
    const int64_t pair = static_cast<int64_t>(m) * topk + wave;
    const int e = moe_expert_id(ids, ids64, pair);
    const bool valid = e >= 0 && e < E;
    const int groups = I / MOE_BLOCK;
    int q0[MOE_MAX_IGROUPS], q1[MOE_MAX_IGROUPS];
    float scale[MOE_MAX_IGROUPS];
    float weight = 0.0f;
    if (valid) {
        const float *h = Hbuf + pair * 2 * I;
        for (int g = 0; g < groups; ++g) {
            // Lane hl owns the 8 values that form K bytes [8*hl, 8*hl+8) of the group.
            float v[8];
            float mx = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int j = g * MOE_BLOCK + hl * 8 + i;
                const float x = h[j];
                v[i] = x / (1.0f + __expf(-x)) * h[I + j];
                mx = fmaxf(mx, fabsf(v[i]));
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
            scale[g] = fmaxf(mx, 1e-10f) / 448.0f;
            const float inv = 1.0f / scale[g];
            q0[g] = moe_pack4_e4m3(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
            q1[g] = moe_pack4_e4m3(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
        }
        if (w_dtype == 1) {
            weight = float(reinterpret_cast<const hip_bfloat16 *>(wts)[pair]);
        } else {
            weight = reinterpret_cast<const float *>(wts)[pair];
        }
    }
    for (int t = t0; t < t1; ++t) {
        float f = 0.0f;
        if (valid) {
            const uint8_t *wrow = W2 + (static_cast<int64_t>(e) * N2 + t * 16 + hl) * I + half * 8;
            const float *s2 = S2 + (static_cast<int64_t>(e) * (N2 / MOE_BLOCK) + (t * 16) / MOE_BLOCK) * groups;
            for (int g = 0; g < groups; ++g) {
                moe_v8f acc;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
#pragma unroll
                for (int c = 0; c < MOE_BLOCK / 16; ++c) {
                    moe_v2i a;
                    a[0] = __shfl(q0[g], 2 * c + half, 32);
                    a[1] = __shfl(q1[g], 2 * c + half, 32);
                    if (hl != 0) {
                        a[0] = 0;
                        a[1] = 0;
                    }
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                        a, moe_load8(wrow + g * MOE_BLOCK + c * 16), acc);
                }
                f += acc[0] * (scale[g] * s2[g]);
            }
            f *= weight;
        }
        if (lane < 16) part[wave][lane] = f;
        __syncthreads();
        if (wave == 0 && lane < 16) {
            f = 0.0f;
            for (int s = 0; s < topk; ++s) f += part[s][lane];
            const int64_t idx = static_cast<int64_t>(m) * N2 + t * 16 + lane;
            if (out_dtype == 0) {
                reinterpret_cast<float *>(Out)[idx] = f;
            } else if (out_dtype == 1) {
                reinterpret_cast<hip_bfloat16 *>(Out)[idx] = hip_bfloat16(f);
            } else {
                reinterpret_cast<__half *>(Out)[idx] = __float2half(f);
            }
        }
        __syncthreads();
    }
#endif
}

static int moe_env_int(const char *name, int dflt) {
    const char *v = getenv(name);
    if (v == nullptr || *v == '\0') return dflt;
    return atoi(v);
}

// M tokens, top-k slots, E local experts, intermediate I (W13 has 2I rows), hidden H.
extern "C" bool r9700_moe_fp8_supports(int64_t M, int64_t topk, int64_t I, int64_t H) {
    return M > 0 && topk > 0 && topk <= MOE_MAX_TOPK && I > 0 && H > 0 &&
           (I % MOE_BLOCK) == 0 && (H % MOE_BLOCK) == 0 && I <= MOE_BLOCK * MOE_MAX_IGROUPS &&
           M * topk * (2 * I / 16) <= INT32_MAX && M * (H / 16) <= INT32_MAX;
}

// Aq [M,H] fp8, As [M,H/128] f32, W13 [E,2I,H] fp8, S13 [E,2I/128,H/128] f32,
// W2 [E,H,I] fp8, S2 [E,H/128,I/128] f32, ids [M,topk] i32/i64, wts [M,topk]
// f32 (0) / bf16 (1), Out [M,H] f32 (0) / bf16 (1) / f16 (2), Hbuf scratch
// [M*topk, 2I] f32.
extern "C" void r9700_moe_fp8_decode_launcher(
    const void *Aq, const float *As, const void *W13, const float *S13,
    const void *W2, const float *S2, const void *ids, int ids64,
    const void *wts, int w_dtype, void *Out, int out_dtype, float *Hbuf,
    int M, int topk, int E, int I, int H, hipStream_t stream) {
    static const int env_tpw1 = moe_env_int("R9700_MOE_TPW1", 0);
    static const int env_tpw2 = moe_env_int("R9700_MOE_TPW2", 0);
    static const int env_target = moe_env_int("R9700_MOE_TARGET_WGS", 128);
    const int N1 = 2 * I;
    // Keep roughly env_target workgroups in flight: fewer, longer ones as the
    // number of pairs grows.
    int tpw1 = env_tpw1 > 0 ? env_tpw1 : max(1, min(N1 / 16, M * topk * (N1 / 16) / env_target));
    int tpw2 = env_tpw2 > 0 ? env_tpw2 : max(1, min(H / 16, M * (H / 16) / env_target));
    const int wgs1 = (N1 / 16 + tpw1 - 1) / tpw1;
    const int wgs2 = (H / 16 + tpw2 - 1) / tpw2;
    hipLaunchKernelGGL(moe_fp8_gemm1_kernel, dim3(M * topk * wgs1), dim3(MOE_SPLIT1 * 32),
                       0, stream, reinterpret_cast<const uint8_t *>(Aq), As,
                       reinterpret_cast<const uint8_t *>(W13), S13, ids, ids64, Hbuf,
                       topk, E, N1, H, tpw1);
    hipLaunchKernelGGL(moe_fp8_gemm2_kernel, dim3(M * wgs2), dim3(topk * 32), 0, stream,
                       Hbuf, reinterpret_cast<const uint8_t *>(W2), S2, ids, ids64, wts,
                       w_dtype, Out, out_dtype, topk, E, I, H, tpw2);
}
