#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <hip/amd_detail/amd_hip_fp8.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

using v2i = int __attribute__((ext_vector_type(2)));
using v8f = float __attribute__((ext_vector_type(8)));

static constexpr int CTA_M = 64;
static constexpr int CTA_N = 64;
static constexpr int BK = 64;
static constexpr int WAVES = 8;
static constexpr int THREADS = WAVES * 32;
static constexpr int KPACK = BK / 4;
static constexpr int LDS_STRIDE = KPACK + 1;
static constexpr int DECODE16_CTA_N = 128;
static constexpr int DECODE32_CTA_N = 64;
static constexpr int DECODE16_N_FRAGS = DECODE16_CTA_N / 16;
static constexpr int DECODE32_N_FRAGS = DECODE32_CTA_N / 16;
static constexpr int DECODE_THREADS = 256;
// Max K-groups whose activation scales are hoisted into LDS by the M<=16 fused
// kernel. 128 groups x 128 elements = K <= 16384. LDS cost 16*128*4 = 8 KiB,
// bringing the M<=16 kernel to 27776 B, still 2 blocks/CU under the 64 KiB cap.
static constexpr int DECODE16_MAX_KG = 128;
// Same for the 17<=M<=32 variant, per split: 32*64*4 = 8 KiB, 29952 B in total.
static constexpr int DECODE32_MAX_KG = 64;

__device__ __forceinline__ void zero8(v8f &x) {
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = 0.0f;
}

__device__ __forceinline__ void store_wmma_16x16(
    float *C, int M, int N, int base_m, int base_n, v8f acc) {
    int lane = threadIdx.x & 31;
    int row = lane & 15;
    int col_group = (lane >> 4) * 8;
    int gn = base_n + row;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int gm = base_m + col_group + i;
        if (gm < M && gn < N) C[gm * N + gn] = acc[i];
    }
}

// full_m: caller guarantees block_m + CTA_M <= M, so no A row is out of bounds.
// Templated on it so the aligned/interior tiles keep the unguarded fast path and
// only the ragged final m-tile (M % 64 != 0) pays the row-bounds check. A rows
// past M load 0; their outputs are masked at store time. B is safe because
// N % 64 == 0 is required, so block_n + row < N always.
template <bool full_m>
__device__ __forceinline__ void load_ab_tile_64x64_impl(
    int buf, const int *A, const int *B,
    int A_i32_stride, int B_i32_stride,
    int block_m, int block_n, int k0, int M,
    int ldsA[2][CTA_M][LDS_STRIDE],
    int ldsB[2][CTA_N][LDS_STRIDE]) {
    int tid = threadIdx.x;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int linear = tid + i * THREADS;
        int row = linear >> 4;
        int kp = linear & 15;
        int arow = block_m + row;
        if (full_m || arow < M) {
            ldsA[buf][row][kp] = A[arow * A_i32_stride + (k0 >> 2) + kp];
        } else {
            ldsA[buf][row][kp] = 0;
        }
        ldsB[buf][row][kp] = B[(block_n + row) * B_i32_stride + (k0 >> 2) + kp];
    }
}

// Back-compat wrapper for the non-block gemm64 path (M rounded up externally).
__device__ __forceinline__ void load_ab_tile_64x64(
    int buf, const int *A, const int *B,
    int A_i32_stride, int B_i32_stride,
    int block_m, int block_n, int k0,
    int ldsA[2][CTA_M][LDS_STRIDE],
    int ldsB[2][CTA_N][LDS_STRIDE]) {
    load_ab_tile_64x64_impl<true>(buf, A, B, A_i32_stride, B_i32_stride,
                                  block_m, block_n, k0, 0, ldsA, ldsB);
}

__global__ __launch_bounds__(THREADS, 2)
void fp8_gemm64_kernel(const int* __restrict__ A,
                       const int* __restrict__ B,
                       float* __restrict__ C,
                       int M, int N, int K,
                       int A_i32_stride, int B_i32_stride) {
#if defined(__gfx1201__)
    __shared__ int ldsA[2][CTA_M][LDS_STRIDE];
    __shared__ int ldsB[2][CTA_N][LDS_STRIDE];
    int lane = threadIdx.x & 31;
    int wave = threadIdx.x >> 5;
    int block_m = blockIdx.y * CTA_M;
    int block_n = blockIdx.x * CTA_N;
    int frag_m = wave & 3;
    int frag_n0 = (wave >> 2) * 2;
    int frag_n1 = frag_n0 + 1;
    v8f acc0, acc1;
    zero8(acc0);
    zero8(acc1);
    load_ab_tile_64x64(0, A, B, A_i32_stride, B_i32_stride, block_m, block_n, 0, ldsA, ldsB);
    __syncthreads();
    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        int next = cur ^ 1;
        int next_k = k0 + BK;
        if (next_k < K) load_ab_tile_64x64(next, A, B, A_i32_stride, B_i32_stride, block_m, block_n, next_k, ldsA, ldsB);
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            int kp = (kk >> 2) + ((lane >> 4) << 1);
            v2i a;
            a[0] = ldsA[cur][frag_m * 16 + (lane & 15)][kp + 0];
            a[1] = ldsA[cur][frag_m * 16 + (lane & 15)][kp + 1];
            v2i b0;
            b0[0] = ldsB[cur][frag_n0 * 16 + (lane & 15)][kp + 0];
            b0[1] = ldsB[cur][frag_n0 * 16 + (lane & 15)][kp + 1];
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b0, acc0);
            v2i b1;
            b1[0] = ldsB[cur][frag_n1 * 16 + (lane & 15)][kp + 0];
            b1[1] = ldsB[cur][frag_n1 * 16 + (lane & 15)][kp + 1];
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b1, acc1);
        }
        __syncthreads();
        cur = next;
    }
    store_wmma_16x16(C, M, N, block_m + frag_m * 16, block_n + frag_n0 * 16, acc0);
    store_wmma_16x16(C, M, N, block_m + frag_m * 16, block_n + frag_n1 * 16, acc1);
#endif
}

template <int CTA_M_SMALL, int CTA_N_SMALL>
__device__ __forceinline__ void load_decode_tile(
    int buf, const int *A, const int *B,
    int A_i32_stride, int B_i32_stride, int block_n, int k0,
    int ldsA[2][CTA_M_SMALL][LDS_STRIDE],
    int ldsB[2][CTA_N_SMALL][LDS_STRIDE]) {
    int total_a = CTA_M_SMALL * KPACK;
    int total_b = CTA_N_SMALL * KPACK;
    for (int linear = threadIdx.x; linear < total_a + total_b; linear += DECODE_THREADS) {
        if (linear < total_a) {
            int row = linear >> 4;
            int kp = linear & 15;
            ldsA[buf][row][kp] = A[row * A_i32_stride + (k0 >> 2) + kp];
        } else {
            int blinear = linear - total_a;
            int row = blinear >> 4;
            int kp = blinear & 15;
            ldsB[buf][row][kp] = B[(block_n + row) * B_i32_stride + (k0 >> 2) + kp];
        }
    }
}

__device__ __forceinline__ void decode16_body(
    const int *A, const int *B, float *C, int M, int N, int K,
    int A_i32_stride, int B_i32_stride,
    int ldsA[2][16][LDS_STRIDE], int ldsB[2][DECODE16_CTA_N][LDS_STRIDE]) {
    int lane = threadIdx.x & 31;
    int wave = threadIdx.x >> 5;
    int block_n = blockIdx.x * DECODE16_CTA_N;
    bool active = wave < DECODE16_N_FRAGS;
    int frag_n = wave;
    v8f acc;
    zero8(acc);
    load_decode_tile<16, DECODE16_CTA_N>(0, A, B, A_i32_stride, B_i32_stride, block_n, 0, ldsA, ldsB);
    __syncthreads();
    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        int next = cur ^ 1;
        int next_k = k0 + BK;
        if (next_k < K) load_decode_tile<16, DECODE16_CTA_N>(next, A, B, A_i32_stride, B_i32_stride, block_n, next_k, ldsA, ldsB);
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            if (active) {
                int kp = (kk >> 2) + ((lane >> 4) << 1);
                v2i a;
                a[0] = ldsA[cur][lane & 15][kp + 0];
                a[1] = ldsA[cur][lane & 15][kp + 1];
                v2i b;
                b[0] = ldsB[cur][frag_n * 16 + (lane & 15)][kp + 0];
                b[1] = ldsB[cur][frag_n * 16 + (lane & 15)][kp + 1];
                acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, acc);
            }
        }
        __syncthreads();
        cur = next;
    }
    if (active) store_wmma_16x16(C, M, N, 0, block_n + frag_n * 16, acc);
}

__device__ __forceinline__ void decode32_body(
    const int *A, const int *B, float *C, int M, int N, int K,
    int A_i32_stride, int B_i32_stride,
    int ldsA[2][32][LDS_STRIDE], int ldsB[2][DECODE32_CTA_N][LDS_STRIDE]) {
    int lane = threadIdx.x & 31;
    int wave = threadIdx.x >> 5;
    int block_n = blockIdx.x * DECODE32_CTA_N;
    bool active = wave < DECODE32_N_FRAGS * 2;
    int frag_m = wave & 1;
    int frag_n = wave >> 1;
    v8f acc;
    zero8(acc);
    load_decode_tile<32, DECODE32_CTA_N>(0, A, B, A_i32_stride, B_i32_stride, block_n, 0, ldsA, ldsB);
    __syncthreads();
    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        int next = cur ^ 1;
        int next_k = k0 + BK;
        if (next_k < K) load_decode_tile<32, DECODE32_CTA_N>(next, A, B, A_i32_stride, B_i32_stride, block_n, next_k, ldsA, ldsB);
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            if (active) {
                int kp = (kk >> 2) + ((lane >> 4) << 1);
                v2i a;
                a[0] = ldsA[cur][frag_m * 16 + (lane & 15)][kp + 0];
                a[1] = ldsA[cur][frag_m * 16 + (lane & 15)][kp + 1];
                v2i b;
                b[0] = ldsB[cur][frag_n * 16 + (lane & 15)][kp + 0];
                b[1] = ldsB[cur][frag_n * 16 + (lane & 15)][kp + 1];
                acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, acc);
            }
        }
        __syncthreads();
        cur = next;
    }
    if (active) store_wmma_16x16(C, M, N, frag_m * 16, block_n + frag_n * 16, acc);
}

__global__ __launch_bounds__(DECODE_THREADS, 2)
void fp8_gemm_m1_kernel(const int* __restrict__ A, const int* __restrict__ B,
                        float* __restrict__ C, int M, int N, int K,
                        int A_i32_stride, int B_i32_stride) {
#if defined(__gfx1201__)
    __shared__ int ldsA[2][16][LDS_STRIDE];
    __shared__ int ldsB[2][DECODE16_CTA_N][LDS_STRIDE];
    decode16_body(A, B, C, M, N, K, A_i32_stride, B_i32_stride, ldsA, ldsB);
#endif
}

__global__ __launch_bounds__(DECODE_THREADS, 2)
void fp8_gemm_m8_kernel(const int* __restrict__ A, const int* __restrict__ B,
                        float* __restrict__ C, int M, int N, int K,
                        int A_i32_stride, int B_i32_stride) {
#if defined(__gfx1201__)
    __shared__ int ldsA[2][16][LDS_STRIDE];
    __shared__ int ldsB[2][DECODE16_CTA_N][LDS_STRIDE];
    decode16_body(A, B, C, M, N, K, A_i32_stride, B_i32_stride, ldsA, ldsB);
#endif
}

__global__ __launch_bounds__(DECODE_THREADS, 2)
void fp8_gemm_m16_kernel(const int* __restrict__ A, const int* __restrict__ B,
                         float* __restrict__ C, int M, int N, int K,
                         int A_i32_stride, int B_i32_stride) {
#if defined(__gfx1201__)
    __shared__ int ldsA[2][16][LDS_STRIDE];
    __shared__ int ldsB[2][DECODE16_CTA_N][LDS_STRIDE];
    decode16_body(A, B, C, M, N, K, A_i32_stride, B_i32_stride, ldsA, ldsB);
#endif
}

__global__ __launch_bounds__(DECODE_THREADS, 2)
void fp8_gemm_m32_kernel(const int* __restrict__ A, const int* __restrict__ B,
                         float* __restrict__ C, int M, int N, int K,
                         int A_i32_stride, int B_i32_stride) {
#if defined(__gfx1201__)
    __shared__ int ldsA[2][32][LDS_STRIDE];
    __shared__ int ldsB[2][DECODE32_CTA_N][LDS_STRIDE];
    decode32_body(A, B, C, M, N, K, A_i32_stride, B_i32_stride, ldsA, ldsB);
#endif
}


__device__ __forceinline__ void store_scaled_value(
    void *C, int C_dtype, int idx, float value) {
    if (C_dtype == 0) {
        reinterpret_cast<float *>(C)[idx] = value;
    } else if (C_dtype == 1) {
        reinterpret_cast<hip_bfloat16 *>(C)[idx] = hip_bfloat16(value);
    } else {
        reinterpret_cast<__half *>(C)[idx] = __float2half(value);
    }
}

__device__ __forceinline__ void add_scaled_acc_16x16(
    v8f &total, v8f acc, int M, int N, int base_m, int base_n,
    int k_group_idx, const float *A_scales, const float *B_scales,
    int a_group_m, int b_group_n,
    int64_t As_stride0, int64_t As_stride1,
    int64_t Bs_stride0, int64_t Bs_stride1) {
    int lane = threadIdx.x & 31;
    int row = lane & 15;
    int col_group = (lane >> 4) * 8;
    int gn = base_n + row;
    float b_scale = 0.0f;
    if (gn < N) {
        int b_group = gn / b_group_n;
        b_scale = B_scales[b_group * Bs_stride0 + k_group_idx * Bs_stride1];
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int gm = base_m + col_group + i;
        if (gm < M && gn < N) {
            int a_group = gm / a_group_m;
            float a_scale = A_scales[a_group * As_stride0 + k_group_idx * As_stride1];
            total[i] += acc[i] * a_scale * b_scale;
        }
    }
}

__device__ __forceinline__ void store_wmma_16x16_any(
    void *C, int C_dtype, int M, int N, int base_m, int base_n, v8f acc) {
    int lane = threadIdx.x & 31;
    int row = lane & 15;
    int col_group = (lane >> 4) * 8;
    int gn = base_n + row;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int gm = base_m + col_group + i;
        if (gm < M && gn < N) store_scaled_value(C, C_dtype, gm * N + gn, acc[i]);
    }
}

template <int CTA_M_SMALL, int CTA_N_SMALL>
__device__ __forceinline__ void load_decode_tile_guarded(
    int buf, const int *A, const int *B,
    int M, int A_i32_stride, int B_i32_stride, int block_n, int k0,
    int ldsA[2][CTA_M_SMALL][LDS_STRIDE],
    int ldsB[2][CTA_N_SMALL][LDS_STRIDE]) {
    int total_a = CTA_M_SMALL * KPACK;
    int total_b = CTA_N_SMALL * KPACK;
    for (int linear = threadIdx.x; linear < total_a + total_b; linear += DECODE_THREADS) {
        if (linear < total_a) {
            int row = linear >> 4;
            int kp = linear & 15;
            ldsA[buf][row][kp] = (row < M)
                ? A[row * A_i32_stride + (k0 >> 2) + kp]
                : 0;
        } else {
            int blinear = linear - total_a;
            int row = blinear >> 4;
            int kp = blinear & 15;
            ldsB[buf][row][kp] = B[(block_n + row) * B_i32_stride + (k0 >> 2) + kp];
        }
    }
}

__device__ __forceinline__ void decode16_block_scaled_body(
    const int *A, const int *B, const float *A_scales, const float *B_scales,
    void *C, int C_dtype, int M, int N, int K,
    int a_group_m, int a_group_k, int b_group_n, int b_group_k,
    int64_t As_stride0, int64_t As_stride1,
    int64_t Bs_stride0, int64_t Bs_stride1,
    int A_i32_stride, int B_i32_stride,
    int ldsA[2][16][LDS_STRIDE], int ldsB[2][DECODE16_CTA_N][LDS_STRIDE]) {
    int lane = threadIdx.x & 31;
    int wave = threadIdx.x >> 5;
    int block_n = blockIdx.x * DECODE16_CTA_N;
    bool active = wave < DECODE16_N_FRAGS;
    int frag_n = wave;
    v8f total;
    zero8(total);
    for (int kg = 0; kg < K; kg += a_group_k) {
        int block_end = kg + a_group_k;
        if (block_end > K) block_end = K;
        int k_group_idx = kg / a_group_k;
        v8f acc;
        zero8(acc);
        load_decode_tile_guarded<16, DECODE16_CTA_N>(0, A, B, M, A_i32_stride, B_i32_stride, block_n, kg, ldsA, ldsB);
        __syncthreads();
        int cur = 0;
        for (int k0 = kg; k0 < block_end; k0 += BK) {
            int next = cur ^ 1;
            int next_k = k0 + BK;
            if (next_k < block_end) {
                load_decode_tile_guarded<16, DECODE16_CTA_N>(next, A, B, M, A_i32_stride, B_i32_stride, block_n, next_k, ldsA, ldsB);
            }
#pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                if (active) {
                    int kp = (kk >> 2) + ((lane >> 4) << 1);
                    v2i a;
                    a[0] = ldsA[cur][lane & 15][kp + 0];
                    a[1] = ldsA[cur][lane & 15][kp + 1];
                    v2i b;
                    b[0] = ldsB[cur][frag_n * 16 + (lane & 15)][kp + 0];
                    b[1] = ldsB[cur][frag_n * 16 + (lane & 15)][kp + 1];
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, acc);
                }
            }
            __syncthreads();
            cur = next;
        }
        if (active) {
            add_scaled_acc_16x16(total, acc, M, N, 0, block_n + frag_n * 16,
                                 k_group_idx, A_scales, B_scales, a_group_m,
                                 b_group_n, As_stride0, As_stride1,
                                 Bs_stride0, Bs_stride1);
        }
        __syncthreads();
    }
    if (active) store_wmma_16x16_any(C, C_dtype, M, N, 0, block_n + frag_n * 16, total);
}

__device__ __forceinline__ void decode32_block_scaled_body(
    const int *A, const int *B, const float *A_scales, const float *B_scales,
    void *C, int C_dtype, int M, int N, int K,
    int a_group_m, int a_group_k, int b_group_n, int b_group_k,
    int64_t As_stride0, int64_t As_stride1,
    int64_t Bs_stride0, int64_t Bs_stride1,
    int A_i32_stride, int B_i32_stride,
    int ldsA[2][32][LDS_STRIDE], int ldsB[2][DECODE32_CTA_N][LDS_STRIDE]) {
    int lane = threadIdx.x & 31;
    int wave = threadIdx.x >> 5;
    int block_n = blockIdx.x * DECODE32_CTA_N;
    bool active = wave < DECODE32_N_FRAGS * 2;
    int frag_m = wave & 1;
    int frag_n = wave >> 1;
    v8f total;
    zero8(total);
    for (int kg = 0; kg < K; kg += a_group_k) {
        int block_end = kg + a_group_k;
        if (block_end > K) block_end = K;
        int k_group_idx = kg / a_group_k;
        v8f acc;
        zero8(acc);
        load_decode_tile_guarded<32, DECODE32_CTA_N>(0, A, B, M, A_i32_stride, B_i32_stride, block_n, kg, ldsA, ldsB);
        __syncthreads();
        int cur = 0;
        for (int k0 = kg; k0 < block_end; k0 += BK) {
            int next = cur ^ 1;
            int next_k = k0 + BK;
            if (next_k < block_end) {
                load_decode_tile_guarded<32, DECODE32_CTA_N>(next, A, B, M, A_i32_stride, B_i32_stride, block_n, next_k, ldsA, ldsB);
            }
#pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                if (active) {
                    int kp = (kk >> 2) + ((lane >> 4) << 1);
                    v2i a;
                    a[0] = ldsA[cur][frag_m * 16 + (lane & 15)][kp + 0];
                    a[1] = ldsA[cur][frag_m * 16 + (lane & 15)][kp + 1];
                    v2i b;
                    b[0] = ldsB[cur][frag_n * 16 + (lane & 15)][kp + 0];
                    b[1] = ldsB[cur][frag_n * 16 + (lane & 15)][kp + 1];
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, acc);
                }
            }
            __syncthreads();
            cur = next;
        }
        if (active) {
            add_scaled_acc_16x16(total, acc, M, N, frag_m * 16,
                                 block_n + frag_n * 16, k_group_idx,
                                 A_scales, B_scales, a_group_m, b_group_n,
                                 As_stride0, As_stride1, Bs_stride0, Bs_stride1);
        }
        __syncthreads();
    }
    if (active) store_wmma_16x16_any(C, C_dtype, M, N, frag_m * 16, block_n + frag_n * 16, total);
}

__global__ __launch_bounds__(DECODE_THREADS, 2)
void fp8_block_scaled_gemm_m16_kernel(
    const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ A_scales, const float* __restrict__ B_scales,
    void* __restrict__ C, int C_dtype, int M, int N, int K,
    int a_group_m, int a_group_k, int b_group_n, int b_group_k,
    int64_t As_stride0, int64_t As_stride1,
    int64_t Bs_stride0, int64_t Bs_stride1,
    int A_i32_stride, int B_i32_stride) {
#if defined(__gfx1201__)
    __shared__ int ldsA[2][16][LDS_STRIDE];
    __shared__ int ldsB[2][DECODE16_CTA_N][LDS_STRIDE];
    decode16_block_scaled_body(A, B, A_scales, B_scales, C, C_dtype,
                               M, N, K, a_group_m, a_group_k,
                               b_group_n, b_group_k, As_stride0,
                               As_stride1, Bs_stride0, Bs_stride1,
                               A_i32_stride, B_i32_stride, ldsA, ldsB);
#endif
}

__global__ __launch_bounds__(DECODE_THREADS, 2)
void fp8_block_scaled_gemm_m32_kernel(
    const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ A_scales, const float* __restrict__ B_scales,
    void* __restrict__ C, int C_dtype, int M, int N, int K,
    int a_group_m, int a_group_k, int b_group_n, int b_group_k,
    int64_t As_stride0, int64_t As_stride1,
    int64_t Bs_stride0, int64_t Bs_stride1,
    int A_i32_stride, int B_i32_stride) {
#if defined(__gfx1201__)
    __shared__ int ldsA[2][32][LDS_STRIDE];
    __shared__ int ldsB[2][DECODE32_CTA_N][LDS_STRIDE];
    decode32_block_scaled_body(A, B, A_scales, B_scales, C, C_dtype,
                               M, N, K, a_group_m, a_group_k,
                               b_group_n, b_group_k, As_stride0,
                               As_stride1, Bs_stride0, Bs_stride1,
                               A_i32_stride, B_i32_stride, ldsA, ldsB);
#endif
}


// GUARD=false: M is a multiple of 64, every m-tile is full -> the original
// unguarded fast path, zero extra instructions. GUARD=true: the ragged final
// m-tile bounds-checks A rows; interior tiles still take the fast path via the
// per-workgroup full_m branch. The launcher picks GUARD by M % 64.
template <bool GUARD>
__global__ __launch_bounds__(THREADS, 2)
void fp8_block_scaled_gemm64_kernel(
    const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ A_scales, const float* __restrict__ B_scales,
    void* __restrict__ C, int C_dtype, int M, int N, int K,
    int a_group_m, int a_group_k, int b_group_n, int b_group_k,
    int64_t As_stride0, int64_t As_stride1,
    int64_t Bs_stride0, int64_t Bs_stride1,
    int A_i32_stride, int B_i32_stride) {
#if defined(__gfx1201__)
    __shared__ int ldsA[2][CTA_M][LDS_STRIDE];
    __shared__ int ldsB[2][CTA_N][LDS_STRIDE];
    int lane = threadIdx.x & 31;
    int wave = threadIdx.x >> 5;
    int block_m = blockIdx.y * CTA_M;
    int block_n = blockIdx.x * CTA_N;
    int frag_m = wave & 3;
    int frag_n0 = (wave >> 2) * 2;
    int frag_n1 = frag_n0 + 1;
    // GUARD=false collapses full_m to a compile-time true, so the loads below
    // reduce to the original unguarded fast path with no branch.
    const bool full_m = GUARD ? ((block_m + CTA_M) <= M) : true;
    v8f total0, total1;
    zero8(total0);
    zero8(total1);
    for (int kg = 0; kg < K; kg += a_group_k) {
        int block_end = kg + a_group_k;
        if (block_end > K) block_end = K;
        int k_group_idx = kg / a_group_k;
        v8f acc0, acc1;
        zero8(acc0);
        zero8(acc1);
        if (full_m) {
            load_ab_tile_64x64_impl<true>(0, A, B, A_i32_stride, B_i32_stride,
                                          block_m, block_n, kg, M, ldsA, ldsB);
        } else {
            load_ab_tile_64x64_impl<false>(0, A, B, A_i32_stride, B_i32_stride,
                                           block_m, block_n, kg, M, ldsA, ldsB);
        }
        __syncthreads();
        int cur = 0;
        for (int k0 = kg; k0 < block_end; k0 += BK) {
            int next = cur ^ 1;
            int next_k = k0 + BK;
            if (next_k < block_end) {
                if (full_m) {
                    load_ab_tile_64x64_impl<true>(next, A, B, A_i32_stride,
                        B_i32_stride, block_m, block_n, next_k, M, ldsA, ldsB);
                } else {
                    load_ab_tile_64x64_impl<false>(next, A, B, A_i32_stride,
                        B_i32_stride, block_m, block_n, next_k, M, ldsA, ldsB);
                }
            }
#pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                int kp = (kk >> 2) + ((lane >> 4) << 1);
                v2i a;
                a[0] = ldsA[cur][frag_m * 16 + (lane & 15)][kp + 0];
                a[1] = ldsA[cur][frag_m * 16 + (lane & 15)][kp + 1];
                v2i b0;
                b0[0] = ldsB[cur][frag_n0 * 16 + (lane & 15)][kp + 0];
                b0[1] = ldsB[cur][frag_n0 * 16 + (lane & 15)][kp + 1];
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b0, acc0);
                v2i b1;
                b1[0] = ldsB[cur][frag_n1 * 16 + (lane & 15)][kp + 0];
                b1[1] = ldsB[cur][frag_n1 * 16 + (lane & 15)][kp + 1];
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b1, acc1);
            }
            __syncthreads();
            cur = next;
        }
        add_scaled_acc_16x16(total0, acc0, M, N, block_m + frag_m * 16,
                             block_n + frag_n0 * 16, k_group_idx, A_scales,
                             B_scales, a_group_m, b_group_n, As_stride0,
                             As_stride1, Bs_stride0, Bs_stride1);
        add_scaled_acc_16x16(total1, acc1, M, N, block_m + frag_m * 16,
                             block_n + frag_n1 * 16, k_group_idx, A_scales,
                             B_scales, a_group_m, b_group_n, As_stride0,
                             As_stride1, Bs_stride0, Bs_stride1);
        __syncthreads();
    }
    store_wmma_16x16_any(C, C_dtype, M, N, block_m + frag_m * 16,
                         block_n + frag_n0 * 16, total0);
    store_wmma_16x16_any(C, C_dtype, M, N, block_m + frag_m * 16,
                         block_n + frag_n1 * 16, total1);
#endif
}

extern "C" void r9700_fp8_block_scaled_gemm_fp8_prefill_launcher(
    const void *A_bytes,
    const void *B_bytes,
    const float *A_scales,
    const float *B_scales,
    void *C,
    int C_dtype,
    int M, int N, int K,
    int a_group_m, int a_group_k,
    int b_group_n, int b_group_k,
    int64_t B_stride0, int64_t B_stride1,
    int64_t As_stride0, int64_t As_stride1,
    int64_t Bs_stride0, int64_t Bs_stride1,
    hipStream_t stream) {
    const int *A = reinterpret_cast<const int *>(A_bytes);
    const int *B = reinterpret_cast<const int *>(B_bytes);
    int A_i32_stride = K / 4;
    int B_i32_stride = static_cast<int>(B_stride0 / 4);
    dim3 block(THREADS);
    dim3 grid((N + CTA_N - 1) / CTA_N, (M + CTA_M - 1) / CTA_M);
    // Aligned M uses the unguarded template (identical to the original kernel);
    // only ragged M pays the row-bounds check on its final m-tile.
    if (M % CTA_M == 0) {
        hipLaunchKernelGGL((fp8_block_scaled_gemm64_kernel<false>), dim3(grid),
            dim3(block), 0, stream, A, B, A_scales, B_scales, C, C_dtype, M, N, K,
            a_group_m, a_group_k, b_group_n, b_group_k, As_stride0, As_stride1,
            Bs_stride0, Bs_stride1, A_i32_stride, B_i32_stride);
    } else {
        hipLaunchKernelGGL((fp8_block_scaled_gemm64_kernel<true>), dim3(grid),
            dim3(block), 0, stream, A, B, A_scales, B_scales, C, C_dtype, M, N, K,
            a_group_m, a_group_k, b_group_n, b_group_k, As_stride0, As_stride1,
            Bs_stride0, Bs_stride1, A_i32_stride, B_i32_stride);
    }
}


__device__ __forceinline__ float load_a_f32(const void *A, int dtype_id, int idx) {
    if (dtype_id == 1) return float(reinterpret_cast<const hip_bfloat16 *>(A)[idx]);
    return __half2float(reinterpret_cast<const __half *>(A)[idx]);
}

__device__ __forceinline__ int pack4_e4m3(float x0, float x1, float x2, float x3) {
    unsigned int b0 = __hip_cvt_float_to_fp8(x0, __HIP_SATFINITE, __HIP_E4M3);
    unsigned int b1 = __hip_cvt_float_to_fp8(x1, __HIP_SATFINITE, __HIP_E4M3);
    unsigned int b2 = __hip_cvt_float_to_fp8(x2, __HIP_SATFINITE, __HIP_E4M3);
    unsigned int b3 = __hip_cvt_float_to_fp8(x3, __HIP_SATFINITE, __HIP_E4M3);
    return static_cast<int>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

// One wave per row: the 32 lanes cooperatively scan [kg, kg+a_group_k) and
// reduce with a butterfly shuffle. The previous version had a single lane scan
// the whole group serially while the other 255 threads idled at the following
// __syncthreads(), costing ~68ns per K element per workgroup.
__device__ __forceinline__ void compute_row_group_scales(
    const void *A, int A_dtype, int M, int K, int kg, int a_group_k,
    float *row_scales, int max_rows) {
    constexpr int kWaves = DECODE_THREADS / 32;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    int end = kg + a_group_k;
    if (end > K) end = K;
    for (int row = wave; row < max_rows; row += kWaves) {
        float max_abs = 0.0f;
        if (row < M) {
            for (int k = kg + lane; k < end; k += 32) {
                float v = load_a_f32(A, A_dtype, row * K + k);
                max_abs = fmaxf(max_abs, fabsf(v));
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                max_abs = fmaxf(max_abs, __shfl_xor(max_abs, off, 32));
            }
        }
        if (lane == 0) {
            row_scales[row] = fmaxf(max_abs / 448.0f, 1.0f / (448.0f * 512.0f));
        }
    }
}

template <int CTA_M_SMALL, int CTA_N_SMALL>
__device__ __forceinline__ void load_fused_quant_decode_tile(
    int buf, const void *A, int A_dtype, const int *B,
    int M, int K, int B_i32_stride, int block_n, int k0,
    const float *row_scales,
    int ldsA[2][CTA_M_SMALL][LDS_STRIDE],
    int ldsB[2][CTA_N_SMALL][LDS_STRIDE]) {
    int total_a = CTA_M_SMALL * KPACK;
    int total_b = CTA_N_SMALL * KPACK;
    for (int linear = threadIdx.x; linear < total_a + total_b; linear += DECODE_THREADS) {
        if (linear < total_a) {
            int row = linear >> 4;
            int kp = linear & 15;
            int k = k0 + (kp << 2);
            int packed = 0;
            if (row < M) {
                float inv_scale = 1.0f / row_scales[row];
                float x0 = load_a_f32(A, A_dtype, row * K + k + 0) * inv_scale;
                float x1 = load_a_f32(A, A_dtype, row * K + k + 1) * inv_scale;
                float x2 = load_a_f32(A, A_dtype, row * K + k + 2) * inv_scale;
                float x3 = load_a_f32(A, A_dtype, row * K + k + 3) * inv_scale;
                packed = pack4_e4m3(x0, x1, x2, x3);
            }
            ldsA[buf][row][kp] = packed;
        } else {
            int blinear = linear - total_a;
            int row = blinear >> 4;
            int kp = blinear & 15;
            ldsB[buf][row][kp] = B[(block_n + row) * B_i32_stride + (k0 >> 2) + kp];
        }
    }
}

__device__ __forceinline__ void add_scaled_acc_16x16_fused_a(
    v8f &total, v8f acc, int M, int N, int base_m, int base_n,
    int k_group_idx, const float *row_scales, const float *B_scales,
    int b_group_n, int64_t Bs_stride0, int64_t Bs_stride1) {
    int lane = threadIdx.x & 31;
    int row = lane & 15;
    int col_group = (lane >> 4) * 8;
    int gn = base_n + row;
    float b_scale = 0.0f;
    if (gn < N) {
        int b_group = gn / b_group_n;
        b_scale = B_scales[b_group * Bs_stride0 + k_group_idx * Bs_stride1];
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int gm = base_m + col_group + i;
        if (gm < M && gn < N) {
            total[i] += acc[i] * row_scales[gm] * b_scale;
        }
    }
}

// ---------------------------------------------------------------------------
// M<=32 fused quant+GEMM inner loop, MT tiles of 16 tokens per pass over B.
//
// The scales for every K-group in this block's range are computed once, up
// front, into LDS. The K loop is then continuous: one global->LDS tile per
// BK=64 slice, double buffered across group boundaries, one __syncthreads() per
// tile. The previous version recomputed scales inside the group loop (extra
// barrier) and restarted the prefetch pipeline every 128 elements, so every
// group paid a cold-load stall and ~2 barriers per tile.
//
// The B loads are also split out of the A loop so their count is a compile-time
// constant (CTA_N*KPACK/DECODE_THREADS == 8), letting the compiler unroll and
// issue 8 independent global loads -- memory-level parallelism this kernel
// needs, being latency bound rather than bandwidth bound at these grid sizes.
// ---------------------------------------------------------------------------

// Four consecutive 16-bit activations in one 8-byte load (rows start 8-byte
// aligned: K is a multiple of 64).
__device__ __forceinline__ uint2 load_a_x4(const void *A, int idx) {
    return *reinterpret_cast<const uint2 *>(reinterpret_cast<const uint16_t *>(A) + idx);
}

__device__ __forceinline__ void unpack_a_x4(uint2 v, int dtype_id, float x[4]) {
    if (dtype_id == 1) {
        x[0] = __uint_as_float(v.x << 16);
        x[1] = __uint_as_float(v.x & 0xFFFF0000u);
        x[2] = __uint_as_float(v.y << 16);
        x[3] = __uint_as_float(v.y & 0xFFFF0000u);
    } else {
        const __half *h = reinterpret_cast<const __half *>(&v);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = __half2float(h[i]);
    }
}

// One wave per (row, K-group). Each wave issues the loads of SCALE_BATCH groups
// before it consumes any: this runs ahead of the first B load, so its memory
// latency is not hidden by anything else.
static constexpr int SCALE_BATCH = 8;

__device__ __forceinline__ void compute_row_group_scales_range(
    const void *A, int A_dtype, int M, int K, int a_group_k,
    int kg_begin, int kg_end, float *scales, int max_kg) {
    constexpr int kWaves = DECODE_THREADS / 32;
    const int lane = threadIdx.x & 31;
    const int ngroups = kg_end - kg_begin;
    int row = 0, g = threadIdx.x >> 5;
    while (row < M) {
        uint2 v[SCALE_BATCH];
        int slot[SCALE_BATCH];
#pragma unroll
        for (int b = 0; b < SCALE_BATCH; ++b) {
            while (g >= ngroups) { g -= ngroups; ++row; }
            const int k = (kg_begin + g) * a_group_k + lane * 4;
            const bool in = row < M;
            slot[b] = in ? row * max_kg + g : -1;
            v[b] = (in && k < K) ? load_a_x4(A, row * K + k) : make_uint2(0u, 0u);
            g += kWaves;
        }
#pragma unroll
        for (int b = 0; b < SCALE_BATCH; ++b) {
            if (slot[b] < 0) break;
            float x[4];
            unpack_a_x4(v[b], A_dtype, x);
            float mx = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
            if (lane == 0) scales[slot[b]] = fmaxf(mx / 448.0f, 1.0f / (448.0f * 512.0f));
        }
        while (g >= ngroups) { g -= ngroups; ++row; }
    }
    // Rows >= M are never read: the tile loader guards on row < M and the
    // accumulator guards on gm < M. No need to fill them.
}

// `g` is relative to the block's first K-group here and in the fold below.
template <int MT, int CTA_N_SMALL>
__device__ __forceinline__ void load_fused_quant_tile_v2(
    int buf, const void *A, int A_dtype, const int *B,
    int M, int K, int B_i32_stride, int block_n, int k0, int g,
    const float *scales, int max_kg,
    int ldsA[2][MT * 16][LDS_STRIDE], int ldsB[2][CTA_N_SMALL][LDS_STRIDE]) {
    constexpr int total_a = 16 * KPACK;              // 256 == DECODE_THREADS
    constexpr int total_b = CTA_N_SMALL * KPACK;     // 2048
    static_assert(total_a == DECODE_THREADS, "one A element per thread and tile");
    static_assert(total_b % DECODE_THREADS == 0, "B loads must unroll evenly");

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int row = mt * 16 + (threadIdx.x >> 4);
        int kp = threadIdx.x & 15;
        int k = k0 + (kp << 2);
        int packed = 0;
        if (row < M) {
            float inv_scale = 1.0f / scales[row * max_kg + g];
            float x[4];
            unpack_a_x4(load_a_x4(A, row * K + k), A_dtype, x);
            packed = pack4_e4m3(x[0] * inv_scale, x[1] * inv_scale,
                                x[2] * inv_scale, x[3] * inv_scale);
        }
        ldsA[buf][row][kp] = packed;
    }
#pragma unroll
    for (int i = 0; i < total_b / DECODE_THREADS; ++i) {
        int blinear = threadIdx.x + i * DECODE_THREADS;
        int row = blinear >> 4;
        int kp = blinear & 15;
        ldsB[buf][row][kp] = B[(block_n + row) * B_i32_stride + (k0 >> 2) + kp];
    }
}

__device__ __forceinline__ void add_scaled_acc_16x16_v2(
    v8f &total, v8f acc, int M, int N, int base_m, int base_n,
    int kg_begin, int g, const float *scales, int max_kg, const float *B_scales,
    int b_group_n, int64_t Bs_stride0, int64_t Bs_stride1) {
    int lane = threadIdx.x & 31;
    int row = lane & 15;
    int col_group = (lane >> 4) * 8;
    int gn = base_n + row;
    float b_scale = 0.0f;
    if (gn < N) {
        int b_group = gn / b_group_n;
        b_scale = B_scales[b_group * Bs_stride0 + (kg_begin + g) * Bs_stride1];
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int gm = base_m + col_group + i;
        if (gm < M && gn < N) {
            total[i] += acc[i] * scales[gm * max_kg + g] * b_scale;
        }
    }
}

// Accumulates one N-tile over this block's [kg_begin, kg_end) K-group range.
// Assumes `scales` is already populated and a __syncthreads() has followed.
template <int MT, int MAX_KG>
__device__ __forceinline__ void fused_quant_decode_accum_tile(
    const void *A, int A_dtype, const int *B, const float *B_scales,
    int M, int N, int K, int a_group_k, int b_group_n,
    int64_t Bs_stride0, int64_t Bs_stride1, int B_i32_stride,
    int kg_begin, int kg_end, int block_n,
    int ldsA[2][MT * 16][LDS_STRIDE], int ldsB[2][DECODE16_CTA_N][LDS_STRIDE],
    float *scales, v8f total[MT]) {
    const int lane = threadIdx.x & 31;
    const int frag_n = threadIdx.x >> 5;   // DECODE16_N_FRAGS == waves == 8
    const int tiles_per_group = a_group_k / BK;

    v8f acc[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        zero8(total[mt]);
        zero8(acc[mt]);
    }

    const int ntiles = K / BK;
    int t_begin = kg_begin * tiles_per_group;
    int t_end = kg_end * tiles_per_group;
    if (t_end > ntiles) t_end = ntiles;

    load_fused_quant_tile_v2<MT, DECODE16_CTA_N>(0, A, A_dtype, B, M, K, B_i32_stride,
        block_n, t_begin * BK, 0, scales, MAX_KG, ldsA, ldsB);
    __syncthreads();

    int cur = 0;
    for (int t = t_begin; t < t_end; ++t) {
        if (t + 1 < t_end) {
            // Writes buf cur^1, which every wave finished reading before the
            // barrier that ended iteration t-1. Safe to overlap with compute.
            load_fused_quant_tile_v2<MT, DECODE16_CTA_N>(cur ^ 1, A, A_dtype, B, M, K,
                B_i32_stride, block_n, (t + 1) * BK,
                (t + 1) / tiles_per_group - kg_begin, scales, MAX_KG, ldsA, ldsB);
        }
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            int kp = (kk >> 2) + ((lane >> 4) << 1);
            v2i b;
            b[0] = ldsB[cur][frag_n * 16 + (lane & 15)][kp + 0];
            b[1] = ldsB[cur][frag_n * 16 + (lane & 15)][kp + 1];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                v2i a;
                a[0] = ldsA[cur][mt * 16 + (lane & 15)][kp + 0];
                a[1] = ldsA[cur][mt * 16 + (lane & 15)][kp + 1];
                acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, acc[mt]);
            }
        }
        // Fold at a group boundary, and at the tail if K is not a whole number
        // of groups.
        if ((t + 1) % tiles_per_group == 0 || t + 1 == t_end) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                add_scaled_acc_16x16_v2(total[mt], acc[mt], M, N, mt * 16,
                    block_n + frag_n * 16, kg_begin, t / tiles_per_group - kg_begin,
                    scales, MAX_KG, B_scales, b_group_n, Bs_stride0, Bs_stride1);
                zero8(acc[mt]);
            }
        }
        __syncthreads();
        cur ^= 1;
    }
}

__device__ __forceinline__ void fused_quant_decode32_body(
    const void *A, int A_dtype, const int *B, const float *B_scales,
    void *C, int C_dtype, int M, int N, int K,
    int a_group_k, int b_group_n, int64_t Bs_stride0, int64_t Bs_stride1,
    int B_i32_stride,
    int ldsA[2][32][LDS_STRIDE], int ldsB[2][DECODE32_CTA_N][LDS_STRIDE],
    float row_scales[32]) {
    int lane = threadIdx.x & 31;
    int wave = threadIdx.x >> 5;
    int block_n = blockIdx.x * DECODE32_CTA_N;
    bool active = wave < DECODE32_N_FRAGS * 2;
    int frag_m = wave & 1;
    int frag_n = wave >> 1;
    v8f total;
    zero8(total);
    for (int kg = 0; kg < K; kg += a_group_k) {
        int block_end = kg + a_group_k;
        if (block_end > K) block_end = K;
        int k_group_idx = kg / a_group_k;
        compute_row_group_scales(A, A_dtype, M, K, kg, a_group_k, row_scales, 32);
        __syncthreads();
        v8f acc;
        zero8(acc);
        load_fused_quant_decode_tile<32, DECODE32_CTA_N>(0, A, A_dtype, B, M, K,
            B_i32_stride, block_n, kg, row_scales, ldsA, ldsB);
        __syncthreads();
        int cur = 0;
        for (int k0 = kg; k0 < block_end; k0 += BK) {
            int next = cur ^ 1;
            int next_k = k0 + BK;
            if (next_k < block_end) {
                load_fused_quant_decode_tile<32, DECODE32_CTA_N>(next, A, A_dtype, B,
                    M, K, B_i32_stride, block_n, next_k, row_scales, ldsA, ldsB);
            }
#pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                if (active) {
                    int kp = (kk >> 2) + ((lane >> 4) << 1);
                    v2i a;
                    a[0] = ldsA[cur][frag_m * 16 + (lane & 15)][kp + 0];
                    a[1] = ldsA[cur][frag_m * 16 + (lane & 15)][kp + 1];
                    v2i b;
                    b[0] = ldsB[cur][frag_n * 16 + (lane & 15)][kp + 0];
                    b[1] = ldsB[cur][frag_n * 16 + (lane & 15)][kp + 1];
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, acc);
                }
            }
            __syncthreads();
            cur = next;
        }
        if (active) {
            add_scaled_acc_16x16_fused_a(total, acc, M, N, frag_m * 16,
                block_n + frag_n * 16, k_group_idx, row_scales, B_scales,
                b_group_n, Bs_stride0, Bs_stride1);
        }
        __syncthreads();
    }
    if (active) store_wmma_16x16_any(C, C_dtype, M, N, frag_m * 16,
        block_n + frag_n * 16, total);
}

// ---------------------------------------------------------------------------
// Split-K decode path.
//
// grid.x = N/DECODE16_CTA_N is only 40 workgroups for the N=5120 shapes, which
// leaves 24 of the 64 CUs idle and gives 1 workgroup per CU -- far too few waves
// in flight to hide GDDR6 latency on a bandwidth-bound GEMV. Splitting the K
// loop across grid.y multiplies the workgroup count. Each split writes its own
// fp32 partial (no atomics, so the result is deterministic) and a trivial reduce
// kernel sums them into C.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void store_f32_16x16(
    float * __restrict__ P, int M, int N, int base_m, int base_n, v8f acc) {
    int lane = threadIdx.x & 31;
    int gn = base_n + (lane & 15);
    int m0 = base_m + ((lane >> 4) << 3);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int gm = m0 + i;
        if (gm < M && gn < N) P[gm * N + gn] = acc[i];
    }
}

template <int MT, int MAX_KG>
__global__ __launch_bounds__(DECODE_THREADS, 2)
void fp8_block_scaled_quant_gemm_splitk_kernel(
    const void* __restrict__ A, int A_dtype, const int* __restrict__ B,
    const float* __restrict__ B_scales, float* __restrict__ Cpart,
    int M, int N, int K, int a_group_k, int b_group_n,
    int64_t Bs_stride0, int64_t Bs_stride1, int B_i32_stride,
    int kg_total, int kg_per_split, int ntiles_n) {
#if defined(__gfx1201__)
    __shared__ int ldsA[2][MT * 16][LDS_STRIDE];
    __shared__ int ldsB[2][DECODE16_CTA_N][LDS_STRIDE];
    __shared__ float scales[MT * 16 * MAX_KG];
    int kg_begin = blockIdx.y * kg_per_split;
    if (kg_begin >= kg_total) return;   // block-uniform: safe before __syncthreads
    int kg_end = kg_begin + kg_per_split;
    if (kg_end > kg_total) kg_end = kg_total;

    // Scales depend only on A and the K range, not on the N tile: hoist.
    compute_row_group_scales_range(A, A_dtype, M, K, a_group_k, kg_begin, kg_end,
                                   scales, MAX_KG);
    __syncthreads();

    float *mine = Cpart + static_cast<size_t>(blockIdx.y) * M * N;
    for (int xi = blockIdx.x; xi < ntiles_n; xi += gridDim.x) {
        v8f total[MT];
        fused_quant_decode_accum_tile<MT, MAX_KG>(A, A_dtype, B, B_scales, M, N, K,
            a_group_k, b_group_n, Bs_stride0, Bs_stride1, B_i32_stride,
            kg_begin, kg_end, xi * DECODE16_CTA_N, ldsA, ldsB, scales, total);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            store_f32_16x16(mine, M, N, mt * 16,
                xi * DECODE16_CTA_N + (threadIdx.x >> 5) * 16, total[mt]);
        }
    }
#endif
}

__global__ __launch_bounds__(256)
void fp8_splitk_reduce_kernel(const float* __restrict__ P, void* __restrict__ C,
                              int C_dtype, int MN, int splits) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= MN) return;
    float s = 0.0f;
    for (int i = 0; i < splits; ++i) s += P[static_cast<size_t>(i) * MN + idx];
    store_scaled_value(C, C_dtype, idx, s);
}

// Workgroups we aim to have resident. Once grid.x is capped by
// decode16_xblocks_cap(), split-K is what refills the machine, so the best
// target rose from 128 to 256 (26.5 vs ~24 tok/s end-to-end).
static int splitk_target_wgs() {
    static int cached = -1;
    if (cached < 0) {
        const char *s = getenv("ESDMAX_FP8_SPLITK_WGS");
        int t = s ? atoi(s) : 256;
        cached = t < 1 ? 1 : t;
    }
    return cached;
}

static constexpr int SPLITK_MIN_GROUPS = 4;   // don't slice K too thin
static constexpr int SPLITK_MAX = 8;

// Each workgroup keeps DECODE16_CTA_N (=128) strided DRAM streams open, one per
// B row. Efficiency falls sharply as the number of *distinct* rows in flight
// (distinct blockIdx.x among resident workgroups, times 128) grows past ~8K:
// measured 81% at 5120 rows, 69% at 8192, 47% at 16384. Split-K adds workgroups
// but not distinct blockIdx.x, so it cannot fix this. Capping grid.x and having
// each workgroup walk several N tiles sequentially does.
// Explicit override via ESDMAX_FP8_XBLOCKS, or 0 when unset (=> shape-derived
// default below). An explicit value forces a single constant for every shape,
// which is what the XBLOCKS sweep/tuning harness relies on.
static int decode16_xblocks_cap_env() {
    static int cached = -2;
    if (cached == -2) {
        const char *s = getenv("ESDMAX_FP8_XBLOCKS");
        int t = s ? atoi(s) : 0;
        cached = (s && t < 1) ? 1 : t;
    }
    return cached;
}

// grid.x cap for the M<=16 kernel. The physical quantity is grid.x itself --
// distinct row-groups (blockIdx.x * CTA_N rows) streaming from DRAM at once: too
// many thrash the DRAM row-streams, too few starve the machine of waves (and
// split-K cannot add distinct blockIdx.x). No single constant suits every shape,
// so the caller passes a per-shape cap (`cap_arg`); the per-shape table lives in
// the Python backend (one model, one card, by design). Precedence:
//   cap_arg > 0        -> use it (the per-shape value from Python)
//   ESDMAX_FP8_XBLOCKS -> forces a constant for the sweep/tuning harness
//   otherwise          -> 10 (robust fallback)
static inline int decode16_xblocks(int N, int cap_arg) {
    int ntiles_n = (N + DECODE16_CTA_N - 1) / DECODE16_CTA_N;
    int env = decode16_xblocks_cap_env();
    int cap = cap_arg > 0 ? cap_arg : (env ? env : 10);
    if (ntiles_n <= cap) return ntiles_n;
    int tiles_per_wg = (ntiles_n + cap - 1) / cap;
    return (ntiles_n + tiles_per_wg - 1) / tiles_per_wg;
}

static inline int splitk_groups_per_split(int N, int K, int a_group_k, int cap) {
    int grid_x = decode16_xblocks(N, cap);
    int kg_total = (K + a_group_k - 1) / a_group_k;
    int want = (splitk_target_wgs() + grid_x - 1) / grid_x;
    if (want < 1) want = 1;
    if (want > SPLITK_MAX) want = SPLITK_MAX;
    int max_splits = kg_total / SPLITK_MIN_GROUPS;
    if (max_splits < 1) max_splits = 1;
    if (want > max_splits) want = max_splits;
    return (kg_total + want - 1) / want;   // groups per split
}

// The kernels above read whole 128-row N-tiles and keep a bounded number of
// K-groups in LDS. Everything else goes to the 64-row m32 kernel.
static inline bool decode_tiled_ok(int M, int N, int K, int a_group_k, int cap) {
    if (N % DECODE16_CTA_N != 0) return false;
    return M <= 16 || splitk_groups_per_split(N, K, a_group_k, cap) <= DECODE32_MAX_KG;
}

// Actual number of splits, recomputed from groups_per_split so that every split
// has at least one k-group -- otherwise its partial slice is never written and
// the reduce would sum uninitialized memory.
extern "C" int r9700_fp8_decode_splitk(int M, int N, int K, int a_group_k,
                                       int xblocks) {
    if (a_group_k <= 0 || !decode_tiled_ok(M, N, K, a_group_k, xblocks)) return 1;
    int kg_total = (K + a_group_k - 1) / a_group_k;
    int per = splitk_groups_per_split(N, K, a_group_k, xblocks);
    if (per <= 0) return 1;
    return (kg_total + per - 1) / per;
}

template <int MT, int MAX_KG>
__global__ __launch_bounds__(DECODE_THREADS, 2)
void fp8_block_scaled_quant_gemm_nosplit_kernel(
    const void* __restrict__ A, int A_dtype, const int* __restrict__ B,
    const float* __restrict__ B_scales, void* __restrict__ C, int C_dtype,
    int M, int N, int K, int a_group_k, int b_group_n,
    int64_t Bs_stride0, int64_t Bs_stride1, int B_i32_stride, int ntiles_n) {
#if defined(__gfx1201__)
    __shared__ int ldsA[2][MT * 16][LDS_STRIDE];
    __shared__ int ldsB[2][DECODE16_CTA_N][LDS_STRIDE];
    __shared__ float scales[MT * 16 * MAX_KG];
    int kg_total = (K + a_group_k - 1) / a_group_k;

    compute_row_group_scales_range(A, A_dtype, M, K, a_group_k, 0, kg_total,
                                   scales, MAX_KG);
    __syncthreads();

    for (int xi = blockIdx.x; xi < ntiles_n; xi += gridDim.x) {
        v8f total[MT];
        fused_quant_decode_accum_tile<MT, MAX_KG>(A, A_dtype, B, B_scales, M, N, K,
            a_group_k, b_group_n, Bs_stride0, Bs_stride1, B_i32_stride,
            0, kg_total, xi * DECODE16_CTA_N, ldsA, ldsB, scales, total);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            store_wmma_16x16_any(C, C_dtype, M, N, mt * 16,
                xi * DECODE16_CTA_N + (threadIdx.x >> 5) * 16, total[mt]);
        }
    }
#endif
}

__global__ __launch_bounds__(DECODE_THREADS, 2)
void fp8_block_scaled_quant_gemm_m32_kernel(
    const void* __restrict__ A, int A_dtype, const int* __restrict__ B,
    const float* __restrict__ B_scales, void* __restrict__ C, int C_dtype,
    int M, int N, int K, int a_group_k, int b_group_n,
    int64_t Bs_stride0, int64_t Bs_stride1, int B_i32_stride) {
#if defined(__gfx1201__)
    __shared__ int ldsA[2][32][LDS_STRIDE];
    __shared__ int ldsB[2][DECODE32_CTA_N][LDS_STRIDE];
    __shared__ float row_scales[32];
    fused_quant_decode32_body(A, A_dtype, B, B_scales, C, C_dtype, M, N, K,
        a_group_k, b_group_n, Bs_stride0, Bs_stride1, B_i32_stride,
        ldsA, ldsB, row_scales);
#endif
}

extern "C" void r9700_fp8_block_scaled_quant_gemm_fp8_launcher(
    const void *A, int A_dtype,
    const void *B_bytes,
    const float *B_scales,
    void *C,
    int C_dtype,
    int M, int N, int K,
    int a_group_m, int a_group_k,
    int b_group_n, int b_group_k,
    int64_t B_stride0, int64_t B_stride1,
    int64_t Bs_stride0, int64_t Bs_stride1,
    float *partials, int splits, int xblocks,
    hipStream_t stream) {
    const int *B = reinterpret_cast<const int *>(B_bytes);
    int B_i32_stride = static_cast<int>(B_stride0 / 4);
    int ntiles_n = (N + DECODE16_CTA_N - 1) / DECODE16_CTA_N;
    const bool tiled = decode_tiled_ok(M, N, K, a_group_k, xblocks);
    if (tiled && splits > 1 && partials != nullptr) {
        int kg_total = (K + a_group_k - 1) / a_group_k;
        int per = splitk_groups_per_split(N, K, a_group_k, xblocks);
        dim3 block(DECODE_THREADS);
        dim3 grid(decode16_xblocks(N, xblocks), splits);
        if (M <= 16) {
            hipLaunchKernelGGL((fp8_block_scaled_quant_gemm_splitk_kernel<1, DECODE16_MAX_KG>),
                dim3(grid), dim3(block), 0, stream, A, A_dtype, B, B_scales,
                partials, M, N, K, a_group_k, b_group_n, Bs_stride0, Bs_stride1,
                B_i32_stride, kg_total, per, ntiles_n);
        } else {
            hipLaunchKernelGGL((fp8_block_scaled_quant_gemm_splitk_kernel<2, DECODE32_MAX_KG>),
                dim3(grid), dim3(block), 0, stream, A, A_dtype, B, B_scales,
                partials, M, N, K, a_group_k, b_group_n, Bs_stride0, Bs_stride1,
                B_i32_stride, kg_total, per, ntiles_n);
        }
        int MN = M * N;
        hipLaunchKernelGGL((fp8_splitk_reduce_kernel), dim3((MN + 255) / 256),
            dim3(256), 0, stream, partials, C, C_dtype, MN, splits);
    } else if (tiled) {
        dim3 block(DECODE_THREADS);
        dim3 grid(decode16_xblocks(N, xblocks));
        if (M <= 16) {
            hipLaunchKernelGGL((fp8_block_scaled_quant_gemm_nosplit_kernel<1, DECODE16_MAX_KG>),
                dim3(grid), dim3(block), 0, stream, A, A_dtype, B, B_scales, C, C_dtype,
                M, N, K, a_group_k, b_group_n, Bs_stride0, Bs_stride1,
                B_i32_stride, ntiles_n);
        } else {
            hipLaunchKernelGGL((fp8_block_scaled_quant_gemm_nosplit_kernel<2, DECODE32_MAX_KG>),
                dim3(grid), dim3(block), 0, stream, A, A_dtype, B, B_scales, C, C_dtype,
                M, N, K, a_group_k, b_group_n, Bs_stride0, Bs_stride1,
                B_i32_stride, ntiles_n);
        }
    } else {
        dim3 block(DECODE_THREADS);
        dim3 grid((N + DECODE32_CTA_N - 1) / DECODE32_CTA_N);
        hipLaunchKernelGGL((fp8_block_scaled_quant_gemm_m32_kernel), dim3(grid),
            dim3(block), 0, stream, A, A_dtype, B, B_scales, C, C_dtype,
            M, N, K, a_group_k, b_group_n, Bs_stride0, Bs_stride1,
            B_i32_stride);
    }
}

extern "C" void r9700_fp8_block_scaled_gemm_fp8_launcher(
    const void *A_bytes,
    const void *B_bytes,
    const float *A_scales,
    const float *B_scales,
    void *C,
    int C_dtype,
    int M, int N, int K,
    int a_group_m, int a_group_k,
    int b_group_n, int b_group_k,
    int64_t B_stride0, int64_t B_stride1,
    int64_t As_stride0, int64_t As_stride1,
    int64_t Bs_stride0, int64_t Bs_stride1,
    hipStream_t stream) {
    const int *A = reinterpret_cast<const int *>(A_bytes);
    const int *B = reinterpret_cast<const int *>(B_bytes);
    int A_i32_stride = K / 4;
    int B_i32_stride = static_cast<int>(B_stride0 / 4);
    if (false) {
        printf("LAUNCH block_scaled_gemm_fp8 M=%d N=%d K=%d\n", M, N, K);
    }
    if (M <= 16) {
        dim3 block(DECODE_THREADS);
        dim3 grid((N + DECODE16_CTA_N - 1) / DECODE16_CTA_N);
       hipLaunchKernelGGL(( fp8_block_scaled_gemm_m16_kernel), dim3(grid), dim3(block), 0, stream, 
            A, B, A_scales, B_scales, C, C_dtype, M, N, K,
            a_group_m, a_group_k, b_group_n, b_group_k,
            As_stride0, As_stride1, Bs_stride0, Bs_stride1,
            A_i32_stride, B_i32_stride);
    } else {
        dim3 block(DECODE_THREADS);
        dim3 grid((N + DECODE32_CTA_N - 1) / DECODE32_CTA_N);
       hipLaunchKernelGGL(( fp8_block_scaled_gemm_m32_kernel), dim3(grid), dim3(block), 0, stream, 
            A, B, A_scales, B_scales, C, C_dtype, M, N, K,
            a_group_m, a_group_k, b_group_n, b_group_k,
            As_stride0, As_stride1, Bs_stride0, Bs_stride1,
            A_i32_stride, B_i32_stride);
    }
}

extern "C" void r9700_fp8_gemm_fp8_launcher(const void *A_bytes,
                                             const void *B_bytes,
                                             float *C,
                                             int M, int N, int K,
                                             hipStream_t stream) {
    const int *A = reinterpret_cast<const int *>(A_bytes);
    const int *B = reinterpret_cast<const int *>(B_bytes);
    int A_i32_stride = K / 4;
    int B_i32_stride = K / 4;

    if (M <= 1) {
        dim3 block(DECODE_THREADS);
        dim3 grid((N + DECODE16_CTA_N - 1) / DECODE16_CTA_N);
       hipLaunchKernelGGL(( fp8_gemm_m1_kernel), dim3(grid), dim3(block), 0, stream, A, B, C, M, N, K, A_i32_stride, B_i32_stride);
    } else if (M <= 8) {
        dim3 block(DECODE_THREADS);
        dim3 grid((N + DECODE16_CTA_N - 1) / DECODE16_CTA_N);
       hipLaunchKernelGGL(( fp8_gemm_m8_kernel), dim3(grid), dim3(block), 0, stream, A, B, C, M, N, K, A_i32_stride, B_i32_stride);
    } else if (M <= 16) {
        dim3 block(DECODE_THREADS);
        dim3 grid((N + DECODE16_CTA_N - 1) / DECODE16_CTA_N);
       hipLaunchKernelGGL(( fp8_gemm_m16_kernel), dim3(grid), dim3(block), 0, stream, A, B, C, M, N, K, A_i32_stride, B_i32_stride);
    } else if (M <= 32) {
        dim3 block(DECODE_THREADS);
        dim3 grid((N + DECODE32_CTA_N - 1) / DECODE32_CTA_N);
       hipLaunchKernelGGL(( fp8_gemm_m32_kernel), dim3(grid), dim3(block), 0, stream, A, B, C, M, N, K, A_i32_stride, B_i32_stride);
    } else {
        dim3 block(THREADS);
        dim3 grid((N + CTA_N - 1) / CTA_N, (M + CTA_M - 1) / CTA_M);
       hipLaunchKernelGGL(( fp8_gemm64_kernel), dim3(grid), dim3(block), 0, stream, A, B, C, M, N, K, A_i32_stride, B_i32_stride);
    }
}


// Prototype single-launch Qwen3.6 flat-layout GDN decode kernel for gfx1201.
// Narrow contract: M=1, H=8, HV=24, K=128, V=128, conv width=4.
static constexpr int GDN_H = 8;
static constexpr int GDN_HV = 24;
static constexpr int GDN_K = 128;
static constexpr int GDN_V = 128;
static constexpr int GDN_G = GDN_HV / GDN_H;
static constexpr int GDN_CONV_WIDTH = 4;
static constexpr int GDN_STATE_LEN = GDN_CONV_WIDTH - 1;
static constexpr int GDN_CONV_DIM = 2 * GDN_H * GDN_K + GDN_HV * GDN_V;
static constexpr int GDN_Z_OFFSET = GDN_CONV_DIM;
static constexpr int GDN_QKVZ_DIM = GDN_CONV_DIM + GDN_HV * GDN_V;
static constexpr int GDN_THREADS = 256;

__device__ __forceinline__ float bf16_to_float(hip_bfloat16 x) {
    return static_cast<float>(x);
}

__device__ __forceinline__ hip_bfloat16 float_to_bf16(float x) {
    return hip_bfloat16(x);
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_threshold_f32(float x) {
    return x <= 20.0f ? log1pf(expf(x)) : x;
}

__device__ __forceinline__ int gdn_feature_q(int h, int k) {
    return h * GDN_K + k;
}

__device__ __forceinline__ int gdn_feature_k(int h, int k) {
    return GDN_H * GDN_K + h * GDN_K + k;
}

__device__ __forceinline__ int gdn_feature_v(int hv, int v) {
    return 2 * GDN_H * GDN_K + hv * GDN_V + v;
}

__device__ float gdn_conv_update_one(const hip_bfloat16 *__restrict__ qkvz,
                                    hip_bfloat16 *__restrict__ conv_state,
                                    const hip_bfloat16 *__restrict__ conv_weight,
                                    int feature,
                                    int state_idx,
                                    int64_t conv_state_stride0,
                                    int64_t conv_state_stride1,
                                    int64_t conv_state_stride2,
                                    int64_t conv_weight_stride0,
                                    int64_t conv_weight_stride1,
                                    bool do_update) {
    float x = bf16_to_float(qkvz[feature]);
    float s0 = bf16_to_float(conv_state[state_idx * conv_state_stride0 +
                                        feature * conv_state_stride1 +
                                        0 * conv_state_stride2]);
    float s1 = bf16_to_float(conv_state[state_idx * conv_state_stride0 +
                                        feature * conv_state_stride1 +
                                        1 * conv_state_stride2]);
    float s2 = bf16_to_float(conv_state[state_idx * conv_state_stride0 +
                                        feature * conv_state_stride1 +
                                        2 * conv_state_stride2]);
    float w0 = bf16_to_float(conv_weight[feature * conv_weight_stride0 +
                                         0 * conv_weight_stride1]);
    float w1 = bf16_to_float(conv_weight[feature * conv_weight_stride0 +
                                         1 * conv_weight_stride1]);
    float w2 = bf16_to_float(conv_weight[feature * conv_weight_stride0 +
                                         2 * conv_weight_stride1]);
    float w3 = bf16_to_float(conv_weight[feature * conv_weight_stride0 +
                                         3 * conv_weight_stride1]);
    float y = silu_f32(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x);
    y = bf16_to_float(float_to_bf16(y));
    if (do_update) {
        conv_state[state_idx * conv_state_stride0 + feature * conv_state_stride1 +
                   0 * conv_state_stride2] = float_to_bf16(s1);
        conv_state[state_idx * conv_state_stride0 + feature * conv_state_stride1 +
                   1 * conv_state_stride2] = float_to_bf16(s2);
        conv_state[state_idx * conv_state_stride0 + feature * conv_state_stride1 +
                   2 * conv_state_stride2] = float_to_bf16(x);
    }
    return y;
}

__global__ __launch_bounds__(GDN_THREADS, 2)
void r9700_flat_gdn_decode_kernel(const hip_bfloat16 *__restrict__ qkvz,
                                  const hip_bfloat16 *__restrict__ ba,
                                  hip_bfloat16 *__restrict__ z_out,
                                  hip_bfloat16 *__restrict__ core_out,
                                  hip_bfloat16 *__restrict__ conv_state,
                                  const hip_bfloat16 *__restrict__ conv_weight,
                                  float *__restrict__ ssm_state,
                                  const float *__restrict__ A_log,
                                  const void *__restrict__ dt_bias,
                                  const int *__restrict__ state_indices,
                                  int dt_bias_dtype,
                                  int64_t dt_bias_stride0,
                                  int64_t conv_state_stride0,
                                  int64_t conv_state_stride1,
                                  int64_t conv_state_stride2,
                                  int64_t conv_weight_stride0,
                                  int64_t conv_weight_stride1,
                                  int64_t ssm_state_stride0,
                                  int64_t z_stride0,
                                  int64_t z_stride1,
                                  int64_t core_stride0,
                                  int64_t core_stride1) {
#if defined(__gfx1201__)
    __shared__ float q[GDN_K];
    __shared__ float k[GDN_K];
    __shared__ float q_norm;
    __shared__ float k_norm;

    int h = blockIdx.x;
    int tid = threadIdx.x;
    int state_idx = state_indices[0];
    if (state_idx < 0 || h >= GDN_H) return;

    if (tid < GDN_K) {
        int kk = tid;
        q[kk] = gdn_conv_update_one(qkvz, conv_state, conv_weight,
                                    gdn_feature_q(h, kk), state_idx,
                                    conv_state_stride0, conv_state_stride1,
                                    conv_state_stride2, conv_weight_stride0,
                                    conv_weight_stride1, true);
        k[kk] = gdn_conv_update_one(qkvz, conv_state, conv_weight,
                                    gdn_feature_k(h, kk), state_idx,
                                    conv_state_stride0, conv_state_stride1,
                                    conv_state_stride2, conv_weight_stride0,
                                    conv_weight_stride1, true);
    }
    __syncthreads();

    if (tid == 0) {
        float qs = 0.0f;
        float ks = 0.0f;
#pragma unroll
        for (int kk = 0; kk < GDN_K; ++kk) {
            qs += q[kk] * q[kk];
            ks += k[kk] * k[kk];
        }
        q_norm = rsqrtf(qs + 1e-6f) * rsqrtf(static_cast<float>(GDN_K));
        k_norm = rsqrtf(ks + 1e-6f);
    }
    __syncthreads();
    if (tid < GDN_K) {
        q[tid] *= q_norm;
        k[tid] *= k_norm;
    }
    __syncthreads();

    for (int local = tid; local < GDN_G * GDN_V; local += GDN_THREADS) {
        int g = local / GDN_V;
        int v = local - g * GDN_V;
        int hv = h * GDN_G + g;
        float v_val = gdn_conv_update_one(qkvz, conv_state, conv_weight,
                                          gdn_feature_v(hv, v), state_idx,
                                          conv_state_stride0, conv_state_stride1,
                                          conv_state_stride2, conv_weight_stride0,
                                          conv_weight_stride1, true);
        float b_val = bf16_to_float(ba[hv]);
        float a_val = bf16_to_float(ba[GDN_HV + hv]);
        float dt_val = 0.0f;
        int64_t dt_off = hv * dt_bias_stride0;
        if (dt_bias_dtype == 0) {
            dt_val = reinterpret_cast<const float *>(dt_bias)[dt_off];
        } else if (dt_bias_dtype == 1) {
            dt_val = bf16_to_float(
                reinterpret_cast<const hip_bfloat16 *>(dt_bias)[dt_off]);
        } else {
            dt_val = __half2float(reinterpret_cast<const __half *>(dt_bias)[dt_off]);
        }
        float x = a_val + dt_val;
        float g_val = -expf(A_log[hv]) * softplus_threshold_f32(x);
        float beta = 1.0f / (1.0f + expf(-b_val));
        float decay = expf(g_val);
        float dot_hk = 0.0f;
        int state_base = state_idx * ssm_state_stride0 + hv * GDN_V * GDN_K +
                         v * GDN_K;
#pragma unroll 4
        for (int kk = 0; kk < GDN_K; ++kk) {
            dot_hk += ssm_state[state_base + kk] * k[kk];
        }
        float v_update = (v_val - dot_hk * decay) * beta;
        float out = 0.0f;
#pragma unroll 4
        for (int kk = 0; kk < GDN_K; ++kk) {
            float h_new = ssm_state[state_base + kk] * decay + v_update * k[kk];
            ssm_state[state_base + kk] = h_new;
            out += h_new * q[kk];
        }
        z_out[hv * z_stride0 + v * z_stride1] =
            qkvz[GDN_Z_OFFSET + hv * GDN_V + v];
        core_out[hv * core_stride0 + v * core_stride1] = float_to_bf16(out);
    }
#endif
}

extern "C" void r9700_flat_gdn_decode_launcher(
    const void *qkvz, const void *ba, void *z_out, void *core_out,
    void *conv_state, const void *conv_weight, float *ssm_state,
    const float *A_log, const void *dt_bias, const int *state_indices,
    int dt_bias_dtype, int64_t dt_bias_stride0,
    int64_t conv_state_stride0, int64_t conv_state_stride1,
    int64_t conv_state_stride2, int64_t conv_weight_stride0,
    int64_t conv_weight_stride1, int64_t ssm_state_stride0,
    int64_t z_stride0, int64_t z_stride1, int64_t core_stride0,
    int64_t core_stride1, hipStream_t stream) {
    dim3 grid(GDN_H);
    dim3 block(GDN_THREADS);
    hipLaunchKernelGGL(r9700_flat_gdn_decode_kernel, grid, block, 0, stream,
                       reinterpret_cast<const hip_bfloat16 *>(qkvz),
                       reinterpret_cast<const hip_bfloat16 *>(ba),
                       reinterpret_cast<hip_bfloat16 *>(z_out),
                       reinterpret_cast<hip_bfloat16 *>(core_out),
                       reinterpret_cast<hip_bfloat16 *>(conv_state),
                       reinterpret_cast<const hip_bfloat16 *>(conv_weight),
                       ssm_state, A_log, dt_bias, state_indices,
                       dt_bias_dtype, dt_bias_stride0,
                       conv_state_stride0, conv_state_stride1,
                       conv_state_stride2, conv_weight_stride0,
                       conv_weight_stride1, ssm_state_stride0,
                       z_stride0, z_stride1, core_stride0, core_stride1);
}
