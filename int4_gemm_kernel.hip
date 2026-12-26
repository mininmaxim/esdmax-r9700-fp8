// R9700 (gfx1201, RDNA4) W4A8 linear kernels for the "fractional_q4" weight
// format (Muse Glimmer 1.5 INT4: uint4 codes, group size 256 along K, fp16
// scale + fp16 fractional zero point per group) with dynamic per-token
// symmetric INT8 activations -- the exact recipe the model was trained with.
//
//   w[n,k]   = (q[n,k] + offset[n,g]) * scale[n,g]            g = k / 256
//   x[m,k]  ~=  xq[m,k] * xs[m]                               xq in [-127,127]
//   y[m,n]   = xs[m] * sum_g scale[n,g] * ( sum_{k in g} q[n,k]*xq[m,k]
//                                           + offset[n,g] * sum_{k in g} xq[m,k] )
//
// The inner integer dot product runs on the RDNA4 integer WMMA
// (v_wmma_i32_16x16x32_iu4): the checkpoint's packed nibbles are fed to the
// instruction as they are (low nibble = even column is exactly the operand
// layout), so the weight is never unpacked. An int8 activation is split into
// two nibble planes, xq = 16*hi + lo with hi signed and lo unsigned, giving two
// WMMAs per 32 weights x 16 rows x 16 tokens.
//
// Memory layout ("tile" layout, produced once at load time by the Python side):
// a wave owns 16 consecutive output rows and walks K in chunks of 32. For chunk
// c, lane l reads 8 bytes: row (l & 15), bytes [16c + 8*(l>>4), +8). The repack
// stores those 32x8 bytes contiguously, so every wave reads one purely
// sequential DRAM stream (256 B per load instruction, 4 cache lines) instead of
// 16 strided row streams.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <stdint.h>
#include <stdlib.h>

// The activation quantiser must follow the trained recipe bit for bit (fp16
// scale, true division, round-to-nearest-even) although the extension is built
// with -ffast-math, which folds a float->half->float round trip and turns the
// division into a reciprocal multiply. So the fp16 rounding is done on the bit
// pattern and reciprocal math is switched off for this file.
#pragma clang fp reciprocal(off) reassociate(off)

using fq4_v2i = int __attribute__((ext_vector_type(2)));
using fq4_v8i = int __attribute__((ext_vector_type(8)));
using fq4_v8f = float __attribute__((ext_vector_type(8)));

static constexpr int FQ4_GROUP = 256;                   // weights per scale group
static constexpr int FQ4_CHUNK = 32;                    // K per WMMA
static constexpr int FQ4_CPG = FQ4_GROUP / FQ4_CHUNK;   // chunks per group
static constexpr int FQ4_WAVES = 4;                     // waves per workgroup
static constexpr int FQ4_THREADS = FQ4_WAVES * 32;
static constexpr int FQ4_QTHREADS = 1024;               // activation-quant block
static constexpr int FQ4_MAX_GROUPS = 256;              // K <= 65536

__device__ __forceinline__ float fq4_load_x(const void *X, int dtype, int64_t idx) {
    if (dtype == 1) return float(reinterpret_cast<const hip_bfloat16 *>(X)[idx]);
    if (dtype == 2) return __half2float(reinterpret_cast<const __half *>(X)[idx]);
    return reinterpret_cast<const float *>(X)[idx];
}

// Round a positive float to the nearest fp16 value (ties to even), as a float.
__device__ __forceinline__ float fq4_round_to_fp16(float v) {
    if (v >= 65504.0f) return 65504.0f;
    if (v < 6.103515625e-05f) {          // fp16 subnormal range: quantum 2^-24
        return rintf(v * 16777216.0f) * 5.9604644775390625e-8f;
    }
    unsigned int b = __float_as_uint(v);
    b += 0xFFFu + ((b >> 13) & 1u);       // RNE on the 13 dropped mantissa bits
    b &= ~0x1FFFu;
    return __uint_as_float(b);
}

// INT8 code of x: rtne(x / scale) clamped to +-127. The hardware divide is up to
// an ulp off, which sends an exact .5 quotient (they do occur: bf16 / fp16 has few
// mantissa bits) to the wrong neighbour. One residual step makes it exact.
__device__ __forceinline__ int fq4_code(float x, float scale) {
    float q = x / scale;
    q += __builtin_fmaf(-q, scale, x) / scale;
    return static_cast<int>(fminf(fmaxf(rintf(q), -127.0f), 127.0f));
}

__device__ __forceinline__ void fq4_store(void *C, int dtype, int64_t idx, float v) {
    if (dtype == 0) {
        reinterpret_cast<float *>(C)[idx] = v;
    } else if (dtype == 1) {
        reinterpret_cast<hip_bfloat16 *>(C)[idx] = hip_bfloat16(v);
    } else {
        reinterpret_cast<__half *>(C)[idx] = __float2half(v);
    }
}

// Byte address of activation byte j (two codes) of token m in the tile layout.
__device__ __forceinline__ int64_t fq4_plane_addr(int m, int j, int chunks) {
    int mt = m >> 4, r = m & 15;
    int c = j >> 4, half = (j >> 3) & 1, b = j & 7;
    return ((static_cast<int64_t>(mt) * chunks + c) * 32 + half * 16 + r) * 8 + b;
}

// Per-token dynamic symmetric INT8 activation quantisation.
//   scale = fp16(max(amax / 127, 2^-24));  q = rtne(x / scale).clamp(-127, 127)
// One 32-wave workgroup per token: this kernel sits in front of every GEMM, so
// its latency (not its throughput) is what matters at decode. After the amax
// reduction each wave owns whole scale groups. Emits the two nibble planes in
// tile layout, the per-group code sums S[m,g] (for the fractional zero point
// term) and xs[m]. Rows m >= M (padding up to a multiple of 16) are zero-filled.
__global__ __launch_bounds__(FQ4_QTHREADS)
void fq4_quant_act_kernel(const void *__restrict__ X, int x_dtype, int M, int K,
                          uint8_t *__restrict__ Alo, uint8_t *__restrict__ Ahi,
                          float *__restrict__ S, float *__restrict__ xs) {
    __shared__ float red[FQ4_QTHREADS / 32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int m = blockIdx.x;
    const int G = K / FQ4_GROUP;
    const int chunks = K / FQ4_CHUNK;
    const int half_k = K >> 1;
    const int64_t srow = (static_cast<int64_t>(m >> 4) * G) * 16 + (m & 15);
    if (m >= M) {
        for (int j = tid; j < half_k; j += FQ4_QTHREADS) {
            int64_t a = fq4_plane_addr(m, j, chunks);
            Alo[a] = 0;
            Ahi[a] = 0;
        }
        for (int g = tid; g < G; g += FQ4_QTHREADS) S[srow + static_cast<int64_t>(g) * 16] = 0.0f;
        if (tid == 0) xs[m] = 0.0f;
        return;
    }
    const int64_t xrow = static_cast<int64_t>(m) * K;
    float mx = 0.0f;
    for (int k = tid; k < K; k += FQ4_QTHREADS) mx = fmaxf(mx, fabsf(fq4_load_x(X, x_dtype, xrow + k)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
    if (lane == 0) red[wave] = mx;
    __syncthreads();
    mx = red[lane];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
    const float scale = fq4_round_to_fp16(fmaxf(mx / 127.0f, 5.9604644775390625e-8f));
    for (int g = wave; g < G; g += FQ4_QTHREADS / 32) {
        int s = 0;
#pragma unroll
        for (int it = 0; it < FQ4_GROUP / 64; ++it) {
            const int j = g * (FQ4_GROUP / 2) + it * 32 + lane;   // byte (code pair) index
            float x0 = fq4_load_x(X, x_dtype, xrow + 2 * j);
            float x1 = fq4_load_x(X, x_dtype, xrow + 2 * j + 1);
            int q0 = fq4_code(x0, scale);
            int q1 = fq4_code(x1, scale);
            int64_t a = fq4_plane_addr(m, j, chunks);
            Alo[a] = static_cast<uint8_t>((q0 & 15) | ((q1 & 15) << 4));
            Ahi[a] = static_cast<uint8_t>(((q0 >> 4) & 15) | (((q1 >> 4) & 15) << 4));
            s += q0 + q1;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
        if (lane == 0) S[srow + static_cast<int64_t>(g) * 16] = static_cast<float>(s);
    }
    if (tid == 0) xs[m] = scale;
}

// Accumulates groups [g0, g1) of row tile t for MT token tiles into f.
template <int MT>
__device__ __forceinline__ void fq4_accumulate(
    const fq4_v2i *__restrict__ W, const __half *__restrict__ SO,
    const fq4_v2i *__restrict__ Alo, const fq4_v2i *__restrict__ Ahi,
    const float *__restrict__ S, int G, int chunks, int mt0, int t, int g0, int g1,
    int lane, fq4_v8f *f) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    const int half = lane >> 4;
    const fq4_v2i *w = W + static_cast<int64_t>(t) * chunks * 32 + lane;
    const __half *so = SO + static_cast<int64_t>(t) * G * 32 + (lane & 15);
    for (int g = g0; g < g1; ++g) {
        fq4_v8i lo[MT], hi[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { lo[mt][i] = 0; hi[mt][i] = 0; }
        }
        fq4_v2i b[FQ4_CPG];
#pragma unroll
        for (int c = 0; c < FQ4_CPG; ++c) b[c] = w[static_cast<int64_t>(g * FQ4_CPG + c) * 32];
#pragma unroll
        for (int c = 0; c < FQ4_CPG; ++c) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int64_t ai = (static_cast<int64_t>(mt0 + mt) * chunks + g * FQ4_CPG + c) * 32 + lane;
                lo[mt] = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(false, Alo[ai], false, b[c], lo[mt], false);
                hi[mt] = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, Ahi[ai], false, b[c], hi[mt], false);
            }
        }
        const float sc = __half2float(so[static_cast<int64_t>(g) * 32]);
        const float of = __half2float(so[static_cast<int64_t>(g) * 32 + 16]);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const float *s = S + (static_cast<int64_t>(mt0 + mt) * G + g) * 16 + half * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                f[mt][i] += (static_cast<float>(lo[mt][i] + hi[mt][i] * 16) + of * s[i]) * sc;
            }
        }
    }
#endif
}

template <int MT>
__device__ __forceinline__ void fq4_store_tile(void *__restrict__ C, int C_dtype,
                                               const float *__restrict__ xs, int M, int N,
                                               int mt0, int t, int lane, const fq4_v8f *f) {
    const int n = t * 16 + (lane & 15);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = (mt0 + mt) * 16 + (lane >> 4) * 8 + i;
            if (m < M) fq4_store(C, C_dtype, static_cast<int64_t>(m) * N + n, f[mt][i] * xs[m]);
        }
    }
}

// W4A8 GEMM, MT token tiles (16 tokens each) per pass over the weights.
// No LDS and no barriers: every wave is independent and streams its own tiles.
template <int MT>
__global__ __launch_bounds__(FQ4_THREADS)
void fq4_gemm_kernel(const fq4_v2i *__restrict__ W, const __half *__restrict__ SO,
                     const fq4_v2i *__restrict__ Alo, const fq4_v2i *__restrict__ Ahi,
                     const float *__restrict__ S, const float *__restrict__ xs,
                     void *__restrict__ C, int C_dtype, int M, int N, int K, int mt0) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int G = K / FQ4_GROUP;
    const int chunks = K / FQ4_CHUNK;
    const int ntiles = N >> 4;
    const int stride = gridDim.x * FQ4_WAVES;
    for (int t = blockIdx.x * FQ4_WAVES + wave; t < ntiles; t += stride) {
        fq4_v8f f[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) f[mt][i] = 0.0f;
        }
        fq4_accumulate<MT>(W, SO, Alo, Ahi, S, G, chunks, mt0, t, 0, G, lane, f);
        fq4_store_tile<MT>(C, C_dtype, xs, M, N, mt0, t, lane, f);
    }
}

// Split-K variant for shapes with few row tiles: the SPLIT waves of a workgroup
// share one row tile and each streams a K segment, so a short, wide layer still
// keeps enough independent DRAM streams in flight. Partials meet in LDS.
template <int MT, int SPLIT>
__global__ __launch_bounds__(SPLIT * 32)
void fq4_gemm_splitk_kernel(const fq4_v2i *__restrict__ W, const __half *__restrict__ SO,
                            const fq4_v2i *__restrict__ Alo, const fq4_v2i *__restrict__ Ahi,
                            const float *__restrict__ S, const float *__restrict__ xs,
                            void *__restrict__ C, int C_dtype, int M, int N, int K, int mt0) {
    __shared__ float part[SPLIT - 1][MT][8][32];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int G = K / FQ4_GROUP;
    const int chunks = K / FQ4_CHUNK;
    const int ntiles = N >> 4;
    const int g0 = (wave * G) / SPLIT;
    const int g1 = ((wave + 1) * G) / SPLIT;
    for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
        fq4_v8f f[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) f[mt][i] = 0.0f;
        }
        fq4_accumulate<MT>(W, SO, Alo, Ahi, S, G, chunks, mt0, t, g0, g1, lane, f);
        if (wave > 0) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) part[wave - 1][mt][i][lane] = f[mt][i];
            }
        }
        __syncthreads();
        if (wave == 0) {
#pragma unroll
            for (int s = 0; s < SPLIT - 1; ++s) {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) f[mt][i] += part[s][mt][i][lane];
                }
            }
            fq4_store_tile<MT>(C, C_dtype, xs, M, N, mt0, t, lane, f);
        }
        __syncthreads();
    }
}

static int fq4_env_int(const char *name, int dflt) {
    const char *v = getenv(name);
    if (v == nullptr || *v == '\0') return dflt;
    return atoi(v);
}

extern "C" bool r9700_fq4_supports(int64_t M, int64_t N, int64_t K) {
    return M > 0 && N > 0 && K > 0 && (N % 16) == 0 && (K % FQ4_GROUP) == 0 &&
           K <= static_cast<int64_t>(FQ4_MAX_GROUPS) * FQ4_GROUP;
}

// X [M,K] (f32=0 / bf16=1 / f16=2), W tile layout (N*K/2 bytes), SO tile layout
// ([N/16][K/256][2][16] fp16: scale, offset), C [M,N]. Scratch (caller-owned):
// Alo/Ahi Mpad*K/2 bytes each, S Mpad*K/256 floats, xs Mpad floats, where
// Mpad = roundup(M, 16). xblocks > 0 caps the number of workgroups.
extern "C" void r9700_fq4_linear_launcher(const void *X, int x_dtype, int M, int K,
                                          const void *W, const void *SO, int N,
                                          void *C, int C_dtype,
                                          void *Alo, void *Ahi, float *S, float *xs,
                                          int xblocks, hipStream_t stream) {
    static const int env_xblocks = fq4_env_int("R9700_FQ4_XBLOCKS", 0);
    static const int env_mt = fq4_env_int("R9700_FQ4_MT", 4);
    static const int env_split = fq4_env_int("R9700_FQ4_SPLIT", -1);
    static const int env_target = fq4_env_int("R9700_FQ4_TARGET_WAVES", 1024);
    const int Mpad = (M + 15) & ~15;
    hipLaunchKernelGGL(fq4_quant_act_kernel, dim3(Mpad), dim3(FQ4_QTHREADS), 0, stream,
                       X, x_dtype, M, K, reinterpret_cast<uint8_t *>(Alo),
                       reinterpret_cast<uint8_t *>(Ahi), S, xs);
    const int ntiles = N >> 4;
    const int G = K / FQ4_GROUP;
    // Aim for at least FQ4_TARGET_WAVES independent weight streams.
    int split = env_split;
    if (split < 0) {
        split = 1;
        while (split < 8 && ntiles * split < env_target && G >= split * 2) split *= 2;
    }
    if (split > G) split = 1;
    int grid = split > 1 ? ntiles : (ntiles + FQ4_WAVES - 1) / FQ4_WAVES;
    int cap = xblocks > 0 ? xblocks : env_xblocks;
    if (cap > 0 && cap < grid) grid = cap;
    const auto *w = reinterpret_cast<const fq4_v2i *>(W);
    const auto *so = reinterpret_cast<const __half *>(SO);
    const auto *alo = reinterpret_cast<const fq4_v2i *>(Alo);
    const auto *ahi = reinterpret_cast<const fq4_v2i *>(Ahi);
    const int mtiles = Mpad >> 4;
#define FQ4_LAUNCH(MT)                                                                      \
    do {                                                                                    \
        if (split == 8) {                                                                   \
            hipLaunchKernelGGL((fq4_gemm_splitk_kernel<MT, 8>), dim3(grid), dim3(256), 0,   \
                               stream, w, so, alo, ahi, S, xs, C, C_dtype, M, N, K, mt0);   \
        } else if (split == 4) {                                                            \
            hipLaunchKernelGGL((fq4_gemm_splitk_kernel<MT, 4>), dim3(grid), dim3(128), 0,   \
                               stream, w, so, alo, ahi, S, xs, C, C_dtype, M, N, K, mt0);   \
        } else if (split == 2) {                                                            \
            hipLaunchKernelGGL((fq4_gemm_splitk_kernel<MT, 2>), dim3(grid), dim3(64), 0,    \
                               stream, w, so, alo, ahi, S, xs, C, C_dtype, M, N, K, mt0);   \
        } else {                                                                            \
            hipLaunchKernelGGL(fq4_gemm_kernel<MT>, dim3(grid), dim3(FQ4_THREADS), 0,       \
                               stream, w, so, alo, ahi, S, xs, C, C_dtype, M, N, K, mt0);   \
        }                                                                                   \
        mt0 += MT;                                                                          \
    } while (0)
    for (int mt0 = 0; mt0 < mtiles;) {
        const int rem = mtiles - mt0;
        if (rem >= 4 && env_mt >= 4) {
            FQ4_LAUNCH(4);
        } else if (rem >= 2 && env_mt >= 2) {
            FQ4_LAUNCH(2);
        } else {
            FQ4_LAUNCH(1);
        }
    }
#undef FQ4_LAUNCH
}
