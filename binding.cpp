#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPException.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <climits>
#include <cstdio>

extern "C" void r9700_fp8_gemm_fp8_launcher(const void *A_bytes,
                                             const void *B_bytes,
                                             float *C,
                                             int M, int N, int K,
                                             hipStream_t stream);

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
    hipStream_t stream);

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
    hipStream_t stream);

extern "C" int r9700_fp8_decode_splitk(int M, int N, int K, int a_group_k,
                                       int xblocks);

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
    hipStream_t stream);


extern "C" void r9700_flat_gdn_decode_launcher(
    const void *qkvz, const void *ba, void *z_out, void *core_out,
    void *conv_state, const void *conv_weight, float *ssm_state,
    const float *A_log, const void *dt_bias, const int *state_indices,
    int dt_bias_dtype, int64_t dt_bias_stride0,
    int64_t conv_state_stride0, int64_t conv_state_stride1,
    int64_t conv_state_stride2, int64_t conv_weight_stride0,
    int64_t conv_weight_stride1, int64_t ssm_state_stride0,
    int64_t z_stride0, int64_t z_stride1, int64_t core_stride0,
    int64_t core_stride1, hipStream_t stream);

extern "C" bool r9700_moe_fp8_supports(int64_t M, int64_t topk, int64_t I, int64_t H);
extern "C" void r9700_moe_fp8_decode_launcher(
    const void *Aq, const float *As, const void *W13, const float *S13,
    const void *W2, const float *S2, const void *ids, int ids64,
    const void *wts, int w_dtype, void *Out, int out_dtype, float *Hbuf,
    int M, int topk, int E, int I, int H, hipStream_t stream);
extern "C" bool r9700_fq4_supports(int64_t M, int64_t N, int64_t K);
extern "C" void r9700_fq4_linear_launcher(const void *X, int x_dtype, int M, int K,
                                          const void *W, const void *SO, int N,
                                          void *C, int C_dtype,
                                          void *Alo, void *Ahi, float *S, float *xs,
                                          int xblocks, hipStream_t stream);

static void check_fp8_input(const torch::Tensor &x, const char *name) {
    TORCH_CHECK(x.is_cuda(), name, " must be a HIP/CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kUInt8 || x.scalar_type() == torch::kFloat8_e4m3fn,
                name, " must be torch.uint8 or torch.float8_e4m3fn");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 4 == 0,
                name, " data pointer must be 4-byte aligned");
}


static void check_fp8_device_input(const torch::Tensor &x, const char *name) {
    TORCH_CHECK(x.is_cuda(), name, " must be a HIP/CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kUInt8 ||
                    x.scalar_type() == torch::kFloat8_e4m3fn,
                name, " must be torch.uint8 or torch.float8_e4m3fn");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 4 == 0,
                name, " data pointer must be 4-byte aligned");
}

static void check_b_row_major_padded(const torch::Tensor &B,
                                     int64_t N, int64_t K,
                                     int64_t B_stride0,
                                     int64_t B_stride1) {
    check_fp8_device_input(B, "B");
    TORCH_CHECK(B.dim() == 2, "B must be a 2D tensor");
    TORCH_CHECK(B.size(0) == N && B.size(1) == K,
                "B must have logical shape [N, K]");
    TORCH_CHECK(B.stride(0) == B_stride0 && B.stride(1) == B_stride1,
                "passed B strides must match B.stride()");
    TORCH_CHECK(B_stride1 == 1,
                "B must use row-major K-contiguous layout, B.stride(1) == 1");
    TORCH_CHECK(B_stride0 >= K,
                "B row stride must be at least logical K");
    TORCH_CHECK((B_stride0 % 4) == 0,
                "B row stride must be divisible by 4 for packed uint32 loads");
}

torch::Tensor gemm_fp8(torch::Tensor A, torch::Tensor B, int64_t M, int64_t N, int64_t K) {
    TORCH_CHECK(M > 0 && N > 0 && K > 0, "M, N, K must be positive");
    TORCH_CHECK(K % 64 == 0, "K must be a multiple of 64");
    TORCH_CHECK(N % 64 == 0, "N must be a multiple of 64 for the gfx1201 kernels");
    TORCH_CHECK(M <= INT32_MAX && N <= INT32_MAX && K <= INT32_MAX, "dimensions exceed int32 range");
    check_fp8_input(A, "A");
    check_fp8_input(B, "B");
    int64_t physical_m = (M <= 16) ? 16 : ((M <= 32) ? 32 : ((M + 63) / 64) * 64);
    TORCH_CHECK(A.numel() >= physical_m * K,
                "A must contain at least physical_m*K bytes/elements; physical_m is 16 for M<=16, 32 for M<=32, otherwise round_up(M,64)");
    TORCH_CHECK(B.numel() >= N * K, "B must contain at least N*K bytes/elements in packed [N,K] layout");

    auto C = torch::empty({M, N}, A.options().dtype(torch::kFloat32));
    auto stream = at::hip::getCurrentHIPStream().stream();
    r9700_fp8_gemm_fp8_launcher(A.data_ptr(), B.data_ptr(), C.data_ptr<float>(),
                                static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}

static void check_scale_input(const torch::Tensor &x, const char *name) {
    TORCH_CHECK(x.is_cuda(), name, " must be a HIP/CUDA tensor");
    TORCH_CHECK(x.dim() == 2, name, " must be a 2D tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32,
                name, " must be torch.float32");
}

static int output_dtype_id(const torch::Tensor &x) {
    if (x.scalar_type() == torch::kFloat32) return 0;
    if (x.scalar_type() == torch::kBFloat16) return 1;
    if (x.scalar_type() == torch::kFloat16) return 2;
    TORCH_CHECK(false, "C must be float32, bfloat16, or float16");
}

bool supports_block_scaled_gemm_fp8(int64_t M, int64_t N, int64_t K,
                                   int64_t a_group_m, int64_t a_group_k,
                                   int64_t b_group_n, int64_t b_group_k) {
    return M > 0 && M <= 32 && N > 0 && K > 0 &&
           (N % 64) == 0 && (K % 64) == 0 &&
           a_group_m > 0 && a_group_k > 0 &&
           b_group_n > 0 && b_group_k > 0 &&
           (a_group_k % 64) == 0 && (b_group_k % 64) == 0;
}

void block_scaled_gemm_fp8(torch::Tensor A,
                                    torch::Tensor B,
                                    torch::Tensor A_scales,
                                    torch::Tensor B_scales,
                                    torch::Tensor C,
                                    int64_t M, int64_t N, int64_t K,
                                    int64_t a_group_m, int64_t a_group_k,
                                    int64_t b_group_n, int64_t b_group_k,
                                    int64_t B_stride0, int64_t B_stride1) {
    TORCH_CHECK(M > 0 && N > 0 && K > 0, "M, N, K must be positive");
    TORCH_CHECK(M <= 32,
                "block_scaled_gemm_fp8 currently supports decode M<=32 only");
    TORCH_CHECK(K % 64 == 0, "K must be a multiple of 64");
    TORCH_CHECK(N % 64 == 0,
                "N must be a multiple of 64 for the gfx1201 kernels");
    TORCH_CHECK(a_group_m > 0 && a_group_k > 0 && b_group_n > 0 && b_group_k > 0,
                "group sizes must be positive");
    TORCH_CHECK(a_group_k % 64 == 0 && b_group_k % 64 == 0,
                "K group sizes must be multiples of 64");
    TORCH_CHECK(M <= INT32_MAX && N <= INT32_MAX && K <= INT32_MAX,
                "dimensions exceed int32 range");
    check_fp8_input(A, "A");
    check_b_row_major_padded(B, N, K, B_stride0, B_stride1);
    check_scale_input(A_scales, "A_scales");
    check_scale_input(B_scales, "B_scales");
    TORCH_CHECK(C.is_cuda(), "C must be a HIP/CUDA tensor");
    TORCH_CHECK(C.dim() == 2 && C.size(0) == M && C.size(1) == N,
                "C must have shape [M, N]");
    TORCH_CHECK(C.is_contiguous(), "C must be contiguous");

    TORCH_CHECK(A.numel() >= M * K,
                "A must contain at least logical M*K elements");
    TORCH_CHECK(A_scales.size(0) >= (M + a_group_m - 1) / a_group_m,
                "A_scales first dimension is too small");
    TORCH_CHECK(A_scales.size(1) >= (K + a_group_k - 1) / a_group_k,
                "A_scales second dimension is too small");
    TORCH_CHECK(B_scales.size(0) >= (N + b_group_n - 1) / b_group_n,
                "B_scales first dimension is too small");
    TORCH_CHECK(B_scales.size(1) >= (K + b_group_k - 1) / b_group_k,
                "B_scales second dimension is too small");

    auto stream = at::hip::getCurrentHIPStream().stream();
    r9700_fp8_block_scaled_gemm_fp8_launcher(
        A.data_ptr(), B.data_ptr(), A_scales.data_ptr<float>(),
        B_scales.data_ptr<float>(), C.data_ptr(), output_dtype_id(C),
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        static_cast<int>(a_group_m), static_cast<int>(a_group_k),
        static_cast<int>(b_group_n), static_cast<int>(b_group_k),
        B_stride0, B_stride1,
        A_scales.stride(0), A_scales.stride(1),
        B_scales.stride(0), B_scales.stride(1), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

bool supports_block_scaled_gemm_fp8_prefill(int64_t M, int64_t N, int64_t K,
                                           int64_t a_group_m, int64_t a_group_k,
                                           int64_t b_group_n, int64_t b_group_k) {
    // M need not be a multiple of 64: the kernel guards the ragged final m-tile.
    return M > 32 && N > 0 && K > 0 &&
           (N % 64) == 0 && (K % 64) == 0 &&
           a_group_m > 0 && a_group_k > 0 &&
           b_group_n > 0 && b_group_k > 0 &&
           (a_group_k % 64) == 0 && (b_group_k % 64) == 0;
}

void block_scaled_gemm_fp8_prefill(torch::Tensor A,
                                            torch::Tensor B,
                                            torch::Tensor A_scales,
                                            torch::Tensor B_scales,
                                            torch::Tensor C,
                                            int64_t M, int64_t N, int64_t K,
                                            int64_t a_group_m, int64_t a_group_k,
                                            int64_t b_group_n, int64_t b_group_k,
                                            int64_t B_stride0, int64_t B_stride1) {
    TORCH_CHECK(M > 32, "block_scaled_gemm_fp8_prefill requires M > 32");
    TORCH_CHECK(N > 0 && K > 0, "N and K must be positive");
    TORCH_CHECK(K % 64 == 0, "K must be a multiple of 64");
    TORCH_CHECK(N % 64 == 0,
                "N must be a multiple of 64 for the gfx1201 kernels");
    TORCH_CHECK(a_group_m > 0 && a_group_k > 0 && b_group_n > 0 && b_group_k > 0,
                "group sizes must be positive");
    TORCH_CHECK(a_group_k % 64 == 0 && b_group_k % 64 == 0,
                "K group sizes must be multiples of 64");
    TORCH_CHECK(M <= INT32_MAX && N <= INT32_MAX && K <= INT32_MAX,
                "dimensions exceed int32 range");
    check_fp8_input(A, "A");
    check_b_row_major_padded(B, N, K, B_stride0, B_stride1);
    check_scale_input(A_scales, "A_scales");
    check_scale_input(B_scales, "B_scales");
    TORCH_CHECK(C.is_cuda(), "C must be a HIP/CUDA tensor");
    TORCH_CHECK(C.dim() == 2 && C.size(0) == M && C.size(1) == N,
                "C must have shape [M, N]");
    TORCH_CHECK(C.is_contiguous(), "C must be contiguous");
    TORCH_CHECK(A.numel() >= M * K,
                "A must contain at least logical M*K elements");
    TORCH_CHECK(A_scales.size(0) >= (M + a_group_m - 1) / a_group_m,
                "A_scales first dimension is too small");
    TORCH_CHECK(A_scales.size(1) >= (K + a_group_k - 1) / a_group_k,
                "A_scales second dimension is too small");
    TORCH_CHECK(B_scales.size(0) >= (N + b_group_n - 1) / b_group_n,
                "B_scales first dimension is too small");
    TORCH_CHECK(B_scales.size(1) >= (K + b_group_k - 1) / b_group_k,
                "B_scales second dimension is too small");

    auto stream = at::hip::getCurrentHIPStream().stream();
    r9700_fp8_block_scaled_gemm_fp8_prefill_launcher(
        A.data_ptr(), B.data_ptr(), A_scales.data_ptr<float>(),
        B_scales.data_ptr<float>(), C.data_ptr(), output_dtype_id(C),
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        static_cast<int>(a_group_m), static_cast<int>(a_group_k),
        static_cast<int>(b_group_n), static_cast<int>(b_group_k),
        B_stride0, B_stride1,
        A_scales.stride(0), A_scales.stride(1),
        B_scales.stride(0), B_scales.stride(1), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}



static int input_dtype_id(const torch::Tensor &x) {
    if (x.scalar_type() == torch::kBFloat16) return 1;
    if (x.scalar_type() == torch::kFloat16) return 2;
    TORCH_CHECK(false, "A must be bfloat16 or float16");
}

// The M<=16 kernel hoists all K-group activation scales into LDS, which caps K
// at DECODE16_MAX_KG(128) * 128 = 16384. Larger K falls back to Triton.
static constexpr int64_t kDecode16MaxK = 128 * 128;

bool supports_block_scaled_quant_gemm_fp8(int64_t M, int64_t N, int64_t K,
                                         int64_t a_group_m, int64_t a_group_k,
                                         int64_t b_group_n, int64_t b_group_k) {
    return M > 0 && M <= 32 && N > 0 && K > 0 &&
           (N % 64) == 0 && (K % 64) == 0 &&
           (M > 16 || K <= kDecode16MaxK) &&
           a_group_m == 1 && a_group_k == 128 &&
           b_group_n == 128 && b_group_k == 128;
}

void block_scaled_quant_gemm_fp8(torch::Tensor A,
                                          torch::Tensor B,
                                          torch::Tensor B_scales,
                                          torch::Tensor C,
                                          int64_t M, int64_t N, int64_t K,
                                          int64_t a_group_m, int64_t a_group_k,
                                          int64_t b_group_n, int64_t b_group_k,
                                          int64_t B_stride0, int64_t B_stride1,
                                          int64_t xblocks) {
    TORCH_CHECK(M > 0 && M <= 32,
                "block_scaled_quant_gemm_fp8 prototype supports decode M<=32 only");
    TORCH_CHECK(N > 0 && K > 0, "N and K must be positive");
    TORCH_CHECK(K % 64 == 0, "K must be a multiple of 64");
    TORCH_CHECK(N % 64 == 0,
                "N must be a multiple of 64 for the gfx1201 kernels");
    TORCH_CHECK(M > 16 || K <= kDecode16MaxK,
                "fused quant GEMM M<=16 path supports K <= ", kDecode16MaxK,
                " (LDS-hoisted activation scales), got K=", K);
    TORCH_CHECK(a_group_m == 1 && a_group_k == 128,
                "fused quant GEMM supports activation group shape (1,128) only");
    TORCH_CHECK(b_group_n == 128 && b_group_k == 128,
                "fused quant GEMM supports weight group shape (128,128) only");
    TORCH_CHECK(M <= INT32_MAX && N <= INT32_MAX && K <= INT32_MAX,
                "dimensions exceed int32 range");
    TORCH_CHECK(A.is_cuda(), "A must be a HIP/CUDA tensor");
    TORCH_CHECK(A.dim() == 2 && A.size(0) == M && A.size(1) == K,
                "A must have shape [M,K]");
    TORCH_CHECK(A.is_contiguous(), "A must be contiguous");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(A.data_ptr()) % 8 == 0,
                "A must be 8-byte aligned");
    int A_dtype = input_dtype_id(A);
    check_b_row_major_padded(B, N, K, B_stride0, B_stride1);
    check_scale_input(B_scales, "B_scales");
    TORCH_CHECK(C.is_cuda(), "C must be a HIP/CUDA tensor");
    TORCH_CHECK(C.dim() == 2 && C.size(0) == M && C.size(1) == N,
                "C must have shape [M,N]");
    TORCH_CHECK(C.is_contiguous(), "C must be contiguous");
    TORCH_CHECK(B_scales.size(0) >= (N + b_group_n - 1) / b_group_n,
                "B_scales first dimension is too small");
    TORCH_CHECK(B_scales.size(1) >= (K + b_group_k - 1) / b_group_k,
                "B_scales second dimension is too small");

    auto stream = at::hip::getCurrentHIPStream().stream();

    // Split-K needs one fp32 partial buffer per split. Allocated from the torch
    // caching allocator, so it is cheap and cudagraph-capture safe.
    int splits = r9700_fp8_decode_splitk(static_cast<int>(M), static_cast<int>(N),
                                         static_cast<int>(K),
                                         static_cast<int>(a_group_k),
                                         static_cast<int>(xblocks));
    torch::Tensor partials;
    float *pptr = nullptr;
    if (splits > 1) {
        partials = torch::empty({splits, M, N},
                                A.options().dtype(torch::kFloat32));
        pptr = partials.data_ptr<float>();
    }

    r9700_fp8_block_scaled_quant_gemm_fp8_launcher(
        A.data_ptr(), A_dtype, B.data_ptr(), B_scales.data_ptr<float>(),
        C.data_ptr(), output_dtype_id(C), static_cast<int>(M),
        static_cast<int>(N), static_cast<int>(K), static_cast<int>(a_group_m),
        static_cast<int>(a_group_k), static_cast<int>(b_group_n),
        static_cast<int>(b_group_k), B_stride0, B_stride1,
        B_scales.stride(0), B_scales.stride(1), pptr, splits,
        static_cast<int>(xblocks), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static void check_bf16_cuda(const torch::Tensor &x, const char *name) {
    TORCH_CHECK(x.is_cuda(), name, " must be a HIP/CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16,
                name, " must be torch.bfloat16");
}

void flat_gdn_decode(torch::Tensor qkvz,
                     torch::Tensor ba,
                     torch::Tensor z_out,
                     torch::Tensor core_out,
                     torch::Tensor conv_state,
                     torch::Tensor conv_weight,
                     torch::Tensor ssm_state,
                     torch::Tensor A_log,
                     torch::Tensor dt_bias,
                     torch::Tensor state_indices,
                     int64_t num_actual_tokens,
                     int64_t H, int64_t HV, int64_t K, int64_t V) {
    TORCH_CHECK(num_actual_tokens == 1,
                "flat_gdn_decode prototype supports decode num_actual_tokens == 1 only");
    TORCH_CHECK(H == 8 && HV == 24 && K == 128 && V == 128,
                "flat_gdn_decode prototype supports H=8,HV=24,K=128,V=128 only");
    check_bf16_cuda(qkvz, "qkvz");
    check_bf16_cuda(ba, "ba");
    check_bf16_cuda(z_out, "z_out");
    check_bf16_cuda(core_out, "core_out");
    check_bf16_cuda(conv_state, "conv_state");
    check_bf16_cuda(conv_weight, "conv_weight");
    TORCH_CHECK(qkvz.dim() == 2 && qkvz.size(0) >= 1 && qkvz.size(1) == 8192,
                "qkvz must have shape [>=1,8192]");
    TORCH_CHECK(qkvz.stride(1) == 1, "qkvz last dimension must be contiguous");
    TORCH_CHECK(ba.dim() == 2 && ba.size(0) >= 1 && ba.size(1) == 48,
                "ba must have shape [>=1,48]");
    TORCH_CHECK(ba.stride(1) == 1, "ba last dimension must be contiguous");
    TORCH_CHECK(z_out.dim() == 3 && z_out.size(0) >= 1 &&
                    z_out.size(1) == 24 && z_out.size(2) == 128,
                "z_out must have shape [>=1,24,128]");
    TORCH_CHECK(core_out.dim() == 3 && core_out.size(0) >= 1 &&
                    core_out.size(1) == 24 && core_out.size(2) == 128,
                "core_out must have shape [>=1,24,128]");
    TORCH_CHECK(conv_state.dim() == 3 && conv_state.size(1) == 5120 &&
                    conv_state.size(2) >= 3,
                "conv_state must have shape [cache,5120,>=3]");
    TORCH_CHECK(conv_state.stride(1) == 1,
                "conv_state feature dimension must be contiguous");
    TORCH_CHECK(conv_weight.dim() == 2 && conv_weight.size(0) == 5120 &&
                    conv_weight.size(1) == 4,
                "conv_weight must have shape [5120,4]");
    TORCH_CHECK(conv_weight.stride(1) == 1,
                "conv_weight last dimension must be contiguous");
    TORCH_CHECK(ssm_state.is_cuda(), "ssm_state must be a HIP/CUDA tensor");
    TORCH_CHECK(ssm_state.scalar_type() == torch::kFloat32,
                "flat_gdn_decode prototype supports float32 ssm_state only");
    TORCH_CHECK(ssm_state.dim() == 4 && ssm_state.size(1) == 24 &&
                    ssm_state.size(2) == 128 && ssm_state.size(3) == 128,
                "ssm_state must have shape [cache,24,128,128]");
    TORCH_CHECK(ssm_state.stride(3) == 1,
                "ssm_state K dimension must be contiguous");
    TORCH_CHECK(A_log.is_cuda() && A_log.scalar_type() == torch::kFloat32 &&
                    A_log.numel() >= 24,
                "A_log must be CUDA float32 with at least 24 elements");
    TORCH_CHECK(dt_bias.is_cuda() && dt_bias.numel() >= 24,
                "dt_bias must be CUDA with at least 24 elements");
    TORCH_CHECK(dt_bias.dim() >= 1, "dt_bias must have at least one dimension");
    TORCH_CHECK(dt_bias.stride(0) >= 1, "dt_bias stride(0) must be positive");
    int dt_bias_dtype = -1;
    if (dt_bias.scalar_type() == torch::kFloat32) {
        dt_bias_dtype = 0;
    } else if (dt_bias.scalar_type() == torch::kBFloat16) {
        dt_bias_dtype = 1;
    } else if (dt_bias.scalar_type() == torch::kFloat16) {
        dt_bias_dtype = 2;
    }
    TORCH_CHECK(dt_bias_dtype >= 0,
                "dt_bias must be float32, bfloat16, or float16");
    TORCH_CHECK(state_indices.is_cuda() && state_indices.scalar_type() == torch::kInt32 &&
                    state_indices.numel() >= 1,
                "state_indices must be CUDA int32 with at least one element");

    auto stream = at::hip::getCurrentHIPStream().stream();
    r9700_flat_gdn_decode_launcher(
        qkvz.data_ptr(), ba.data_ptr(), z_out.data_ptr(), core_out.data_ptr(),
        conv_state.data_ptr(), conv_weight.data_ptr(), ssm_state.data_ptr<float>(),
        A_log.data_ptr<float>(), dt_bias.data_ptr(), state_indices.data_ptr<int>(),
        dt_bias_dtype, dt_bias.stride(0), conv_state.stride(0), conv_state.stride(1),
        conv_state.stride(2), conv_weight.stride(0), conv_weight.stride(1),
        ssm_state.stride(0), z_out.stride(1), z_out.stride(2),
        core_out.stride(1), core_out.stride(2), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

TORCH_LIBRARY(r9700_fp8, m) {
    // C is written in place. Declared as a mutable input with a void return:
    // functionalization under torch.compile rejects ops that *return* an aliased
    // tensor, but accepts a mutable input + no return (as flat_gdn_decode does).
    m.def("gemm_fp8(Tensor A, Tensor B, int M, int N, int K) -> Tensor");
    m.def("block_scaled_gemm_fp8(Tensor A, Tensor B, Tensor A_scales, Tensor B_scales, Tensor(a!) C, int M, int N, int K, int a_group_m, int a_group_k, int b_group_n, int b_group_k, int B_stride0, int B_stride1) -> ()");
    m.def("block_scaled_gemm_fp8_prefill(Tensor A, Tensor B, Tensor A_scales, Tensor B_scales, Tensor(a!) C, int M, int N, int K, int a_group_m, int a_group_k, int b_group_n, int b_group_k, int B_stride0, int B_stride1) -> ()");
    m.def("block_scaled_quant_gemm_fp8(Tensor A, Tensor B, Tensor B_scales, Tensor(a!) C, int M, int N, int K, int a_group_m, int a_group_k, int b_group_n, int b_group_k, int B_stride0, int B_stride1, int xblocks=0) -> ()");
    m.def("supports_block_scaled_gemm_fp8(int M, int N, int K, int a_group_m, int a_group_k, int b_group_n, int b_group_k) -> bool");
    m.def("supports_block_scaled_gemm_fp8_prefill(int M, int N, int K, int a_group_m, int a_group_k, int b_group_n, int b_group_k) -> bool");
    m.def("supports_block_scaled_quant_gemm_fp8(int M, int N, int K, int a_group_m, int a_group_k, int b_group_n, int b_group_k) -> bool");
}

TORCH_LIBRARY_IMPL(r9700_fp8, CUDA, m) {
    m.impl("gemm_fp8", &gemm_fp8);
    m.impl("block_scaled_gemm_fp8", &block_scaled_gemm_fp8);
    m.impl("block_scaled_gemm_fp8_prefill", &block_scaled_gemm_fp8_prefill);
    m.impl("block_scaled_quant_gemm_fp8", &block_scaled_quant_gemm_fp8);
    m.impl("supports_block_scaled_gemm_fp8", &supports_block_scaled_gemm_fp8);
    m.impl("supports_block_scaled_gemm_fp8_prefill", &supports_block_scaled_gemm_fp8_prefill);
    m.impl("supports_block_scaled_quant_gemm_fp8", &supports_block_scaled_quant_gemm_fp8);
}



TORCH_LIBRARY_IMPL(r9700_fp8, CompositeExplicitAutograd, m) {
    m.impl("supports_block_scaled_gemm_fp8", &supports_block_scaled_gemm_fp8);
    m.impl("supports_block_scaled_gemm_fp8_prefill", &supports_block_scaled_gemm_fp8_prefill);
    m.impl("supports_block_scaled_quant_gemm_fp8", &supports_block_scaled_quant_gemm_fp8);
}

TORCH_LIBRARY(r9700_gdn, m) {
    // z_out, core_out, conv_state and ssm_state are all written in place.
    m.def("flat_gdn_decode(Tensor qkvz, Tensor ba, Tensor(a!) z_out, Tensor(b!) core_out, Tensor(c!) conv_state, Tensor conv_weight, Tensor(d!) ssm_state, Tensor A_log, Tensor dt_bias, Tensor state_indices, int num_actual_tokens, int H, int HV, int K, int V) -> ()");
}

TORCH_LIBRARY_IMPL(r9700_gdn, CUDA, m) {
    m.impl("flat_gdn_decode", &flat_gdn_decode);
}

// ---------------------------------------------------------------------------
// fractional_q4 (Muse Glimmer 1.5 INT4) W4A8 linear. See int4_gemm_kernel.hip.
// ---------------------------------------------------------------------------
bool fq4_supports(int64_t M, int64_t N, int64_t K) {
    return r9700_fq4_supports(M, N, K);
}

// x [M,K] f32/bf16/f16; w: tile-layout packed codes (N*K/2 bytes, any dtype);
// so: tile-layout fp16 [N/16, K/256, 2, 16] (scale, offset); out [M,N].
void fq4_linear(torch::Tensor x, torch::Tensor w, torch::Tensor so,
                torch::Tensor out, int64_t N, int64_t K, int64_t xblocks) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda() && so.is_cuda() && out.is_cuda(),
                "fq4_linear: all tensors must be HIP/CUDA tensors");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == K, "fq4_linear: x must be [M,K]");
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && so.is_contiguous() &&
                out.is_contiguous(), "fq4_linear: tensors must be contiguous");
    const int64_t M = x.size(0);
    TORCH_CHECK(r9700_fq4_supports(M, N, K),
                "fq4_linear: unsupported shape M=", M, " N=", N, " K=", K);
    TORCH_CHECK(M <= INT32_MAX && N <= INT32_MAX && K <= INT32_MAX,
                "fq4_linear: dimensions exceed int32 range");
    TORCH_CHECK(static_cast<int64_t>(w.nbytes()) == N * (K / 2),
                "fq4_linear: w must hold N*K/2 bytes");
    TORCH_CHECK(so.scalar_type() == torch::kFloat16 &&
                so.numel() == (N / 16) * (K / 256) * 32,
                "fq4_linear: so must be float16 with N/16 * K/256 * 32 elements");
    TORCH_CHECK(out.dim() == 2 && out.size(0) == M && out.size(1) == N,
                "fq4_linear: out must be [M,N]");
    int x_dtype;
    if (x.scalar_type() == torch::kFloat32) x_dtype = 0;
    else if (x.scalar_type() == torch::kBFloat16) x_dtype = 1;
    else if (x.scalar_type() == torch::kFloat16) x_dtype = 2;
    else TORCH_CHECK(false, "fq4_linear: x must be float32, bfloat16 or float16");
    const int64_t Mpad = (M + 15) & ~static_cast<int64_t>(15);
    // Scratch comes from the torch caching allocator: cheap and capture-safe.
    auto opt8 = x.options().dtype(torch::kUInt8);
    auto planes = torch::empty({2, Mpad * (K / 2)}, opt8);
    auto sums = torch::empty({Mpad * (K / 256) + Mpad}, x.options().dtype(torch::kFloat32));
    auto stream = at::hip::getCurrentHIPStream().stream();
    uint8_t *pl = planes.data_ptr<uint8_t>();
    float *sp = sums.data_ptr<float>();
    r9700_fq4_linear_launcher(x.data_ptr(), x_dtype, static_cast<int>(M),
                              static_cast<int>(K), w.data_ptr(), so.data_ptr(),
                              static_cast<int>(N), out.data_ptr(),
                              output_dtype_id(out), pl, pl + Mpad * (K / 2), sp,
                              sp + Mpad * (K / 256), static_cast<int>(xblocks),
                              stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Fused FP8 MoE experts for decode-sized batches (see moe_fp8_kernel.hip).
// aq [M,H] fp8, a_scale [M,H/128] f32, w13 [E,2I,H] fp8, w13_scale
// [E,2I/128,H/128] f32, w2 [E,H,I] fp8, w2_scale [E,H/128,I/128] f32,
// topk_ids [M,topk] i32/i64, topk_weights [M,topk] f32/bf16, out [M,H].
void moe_fp8_decode(torch::Tensor aq, torch::Tensor a_scale, torch::Tensor w13,
                    torch::Tensor w13_scale, torch::Tensor w2, torch::Tensor w2_scale,
                    torch::Tensor topk_ids, torch::Tensor topk_weights,
                    torch::Tensor out) {
    for (const auto *t : {&aq, &a_scale, &w13, &w13_scale, &w2, &w2_scale, &topk_ids,
                          &topk_weights, &out}) {
        TORCH_CHECK(t->is_cuda() && t->is_contiguous(),
                    "moe_fp8_decode: tensors must be contiguous HIP/CUDA tensors");
    }
    TORCH_CHECK(aq.dim() == 2 && w13.dim() == 3 && w2.dim() == 3 && topk_ids.dim() == 2,
                "moe_fp8_decode: bad tensor ranks");
    const int64_t M = aq.size(0), H = aq.size(1);
    const int64_t E = w13.size(0), I = w2.size(2), topk = topk_ids.size(1);
    TORCH_CHECK(r9700_moe_fp8_supports(M, topk, I, H),
                "moe_fp8_decode: unsupported shape M=", M, " topk=", topk, " I=", I, " H=", H);
    TORCH_CHECK(aq.element_size() == 1 && w13.element_size() == 1 && w2.element_size() == 1,
                "moe_fp8_decode: aq, w13 and w2 must be FP8");
    TORCH_CHECK(w13.size(1) == 2 * I && w13.size(2) == H && w2.size(0) == E && w2.size(1) == H,
                "moe_fp8_decode: weight shapes must be [E,2I,H] and [E,H,I]");
    TORCH_CHECK(a_scale.scalar_type() == torch::kFloat32 && a_scale.numel() == M * (H / 128),
                "moe_fp8_decode: a_scale must be float32 [M,H/128]");
    TORCH_CHECK(w13_scale.scalar_type() == torch::kFloat32 &&
                w13_scale.numel() == E * (2 * I / 128) * (H / 128),
                "moe_fp8_decode: w13_scale must be float32 [E,2I/128,H/128]");
    TORCH_CHECK(w2_scale.scalar_type() == torch::kFloat32 &&
                w2_scale.numel() == E * (H / 128) * (I / 128),
                "moe_fp8_decode: w2_scale must be float32 [E,H/128,I/128]");
    TORCH_CHECK(topk_ids.size(0) == M && topk_weights.numel() == M * topk,
                "moe_fp8_decode: topk tensors must be [M,topk]");
    TORCH_CHECK(out.dim() == 2 && out.size(0) == M && out.size(1) == H,
                "moe_fp8_decode: out must be [M,H]");
    int ids64;
    if (topk_ids.scalar_type() == torch::kInt64) ids64 = 1;
    else if (topk_ids.scalar_type() == torch::kInt32) ids64 = 0;
    else TORCH_CHECK(false, "moe_fp8_decode: topk_ids must be int32 or int64");
    int w_dtype;
    if (topk_weights.scalar_type() == torch::kFloat32) w_dtype = 0;
    else if (topk_weights.scalar_type() == torch::kBFloat16) w_dtype = 1;
    else TORCH_CHECK(false, "moe_fp8_decode: topk_weights must be float32 or bfloat16");
    auto hbuf = torch::empty({M * topk * 2 * I}, aq.options().dtype(torch::kFloat32));
    auto stream = at::hip::getCurrentHIPStream().stream();
    r9700_moe_fp8_decode_launcher(
        aq.data_ptr(), a_scale.data_ptr<float>(), w13.data_ptr(),
        w13_scale.data_ptr<float>(), w2.data_ptr(), w2_scale.data_ptr<float>(),
        topk_ids.data_ptr(), ids64, topk_weights.data_ptr(), w_dtype, out.data_ptr(),
        output_dtype_id(out), hbuf.data_ptr<float>(), static_cast<int>(M),
        static_cast<int>(topk), static_cast<int>(E), static_cast<int>(I),
        static_cast<int>(H), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

TORCH_LIBRARY(r9700_moe, m) {
    m.def("moe_fp8_decode(Tensor aq, Tensor a_scale, Tensor w13, Tensor w13_scale, Tensor w2, Tensor w2_scale, Tensor topk_ids, Tensor topk_weights, Tensor(a!) out) -> ()");
}

TORCH_LIBRARY_IMPL(r9700_moe, CUDA, m) {
    m.impl("moe_fp8_decode", &moe_fp8_decode);
}

TORCH_LIBRARY(r9700_int4, m) {
    m.def("fq4_linear(Tensor x, Tensor w, Tensor so, Tensor(a!) out, int N, int K, int xblocks) -> ()");
    m.def("fq4_supports(int M, int N, int K) -> bool");
}

TORCH_LIBRARY_IMPL(r9700_int4, CUDA, m) {
    m.impl("fq4_linear", &fq4_linear);
}

TORCH_LIBRARY_IMPL(r9700_int4, CompositeExplicitAutograd, m) {
    m.impl("fq4_supports", &fq4_supports);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
