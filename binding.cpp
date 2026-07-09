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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
