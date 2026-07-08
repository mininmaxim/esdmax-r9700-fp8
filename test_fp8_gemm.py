import argparse
import time
from pathlib import Path

import torch

try:
    import r9700_fp8_gfx1201  # noqa: F401, loads torch.ops.r9700_fp8
except ImportError:
    import importlib.util
    so_files = sorted(Path(__file__).resolve().parent.glob("**/r9700_fp8_gfx1201*.so"))
    if not so_files:
        raise
    spec = importlib.util.spec_from_file_location("r9700_fp8_gfx1201", so_files[-1])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)


def fp8_random_bytes(shape, device):
    sign = torch.randint(0, 2, shape, device=device, dtype=torch.uint8) << 7
    exp = torch.randint(0, 9, shape, device=device, dtype=torch.uint8) << 3
    mant = torch.randint(0, 8, shape, device=device, dtype=torch.uint8)
    mant = torch.where((exp == 0) & (mant == 0), torch.ones_like(mant), mant)
    return sign | exp | mant


def fp8_decode_u8(x):
    u = x.to(torch.int32)
    sign = (u >> 7) & 1
    exp = (u >> 3) & 0x0F
    mant = u & 0x07
    sub = torch.ldexp(mant.to(torch.float32) / 8.0, torch.full_like(mant, -6, dtype=torch.int32))
    norm = torch.ldexp(1.0 + mant.to(torch.float32) / 8.0, exp - 7)
    val = torch.where(exp == 0, sub, norm)
    return torch.where(sign == 1, -val, val)


def make_inputs(M, N, K, dtype, device):
    physical_m = 16 if M <= 16 else 32 if M <= 32 else ((M + 63) // 64) * 64
    A_u8 = fp8_random_bytes((physical_m, K), device)
    B_u8 = fp8_random_bytes((N, K), device)
    if dtype == "float8":
        return A_u8.view(torch.float8_e4m3fn), B_u8.view(torch.float8_e4m3fn), A_u8, B_u8
    return A_u8, B_u8, A_u8, B_u8


def check_shape(M, N, K, dtype):
    device = "cuda"
    A, B, A_u8, B_u8 = make_inputs(M, N, K, dtype, device)
    C = torch.ops.r9700_fp8.gemm_fp8(A, B, M, N, K)
    ref = fp8_decode_u8(A_u8[:M, :K]) @ fp8_decode_u8(B_u8[:N, :K]).t()
    diff = (C - ref).abs()
    print(
        f"check dtype={dtype:6s} M={M:2d} N={N:3d} K={K:3d} "
        f"max_abs_diff={diff.max().item():.9g} mean_abs_diff={diff.mean().item():.9g}"
    )


def bench_shape(M, N, K, dtype, iters):
    device = "cuda"
    A, B, _, _ = make_inputs(M, N, K, dtype, device)
    for _ in range(10):
        torch.ops.r9700_fp8.gemm_fp8(A, B, M, N, K)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        C = torch.ops.r9700_fp8.gemm_fp8(A, B, M, N, K)
    stop.record()
    stop.synchronize()
    ms = start.elapsed_time(stop) / iters
    tflops = 2.0 * M * N * K / (ms / 1000.0) / 1e12
    print(f"bench dtype={dtype:6s} M={M:4d} N={N:5d} K={K:5d} ms={ms:9.6f} TFLOPS={tflops:8.3f}")
    return C


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=["uint8", "float8"], default="uint8")
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "ROCm PyTorch device is required"
    check_shape(1, 64, 64, args.dtype)
    check_shape(8, 64, 64, args.dtype)
    check_shape(16, 64, 64, args.dtype)
    check_shape(32, 64, 64, args.dtype)
    check_shape(64, 64, 64, args.dtype)

    shapes = [
        (1, 7168, 7168),
        (8, 7168, 7168),
        (16, 7168, 7168),
        (32, 7168, 7168),
        (1, 24576, 7168),
        (8, 24576, 7168),
        (16, 24576, 7168),
        (32, 24576, 7168),
        (128, 24576, 7168),
        (512, 7168, 7168),
    ]
    for M, N, K in shapes:
        iters = args.iters if M <= 32 else max(20, args.iters // 2)
        bench_shape(M, N, K, args.dtype, iters)


if __name__ == "__main__":
    main()
