"""Per-call GPU-time benchmark for the esdmax gfx1201 FP8 block-scaled GEMM paths.

Compares, for the real Qwen3.6-27B TP2 shapes:

  fused    : block_scaled_quant_gemm_fp8   (current decode path, M<=32)
  split    : QuantFP8 + block_scaled_gemm_fp8   (the old 10 tps path)
  quant    : QuantFP8 alone
  gemm     : block_scaled_gemm_fp8 alone
  triton   : w8a8_triton_block_scaled_mm_func (vLLM fallback)
  roofline : N*K bytes / measured device read bandwidth

Timing is done with torch.cuda.Event so it measures GPU time, not launch overhead.

Usage:
    ESDMAX_FP8_KERNEL_DIR=/opt/ai/tests/kernels/gfx1201 \
        /opt/ai/pvenv/bin/python3 bench_fp8_paths.py
"""

import argparse
import importlib.util
import os
from pathlib import Path

import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
from vllm.platforms import current_platform

# (N, K) weight shapes as they appear per-GPU under TP=2, with how many
# invocations each gets per decode token. Qwen3.6-27B is 64 layers:
# layer_types = 48 linear_attention (GDN) + 16 full_attention.
SHAPES = [
    ((8192, 5120), 48, "gdn_in_proj"),
    ((5120, 3072), 64, "out_proj"),
    ((17408, 5120), 64, "gate_up_proj"),
    ((5120, 8704), 64, "down_proj"),
    ((7168, 5120), 16, "attn_qkv"),
]

BLOCK = 128
FP8_DTYPE = current_platform.fp8_dtype()


def load_ext() -> None:
    kernel_dir = Path(os.environ.get("ESDMAX_FP8_KERNEL_DIR", Path(__file__).parent))
    so = sorted(kernel_dir.glob("r9700_fp8_gfx1201*.so"))
    if not so:
        raise SystemExit(f"no r9700_fp8_gfx1201*.so under {kernel_dir}")
    spec = importlib.util.spec_from_file_location("r9700_fp8_gfx1201", so[-1])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)


def timeit(fn, iters: int = 50, warmup: int = 10) -> float:
    """Median GPU microseconds per call.

    fn takes the iteration index so callers can rotate over cold weight buffers.
    Navi 48 has a 64 MB Infinity Cache: re-timing the same B tensor in a loop
    measures LLC bandwidth, not DRAM, and reports >100% of the DRAM roofline.
    In real decode every weight is a cold DRAM read, so rotate.
    """
    for i in range(warmup):
        fn(i)
    torch.cuda.synchronize()
    times = []
    for i in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn(warmup + i)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def measure_read_bw(nbytes: int = 1 << 29) -> float:
    """Device streaming bandwidth in GB/s, via a large device-to-device copy.

    copy_ touches nbytes read + nbytes written, so effective read bandwidth for a
    read-only kernel is approximated by the same number. 512 MB >> the 64 MB LLC,
    so this is a genuine DRAM number.
    """
    src = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    us = timeit(lambda _i: dst.copy_(src), iters=20, warmup=5)
    return (2 * nbytes) / (us * 1e-6) / 1e9


LLC_BYTES = 64 << 20  # Navi 48 Infinity Cache


def make_inputs(M: int, N: int, K: int, dtype=torch.bfloat16):
    a = torch.randn(M, K, device="cuda", dtype=dtype)
    b = (torch.randn(N, K, device="cuda", dtype=torch.float32) / 8).to(FP8_DTYPE)
    bs = torch.rand(N // BLOCK, K // BLOCK, device="cuda", dtype=torch.float32) + 0.5
    return a, b, bs


def make_b_rotation(b: torch.Tensor) -> list[torch.Tensor]:
    """Enough distinct copies of B that consecutive timed calls miss the LLC."""
    nbuf = max(2, min(24, -(-4 * LLC_BYTES // b.numel())))
    return [b] + [b.clone() for _ in range(nbuf - 1)]


def run_shape(N: int, K: int, M: int, bw_gbs: float, tol: float):
    ops = torch.ops.r9700_fp8
    a, b, bs = make_inputs(M, N, K)
    out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    quant = QuantFP8(static=False, group_shape=GroupShape(1, BLOCK), use_ue8m0=False)

    s0, s1 = b.stride(0), b.stride(1)
    bufs = make_b_rotation(b)
    nb = len(bufs)
    results: dict[str, float] = {}

    def call_fused(i=0):
        # Mutates `out` in place, returns None (schema `-> ()`).
        ops.block_scaled_quant_gemm_fp8(
            a, bufs[i % nb], bs, out, M, N, K, 1, BLOCK, BLOCK, BLOCK, s0, s1
        )
        return out

    def call_quant(i=0):
        return quant(a)

    qa, qas = quant(a)

    def _gemm(bi: torch.Tensor, q, qs):
        o = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
        gemm = (
            ops.block_scaled_gemm_fp8
            if M <= 32
            else ops.block_scaled_gemm_fp8_prefill
        )
        # Mutates `o` in place, returns None (schema `-> ()`).
        gemm(q, bi, qs, bs, o, M, N, K, 1, BLOCK, BLOCK, BLOCK, s0, s1)
        return o

    def call_gemm(i=0):
        return _gemm(bufs[i % nb], qa, qas)

    def call_split(i=0):
        q, qs = quant(a)
        return _gemm(bufs[i % nb], q, qs)

    def call_triton(i=0):
        q, qs = quant(a)
        return torch.ops.vllm.w8a8_triton_block_scaled_mm_func(
            q, bufs[i % nb], qs, bs, [BLOCK, BLOCK], torch.bfloat16
        )

    if M <= 32:
        results["fused"] = timeit(call_fused)
    results["quant"] = timeit(call_quant)
    results["gemm"] = timeit(call_gemm)
    results["split"] = timeit(call_split)
    try:
        results["triton"] = timeit(call_triton)
    except Exception as exc:  # noqa: BLE001
        print(f"    triton unavailable: {exc}")

    # Roofline: every B byte must be read once.
    roofline_us = (N * K) / (bw_gbs * 1e9) * 1e6
    results["roofline"] = roofline_us

    # Correctness smoke check: fused vs split must agree.
    ok = ""
    if M <= 32:
        ref = call_split().float()
        got = call_fused().float()
        rel = (got - ref).abs().max().item() / max(ref.abs().max().item(), 1e-6)
        ok = "OK" if rel < tol else f"MISMATCH rel={rel:.4f}"
    return results, ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, nargs="+", default=[1, 8, 21, 32, 256, 2048])
    ap.add_argument("--tol", type=float, default=0.05)
    args = ap.parse_args()

    load_ext()
    ctx = set_current_vllm_config(VllmConfig())
    ctx.__enter__()
    bw = measure_read_bw()
    print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"measured device read bandwidth: {bw:.1f} GB/s\n")

    per_token_fused = 0.0
    per_token_split = 0.0
    per_token_roof = 0.0

    for (N, K), count, tag in SHAPES:
        print(f"=== W({N},{K})  [{tag}]  x{count}/token ===")
        for M in args.m:
            r, ok = run_shape(N, K, M, bw, args.tol)
            cols = " ".join(f"{k}={v:8.1f}us" for k, v in r.items())
            eff = r["roofline"] / r.get("fused", r["split"]) * 100
            print(f"  M={M:<5} {cols}  bw_eff={eff:5.1f}% {ok}")
            if M == 1:
                per_token_fused += r["fused"] * count
                per_token_split += r["split"] * count
                per_token_roof += r["roofline"] * count
        print()

    print("=== decode (M=1) totals per token, GPU time in the FP8 linear path ===")
    print(f"  fused path     : {per_token_fused / 1000:7.2f} ms/token")
    print(f"  split path     : {per_token_split / 1000:7.2f} ms/token")
    print(f"  bandwidth roof : {per_token_roof / 1000:7.2f} ms/token")
    delta = per_token_fused - per_token_split
    print(f"\n  fused - split  : {delta / 1000:+7.2f} ms/token")
    if per_token_fused > 0:
        print(f"  implied tps if GEMM were the only cost: "
              f"fused={1000 / (per_token_fused / 1000):.1f} "
              f"split={1000 / (per_token_split / 1000):.1f} "
              f"roof={1000 / (per_token_roof / 1000):.1f}")


if __name__ == "__main__":
    main()
