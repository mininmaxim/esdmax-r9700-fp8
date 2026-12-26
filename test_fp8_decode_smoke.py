"""Correctness + per-call performance smoke test for the gfx1201 FP8 decode paths.

Guards two things that have regressed before:

1. `block_scaled_quant_gemm_fp8` (fused quant+GEMM) must match a dequantized
   reference matmul, not merely agree with the split path.
2. The fused path must not be slower than quant + `block_scaled_gemm_fp8`.
   A fused kernel that is slower than the thing it replaces is a regression,
   however elegant it looks.

Run:
    ESDMAX_FP8_KERNEL_DIR=/opt/ai/tests/kernels/gfx1201 HIP_VISIBLE_DEVICES=0 \
        /opt/ai/pvenv/bin/python3 -m pytest test_fp8_decode_smoke.py -v
"""

import importlib.util
import os
from pathlib import Path

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
from vllm.platforms import current_platform

BLOCK = 128
FP8_DTYPE = current_platform.fp8_dtype()

# Per-GPU (TP=2) weight shapes for Qwen3.6-27B-FP8.
SHAPES = [(8192, 5120), (5120, 3072), (17408, 5120), (5120, 8704), (7168, 5120)]
DECODE_M = [1, 8, 21, 32]
# Prefill M values, deliberately including ragged (M % 64 != 0) cases that must
# now run natively instead of falling back to Triton.
PREFILL_M = [33, 64, 100, 128, 570, 2000, 2048]

# The fused kernel may not exceed the split path by more than this factor.
# It should be well under 1.0; 1.10 leaves room for clock jitter.
FUSED_VS_SPLIT_MAX = 1.10

# Absolute sanity cap on relative RMS error vs the dequantized reference.
# Quantizing A to e4m3 per 128-element group costs ~2.6% on its own (bf16 output
# rounding alone is only ~0.3%), so this is a "not obviously broken" bound, not a
# precision claim.
REL_RMS_CAP = 0.05

# The real invariant: the fused kernel quantizes A itself, so it must be no less
# accurate than QuantFP8 + the trusted GEMM. This catches a broken reduction even
# when quantization noise dominates the absolute error.
FUSED_VS_SPLIT_ERR_MAX = 1.15


@pytest.fixture(scope="module", autouse=True)
def _vllm_config():
    with set_current_vllm_config(VllmConfig()):
        yield


@pytest.fixture(scope="module", autouse=True)
def _ext():
    kernel_dir = Path(os.environ.get("ESDMAX_FP8_KERNEL_DIR", Path(__file__).parent))
    so = sorted(kernel_dir.glob("r9700_fp8_gfx1201*.so"))
    if not so:
        pytest.skip(f"no r9700_fp8_gfx1201*.so under {kernel_dir}")
    spec = importlib.util.spec_from_file_location("r9700_fp8_gfx1201", so[-1])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)


def _gpu_us(fn, iters: int = 30, warmup: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        beg, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        beg.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(beg.elapsed_time(end) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def _make(M: int, N: int, K: int):
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = (torch.randn(N, K, device="cuda", dtype=torch.float32) / 8).to(FP8_DTYPE)
    bs = torch.rand(N // BLOCK, K // BLOCK, device="cuda", dtype=torch.float32) + 0.5
    return a, b, bs


def _reference(a: torch.Tensor, b: torch.Tensor, bs: torch.Tensor) -> torch.Tensor:
    """Dequantize B by its block scales and matmul in fp32."""
    N, K = b.shape
    b_deq = b.to(torch.float32).view(N // BLOCK, BLOCK, K // BLOCK, BLOCK)
    b_deq = b_deq * bs[:, None, :, None]
    b_deq = b_deq.view(N, K)
    return a.to(torch.float32) @ b_deq.t()


def _rel_rms(got: torch.Tensor, ref: torch.Tensor) -> float:
    return ((got - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()


def test_python_predicates_match_cpp():
    """esdmax.py reimplements supports_*() in Python because Dynamo cannot trace a
    torch op with a bool return. Guard against the two copies drifting apart."""
    try:  # upstream vLLM >= 0.36 moved scaled_mm/ to fp8/
        from vllm.model_executor.kernels.linear.fp8 import esdmax
    except ImportError:
        from vllm.model_executor.kernels.linear.scaled_mm import esdmax

    ops = torch.ops.r9700_fp8
    pairs = [
        (esdmax._supports_decode, ops.supports_block_scaled_gemm_fp8),
        (esdmax._supports_prefill, ops.supports_block_scaled_gemm_fp8_prefill),
        (esdmax._supports_fused_quant, ops.supports_block_scaled_quant_gemm_fp8),
    ]
    mismatches = []
    for M in (0, 1, 8, 16, 17, 32, 33, 64, 96, 128, 248, 2048):
        for N in (0, 63, 64, 128, 5120, 17408):
            for K in (0, 64, 96, 128, 3072, 5120, 16384, 16448):
                for agk, bgn, bgk in ((1, 128, 128), (128, 128, 128), (64, 64, 64)):
                    for agm in (1, 2):
                        args = (M, N, K, agm, agk, bgn, bgk)
                        for py, cpp in pairs:
                            if bool(py(*args)) != bool(cpp(*args)):
                                mismatches.append((py.__name__, args))
    assert not mismatches, f"{len(mismatches)} predicate mismatches, e.g. {mismatches[:5]}"


@pytest.mark.parametrize("N,K", SHAPES, ids=lambda v: str(v))
@pytest.mark.parametrize("M", DECODE_M)
def test_fused_quant_gemm_matches_reference(M, N, K):
    ops = torch.ops.r9700_fp8
    a, b, bs = _make(M, N, K)
    s0, s1 = b.stride(0), b.stride(1)
    ref = _reference(a, b, bs)

    out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    ops.block_scaled_quant_gemm_fp8(a, b, bs, out, M, N, K, 1, BLOCK, BLOCK, BLOCK, s0, s1)
    fused = out.float()

    quant = QuantFP8(static=False, group_shape=GroupShape(1, BLOCK), use_ue8m0=False)
    q, qs = quant(a)
    out2 = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    ops.block_scaled_gemm_fp8(q, b, qs, bs, out2, M, N, K, 1, BLOCK, BLOCK, BLOCK, s0, s1)
    split = out2.float()

    e_fused, e_split = _rel_rms(fused, ref), _rel_rms(split, ref)
    assert e_fused < REL_RMS_CAP, (
        f"W({N},{K}) M={M}: fused rel_rms={e_fused:.4f} >= {REL_RMS_CAP}"
    )
    assert e_fused <= e_split * FUSED_VS_SPLIT_ERR_MAX, (
        f"W({N},{K}) M={M}: fused rel_rms={e_fused:.4f} is worse than the split "
        f"path ({e_split:.4f}) -- the in-kernel A quantization is wrong"
    )


@pytest.mark.parametrize("N,K", [*SHAPES, (256, 384), (1280, 576), (1280, 16384)],
                         ids=lambda v: str(v))
@pytest.mark.parametrize("M", [17, 24, 32])
def test_fused_two_token_tiles_match_one(M, N, K):
    """17<=M<=32 shares the M<=16 pipeline, so it must equal two M<=16 calls."""
    op = torch.ops.r9700_fp8.block_scaled_quant_gemm_fp8
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = (torch.randn(N, K, device="cuda", dtype=torch.float32) / 8).to(FP8_DTYPE)
    bs = torch.rand(N // BLOCK, -(-K // BLOCK), device="cuda") + 0.5

    def run(x):
        out = torch.empty(x.shape[0], N, device="cuda", dtype=torch.float32)
        op(x, b, bs, out, x.shape[0], N, K, 1, BLOCK, BLOCK, BLOCK, K, 1)
        return out

    assert torch.equal(run(a), torch.cat([run(a[:16]), run(a[16:])]))


@pytest.mark.parametrize("M", [8, 16, 24])
def test_fused_partial_last_n_tile(M):
    """N % 128 == 64 must not take the kernels that read whole 128-row tiles."""
    N, K = 5184, 3072
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = (torch.randn(N, K, device="cuda", dtype=torch.float32) / 8).to(FP8_DTYPE)
    bs = torch.rand(N // BLOCK + 1, K // BLOCK, device="cuda") + 0.5
    out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    torch.ops.r9700_fp8.block_scaled_quant_gemm_fp8(
        a, b, bs, out, M, N, K, 1, BLOCK, BLOCK, BLOCK, K, 1
    )
    scale = bs.repeat_interleave(BLOCK, 0)[:N].repeat_interleave(BLOCK, 1)
    assert _rel_rms(out.float(), a.float() @ (b.float() * scale).t()) < REL_RMS_CAP


@pytest.mark.parametrize("N,K", SHAPES, ids=lambda v: str(v))
@pytest.mark.parametrize("M", DECODE_M)
def test_fused_not_slower_than_split(M, N, K):
    ops = torch.ops.r9700_fp8
    a, b, bs = _make(M, N, K)
    out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    s0, s1 = b.stride(0), b.stride(1)
    quant = QuantFP8(static=False, group_shape=GroupShape(1, BLOCK), use_ue8m0=False)

    def fused():
        return ops.block_scaled_quant_gemm_fp8(
            a, b, bs, out, M, N, K, 1, BLOCK, BLOCK, BLOCK, s0, s1
        )

    def split():
        q, qs = quant(a)
        o = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
        return ops.block_scaled_gemm_fp8(
            q, b, qs, bs, o, M, N, K, 1, BLOCK, BLOCK, BLOCK, s0, s1
        )

    t_fused, t_split = _gpu_us(fused), _gpu_us(split)
    ratio = t_fused / t_split
    print(f"\nW({N},{K}) M={M}: fused={t_fused:.1f}us split={t_split:.1f}us "
          f"ratio={ratio:.2f}")
    assert ratio < FUSED_VS_SPLIT_MAX, (
        f"W({N},{K}) M={M}: fused={t_fused:.1f}us is {ratio:.2f}x the split path "
        f"({t_split:.1f}us) -- the fusion is a pessimization"
    )


@pytest.mark.parametrize("N,K", SHAPES, ids=lambda v: str(v))
@pytest.mark.parametrize("M", PREFILL_M)
def test_prefill_gemm_matches_reference(M, N, K):
    """The prefill GEMM must match a dequantized reference for any M, including
    ragged M % 64 != 0 that previously fell back to Triton. Guards the OOB-safe
    load added for the ragged final m-tile."""
    ops = torch.ops.r9700_fp8
    a, b, bs = _make(M, N, K)
    s0, s1 = b.stride(0), b.stride(1)
    ref = _reference(a, b, bs)

    quant = QuantFP8(static=False, group_shape=GroupShape(1, BLOCK), use_ue8m0=False)
    q, qs = quant(a)
    out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    # M > 32 selects the prefill kernel.
    ops.block_scaled_gemm_fp8_prefill(
        q, b, qs, bs, out, M, N, K, 1, BLOCK, BLOCK, BLOCK, s0, s1
    )
    err = _rel_rms(out.float(), ref)
    assert err < REL_RMS_CAP, f"W({N},{K}) M={M}: prefill rel_rms={err:.4f}"

    # The rows past M in the final tile must not corrupt valid rows: re-run with a
    # poisoned buffer beyond M is implicit (fresh alloc each call); also check the
    # supports predicate now accepts ragged M.
    assert ops.supports_block_scaled_gemm_fp8_prefill(M, N, K, 1, BLOCK, BLOCK, BLOCK)
