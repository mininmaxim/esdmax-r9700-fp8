"""Fused FP8 MoE decode kernel (torch.ops.r9700_moe.moe_fp8_decode) vs a torch
reference of the generic path: per-token-group FP8 activations, 128x128
block-scaled FP8 expert weights, SiLU-gated activation, top-k weighted sum."""
import glob
import importlib.util
import os

import pytest
import torch

_dir = os.environ.get("ESDMAX_FP8_KERNEL_DIR", os.path.dirname(os.path.abspath(__file__)))
_so = sorted(glob.glob(os.path.join(_dir, "r9700_fp8_gfx1201*.so")))[-1]
_spec = importlib.util.spec_from_file_location("r9700_fp8_gfx1201", _so)
_spec.loader.exec_module(importlib.util.module_from_spec(_spec))

DEV = "cuda"
FP8 = torch.float8_e4m3fn


def quant_groups(x):
    """Per-row, per-128-group dynamic FP8: returns codes and scales [rows, K/128]."""
    g = x.float().unflatten(-1, (-1, 128))
    scale = g.abs().amax(-1).clamp(min=1e-10) / 448.0
    q = (g / scale.unsqueeze(-1)).clamp(-448, 448).to(FP8)
    return q.flatten(-2), scale


def block_weight(n, k, e, gen):
    w = (torch.randn(e, n, k, generator=gen) * 100).clamp(-448, 448).to(FP8)
    s = torch.rand(e, n // 128, k // 128, generator=gen) * 2e-4 + 5e-5
    return w.to(DEV), s.float().to(DEV)


def dequant(w, s):
    return w.float() * s.repeat_interleave(128, -2).repeat_interleave(128, -1)


def reference(aq, a_s, w13, s13, w2, s2, ids, wts):
    inter = w2.shape[2]
    x = aq.float() * a_s.repeat_interleave(128, -1)
    out = torch.zeros(aq.shape[0], w2.shape[1], device=DEV, dtype=torch.float64)
    for m in range(aq.shape[0]):
        for slot in range(ids.shape[1]):
            e = int(ids[m, slot])
            h = dequant(w13[e], s13[e]).double() @ x[m].double()
            a = torch.nn.functional.silu(h[:inter]) * h[inter:]
            q, sc = quant_groups(a.float()[None])
            a = (q.float() * sc.repeat_interleave(128, -1))[0]
            out[m] += float(wts[m, slot]) * (dequant(w2[e], s2[e]).double() @ a.double())
    return out


@pytest.mark.parametrize("m", [1, 2, 4, 7, 16, 32])
@pytest.mark.parametrize("inter,hidden,experts,topk", [(256, 2048, 64, 8), (512, 1024, 16, 4), (128, 256, 8, 2)])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_moe_fp8_decode(m, inter, hidden, experts, topk, out_dtype):
    gen = torch.Generator().manual_seed(m * 131 + inter + topk)
    w13, s13 = block_weight(2 * inter, hidden, experts, gen)
    w2, s2 = block_weight(hidden, inter, experts, gen)
    x = torch.randn(m, hidden, generator=gen).to(DEV)
    aq, a_s = quant_groups(x)
    ids = torch.stack([torch.randperm(experts, generator=gen)[:topk] for _ in range(m)]).to(DEV)
    wts = torch.softmax(torch.randn(m, topk, generator=gen), -1).to(DEV)
    ref = reference(aq, a_s, w13, s13, w2, s2, ids, wts)
    for ids_t in (ids, ids.int()):
        for wts_t in (wts, wts.to(torch.bfloat16)):
            out = torch.full((m, hidden), float("nan"), device=DEV, dtype=out_dtype)
            torch.ops.r9700_moe.moe_fp8_decode(aq, a_s, w13, s13, w2, s2, ids_t, wts_t, out)
            err = (out.double() - ref).abs().max() / ref.abs().max()
            # the second GEMM sees FP8 codes that may differ by one ulp at ties
            assert err < 2e-2, f"rel err {err:.3e}"


def test_invalid_expert_contributes_zero():
    gen = torch.Generator().manual_seed(7)
    w13, s13 = block_weight(512, 2048, 8, gen)
    w2, s2 = block_weight(2048, 256, 8, gen)
    aq, a_s = quant_groups(torch.randn(2, 2048, generator=gen).to(DEV))
    ids = torch.tensor([[1, -1], [3, 5]], device=DEV)
    wts = torch.full((2, 2), 0.5, device=DEV)
    out = torch.empty(2, 2048, device=DEV)
    torch.ops.r9700_moe.moe_fp8_decode(aq, a_s, w13, s13, w2, s2, ids, wts, out)
    ids0 = torch.tensor([[1, 1], [3, 5]], device=DEV)
    wts0 = torch.tensor([[0.5, 0.0], [0.5, 0.5]], device=DEV)
    ref = reference(aq, a_s, w13, s13, w2, s2, ids0, wts0)
    assert (out.double() - ref).abs().max() / ref.abs().max() < 2e-2
