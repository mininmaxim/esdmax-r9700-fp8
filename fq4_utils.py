"""Helpers for the fractional_q4 (Muse Glimmer 1.5 INT4) W4A8 kernels.

Layouts are documented in int4_gemm_kernel.hip. Everything here is pure torch so
vLLM and the tests share one definition of the repack and of the reference math.
"""
import torch

GROUP = 256


def unpack_codes(weight_packed: torch.Tensor) -> torch.Tensor:
    """uint8 [N, K/2] (low nibble = even column) -> uint8 codes [N, K]."""
    lo = weight_packed & 0x0F
    hi = weight_packed >> 4
    return torch.stack([lo, hi], dim=-1).reshape(weight_packed.shape[0], -1)


def dequantize(weight_packed, weight_scale, weight_offset, dtype=torch.float32):
    """Exact trained weights: (q + offset) * scale per group of 256 columns."""
    n = weight_packed.shape[0]
    q = unpack_codes(weight_packed).to(torch.float32).view(n, -1, GROUP)
    w = (q + weight_offset.float()[..., None]) * weight_scale.float()[..., None]
    return w.view(n, -1).to(dtype)


def to_tile_layout(weight_packed, weight_scale, weight_offset):
    """Row-major checkpoint tensors -> (w_tiles uint8 [N*K/2], so fp16 [N/16,G,2,16])."""
    n, half_k = weight_packed.shape
    k = half_k * 2
    assert n % 16 == 0 and k % GROUP == 0, (n, k)
    g = k // GROUP
    w = weight_packed.reshape(n // 16, 16, k // 32, 2, 8).permute(0, 2, 3, 1, 4)
    w = w.contiguous().view(-1)
    sc = weight_scale.to(torch.float16).reshape(n // 16, 16, g).permute(0, 2, 1)
    of = weight_offset.to(torch.float16).reshape(n // 16, 16, g).permute(0, 2, 1)
    so = torch.stack([sc, of], dim=2).contiguous()
    return w, so


def quantize_act(x: torch.Tensor):
    """Dynamic per-token symmetric INT8: returns (xq float [M,K], xs float [M,1])."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    xs = torch.clamp(amax / 127.0, min=2.0 ** -24).to(torch.float16).float()
    xq = torch.clamp(torch.round(xf / xs), -127, 127)
    return xq, xs


def linear_ref(x, weight_packed, weight_scale, weight_offset, act_int8=True):
    """Reference W4A8 (or W4A-float) linear in float64."""
    w = dequantize(weight_packed, weight_scale, weight_offset, torch.float64)
    if act_int8:
        xq, xs = quantize_act(x)
        return (xq.double() @ w.T) * xs.double()
    return x.double() @ w.T


def random_layer(n, k, device, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=g)
    scale = (torch.rand(n, k // GROUP, generator=g) * 0.01 + 0.001).to(torch.float16)
    offset = (-7.5 + torch.randn(n, k // GROUP, generator=g)).to(torch.float16)
    return packed.to(device), scale.to(device), offset.to(device)
