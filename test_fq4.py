"""Correctness of r9700_int4.fq4_linear against the float64 reference."""
import importlib.util, os, glob
import pytest, torch
import fq4_utils as U

def _load():
    d = os.environ.get("ESDMAX_FP8_KERNEL_DIR", os.path.dirname(__file__))
    path = sorted(glob.glob(os.path.join(d, "r9700_fp8_gfx1201*.so")))[-1]
    spec = importlib.util.spec_from_file_location("r9700_fp8_gfx1201", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
_load()
DEV = "cuda"

def _no_ties(x):
    """Nudge activations sitting within 1e-3 of a rounding boundary. The GPU
    divide is not correctly rounded, so an exact .5 tie may round the other way
    than torch does -- equally valid quantisation, but not comparable bit for
    bit. The per-token max is left alone so the scale does not move."""
    for _ in range(4):
        _, xs = U.quantize_act(x)
        r = x.float() / xs
        frac = (r - r.floor() - 0.5).abs()
        bad = (frac < 1e-3) & (x.float().abs() < x.float().abs().amax(-1, keepdim=True))
        if not bad.any():
            break
        x = torch.where(bad, (x.float() * 1.013).to(x.dtype), x)
    return x

@pytest.mark.parametrize("M", [1, 2, 7, 16, 17, 33, 64, 100])
@pytest.mark.parametrize("N,K", [(64, 512), (256, 6656), (4608, 6656), (6656, 4096), (208, 19968)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_fq4_linear_matches_reference(M, N, K, dtype):
    packed, scale, offset = U.random_layer(N, K, DEV, seed=N + K)
    w, so = U.to_tile_layout(packed, scale, offset)
    torch.manual_seed(M)
    x = _no_ties((torch.randn(M, K, device=DEV) * torch.rand(M, 1, device=DEV) * 4).to(dtype))
    out = torch.empty(M, N, device=DEV, dtype=torch.float32)
    torch.ops.r9700_int4.fq4_linear(x, w, so, out, N, K, 0)
    ref = U.linear_ref(x, packed, scale, offset)
    err = (out.double() - ref).abs().max().item()
    mag = ref.abs().max().item()
    assert err <= 2e-5 * mag + 1e-6, (err, mag)

def test_fq4_output_dtypes_and_xblocks():
    N, K, M = 4608, 6656, 5
    packed, scale, offset = U.random_layer(N, K, DEV, seed=3)
    w, so = U.to_tile_layout(packed, scale, offset)
    x = _no_ties(torch.randn(M, K, device=DEV, dtype=torch.bfloat16))
    ref = U.linear_ref(x, packed, scale, offset)
    for dt, tol in ((torch.bfloat16, 1e-2), (torch.float16, 2e-3), (torch.float32, 2e-5)):
        for xb in (0, 1, 7):
            out = torch.empty(M, N, device=DEV, dtype=dt)
            torch.ops.r9700_int4.fq4_linear(x, w, so, out, N, K, xb)
            rel = ((out.double() - ref).abs().max() / ref.abs().max()).item()
            assert rel < tol, (dt, xb, rel)

@pytest.mark.parametrize("seed", range(8))
def test_fq4_activation_codes_exact_on_ties(seed):
    """Row n of the weight picks activation n, so the output is the INT8 code
    itself. Exact .5 quotients (a few per million bf16 values) must round to even
    like the trained recipe; the reference divides in float64."""
    N = K = 2048; M = 1024
    i = torch.arange(N, device=DEV)
    packed = torch.zeros(N, K // 2, dtype=torch.uint8, device=DEV)
    packed[i, i // 2] = torch.where(i % 2 == 0, 1, 16).to(torch.uint8)
    scale = torch.ones(N, K // U.GROUP, dtype=torch.float16, device=DEV)
    w, so = U.to_tile_layout(packed, scale, torch.zeros_like(scale))
    torch.manual_seed(seed)
    x = (torch.randn(M, K, device=DEV) * torch.rand(M, 1, device=DEV) * 30).to(torch.bfloat16)
    out = torch.empty(M, N, device=DEV, dtype=torch.float32)
    torch.ops.r9700_int4.fq4_linear(x, w, so, out, N, K, 0)
    xs = torch.clamp(x.float().abs().amax(-1, keepdim=True) / 127.0, min=2.0 ** -24).to(torch.float16).double()
    codes = torch.round(x.double() / xs).clamp(-127, 127)
    assert torch.equal(torch.round(out.double() / xs), codes)
