"""Timing of the fused FP8 MoE decode kernel on Qwen4-35B-A3B shapes."""
import argparse, glob, importlib.util, os, time
import torch

p = argparse.ArgumentParser()
p.add_argument("--tp", type=int, default=2)
p.add_argument("--m", type=int, nargs="+", default=[1, 4, 8, 16, 32])
p.add_argument("--iters", type=int, default=200)
p.add_argument("--reps", type=int, default=7)
p.add_argument("--bw", type=float, default=580.0, help="roofline GB/s")
a = p.parse_args()
d = os.environ.get("ESDMAX_FP8_KERNEL_DIR", os.path.dirname(os.path.abspath(__file__)))
so = sorted(glob.glob(os.path.join(d, "r9700_fp8_gfx1201*.so")))[-1]
spec = importlib.util.spec_from_file_location("r9700_fp8_gfx1201", so)
spec.loader.exec_module(importlib.util.module_from_spec(spec))

E, H, I, TOPK, LAYERS = 256, 2048, 512 // a.tp, 8, 40
dev, FP8 = "cuda", torch.float8_e4m3fn
g = torch.Generator().manual_seed(0)
# several layers' worth of experts so consecutive calls never hit a warm cache
layers = []
for _ in range(4):
    w13 = (torch.randn(E, 2 * I, H, generator=g) * 100).clamp(-448, 448).to(FP8).to(dev)
    w2 = (torch.randn(E, H, I, generator=g) * 100).clamp(-448, 448).to(FP8).to(dev)
    s13 = torch.full((E, 2 * I // 128, H // 128), 1e-4, device=dev)
    s2 = torch.full((E, H // 128, I // 128), 1e-4, device=dev)
    layers.append((w13, s13, w2, s2))
op = torch.ops.r9700_moe.moe_fp8_decode
for M in a.m:
    aq = (torch.randn(M, H, generator=g) * 100).to(FP8).to(dev)
    a_s = torch.full((M, H // 128), 1e-2, device=dev)
    ids = torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(M)]).to(dev)
    wts = torch.full((M, TOPK), 1.0 / TOPK, device=dev)
    out = torch.empty(M, H, device=dev, dtype=torch.bfloat16)
    for i in range(8):
        op(aq, a_s, *layers[i % 4], ids, wts, out)
    dt = float("inf")
    for _ in range(a.reps):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for i in range(a.iters):
            op(aq, a_s, *layers[i % 4], ids, wts, out)
        torch.cuda.synchronize(); dt = min(dt, (time.perf_counter() - t0) / a.iters)
    nbytes = M * TOPK * 3 * I * H
    print(f"TP={a.tp} M={M:3d}  {dt*1e6:7.1f} us/layer  {nbytes/dt/1e9:6.1f} GB/s  "
          f"eff {100*nbytes/(a.bw*1e9)/dt:5.1f}%  -> {dt*LAYERS*1e3:6.2f} ms for {LAYERS} layers")
