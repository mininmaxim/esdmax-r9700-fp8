"""Per-call GPU time of r9700_int4.fq4_linear on the Muse Glimmer 1.5 decode
shapes against a DRAM bandwidth roofline.  python bench_fq4.py [--tp 1|2] [--m 1]"""
import argparse, time, torch, test_fq4  # noqa: F401  (loads the extension)
import fq4_utils as U

p = argparse.ArgumentParser()
p.add_argument("--tp", type=int, default=1)
p.add_argument("--m", type=int, nargs="+", default=[1])
p.add_argument("--xblocks", type=int, default=0)
p.add_argument("--bw", type=float, default=580.0, help="roofline GB/s")
p.add_argument("--iters", type=int, default=100)
p.add_argument("--reps", type=int, default=7)
a = p.parse_args()
H, FF, QH, KVH, L, V = 6656, 19968, 4096, 256, 52, 202048
tp = a.tp
shapes = {  # name: (N, K, calls per token)
    "qkv_proj": ((QH + 2 * KVH) // tp, H, L),
    "attn_gate": (QH // tp, H, L),
    "o_proj": (H, QH // tp, L),
    "gate_up": (2 * FF // tp, H, L),
    "down_proj": (H, FF // tp, L),
    "lm_head": (V // tp, H, 1),
}
dev = "cuda"
for M in a.m:
    tot_t = tot_b = 0.0
    print(f"--- TP={tp} M={M} xblocks={a.xblocks}")
    for name, (N, K, calls) in shapes.items():
        N -= N % 16
        # several distinct copies so consecutive calls never hit a warm cache
        copies = max(1, min(4, int(2e9 // (N * K // 2))))
        layers = [U.to_tile_layout(*U.random_layer(N, K, dev, seed=i)) for i in range(copies)]
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        out = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
        for i in range(3):
            torch.ops.r9700_int4.fq4_linear(x, *layers[i % copies], out, N, K, a.xblocks)
        dt = float("inf")  # best of several runs: short loops are noisy
        for _ in range(a.reps):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for i in range(a.iters):
                torch.ops.r9700_int4.fq4_linear(x, *layers[i % copies], out, N, K, a.xblocks)
            torch.cuda.synchronize(); dt = min(dt, (time.perf_counter() - t0) / a.iters)
        nbytes = N * K / 2 + N * (K // 256) * 4
        roof = nbytes / (a.bw * 1e9)
        print(f"{name:10s} N={N:6d} K={K:5d}  {dt*1e6:8.1f} us  {nbytes/dt/1e9:6.1f} GB/s  eff {100*roof/dt:5.1f}%")
        tot_t += dt * calls; tot_b += nbytes * calls
        del layers
    print(f"per token (linear only): {tot_t*1e3:.1f} ms -> {1/tot_t:.1f} steps/s | {tot_b/1e9:.2f} GB/step/GPU | roofline {a.bw*1e9/tot_b:.1f} steps/s")
