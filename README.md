# ESDMAX — R9700 (gfx1201) FP8 block-scaled GEMM kernels

HIP PyTorch extension providing FP8 block-scaled GEMM/GEMV kernels for the AMD
Radeon AI PRO R9700 (gfx1201, RDNA4, 64 CU, ~580 GB/s achievable), used by vLLM
via `VLLM_ROCM_USE_ESDMAX_FP8_GEMM=1`.

Paired vLLM fork: https://github.com/mininmaxim/vllm (branch `esdmax-r9700-fp8`)
— see its `ESDMAX_KERNEL_README.md` for the full quick-start and the
`start_vllm.sh` launcher.

## Build

```bash
/opt/ai/pvenv/bin/python3 setup.py build_ext --inplace
```

## Test

```bash
ESDMAX_FP8_KERNEL_DIR=$PWD HIP_VISIBLE_DEVICES=0 VLLM_ROCM_USE_AITER=0 \
  /opt/ai/pvenv/bin/python3 -m pytest test_fp8_decode_smoke.py -q
```

`test_fp8_decode_smoke.py` asserts two things per shape:

1. the fused quant+GEMM matches a dequantized reference, and is no *less*
   accurate than `QuantFP8` + the trusted GEMM (catches a broken reduction even
   when e4m3 quantization noise dominates the absolute error);
2. the fused path is **not slower** than quant + GEMM.

(2) exists because a previous fused kernel was numerically correct but 3.6x
slower than the non-fused path it replaced. Only a timing assertion caught it.

## Benchmark

```bash
ESDMAX_FP8_KERNEL_DIR=$PWD HIP_VISIBLE_DEVICES=0 VLLM_ROCM_USE_AITER=0 \
  /opt/ai/pvenv/bin/python3 bench_fp8_paths.py --m 1
```

Reports per-call GPU time for fused / split / quant / gemm against a measured
bandwidth roofline, for the real Qwen3.6-27B TP=2 decode shapes.

## Decode performance history

Qwen3.6-27B-FP8, TP=2, 2x R9700, single stream, `ESDMAX_PROFILE=0`,
measured end-to-end through the vLLM OpenAI server.

| configuration | tok/s |
| --- | --- |
| quant + GEMM (split path) | 9.5 |
| fused quant+GEMM, serial scale scan | 7.0 |
| + wave-parallel scale reduction | 11.4 |
| + decode cudagraphs (`-cc.cudagraph_mode=FULL_DECODE_ONLY`) | 15.2 |
| + split-K | 21.2 |
| + hoisted scales, continuous K pipeline, N grid-stride | **26.5** |
| bandwidth roofline (13.44 GB/GPU/token @ 580 GB/s) | 43.2 |

For reference, llama.cpp UD-Q8_K_XL on 2x RX 7900 XTX reaches 31 tok/s -- but at
960 GB/s peak per GPU (~1.5x this card) while reading ~6% *more* bytes per token
(Q8_K_XL is ~8.5 bpw vs FP8's 8.06). Normalized, that is ~51% of its roofline
against our 61%.

Four kernel-side fixes account for 7.0 -> 26.5:

**Wave-parallel scale reduction.** `compute_row_group_scales` used one thread
per row to scan `a_group_k` elements serially, inside the K-group loop, in every
workgroup. At M=1 a single lane did all K dependent loads while 255 threads
waited at `__syncthreads()`. Overhead was proportional to K and independent of
N (~68 ns per K element) — the signature of a serial scan. Replaced with a
butterfly `__shfl_xor` reduction across a wave.

**Split-K.** `grid.x = N/128` gives only 40 workgroups on 64 CUs for the N=5120
shapes (1 WG/CU), far too few waves in flight to hide GDDR6 latency on a
bandwidth-bound GEMV. Splitting the K loop across `grid.y` multiplies workgroup
count; each split writes an fp32 partial and a reduce kernel sums them (no
atomics, so results stay deterministic). 15.2 -> 21.2 tok/s.

**Hoisted scales + continuous K pipeline.** Scales were recomputed inside the
K-group loop (an extra barrier), and the double-buffer prefetch restarted every
128 elements, so each group paid a cold-load stall. Now all scales for a block's
K range are computed once into LDS and the K loop is continuous, with one barrier
per BK=64 tile. B loads are also split out of the A loop so their count is a
compile-time constant and the compiler issues 8 independent loads. Worth 13% of
the GEMM path (42.1 -> 36.6 ms/token).

**N grid-stride.** Each workgroup keeps CTA_N=128 strided DRAM streams open, one
per B row. Efficiency collapses as the number of *distinct* rows in flight
(distinct `blockIdx.x` among resident workgroups, times 128) grows:

| rows in flight | 5120 | 7168 | 8192 | 16384 |
| --- | --- | --- | --- | --- |
| roofline efficiency | 81% | 66% | 69% | 47% |

`gate_up` (N=17408, `grid.x`=136) sat at the bad end, and split-K cannot help it:
splits add workgroups but not distinct `blockIdx.x`. Sweeping splits 1..8 at
N=17408 moved efficiency by <1% (46.5% -> 50.3%). Capping `grid.x` and having
each workgroup walk several N tiles sequentially took it 47% -> 72%.
21.2 -> 26.5 tok/s.

Roofline efficiency per shape, cold-DRAM, at the shipped **per-shape** cap, with
the old constant `XBLOCKS=32` and the intermediate constant `=10` for comparison.
All five decode shapes, weighted by invocations per token:

| W(N,K) | ×/tok | ntiles_n | eff @32 | eff @10 | **shipped** | cap |
| --- | --- | --- | --- | --- | --- | --- |
| (17408, 5120) `gate_up_proj` | 64 | 136 | 71% | 91% | **91%** | 10 |
| (8192, 5120) `gdn_in_proj` | 48 | 64 | 70% | 79% | **79%** | 10 |
| (7168, 5120) `attn_qkv` | 16 | 56 | 66% | 80% | **80%** | 8 |
| (5120, 8704) `down_proj` | 64 | 40 | 78% | 84% | **86%** | 14 |
| (5120, 3072) `out_proj` | 64 | 40 | 62% | 55% | **63%** | 14 |

Per-token GEMM (weighted over all five shapes, cold-DRAM): **29.3 ms (const 32)
→ 25.4 (const 10) → 24.9 (per-shape)**, i.e. 34.2 → 40.2 tok/s GEMM-only.
`gate_up` is ~169 µs, beating vLLM's Triton block-scaled fallback (~185 µs).

**Why the cap is per-shape, not constant.** The physical quantity is `grid.x` —
distinct row-groups streaming from DRAM at once. A single cap cannot suit every
shape: the `K=5120` shapes peak at `grid.x ≈ 8-10`, but the two `ntiles_n=40`
shapes (`down_proj`/`out_proj`) have too few tiles to fill the machine at cap 10
and peak ~12% faster at `grid.x ≈ 14`. A constant `=10` left `out_proj` ~12%
*slower* than `=32` (49 vs 43 µs); a constant `=14` wrecked `gate_up` (199 vs 168
µs). So each of the model's five weights gets its own measured-optimal cap. This
recovers the last ~2% (25.4 → 24.9 ms/token) that no single constant could.

**Where the table lives.** The per-shape cap is a hardcoded `(N,K) -> cap` table
in the *Python* backend (`_ESDMAX_XBLOCKS` in vLLM's `esdmax.py`), resolved once
per layer at construction and passed into the fused decode op as the `xblocks`
argument. The kernel itself holds no table — it just consumes the cap (`0` =
fall back to 10). This keeps the config (one model, one card) in Python where it
is trivial to edit, off the decode hot path.

Note: this is a **per-op** win. End-to-end single-stream decode does *not* move
(the captured decode already saturates DRAM across overlapping kernels), so this
~2% is below the end-to-end noise floor. It is a strictly-not-worse default; the
real end-to-end levers are torch.compile, MTP, and batching — not the per-kernel
grid.

## Tuning

- Per-shape cap (the `xblocks` op argument) — cap on `grid.x` for the M<=16 kernel.
  Each workgroup walks `ceil(ntiles_n / cap)` N tiles. Fewer distinct `blockIdx.x`
  means fewer concurrent DRAM row-streams; split-K refills the machine. In vLLM the
  cap comes per-shape from the `_ESDMAX_XBLOCKS` table in `esdmax.py` (see above).
- `ESDMAX_FP8_XBLOCKS` env — forces a single constant cap for *every* shape,
  overriding the per-shape default only when the op is called with `xblocks=0`
  (as the bench/sweep harness does). This is what the tuning sweep relies on;
  uncapped (=136) gives 21.2 tok/s. Precedence: op `xblocks` arg > this env > 10.
- `ESDMAX_FP8_SPLITK_WGS` (default 256) — target resident workgroups used to pick
  the split count. With `grid.x` capped, split-K is what refills the machine.

## Benchmarking caveat

Navi 48 has a **64 MB Infinity Cache**. Timing a GEMV against the same weight
tensor in a loop measures LLC bandwidth, not DRAM, and reports >100% of the DRAM
roofline for any B under 64 MB — which is four of the five decode shapes. It made
`gate_up` (85 MB, the only one that does not fit) look uniquely broken when it was
merely the only one being measured honestly. `bench_fp8_paths.py` rotates over
~280 MB of distinct B buffers so every timed call is a cold DRAM read. Do not
remove that rotation.

## Notes

- RDNA4 WMMA has FP8 forms only for fp8/bf8 x fp8/bf8 operands — there is no
  bf16 x fp8 mixed form. This does *not* mean decode must quantize activations:
  at M=1 the GEMV is ~2 FLOP/byte and entirely bandwidth-bound, so WMMA buys
  nothing. (llama.cpp reaches comparable roofline efficiency on gfx1100, which
  has no FP8 WMMA at all, using integer dot products.)
- `supports_block_scaled_gemm_fp8_prefill` requires `M % 64 == 0`; other prefill
  chunk sizes silently fall back to vLLM's Triton kernel.
- torch.compile now works: the vLLM backend wraps the M-dependent dispatch in an
  opaque custom op (`esdmax::block_scaled_apply`) with a `register_fake`, so Dynamo
  no longer specializes the token dim. The GEMM ops still carry fake impls for
  meta tracing. `COMPILE=1` is the default in `start_vllm.sh`; `-cc.mode=none`
  remains as the `COMPILE=0` fallback.

## Op surface

```python
torch.ops.r9700_fp8.gemm_fp8(A, B, M, N, K) -> C
torch.ops.r9700_fp8.block_scaled_gemm_fp8(A, B, As, Bs, C, ...) -> C          # M<=32
torch.ops.r9700_fp8.block_scaled_gemm_fp8_prefill(A, B, As, Bs, C, ...) -> C  # M>32, M%64==0
torch.ops.r9700_fp8.block_scaled_quant_gemm_fp8(A, B, Bs, C, ..., xblocks=0) -> C  # fused, M<=32
```

`B` is `[N, K]` row-major (padded rows allowed). `Bs` is `[N/128, K/128]` fp32.
For the fused op, `A` is bf16/fp16 `[M, K]` and is quantized in-kernel. The
trailing `xblocks` arg is the per-shape `grid.x` cap (default `0` = internal
fallback of 10); the vLLM backend passes the value from its `_ESDMAX_XBLOCKS`
table.
