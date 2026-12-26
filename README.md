# ESDMAX — R9700 (gfx1201) FP8 block-scaled GEMM kernels

HIP PyTorch extension providing FP8 block-scaled GEMM/GEMV kernels for the AMD
Radeon AI PRO R9700 (gfx1201, RDNA4, 64 CU, ~580 GB/s achievable), used by vLLM
via `VLLM_ROCM_USE_ESDMAX_FP8_GEMM=1`.

Paired vLLM fork: https://github.com/mininmaxim/vllm (branch `esdmax-r9700-fp8`)
— see its `ESDMAX_KERNEL_README.md` for the full quick-start and the
`start_vllm.sh` launcher.

The same extension also carries (2026-12, ROCm 10.2 / Python 3.14):

- **INT4 W4A8 linear** (`int4_gemm_kernel.hip`, `torch.ops.r9700_int4.*`) for the
  `fractional_q4` format of Muse Glimmer 1.5 INT4 — see [INT4](#int4-fractional_q4-w4a8).
- **Fused FP8 MoE experts** (`moe_fp8_kernel.hip`, `torch.ops.r9700_moe.*`) for
  block-quantized MoE models such as Qwen4-35B-A3B-FP8 — see [MoE](#moe-fused-fp8-experts).

## Build

Current stack (Python 3.14, torch 2.16+rocm10.2); the production `.so` lives in
`py314/`, which is what `start_vllm.sh` points `ESDMAX_FP8_KERNEL_DIR` at:

```bash
export ROCM_PATH="$(/opt/ai/pvenv314/bin/rocm-sdk path --root)" HIP_PATH="$ROCM_PATH" \
  ROCM_HOME="$ROCM_PATH" PYTORCH_ROCM_ARCH=gfx1201 \
  PATH="$(/opt/ai/pvenv314/bin/rocm-sdk path --bin):/opt/ai/pvenv314/bin:$PATH"
python setup.py build_ext --build-lib py314 --build-temp build/temp-py314
```

(The commands below predate the move and still say `/opt/ai/pvenv`; use
`/opt/ai/pvenv314/bin/python` and `ESDMAX_FP8_KERNEL_DIR=$PWD/py314`.)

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

**17<=M<=32 (2026-12-26).** Steps with 17-32 tokens (3-5 streams of Muse with
DFlash-2, 5-8 streams of Qwen with MTP) used to take a separate kernel with none
of the above and cost more than M=64. They now run the same pipeline with two
16-token tiles per pass over B; output is bit-identical to two M<=16 calls.
Cold-DRAM us per call, before -> after:

| W(N,K) | M=16 | M=17 | M=32 |
| --- | --- | --- | --- |
| (19968, 6656) Muse `gate_up` | 288 | 568 -> 325 | 638 -> 384 |
| (6656, 9984) Muse `down` | 148 | 384 -> 172 | 448 -> 200 |
| (17408, 5120) Qwen `gate_up` | 209 | 485 -> 235 | 519 -> 282 |
| (5120, 8704) Qwen `down` | 103 | 330 -> 111 | 375 -> 131 |

**8-byte activation loads (2026-12-26).** Every workgroup scans and quantizes its
own copy of A. Reading four bf16 per load (instead of one), eight K-groups ahead
in the scale scan, recovers about half of that cost with bit-identical output.
Sum over the five Muse shapes, us: M=6 495 -> 475, M=18 601 -> 547, M=30 697 -> 613.
A separate quantizer launch was ruled out: its ~26 us per layer (vLLM's) exceeds
the whole remaining overhead at M<=16. Fewer K splits (4 instead of 8) are slower.

The old kernel remains for `N % 128 != 0`, where 128-row tiles would read past
the end of B (previously they did, for M<=16).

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

- Per-shape cap (the `xblocks` op argument) — cap on `grid.x` for the fused M<=32 kernels.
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

## INT4 (`fractional_q4`, W4A8)

Muse Glimmer 1.5 INT4 stores every language-model linear as packed 4-bit codes
(`weight_packed` uint8 `[N, K/2]`, low nibble = even column) with an fp16 scale
and an fp16 *fractional zero point* per 256 weights: `w = (q + offset) * scale`.
The model is trained with dynamic per-token symmetric INT8 activations, so the
whole product is integer:

```
y[m,n] = xs[m] * sum_g scale[n,g] * ( sum_{k in g} q[n,k]*xq[m,k] + offset[n,g] * sum_{k in g} xq[m,k] )
```

- RDNA4 has an integer WMMA, `v_wmma_i32_16x16x32_iu4`; the checkpoint's packed
  nibbles are exactly its operand layout, so weights are never unpacked. An int8
  activation is split into two nibble planes (`xq = 16*hi + lo`, `hi` signed,
  `lo` unsigned): two WMMAs per 32 weights x 16 rows x 16 tokens.
- Weights are repacked once at load into a "tile" layout (`fq4_utils.to_tile_layout`)
  so each wave reads one sequential DRAM stream.
- The activation quantiser is a separate 1024-thread-per-token kernel in front of
  the GEMM. Its *latency* is what matters at decode: the first version used 128
  threads and cost 7-31 us per call (5 ms per token over 261 calls); the 32-wave
  version took the linear-only time at TP=2 from 17.1 to 12.3 ms per token.
- `fq4_gemm_splitk_kernel` (waves of a workgroup share a row tile and split K)
  exists but did not help once the quantiser was fixed; it is off by default
  (`R9700_FQ4_TARGET_WAVES`, `R9700_FQ4_SPLIT`).

```python
torch.ops.r9700_int4.fq4_linear(x, w_tiles, so_tiles, out, N, K, xblocks)   # x [M,K] bf16/f16/f32
torch.ops.r9700_int4.fq4_supports(M, N, K)                                  # N%16==0, K%256==0
```

Per-rank shapes of Muse Glimmer 1.5 30B at TP=2, one R9700, M=1 (`bench_fq4.py --tp 2`):

| layer | N x K | us | GB/s |
|---|---|---|---|
| qkv_proj | 2304 x 6656 | 14.5 | 545 |
| attn_gate | 2048 x 6656 | 13.5 | 521 |
| o_proj | 6656 x 2048 | 12.4 | 568 |
| gate_up | 19968 x 6656 | 119 | 575 |
| down_proj | 6656 x 9984 | 66 | 516 |
| lm_head | 101024 x 6656 | 560 | 619 |

12.3 ms of linear time per token (6.83 GB read per GPU), 96% of the 580 GB/s roofline.

End to end in vLLM (`/opt/ai/vllm-merge/start_muse_glimmer.sh`, TP=2, compiled,
`bench_vllm.py`, tok/s):

| DFlash-2 draft length (`DRAFT_TOKENS`) | 1 stream | 4 streams | 8 streams | mean accepted |
|---|---|---|---|---|
| 0 (target only) | 55.4 | 212 | 402 | - |
| 3 | 114.0 | 395 | 662 | 2.5 |
| 5 (default) | 124.0 | 394 | 526 | 2.7 |
| 7 | 126.3 | 386 | 462 | 2.8 |
| 10 | 124.6 | 300 | 365 | 2.8 |
| 15 (the drafter's own setting) | 121.6 | 239 | 272 | 2.9 |

The target verifies `DRAFT_TOKENS + 1` tokens per step and per-position acceptance
falls off fast (0.63, 0.42, 0.24, 0.18, 0.13, 0.09, ...), so drafts beyond ~5
tokens are paid for and thrown away. Single-stream step at 15 draft tokens,
synchronised per stage: target forward 22.1 ms, drafter 4.0, sampling 1.2, host
1.0; without the drafter the target forward is 17.2 ms. At TP=1 the same forward
is 25.5 ms against 24.6 ms of pure weight reads, so about 4 ms of the TP=2 step
is the 104 RCCL all-reduces between the two cards, not kernels.

The drafter is W4A16; `ESDMAX_FQ4_W4A16_ON_INT8=1` (set by the launcher) feeds it
INT8 activations too so it also runs on this kernel (107.7 -> 122.0 tok/s at 15
draft tokens, acceptance unchanged; drafts are verified by the target).

Quality against the BF16 checkpoint, teacher-forced on 7188 tokens of English and
Russian prose, code and legal text (`/opt/ai/muse-glimmer/quality/ppl.py`):

| variant | perplexity | NLL vs BF16 | top-1 equal to BF16 |
|---|---|---|---|
| BF16 | 3.028 | - | - |
| INT4, this kernel, TP=2 (default) | 3.103 | +0.024 | 93.1% |
| INT4, this kernel, TP=1 | 3.119 | +0.029 | 92.8% |
| INT4, float emulation of the same W4A8 recipe | 3.108 | +0.026 | 92.7% |
| INT4 weights, BF16 activations (W4A16) | 3.076 | +0.016 | 93.7% |

The kernel matches the emulation within noise (+0.002 +- 0.006 nats per token),
and the gap to BF16 is the format's own (the model card quotes a 2.0% average
accuracy loss). INT8 activations cost about 0.01 nats on top of the 4-bit
weights. TP=2 is slightly closer to BF16 than TP=1 because each rank scales its
own half of a row-parallel input.

Tests: `test_fq4.py` (129 cases against a float64 reference, all M tails, three
dtypes; also run with `R9700_FQ4_SPLIT=2/4/8`). Since 2026-12-22 the quantiser
refines its quotient with one residual step (`fq4_code`): the bare GPU divide
rounded exact .5 ties the wrong way for ~1.7 codes per million. Codes are now
identical to the recipe, and on all 417 linear layers of the checkpoint the worst
error against float64 is 2e-6 of the output RMS (0.19 before, from single flipped
codes next to large activations). Speed is unchanged.

## MoE (fused FP8 experts)

`torch.ops.r9700_moe.moe_fp8_decode(aq, a_scale, w13, w13_scale, w2, w2_scale, topk_ids, topk_weights, out)`

For decode-sized batches every (token, top-k slot) pair picks a different expert,
so the MoE block is a set of independent matrix-vector products whose cost is the
DRAM stream of the selected expert weights. Two launches replace the generic
quantise / align / GEMM / activation / quantise / GEMM / sum sequence:

1. `gemm1`: per (pair, row tiles of `W13[e]`), split-K over 4 waves -> `h` (f32 scratch);
2. `gemm2`: per (token, row tiles of `W2[e]`), one wave per top-k slot. Each wave
   derives `silu(h[:I]) * h[I:]` and its per-128-group FP8 codes in registers,
   runs the GEMV, and the waves reduce over top-k with the router weights.

Inputs are what vLLM's FP8 MoE path already has (pre-quantised activations with
per-token 1x128 scales, row-major expert weights with 128x128 block scales), so
no load-time repack. The FP8 WMMA runs with one live activation row.

Qwen4-35B-A3B-FP8 per-rank shapes at TP=2 (E=256, top-8, I=256, H=2048),
`bench_moe_fp8.py`: 21 us per layer at M=1 (0.85 ms for 40 layers), 93 us at M=4,
168 us at M=8, >= 92% of the roofline. The workgroup granularity matters: with
one row tile per workgroup, M=4..16 dropped to 55-70%; the launcher now aims at
~128 workgroups (`R9700_MOE_TARGET_WGS`, `R9700_MOE_TPW1/2`).

vLLM side: `EsdmaxFp8Experts` (subclass of `TritonExperts`, registered through
`RocmPlatform.get_moe_backends()` as `esdmax_fp8`) uses the kernel for
M <= `ESDMAX_MOE_MAX_TOKENS` (32) and falls back to the grouped Triton path above.

End to end (`/opt/ai/vllm-merge/start_qwen4.sh`, TP=2, compiled, tok/s):

| config | 1 stream | 4 streams | 8 streams |
|---|---|---|---|
| Triton experts, no MTP | 83.3 | 180 | 424 |
| ESDMAX experts, no MTP | 88.7 | 262 | 392 |
| Triton experts, MTP 3 | 149.4 | 445 | 694 |
| ESDMAX experts, MTP 3 (default) | 153.1 | 453 | 686 |
| ESDMAX experts, DFlash-2 drafter (7 tokens, `hc_mean`) | 136.8 | 331 | 385 |

The gain is small because the experts were never the bottleneck here: all
attention / GDN / lm_head weights of this checkpoint are BF16 (2.8 GB read per
GPU per pass) and torch's BF16 `F.linear` on ROCm 10.2 already runs at the
bandwidth roofline (lm_head/2: 816 us = 620 GB/s). With MTP the 248320 x 2048
BF16 lm_head is read four times per step (~3.3 ms of a ~19.6 ms step) — the
next thing worth attacking (an FP8/INT4 lm_head for the draft head only).

Tests: `test_moe_fp8.py` (37 cases against a torch reference of the generic path).
