# ESDMAX — R9700 (gfx1201) FP8 block-scaled GEMM kernels

HIP PyTorch extension providing FP8 block-scaled GEMM/GEMV kernels for the AMD
Radeon AI PRO R9700 (gfx1201, RDNA4, 64 CU, ~580 GB/s achievable), used by vLLM
via `VLLM_ROCM_USE_ESDMAX_FP8_GEMM=1`.

Paired vLLM fork: https://github.com/mininmaxim/vllm (branch `esdmax-r9700-fp8`)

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
| + split-K | **21.2** |
| bandwidth roofline (13.44 GB/GPU/token @ 580 GB/s) | 43.2 |

Two kernel-side fixes account for 7.0 -> 11.4 -> 21.2:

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
atomics, so results stay deterministic).

Roofline efficiency per shape, before -> after split-K:

| W(N,K) | grid.x | before | after |
| --- | --- | --- | --- |
| (5120, 8704) `down_proj` | 40 | 27% | 85% |
| (5120, 3072) `out_proj` | 40 | 22% | 59% |
| (7168, 5120) `attn_qkv` | 56 | 36% | 78% |
| (8192, 5120) `gdn_in_proj` | 64 | 36% | 64% |
| (17408, 5120) `gate_up_proj` | 136 | 56% | 55% |

`gate_up` is correctly left unsplit — grid.x=136 already fills the GPU, and
forcing splits there *degrades* it (47.6% at `ESDMAX_FP8_SPLITK_WGS=512`).

## Tuning

`ESDMAX_FP8_SPLITK_WGS` (default 128) — target resident workgroups used to pick
the split count. 128 measured 21.2 tok/s end-to-end; 256 measured 20.3.

## Notes

- RDNA4 WMMA has FP8 forms only for fp8/bf8 x fp8/bf8 operands — there is no
  bf16 x fp8 mixed form. This does *not* mean decode must quantize activations:
  at M=1 the GEMV is ~2 FLOP/byte and entirely bandwidth-bound, so WMMA buys
  nothing. (llama.cpp reaches comparable roofline efficiency on gfx1100, which
  has no FP8 WMMA at all, using integer dot products.)
- `supports_block_scaled_gemm_fp8_prefill` requires `M % 64 == 0`; other prefill
  chunk sizes silently fall back to vLLM's Triton kernel.
- The bool-returning `supports_*` ops cannot be traced by Dynamo, and the GEMM
  ops have no `Meta`/fake impl, so vLLM must run with `-cc.mode=none`. Decode
  cudagraphs still work.

## Op surface

```python
torch.ops.r9700_fp8.gemm_fp8(A, B, M, N, K) -> C
torch.ops.r9700_fp8.block_scaled_gemm_fp8(A, B, As, Bs, C, ...) -> C          # M<=32
torch.ops.r9700_fp8.block_scaled_gemm_fp8_prefill(A, B, As, Bs, C, ...) -> C  # M>32, M%64==0
torch.ops.r9700_fp8.block_scaled_quant_gemm_fp8(A, B, Bs, C, ...) -> C        # fused, M<=32
```

`B` is `[N, K]` row-major (padded rows allowed). `Bs` is `[N/128, K/128]` fp32.
For the fused op, `A` is bf16/fp16 `[M, K]` and is quantized in-kernel.
