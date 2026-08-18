# Exercise 05 — Memory-Bound Kernel Suite

**Days:** 15–18. **Location:** `kernel-ladder/membound/`. **Yardstick:** `CEILING_GBPS` from Exercise 01's measured plateau (float4 grid-stride copy at ≥ 1 GB), NOT the spec sheet. Every kernel's row includes: minimum-bytes accounting, predicted time, measured time, GB/s, % of ceiling.

## A. Bandwidth suite (day 15)

Copy/scale/add/triad × {fp32, fp16x2, 128-bit vectors} × {1-elem-per-thread, grid-stride} × 1 MB→4 GB. Deliverables: the bandwidth-vs-size plot (L2 size annotated), `machine.json` ceiling, and a half-page "why not 100% of pin bandwidth" with ≥ 5 mechanisms (refresh, read/write turnaround, DRAM bank/row misses, ECC, command/address + granularity overheads).

## B. Fused elementwise chains (day 15)

`y = dropout(scale(residual + bias + gelu(x)))` in bf16: (a) one kernel per op, (b) fully fused, (c) fused + 8-elements-per-thread vectorized.
**Accept:** (c) ≥ 90% of ceiling; prediction from byte accounting within 5%; a 4 KB-input variant demonstrating overhead-bound behavior, with and without CUDA graphs, timed.

## C. Reductions & softmax (day 16)

- Reduction ladder on 256 MB fp32: atomic → smem tree → warp-shuffle two-stage → vectorized multi-element. **Accept:** final ≥ 95% of ceiling; per-variant error vs fp64 recorded (order matters — show it).
- Softmax over (R×C) bf16, C ∈ {128, 1K, 8K, 64K}: three-pass safe, two-pass, one-pass online (running (m, ℓ) with rescaling); dispatch warp-per-row / block-per-row / multi-CTA with online merge. **Accept:** ≥ 90% of ceiling at C ≥ 8K; the fp16-overflow test row (logits {0,12} in fp16 path) passes only in safe/online variants; online merge associativity property-tested.

## D. LayerNorm / RMSNorm forward + backward (day 17)

Forward: two-pass, one-pass Welford (warp-shuffle merge of (n, μ, M2)), warp-per-row and block-per-row, bf16 I/O fp32 compute. Backward: dx fused with its two row-dot-products; dgamma/dbeta as column reductions with smem-staged partials.
**Accept:** forward ≥ 90% of ceiling; backward ≥ 80% (byte accounting written first — it moves more); Welford-vs-two-pass-vs-E[x²]−E[x]² accuracy table on N(1000,1) data showing the cancellation catastrophe; grads match PyTorch autograd under the Exercise 06 policy.

## E. Embedding gather/scatter (day 18)

Table (50K×4096 bf16), 32K Zipfian indices. Forward: coalesce across hidden dim. **Accept:** ≥ 85% of ceiling.
Backward: (a) atomicAdd — demonstrate bitwise run-to-run nondeterminism across 5 runs; (b) sort + segmented reduce (CUB allowed here) — bitwise identical across 5 runs; measure the determinism tax and explain it via the hot-token histogram.

## F. Quantize / dequantize (day 18)

- Per-tensor fp16→int8 absmax (two-kernel and fused-with-prior-scale variants).
- 1×128-block fp16→fp8-E4M3 with per-block scales, + dequant (the DeepSeek-V3 activation scheme).
- Fused dequant→add→quant residual chain.
- Quantize-and-transpose in one kernel (smem tile + swizzle from Exercise 02's derivation).
**Accept:** each ≥ 85% of ceiling; error histograms (per-block max rel err; round-trip bound |dq(q(x))−x| ≤ scale/2) committed; E4M3 vs E5M2 choice justified in one paragraph.

## Global acceptance

One table for the whole suite; every row reproducible via `make bench-membound`; every kernel registered in Exercise 06's ktest with property tests where applicable.
