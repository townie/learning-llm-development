# Exercise 07 — SGEMM Ladder, Part 1 (Days 12–14, +cp.async Day 17)

C = αAB + βC, fp32, row-major; primary benchmark 4096×4096×4096; report also 512³, 2048³, 8192³.
Reference: `cublasSgemm` (warmed up, same handle reused). Follow siboehm's worklog structure but derive every traffic model yourself first.

## Rig requirements
- Correctness: rtol calibrated against fp64 CPU on 256³ (accumulation-order differences are legitimate; `==` and uncalibrated 1e-3 are both wrong).
- GFLOP/s = 2·M·N·K / t; CSV output; `% of cuBLAS` column.

## Ladder + acceptance per rung (Ampere-class GPU)
| # | Kernel | Must show |
|---|--------|-----------|
| 1 | Naive (thread = C[i][j], loop K) | ledger prediction of its AI (~0.25 w/o cache) + `ncu` sectors/request evidence |
| 2 | Coalesced mapping (warp reads contiguous B/C) | **≥ 5× kernel 1** |
| 3 | Smem tiling 32×32×32, two `__syncthreads()` | **≥ 12% cuBLAS**; traffic-reduction factor 2·BM·BN/(BM+BN) derived and measured via `ncu` DRAM bytes (±20%) |
| 4 | 1D thread tile (TM=8), BM=BN=64, BK=8 | **≥ 35% cuBLAS** |
| 5 | 2D register tile TM×TN=8×8, BM=BN=128, BK=8 | **≥ 55% cuBLAS**; smem loads/FMA = 0.25 shown from SASS (LDS count per 64 FFMA) |
| 6 | Vectorized: `float4` GMEM, A-tile transposed in smem, `LDS.128` | **≥ 70% cuBLAS at 4096³** (stretch 80%); zero spills in `ptxas -v` |
| 7 | (Day 17) 2-stage `cp.async` double buffer | measurable gain over #6; `LDGSTS` present in SASS |
| 8 | (Optional) autotune sweep over (BM,BN,BK,TM,TN) ~20 configs | table + chosen config justified by occupancy math |

## Required analysis (goes in the report)
- Traffic table: per rung — DRAM bytes (per K-iteration and total), smem bytes, registers/thread, occupancy, predicted vs measured GFLOP/s.
- Size-sweep curve with tile/wave-quantization explanation for the dips (NVIDIA Matrix Multiplication Background guide's vocabulary).
- `ncu` roofline screenshots showing the AI march from rung 1 → 6.
- One page: "the remaining 30%": name the mechanisms (tensor cores idle — this is SGEMM; async pipelining depth; warp specialization; epilogue) and which module collects each.

## Interview drill
Whiteboard rung-5 loop structure (index math exact, boilerplate elided) in ≤ 25 minutes, twice during days 20–21.
