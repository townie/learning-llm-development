# Exercise 03 — Prefix Sum: from Hillis-Steele to Decoupled Look-back (Days 7–8)

Inclusive scan over fp32 and int32, N up to 2³⁰.

## Stage 1: single block
- `scan_hs` — Hillis-Steele, double-buffered smem (ping-pong indices; the classic bug is same-buffer read/write — racecheck will catch it, but find it by reasoning first).
- `scan_blelloch` — upsweep/downsweep with `CONFLICT_FREE_OFFSET`-style padding (GPU Gems 3 ch 39). Convert exclusive→inclusive correctly.
- Correctness: 1000 random sizes in [1, 2·blockDim], plus sizes 1, 2, 31, 32, 33, 1000, 1024; all-ones input (easy to eyeball); random input vs `np.cumsum` (rtol calibrated vs fp64).

## Stage 2: hierarchical (scan-then-propagate)
Three kernels: block scans + block-sums array → recursive scan of sums → uniform add. Correct at N = 10⁸/10⁹. Ledger: ~3 passes of traffic → predict time; measure.

## Stage 3: decoupled look-back (Merrill & Garland NVR-2016-002)
- Dynamic block ordering via `atomicAdd` ticket (why: launch order ≠ scheduling order; forward progress requires predecessors to be scheduled or done).
- Per-partition descriptor `{flag, aggregate, inclusive_prefix}`; publish aggregate with release semantics (`__threadfence()` before flag store, or `cuda::atomic_ref` release/acquire).
- Look-back loop: walk predecessors, sum aggregates, stop at first PREFIX_AVAILABLE; spin on INVALID.
- Document (half page): why this cannot deadlock given ticket ordering + resident-predecessor reasoning, and what guarantee you are actually leaning on.

## Acceptance
- Look-back scan: exact match with CUB output (int32) and calibrated-rtol match (fp32) over 1000 random sizes up to 2³⁰; `compute-sanitizer --tool racecheck` clean.
- **Throughput ≥ 70% of `cub::DeviceScan::InclusiveSum` at N = 10⁸** and ≥ 1.3× your Stage-2 version.
- `ncu`: total DRAM traffic within 15% of the 2·N·4-byte ideal (read once, write once) at large N.
- Oral: explain the three-state flag protocol and the fence placement in ≤ 3 minutes without notes.
