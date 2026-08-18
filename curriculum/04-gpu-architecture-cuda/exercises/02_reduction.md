# Exercise 02 — Reduction Ladder (Days 5–6)

Sum of N = 2²⁸ fp32 values (also test int32, and fp32 with adversarial magnitudes).

## Ladder (keep every version in the repo, benchmarked)

1. `reduce1_interleaved_mod` — smem tree, `if (tid % (2*s) == 0)` (divergent).
2. `reduce2_interleaved` — strided index, non-divergent (bank conflicts remain).
3. `reduce3_sequential` — `for (s = blockDim.x/2; s > 0; s >>= 1)` sequential addressing.
4. `reduce4_first_add` — halve blocks; add during load.
5. `reduce5_shuffle` — block reduce = per-warp `__shfl_down_sync(0xffffffff, v, s)` tree + smem for warp partials + first-warp finish. No `volatile` tricks; explain in a comment why they are illegal post-Volta.
6. `reduce6_gridstride_vec` — grid-stride per-thread accumulation with `float4` loads, then #5's block reduce. Grid size ≈ 4–32 × SM count, tuned.

Two finishes, both implemented:
- **Two-pass:** kernel writes per-block partials; second launch reduces them.
- **Atomic:** each block `atomicAdd`s the final scalar.

## Required experiments

- Per-rung `ncu`: record mem SOL %, top stall reason. The story should move `barrier`/`short_scoreboard` → `long_scoreboard` at high SOL.
- **Determinism:** 100 runs each finish; two-pass must be bitwise identical (fixed config); atomic version must show ≥ 2 distinct bit patterns (if it doesn't, increase block count and magnitude spread). Half-page write-up connecting to gradient-allreduce determinism.
- Accuracy: compare fp32 GPU tree sum vs fp32 CPU sequential vs fp64 reference on values ~U(0,1) at N=2²⁸; explain why the tree is usually *more* accurate.

## Acceptance
- reduce6 + two-pass: **≥ 90% of measured memcpy bandwidth** at N=2²⁸ and **within 5% of `cub::DeviceReduce::Sum`**.
- Correct for N ∈ {1, 31, 33, 1000, 10⁶+7, 2²⁸} (grid-stride tail handling).
- Ledger prediction (4·N bytes / SOL_MEM) within 15% of measured for reduce6.
- Whiteboard test: write reduce5+two-pass from memory in ≤ 15 min, compiles with ≤ 3 fixes.
