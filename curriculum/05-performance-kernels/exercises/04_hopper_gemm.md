# Exercise 04 — Hopper GEMM: TMA + WGMMA + Warp Specialization + Persistence

**Days:** 13–14 (H100 rental). **Location:** `kernel-ladder/hopper/`. **Yardstick:** cuBLAS bf16 (fp32 accumulate) on the same H100, locked clocks.

## Micro-kernels first (day 13 morning — do not skip)

1. **TMA loader:** host builds a `CUtensorMap` (`cuTensorMapEncodeTiled`) for 128×64 bf16 tiles; kernel: one elected thread issues `cp.async.bulk.tensor.2d`, mbarrier with `expect_tx` for the byte count, consumers `mbarrier.try_wait` on the phase. Verify bytes for interior AND edge tiles (OOB fill behavior).
2. **WGMMA unit:** one warpgroup, `wgmma.mma_async.sync.aligned.m64n128k16`, A/B via smem matrix descriptors (get the swizzle-mode field right — this is where everyone loses an afternoon), `wgmma.fence` / `commit_group` / `wait_group` discipline, fp32 accumulators. Element-exact vs reference.

## The ladder

| Version | Idea | Gate |
|---|---|---|
| v1 | Single warpgroup, TMA loads, WGMMA K-loop, simple epilogue | correct; honest ugly baseline row |
| v2 | Warp specialization: 1 producer WG (TMA, 3–4 mbarrier-fenced smem stages) + 2 consumer WGs (WGMMA over block-tile halves); `setmaxnreg.dec/.inc` to rebalance registers | consumers never stall on producer at steady state (ncu) |
| v3 | Persistent kernel: grid = #SMs, global atomic ticket tile scheduler; TMA store for the epilogue | no inter-tile wave drain; feeds the ≥ 80% stretch tier below |

## ThunderKittens counterpoint (day 14 afternoon)

Rebuild the same GEMM with TK's tile types, load/store ops, and mma calls. Budget ≤ 200 lines. Then write `docs/tk-vs-raw.md` (one page): perf ratio, LOC ratio, what TK abstracted correctly, the first real requirement that would force you out of the abstraction (pick from: exotic epilogue fusion, non-power-of-two tiles, fp8 block scaling, cluster/DSMEM tricks).

## Acceptance criteria (staged — two rented days from zero Hopper experience does not owe anyone 85%)

- **(a) Mandatory:** both micro-kernels plus v1 — a *correct* TMA + WGMMA skeleton, element-validated, with its honest baseline row in the table.
- **(b) Pass gate:** ≥ **60% of cuBLAS bf16 at 4096³** on H100; also report 8192³ and 8192×8192×512. Clearing (a)+(b) closes this exercise.
- **(c) Stretch:** v2 + v3 (warp specialization + persistent scheduling) reaching ≥ **80%** at 4096³.
- **(d) Deferred stretch:** ≥ **85%** (then 90%) — explicitly a *return to this after Module 06* item. Put the date in your gap list; do not burn the rental chasing the last 5% before you've built the fusion/attention instincts that usually explain it.
- **Honest fallback (same clause as Module 04):** in place of (c)/(d), a documented-gap analysis is acceptable — ncu evidence pinning down where the remaining % lives (per-warpgroup issue-active, stall class, stage-occupancy of the TMA pipeline, epilogue fraction), one paragraph per gap, committed alongside the table. A measured 62% with a correct map of the missing 38% is a stronger portfolio artifact than an unexplained 85%.
- TK version ≥ 80% of cuBLAS in ≤ 200 lines (the gap-analysis rule applies here too).
- All global→smem traffic via TMA in v2+ (no `cp.async` fallbacks in the mainloop).
- ncu evidence in the README: producer/consumer overlap visible (issue-active per warpgroup), stage-count sweep table (2/3/4 stages), persistent vs non-persistent delta isolated as its own row.
- A dataflow diagram (TMA → stages → WGMMA → accum → epilogue, with mbarrier arrows and phases) that you can redraw from memory — test yourself day 21.
- Blackwell literacy note (reading-only): half a page on what changes with tcgen05 (tensor memory, CTA-pair MMA) — no implementation required here; Exercise 07 is the optional hands-on version.

## Budget & fallback

15–25 H100-hours covers tiers (a)+(b) at 2026 spot prices. If you choose to chase (c)/(d) on hardware rather than via the documented-gap fallback, 2–3 additional H100 days pulled from the module buffer day and the consolidation block are a sanctioned spend — make that call at the end of day 14 with your table and ncu captures in front of you, not mid-debug. If rental is truly impossible: the micro-kernels and v1–v3 must still be *written* and code-reviewed against CUTLASS's sm90 collectives + the Colfax tutorials, with a documented plan to execute them when hardware is available — but treat this as a debt, not a completion. The module's Hopper claims stay out of your portfolio until measured.
