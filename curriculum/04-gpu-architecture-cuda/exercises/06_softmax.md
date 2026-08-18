# Exercise 06 — Numerically Stable, Online, Fast Softmax (Day 11)

Row-wise softmax over (R × C) fp32; primary shapes (16384,1024), (4096,4096), (256,65536).

## Ladder
1. `softmax_3pass` — max pass, exp-sum pass, normalize pass (smem or global partials). Correctness baseline.
2. `softmax_online` — one fused max+sum pass carrying (m, d) with the Milakov–Gimelshein merge:
   `m' = max(m_a, m_b); d' = d_a·exp(m_a−m') + d_b·exp(m_b−m')`
   implemented as a **generalized block reduction** over the (m,d) pair (reuse day-6 shuffle machinery with the new operator), then a normalize pass. Two passes total over the row.
3. Dispatch by C: `warp-per-row` (C ≤ ~1024: row lives in registers, pure shuffle reduce, no smem, multiple rows per block) vs `block-per-row` (large C: grid-stride within row + block reduce).
4. `softmax_fused_epilogue` — fold a scale + additive mask into the load (attention-score shape); zero extra passes.
5. (Stretch) fp16 I/O with fp32 compute; vectorized `float4`/`half8` loads.

## Required paper work
- Prove the (m,d) merge is associative + commutative (case analysis on which max wins) — this is what legitimizes tree reduction and, later, FlashAttention tiling.
- Traffic model per variant (3-pass = 4·R·C·4B model it exactly incl. writes; online = 3·R·C·4B) → predicted ms per shape in the ledger.

## Acceptance
- Max rel error vs fp64 CPU ≤ 1e-6 across all shapes, including rows containing −inf mask values and rows with all-equal entries.
- No overflow/NaN for inputs in [−80000, 80000] (stability demonstrated by test).
- **≥ 85% of your own traffic-model bound** on (4096,4096); warp-per-row beats block-per-row on (16384,1024) — show the crossover.
- **Within 10% of (or faster than) `torch.nn.functional.softmax`** (same dtype/shape, warmed up, `torch.profiler`-timed) on all three primary shapes.
- Oral: derive the online recurrence cold; state why safe-softmax subtraction is exact (shift invariance) and what breaks in fp16 without it.
