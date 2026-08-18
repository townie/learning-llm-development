# Exercise 02 — The fp32 SGEMM Ladder

**Days:** 2–7. **Location:** `kernel-ladder/sgemm/`. **Yardstick:** cuBLAS SGEMM on your device, day-1 harness rules.

## The rungs

Implement each from the idea alone; read siboehm's version only *after* your measurement is in the table. C = αAB + βC, row-major, fp32, M=N=K=4096 as the primary shape.

You climbed part of this ladder in Module 04 (days 12–14, to ≥ 70% of cuBLAS) — the re-climb is deliberate spiral learning, and re-deriving every rung from memory with your Module 04 code closed is the retention test. The second climb should take a fraction of the time; if a rung fights you as hard as it did the first time, log that — it is telling you exactly which mechanism you never actually internalized.

| Rung | Idea | Must record in ncu |
|---|---|---|
| K1 | Naive, 1 thread per C element | sectors/request for global loads |
| K2 | Coalesced thread→element mapping | sectors/request drops 32→4ish |
| K3 | Shared-memory block tiling (32³) | barrier stall %, smem throughput |
| K4 | 1D thread tiling (TM=8) | FFMA/LDS ratio rising |
| K5 | Tile-size hand-tune of K4 | occupancy + limiter |
| K6 | 2D register tiling (TM×TN=8×8) | achieved occupancy (low is fine!), stall mix |
| K7 | 128-bit vectorized loads/stores, A transposed in smem | LDS.128/LDG.E.128 present in SASS |
| K7s | K7 + zero smem bank conflicts via (a) padding AND (b) derived XOR swizzle — two variants | `l1tex__data_bank_conflicts_*` == 0 |
| K8 | Warp tiling | LSU instruction count drop |
| K9a | Double buffering (2× smem) | long-scoreboard stall drop |
| K9b | cp.async multistage (3–5) + register double buffering | LDGSTS in SASS; issue-active near ceiling |
| K10 | Autotuned final (scripted sweep) | — |

## Side-quest (day 4): transpose ladder

4096² fp32 out-of-place transpose: naive → smem tile (measure the 32-way conflict) → +1 pad → XOR swizzle. Acceptance: final ≥ 90% of your copy-kernel bandwidth, conflicts exactly 0 for both pad and swizzle variants.

## The swizzle derivation (required artifact)

`docs/swizzle-derivation.md`: the bank model (32 banks × 4 B), the collision pattern of your smem→register reads, the XOR construction, and a bijection proof (per row, `c ↦ c ^ f(r)` is an involution/permutation). Include the general `Swizzle<B,M,S>` parameterization and the concrete parameters for (a) fp32 K7s and (b) the 16-byte-chunk case you'll reuse for ldmatrix in Exercise 03.

## Acceptance criteria

- K10 ≥ **90% of cuBLAS at 4096³**; ≥ 85% at 8192×8192×1024; report 1024×1024×8192 honestly (it will be worse — explain why in one paragraph; the fix is Exercise 03's split-K idea).
- Zero smem bank conflicts, zero register spills (`STL`/`LDL` absent from SASS) in K9b/K10.
- SASS inner loop of K10: > 85% FFMA by instruction count (paste the count into the README).
- Every rung has a table row: config, ms, TFLOPS, % cuBLAS, the ncu metric that explains the delta, one sentence of interpretation.
- Correctness: max abs error vs fp64 reference within the tolerance policy (interim: `c·√K·u·scale`; formalized in Exercise 06), on shapes {4096³, 4095×4097×509, 1×1×1}.
- A roofline plot with all rungs marked, marching from the memory-bound region to the compute ceiling.

## Verification drills (do without notes; log results)

- Derive global-memory traffic per FLOP for K1/K3/K6 as functions of tile parameters.
- Given (regs/thread, smem/block, block size) for your K10 config, compute blocks/SM and occupancy by hand; check against ncu.
- Little's law: bytes-in-flight needed to hide HBM latency on your GPU; show your K9b stage count satisfies it.
