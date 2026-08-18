# Exercise 10 — Capstone: Kernel Dossier + Performance Report (Days 20–21)

## The dossier (`notes/dossier.md` + `bench/dossier.csv`)
One row per kernel family (fused elementwise, reduction, scan, histogram, transpose, softmax, SGEMM, HGEMM-TC), all measured on the frozen final versions:

| Column | Source |
|---|---|
| min bytes, FLOPs, AI | your algorithm-level derivation |
| predicted bound (mem/compute) & predicted ms | roofline + SOL_MEM / SOL_FP32 / SOL_TC |
| measured ms, prediction error % | harness |
| mem SOL %, compute SOL % | `ncu` Speed-of-Light |
| achieved occupancy, top stall reason | `ncu` Occupancy / Warp State |
| % of reference | memcpy / CUB / cuBLAS / torch, as applicable |

Plus: the unified roofline figure — your GPU's ceilings, every kernel as predicted (hollow) vs achieved (solid) markers, cuBLAS SGEMM/HGEMM as reference points.

**Acceptance:**
- All 8 families present with complete rows and saved `ncu --set full` reports.
- Mean |prediction error| **< 30%** (each ≥ 50% error carries a written diagnosis of the model bug).
- ≥ 7 of 8 module acceptance criteria met (exercises 02–08); the miss, if any, has a resource-level analysis (`ncu` evidence naming the limiter and the estimated cost of fixing it).
- Entire suite `compute-sanitizer` clean (memcheck + racecheck).

## The report (`notes/module04-report.md`, 6–10 pages)
1. **Machine model** — measured bandwidths/latencies, roofline ceilings, Little's-law budget; nothing quoted from spec sheets without a measurement beside it.
2. **Per-kernel analyses** — one paragraph each: what limits it, the ncu evidence, what you'd try next.
3. **The SGEMM ladder** — traffic-model table + narrative; the bar is siboehm's worklog.
4. **Generational commentary** — your day-17 H100 measurements vs primary-GPU results; which kernels you would restructure for Hopper (TMA/WGMMA) and Blackwell (tcgen05/TMEM), and specifically why.
5. **Open problems** — the honest list handed to Module 05.

Style constraint: every quantitative claim either measured by you or cited to a primary source. A staff engineer should be able to check your arithmetic from the text alone.

## The gauntlet (day 21, self-graded rubric)
Six whiteboard prompts (README day 21), 25 min each, graded /10 on: correctness of structure, index math, resource math, and the *why* narration. Total ≥ 45/60 to close the module; any prompt < 6/10 gets re-drilled 48h later (schedule it in your journal).
