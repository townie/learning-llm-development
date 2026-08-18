# Exercise 06 — Mini-Capstone: A Real Kernel in a Real Repo

**Days:** 17–19 (+ ongoing review follow-up). **Targets:** linkedin/Liger-Kernel, vllm-project/vllm, or sgl-project/sglang.

The deliverable is your first genuine contribution to the field: a profiled, measured, reproducible improvement to a kernel that real users run — landed as a PR, or written up as a rigorous negative result. An unmeasured improvement is a failure; a well-evidenced negative result is a pass.

## Target selection rules (day 17 morning)
- The kernel must be HOT: shown by an nsys timeline to be a meaningful share of step/request time in a workload you can run end-to-end on your hardware. Record its share-of-time number first; it leads every later claim.
- Written in a language you now speak (Triton preferred; CUDA acceptable).
- Scoped to <= 3 days, with a written kill criterion.
- Study the house style first: CONTRIBUTING.md + one recently merged kernel PR (their benchmark format, test conventions, review norms).

Good hunting grounds: Liger's labeled issues (missing fusions, bwd performance, new model ops); vLLM/SGLang Triton quantization, MoE-adjacent, and decode/extend attention kernels at real serving shapes.

## Required artifacts
1. `capstone/PLAN.md` (day 17): workload definition + exact repro script; baseline end-to-end metric; nsys share-of-step-time; ncu profiles at the 3 hottest REAL shapes (from a trace, not round numbers); roofline position and ceiling; ranked hypothesis list with expected value × cost; the one hypothesis attacked first; kill criterion.
2. Lab notebook (day 18): every experiment — config, result, kept/reverted.
3. Measurement battery (day 19): locked clocks; L2-flushed microbenchmarks at >= 8 real shapes, median + IQR; end-to-end runs >= 5x with variance; before/after ncu metric pairs that mechanistically explain the delta; regression check at unoptimized shapes, reported even when unfavorable.
4. The PR (or negative-result write-up as a repo discussion/issue): problem + baseline evidence, the change and its mechanism, tables, regression disclosure, tests added, repro instructions a skeptical reviewer can run on a clean checkout.

## Acceptance
- **Positive path:** reproducible **>= 5% kernel-time improvement** at the stated real shapes; end-to-end delta reported honestly with share-of-time context; repo test suite green plus your added edge-case tests; PR opened upstream in house style.
- **Negative path:** "X should help because Y; it does not because Z" with profiler evidence proving Z, published where the maintainers can see it.
- Either way: a 3-minute verbal version rehearsed (context → hypothesis → evidence → result → next), and a "what I'd attack next in this repo" note.

## Anti-patterns (automatic fail)
- Optimizing a kernel that is < 1% of step time.
- Benchmarks at shapes the workload never produces.
- A speedup claim without the ncu before/after pair that explains it.
- Ignoring or hiding regressions at other shapes.
- Ghosting the review thread after opening the PR.
