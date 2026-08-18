# Exercise 07 — Optional Blackwell Day: NVFP4 GEMM + tcgen05 Microbenchmarks

**Status: OPTIONAL.** One rented B200 day, budget-gated. **Skip without guilt if budget-constrained — but read the docs below regardless**; the reading costs nothing and is the part an interviewer can probe. **Days:** slot it directly after days 13–14 (same rental sprint, while Hopper is fresh) or spend the module buffer day on it. **Location:** `kernel-ladder/blackwell/`. **Yardstick:** the B200 spec sheet — *dense* numbers only, never the "with sparsity" column; day 1's lie list applies with extra force to fp4 marketing.

## Budget

~8–12 B200-hours, roughly $40–80 at 2026 spot prices (B200 rents at a premium over H100; check current rates before committing). Same bill hygiene as days 13–14: image prepared **before** the clock starts — CUDA ≥ 12.8, CUTLASS ≥ 3.8 built for sm100a, Nsight Compute — and the instance shut down the moment the last table row is recorded.

## Why this exists

You just spent two days internalizing Hopper's model: warpgroup-issued WGMMA with register accumulators, TMA, mbarriers. Blackwell breaks that model in an instructive way — the 5th-gen tensor core (`tcgen05`) is issued by a *single thread*, reads operands from shared memory, and accumulates into **TMEM (tensor memory)**, a new dedicated on-SM storage level, with **CTA pairs** letting two CTAs in a cluster cooperate on one MMA. One day of contact now inoculates you against treating your Hopper mental model as permanent. This is not a ladder day: you start *from* CUTLASS's tuned examples rather than an empty file, because the goal is architectural literacy with measurements attached, not another climb.

## Part (a) — NVFP4 block-scaled GEMM via CUTLASS (~4 h)

1. Build and run a CUTLASS Blackwell narrow-precision GEMM example from the CUTLASS repo's `examples/` directory (the Blackwell/SM100 examples are numbered in the 70s; the block-scaled narrow-precision GEMM example is the one you want). Get the stock example passing its own verification first.
2. Modify it: NVFP4 (block-scaled fp4) inputs, fp32 accumulate, M=N=K ∈ {4096, 8192}, and your own operand initialization (unit-variance random, 3 seeds) instead of the example's.
3. **Correctness, done right:** quantize your bf16 operands to NVFP4 with block scales, **dequantize them back to bf16**, and run the reference GEMM (cuBLAS bf16, fp32 accumulate) on the *dequantized* operands — otherwise quantization error swamps everything and the comparison is meaningless. Against that reference the √K·u tolerance model from Exercise 06 governs, with u for fp32 accumulation. Separately record the quantization error itself (max/mean rel err of dequant(quant(x)) vs x per block) so the two error sources stay disentangled in your table — this is the same discipline as day 18's fp8 histograms.
4. Benchmark under day-1 harness rules (warmup, L2 flushed, rotated buffers; lock clocks if the provider image permits, otherwise record the measured clock and say so). Record achieved TFLOPS vs the B200 spec sheet's dense fp4 number — write down *which* spec number you used and where it came from.

## Part (b) — tcgen05 microbenchmark (~3 h)

Using the example's scaffolding (or a stripped copy of it), measure 5th-gen tensor core behavior at **2–3 tile shapes**:

- MMA throughput at e.g. a 64-row shape, a 128-row shape, and — if the scaffolding exposes it — a 2-CTA (CTA-pair / MMA_2SM) shape. Table: shape, TFLOPS, % of dense spec, one-sentence note each.
- One **TMEM observation backed by a measurement**, e.g.: the cost of draining accumulators TMEM→registers for the epilogue as a fraction of runtime at small vs large K, or whether the epilogue's TMEM loads overlap the next tile's MMAs. One is enough; measured, not asserted.

You are not writing raw `tcgen05` PTX from scratch today — read the instruction family (alloc/dealloc, cp, ld/st, mma) closely enough to explain what the CUTLASS code is doing on its behalf.

## Part (c) — the writeup (~1 h, required even if you skip the rental)

Half a page, `docs/hopper-to-blackwell.md`: what changed architecturally and what it means for kernel structure.

- `wgmma.mma_async` (warpgroup-issued, register accumulators) → `tcgen05.mma` (single-thread-issued, TMEM accumulators): what this frees the register file and the warps to do; how the consumer's job shifts from "issue MMAs" toward "drain TMEM through the epilogue".
- Tensor memory as a new level in the hierarchy: explicitly allocated, and the epilogue path becomes TMEM → registers → (smem) → global.
- CTA pairs: two CTAs in a cluster sharing one MMA — larger effective tiles without larger per-CTA smem.
- Larger NVLink domains (NVL72-class): note that the kernel-level impact is mostly a comms/parallelism story for later modules, and move on.
- Close with one honest paragraph: which parts of your Hopper mental model survived intact (TMA, mbarriers, producer/consumer pipelining, persistence) and which got replaced.

## Reading (do this even if you skip the rental)

- **PTX ISA Reference** — https://docs.nvidia.com/cuda/parallel-thread-execution/ — the `tcgen05` instruction family and the tensor-memory section.
- **NVIDIA/cutlass** — https://github.com/NVIDIA/cutlass — the Blackwell functionality notes in the docs and the SM100 examples under `examples/`; skim the block-scaled data-type support notes for how NVFP4 scales are laid out and fed to the MMA.
- **NVIDIA Blackwell architecture whitepaper / technical brief** — the tensor-core and memory-subsystem sections; skip marketing, as with the A100/H100 whitepapers on day 13.

## Acceptance criteria

- **If run:** NVFP4 GEMM verified at 4096³ and 8192³ against the dequantized-operand bf16 reference under a written tolerance (state the derivation); TFLOPS table vs dense fp4 spec at both shapes under harness rules, clock situation recorded; tcgen05 table at 2–3 tile shapes with one measured TMEM observation; `docs/hopper-to-blackwell.md` committed; rental shut down and hours + cost logged in the table header.
- **If skipped:** the reading done, and `docs/hopper-to-blackwell.md` still committed — written from the docs, explicitly labeled *"paper knowledge, unmeasured"*. Same honesty rule as everywhere in this module: unmeasured claims stay flagged until measured.
