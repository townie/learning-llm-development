# Exercise 03 — Ampere Tensor-Core HGEMM: mma.sync + ldmatrix

**Days:** 8–10. **Location:** `kernel-ladder/hgemm/`. **Yardstick:** `cublasGemmEx`, fp16 (or bf16) inputs, **fp32 accumulate**, on your device. Never compare against fp16-accumulate numbers.

## Stage 0 — micro-kernels (day 8, required before the full kernel)

1. **Fragment literacy:** single-warp kernel computing one `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, fragments packed by hand from smem with plain loads. Validate element-exact against a CPU fp32 reference. Deliverable: your hand-drawn A/B/C thread↔element ownership diagrams (photograph into the repo).
2. **ldmatrix literacy:** same kernel with `ldmatrix.sync.aligned.x4` (and `.trans` for B if row-major). Bit-identical output to (1).

## Stage 1 — the ladder

| Version | Idea | Gate |
|---|---|---|
| v1 | Block 128×128, warp tiles, naive row-major smem, ldmatrix + mma, fp32 accum, strided epilogue | correct; record baseline conflicts |
| v2 | XOR-swizzled smem (16-byte-chunk granularity), cp.async stores land pre-swizzled | shared ld/st bank conflicts == 0 exactly |
| v3 | cp.async 3–4-stage pipeline + register double buffering of fragments | ≥ 80% cuBLAS at 4096³ |
| v4 | Real epilogue: fragments → smem staging → 128-bit coalesced stores; α/β; fused bias+GELU variant | epilogue ≤ 5% of runtime at K=4096 |
| v5 | Split-K (atomic/semaphore or two-kernel reduce) | ≥ 1.5× vs v4 at 512×512×32768 |

## Acceptance criteria

- v4/v5 ≥ **85% of cuBLAS at 4096³** (stretch 90%); report the full grid {4096³; 8192×8192×1024; 512×512×32768; 4095×4096×4096} — the last shows your edge-tile handling and alignment falloff.
- Raw PTX `mma.sync` + `ldmatrix` only — wmma is forbidden in this exercise (you may write a wmma version for comparison, clearly labeled).
- Zero bank conflicts via swizzle (padding-based version optional, for the smem-capacity comparison table).
- Correctness under the Exercise 06 tolerance policy vs fp64 reference, including the fused-GELU epilogue (looser tolerance for tanh-approx GELU — justify it).
- README section: pipeline diagram (cp.async stages → ldmatrix → mma → epilogue), the swizzle math for the 16-byte case, and the table.
- Diff notes vs `Bruce-Lee-LY/cuda_hgemm`: ≥ 5 concrete design differences observed, each with your judgment of which choice is better and why.

## Drills

- Redraw m16n8k16 fragment maps from memory 3 days running.
- Wave-quantization arithmetic for your SM count and tile shape at M=N ∈ {4096, 4224}.
- Explain why ldmatrix exists (address-per-thread redistribution) and what breaks if smem rows aren't 128-bit aligned.
