# Exercise 08 — Tensor Cores from First Principles (Day 16)

Target instruction: `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (Ampere/Ada). If on Hopper, still do this exercise with `mma.sync` (wgmma is Module 05).

## Part A — the fragment microscope
Single-warp kernel, inline PTX, one MMA on matrices you constructed (e.g. A[i][j] = 100·i + j encoded in fp16-exact values):
1. Compute D = A·B + C, copy D out, verify against numpy exactly (choose values so fp16 products are exact).
2. Each thread also writes `(laneid → list of (matrix, row, col))` for its A, B, and D registers, derived from *your code's packing*, into a buffer; a Python script renders the ownership diagram.
**Acceptance:** your generated diagram matches the PTX ISA fragment-layout figure for m16n8k16 element-for-element. You can answer cold: which lane holds A[3][7]? which lanes produce D row 5?

## Part B — `ldmatrix`
Load the same fragments from shared memory with `ldmatrix.sync.aligned.m8n8.x4.shared.b16` instead of manual packing. Show (comment + microbenchmark) what it saves vs per-thread `LDS` gymnastics, and where bank conflicts arise if the smem tile isn't padded/swizzled.

## Part C — block-tiled HGEMM
fp16 inputs, fp32 accumulate, 4096³:
- Block tile (e.g. 128×128×32), warps own warp-tiles of multiple MMA tiles, smem staging with day-10 conflict handling; `__syncthreads()` pipeline of the simple (non-async) kind.
- **Acceptance: ≥ 25% of cuBLAS fp16 tensor-core GEMM at 4096³ (stretch 40%).** More is not expected without async pipelines — write down what `ncu` says the limiter is (it should be smem/LDS pressure and issue stalls feeding the MMAs, i.e. the problem TMA/WGMMA exist to solve).
- Correctness: rtol calibrated vs fp64; also run K∈{128, 1024, 4096} error study.

## Part D — the accumulation-precision experiment
Same GEMM three ways at K = 4096 on N(0,1) data and on all-positive data:
fp16-accumulate MMA variant vs fp32-accumulate vs fp64 CPU reference.
**Acceptance:** table of max/mean rel error; a paragraph deriving why error grows ~√K (random signs) vs ~K·eps/2-ish (same sign) and citing where fp8 recipes re-promote to fp32 every 128 MACs (DeepSeek-V3 §3.3, Module 03).

## Drills
- Redraw A/B/D fragment layouts from memory two days later (schedule it).
- Recite dense TC peaks: your GPU, A100 (312 bf16), H100 (~990 bf16 / ~1979 fp8), B200 (~4500 fp8 / ~9000 fp4) TFLOPs, and what "dense" excludes.
