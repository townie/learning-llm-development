# Exercise 05 — CuTe Rewrite + ThunderKittens Port + the Abstraction Essay

**Days:** 15–16. **Prior art:** CUTLASS `media/docs/cute/` (01_layout, 02_layout_algebra, 0t_mma_atom, 0x_gemm_tutorial, swizzle doc), `examples/cute/tutorial/sgemm_*.cu`, Colfax layout-algebra article; ThunderKittens repo + arXiv:2410.20399 + "GPUs Go Brrr".

## Part A — CuTe HGEMM (day 15)
Rewrite your Module 05 Ampere HGEMM (mma.sync + ldmatrix + multistage cp.async) in CuTe:
- gmem tensors via `make_tensor(make_gmem_ptr(...), shape, stride)`; tiling via `local_tile`; `TiledCopy` with an LDGSTS (cp.async) atom; `TiledMMA` on `SM80_16x8x16_F32F16F16F32_TN`; smem layouts using the `Swizzle<B,M,S>` atom — recompute your Module 05 day-4 XOR swizzle in B/M/S form and verify with `cute::print_layout` before running anything.
- Multistage pipeline (3–4 stages) with commit/wait discipline mirroring your hand kernel.
- **Accept:** correct vs cuBLAS under Module 05 ktest tolerances; **within 5% of your hand-written HGEMM** at 4096^3 fp16; a SASS diff note explaining any structural divergence between the two binaries.

## Part B — ThunderKittens port (day 16)
Port ONE kernel to TK with the same test suite as its Triton twin:
- Default: RMSNorm fwd+bwd on Ampere (rt/st tiles, warp reductions, broadcasts).
- If your H100 rental is still live and Part A finished early: attention forward instead, against TK's own example (read theirs only after yours runs).
- **Accept:** passes the identical pytest suite; benchmark row vs the Triton version and PyTorch; a list of every TK primitive used and its CUDA/CuTe/Triton equivalent.

## Part C — The abstraction essay (`notes/abstraction-ladder.md`)
~2 pages, every claim cited to your own measurements across Modules 05–06:
1. For GEMM, RMSNorm, attention: LOC, days-to-correct, % of ceiling, for raw CUDA / CuTe / TK / Triton / torch.compile+FlexAttention (where applicable).
2. The four-column ownership table: who controls threads, shared memory, pipelining, inter-CTA scheduling at each layer.
3. What each layer refused to let you express (concrete incidents, not generalities).
4. A decision tree for "new kernel needed at work — which layer?" ending with the drop-to-CUTLASS criteria from README day 6.

**Accept:** you can deliver the essay verbally in 5 minutes; the table reproduces from memory.
