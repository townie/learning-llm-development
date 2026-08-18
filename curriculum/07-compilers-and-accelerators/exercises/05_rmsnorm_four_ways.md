# Exercise 07.5 — Fused RMSNorm four ways + programming-model comparison

**Days:** 9–14 (assembled day 14). **Deliverable dir:** `xplatform/rmsnorm4/`

## The four implementations

| Dir | Language | Origin | Validation | Performance evidence |
|---|---|---|---|---|
| `cuda/` | CUDA C++ | Module 05 | vs fp64 PyTorch reference | measured GB/s vs your Module 05 bandwidth ceiling |
| `triton/` | Triton | Module 06 | vs PyTorch | measured GB/s |
| `pallas_tpu/` | Pallas (Mosaic) | Day 10 | vs jnp reference (interpret + compiled) | measured on TPU if available, else roofline estimate labeled as estimate |
| `nki/` | NKI | Day 12 | `nki.simulate_kernel` vs numpy | measured on trn1 if rented, else roofline estimate labeled as estimate |

All four: forward with weight, bf16 (or fp16) I/O with fp32 accumulation, shapes [4096, d] for d ∈ {1024, 4096} minimum, plus one non-tile-aligned d (e.g. 5000) proving masking works. CUDA and Triton must also have backward (from Modules 05 and 06 respectively); Pallas-TPU backward is a stretch goal; NKI forward-only is acceptable.

## Hard numeric gates

- Triton and CUDA: ≥ 85–90% of your measured HBM bandwidth ceiling at d ≥ 4096 (Module 05 standard — re-verify, don't trust old numbers).
- Pallas GPU flavor (from day 9, kept in `pallas_tpu/../gpu/` or referenced): ≥ 90% of your Triton kernel's GB/s at d ≥ 4096.
- Every table row states hardware, dtype, and whether the number is measured or estimated.

## COMPARISON.md (the real deliverable)

1500–2500 words. Fixed axes, one section each:

1. Unit of parallelism the programmer reasons about (thread/warp/block ↔ tile program ↔ sequential-grid tile ↔ engine ops on tiles).
2. Memory spaces exposed and who stages data (explicit smem ↔ BlockSpec-managed VMEM ↔ SBUF/PSUM with explicit loads).
3. How the row reduction is expressed in each — include the actual code excerpt (≤10 lines) from each implementation.
4. Compiler-owned vs programmer-owned: scheduling, vectorization, pipelining, masking.
5. Portability and lock-in: what survives a platform switch, what dies.
6. Effort accounting from your logs: LoC, wall-clock hours to first-correct, count of bugs by category.
7. Failure modes you personally hit (be specific; "tiling constraint error on day 10, 90 min" beats generalities).

Close with: "Building a kernel library for an NVIDIA+TPU+Trainium fleet, I would..." — a defensible half-page position.

## Acceptance criteria

- [ ] All four validate from a fresh shell via a single `run_tests.sh` per dir.
- [ ] Numeric gates met (or documented miss with root-cause analysis — a understood miss beats an unexplained pass).
- [ ] COMPARISON.md covers all 7 axes with code excerpts; estimates labeled.
- [ ] Linked from the portfolio top-level README.
