# Exercise 07.4 — NKI kernels in the Neuron simulator

**Days:** 11–12. **Deliverable dir:** `xplatform/nki/`

No Trainium hardware required: everything validates through `nki.simulate_kernel` on CPU. Hardware profiling (trn1.2xlarge, ~$1.3/hr) is an optional bonus clearly separated below.

## Kernels (in order)

1. `memcpy_kernel.py` — [M, N] HBM→SBUF→HBM copy, 2D tile grid, edge masking for M, N not multiples of the 128-partition tile.
2. `exp_kernel.py` — pointwise exp (Scalar engine).
3. `row_sum_kernel.py` — [M, N] → [M] reduction along the free dimension (Vector engine).
4. `rmsnorm_kernel.py` — forward RMSNorm with weight: partition dim = rows (128/tile), free-dim chunking for large d with sum-of-squares accumulated in SBUF; fp32 accumulation with bf16 I/O supported.
5. `matmul_kernel.py` — tiled matmul on the Tensor engine: K-loop in 128-chunks accumulating in PSUM; M, N tiled; fp32 exact vs numpy at 512³; correct at ragged shapes (e.g. 300×500×700).

## Requirements

- Every kernel: `nki.simulate_kernel` test vs numpy at ≥3 shapes including non-multiples of 128; tolerances stated and justified per dtype.
- Every kernel: header comment block mapping the work to engines (Tensor/Vector/Scalar/GPSIMD), stating SBUF residency per tile and DMA round-trips.
- `ANALYSIS.md`: for RMSNorm and matmul, a roofline-position argument — bytes moved, ops per engine, predicted bottleneck (DMA vs Vector vs Tensor engine) — cross-checked against the NKI performance guide's recommendations. Read `aws-neuron/nki-samples`' matmul afterward and list ≥3 optimizations it has that yours lacks.

## Acceptance criteria

- [ ] All 5 kernels pass simulation including ragged shapes.
- [ ] PSUM K-accumulation used in matmul (not SBUF re-loads per K-chunk).
- [ ] Engine-mapping comments and ANALYSIS.md complete; estimated numbers explicitly labeled as estimates.
- [ ] Bonus (hardware): `neuron-profile` capture; report Tensor-engine utilization for matmul and GB/s vs HBM peak for RMSNorm.
