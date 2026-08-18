# Exercise 01 — Benchmark Harness + Memory Microbenchmarks (Days 1–3)

## Part A: the harness (`bench/harness.cuh`)

Everything in this module is measured through this file. Requirements:

- `float time_kernel(F&& launch, int warmup=5, int iters=20)` — CUDA-event timed, returns **median** ms. Assert `cudaGetLastError() == cudaSuccess` after every launch.
- Cross-check: for one kernel, event time vs `std::chrono` around a synced region must agree within 2%.
- `verify(const T* gpu, const T* ref, size_t n, double rtol)` — relative error with an fp64 CPU reference path; prints worst index/value on failure.
- Throughput helpers: `gbps(bytes, ms)`, `gflops(flops, ms)`.
- A `--csv` mode; every experiment appends rows (kernel, size, config, ms, GB/s, GFLOP/s).

**Acceptance:** memcpy D2D benchmark using the harness reports a stable number (stddev/median < 3% over 10 runs); this number is recorded as `SOL_MEM` in `ledger/machine.md`.

## Part B: membench

All curves **predicted on paper first** (transaction/sector model: 32-byte sectors, 128-byte cache lines), prediction sketch committed before the run.

1. **Stride sweep:** kernel reads `a[i*stride]` (grid-stride over a fixed element count), strides 1..64. Plot GB/s (useful bytes) and GB/s (touched sectors) vs stride, read and write separately.
2. **Misalignment sweep:** `a[i + offset]` for byte offsets 0..128 step 4.
3. **AoS vs SoA:** 4-field float struct; kernel touching 1 field of 4, both layouts.
4. **Pointer chase latency:** single-thread random-permutation chain walk; array sizes 1 MB (L2-resident) and 1 GB (HBM). Report latency in ns and cycles (use SM boost clock). Cross-check L2 size boundary by sweeping array size and finding the cliff.

**Acceptance:**
- Stride-curve predictions within 15% for strides 1–8 (model applies); written explanation of where/why the model breaks (cache effects, TLB).
- Measured L2 and HBM latencies recorded; Little's law bytes-in-flight recomputed with measured numbers in `notes/latency-hiding.md`.
- AoS field-access bandwidth ≈ 1/4 of SoA (±20%) — or your explanation of why not on your GPU.

## Profiling checklist
`ncu` on stride-2 and stride-32 kernels: confirm `sectors/request` matches your hand count. Screenshot into `ncu-reports/`.
