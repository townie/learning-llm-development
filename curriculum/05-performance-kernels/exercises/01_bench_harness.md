# Exercise 01 — The Benchmark Harness That Cannot Be Fooled

**Days:** 1 (maintained all module). **Location in your repo:** `kernel-ladder/bench/`

## Spec

A C++/CUDA library + CLI used by every subsequent exercise. Required features:

1. **Clock discipline.** On startup: query current SM/mem clocks via NVML; if not locked (`nvidia-smi -lgc`), print the exact command and exit non-zero unless `--allow-unlocked` is passed, in which case every output row is stamped `UNLOCKED` and includes min/max observed SM clock during the run.
2. **Warmup + repetition.** Configurable warmup iterations (default 10) and timed iterations (default 50). Timing via `cudaEventRecord` pairs around each iteration, plus one `std::chrono` measurement around the whole synchronized batch as a cross-check; if the two disagree by > 3%, warn (something is async that shouldn't be, or the GPU is clock-throttling).
3. **L2 flush.** Between timed iterations, `cudaMemsetAsync` over a buffer sized ≥ 4× `cudaDeviceProp::l2CacheSize`. Flag `--no-flush` to demonstrate the difference.
4. **Buffer rotation.** ≥ 3 independently allocated input/output buffer sets cycled per iteration (defeats L2 residency *and* catches kernels that scribble on their inputs).
5. **Statistics.** Report median, p10, p90, IQR/median. Refuse to print a headline number when IQR/median > 2% (print the distribution instead and tell the user to fix their environment).
6. **Provenance.** Every CSV row: device name, driver + CUDA versions, SM clock (locked value or observed range), git SHA of the kernel repo, dtype(s), accumulate type, shape, and the flags used.
7. **FLOP/byte accounting.** The caller declares work (e.g. `2*M*N*K` FLOPs, or bytes moved for memory-bound kernels); the harness converts time → TFLOPS / GB/s. It never invents work numbers.

## Calibration tasks (required output, committed as plots + CSV)

- cuBLAS SGEMM + HGEMM (fp32 accumulate) TFLOPS vs size for M=N=K ∈ {512..16384}; annotate wave-quantization steps.
- Bandwidth ceiling: float4 copy + triad vs size 1 MB→4 GB; record the plateau as `CEILING_GBPS` in a checked-in `machine.json` consumed by later exercises.
- Three staged lies, each quantified in a table: (a) no warmup vs warmup; (b) 512² GEMM with and without L2 flush + rotation; (c) locked vs unlocked clocks on a pre-heated GPU (run a 5-minute burn first).

## Acceptance criteria

- Run-to-run median drift < 1% across 5 separate sessions (fresh process each) for cuBLAS 4096³ SGEMM, locked clocks.
- The three lies reproduce with the magnitudes you documented (each ≥ 5% distortion, typically far more for (b)).
- `--csv` output feeds `tools/make_table.py` which renders the README ladder tables — no hand-typed numbers anywhere in the portfolio.
- Cross-check discrepancy warning demonstrably fires when you pass it a kernel that skips a `cudaDeviceSynchronize` dependency.

## Anti-goals

Do not build a framework. No plugin registries, no YAML. A header, a `main`, and discipline. Read NVBench's L2-flush and timing code once to sanity-check your design, then close the tab.
