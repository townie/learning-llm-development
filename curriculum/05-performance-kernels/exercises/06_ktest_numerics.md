# Exercise 06 — ktest: The Kernel Test Harness & Numerics Study

**Day:** 19 (retrofitted to everything; used forever after). **Location:** `kernel-ladder/ktest/`

## Spec

A small C++/CUDA (or C++ + pybind, your call) harness every module kernel registers with:

1. **References:** fp64 implementation per op class (CPU is fine; GPU fp64 for speed on big shapes). The reference is the *oracle*; cuBLAS/PyTorch are *cross-checks*, never oracles.
2. **Metrics:** max abs err, max rel err (denominator floored at ~1e-6·scale), and a **ULP-distance histogram**. Write the ULP differ yourself (monotonic integer reinterpretation trick, sign handling, ±0 equal, NaN/Inf policy explicit) and unit-test it on: adjacent floats, ±0, denormals, Inf vs FLT_MAX.
3. **Tolerance policy** (`docs/tolerance-policy.md`): derived, not folklore. GEMM: err ≤ c·√K·u·‖row‖‖col‖ with u of the *accumulate* dtype; reductions: n·u recursive vs log(n)·u tree — match the bound to the implementation; elementwise transcendentals: ULP budget per function; quantize: deterministic bound scale/2. State c and justify it from your empirical fits.
4. **Shape sweeps:** every kernel runs {nominal, 4095/4097-style non-multiples, single row/col, K=1, empty} × ≥ 3 seeds. Edge tiles are where module kernels actually break.
5. **Special values:** NaN/Inf/denormal injection with defined expected behavior (propagate, saturate, or documented error).
6. **Property tests:** softmax shift-invariance and Σ=1; RMSNorm scale-equivariance RMSNorm(αx)=RMSNorm(x); LayerNorm shift+scale behavior; GEMM linearity A(B1+B2)≈AB1+AB2 and (AB)ᵀ≈BᵀAᵀ consistency; online-softmax partial-merge associativity; quantize round-trip bound.
7. **CI:** `run_all_tests.sh` — one command, whole repo, green/red, < 10 min.

## The numerics study (portfolio figure)

Error-vs-K experiment for dot products / GEMM, K = 2^8..2^16, unit-variance random data:
- your fp32 SGEMM, cuBLAS SGEMM, your HGEMM (fp32 accum), and a deliberately bad fp16-accumulate variant;
- plot measured max error against the √K·u model line per accumulate dtype;
- the fp16-accumulate curve must visibly depart the model (and/or saturate/overflow) — annotate where and why;
- half-page interpretation: why bitwise match with cuBLAS is a non-goal (accumulation-order freedom, split-K, tensor-core intra-step ordering), what "correct" therefore means, and how this plot sets your tolerances.

## Acceptance criteria

- Every kernel from Exercises 02–05 registered and green, including adversarial shapes (or explicitly rejecting them with a checked error).
- ULP differ unit tests pass, including the nasty cases above.
- At least one *real* bug found by ktest in your own kernels, written up in the log (if genuinely none: inject three mutations — flipped bound, missing sync, wrong edge-tile guard — and show ktest catches all three).
- Tolerance policy doc committed; the day-19 error-vs-K figure in the README.
- You can defend, aloud, in 2 minutes: "how do you test a GEMM kernel?" — this is a literal interview question and this exercise is your answer.
