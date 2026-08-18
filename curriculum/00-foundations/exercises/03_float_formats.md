# Exercise 03 — Float Formats & Summation Lab

**Days:** 6–7 · **Est. time:** 6–7 h total · **Languages:** Python (Part A), C (Part B)

## Part A — Bit-exact format converters (Day 6)

Implement, from the bit level up (integers and shifts only — no `struct`-punning through float
ops except to unpack the source fp32), conversions **fp32 → {fp16, bf16, fp8-E4M3, fp8-E5M2}**
and back. Handle:

- round-to-nearest-even (ties-to-even) on mantissa truncation — the tie case is where most
  first attempts fail;
- overflow → ±Inf (fp16, bf16, E5M2) but **E4M3 has no Inf**: values above 448 saturate or
  become NaN depending on convention — match `ml_dtypes` (`float8_e4m3fn`: no inf, S.1111.111
  = NaN, max finite 448);
- subnormals in the target format (fp32 normal values can land in fp16/fp8 subnormal range —
  get the implicit-bit handling right);
- ±0, NaN propagation (any-NaN-in → NaN-out; don't try to preserve payloads).

**Verification (non-negotiable):**
- Decode: all 65,536 fp16 bit patterns and all 256 patterns of each fp8 format → fp32; compare
  bit-exactly with `ml_dtypes` / `numpy.float16`.
- Encode: for every target-format value v, check round-trip; additionally sweep 10⁶ random fp32
  values and compare your encode against `ml_dtypes` casting bit-exactly, including NaN class.
- Produce the format table programmatically (max, min normal, min subnormal, epsilon per
  format) and diff it against your hand-built Day 6 table.

**Acceptance:** 0 mismatches on the exhaustive sweeps; random fp32 sweep: 0 mismatches.

Optional stretch (recommended if ahead of schedule): port the fp32→bf16 converter to C as a
branch-free function (`(x_bits + 0x7FFF + ((x_bits >> 16) & 1)) >> 16` plus NaN guard) and
exhaustively test against the Python version — your first taste of the bit tricks inside
real conversion kernels.

## Part B — Summation error lab (Day 7)

In C (fp32 accumulators unless stated), implement:
1. `sum_naive` — left-to-right recursive summation.
2. `sum_pairwise` — recursive halving (switch to naive below n=64).
3. `sum_kahan` — compensated summation. Compile this file WITHOUT `-ffast-math` and add a
   comment explaining what `-ffast-math` would do to it (reassociation deletes the
   compensation); prove it by compiling once with `-O3 -ffast-math` and watching Kahan degrade
   to naive (godbolt or benchmark).

Reference: fp64 naive sum (good enough here; note why: fp64 eps ≪ n·fp32-eps for our n).

**Inputs (all three):**
- `uniform(0,1)` randoms, n = 10³, 10⁴, …, 10⁸;
- the constant 0.1f repeated n times (0.1 is inexact in binary — compounding bias, not noise);
- adversarial: 1.0f followed by 10⁸ copies of 1e-8f (naive fp32 returns ≈ 1.0 — every small
  addend is absorbed; compute the true answer ≈ 2.0).

**Deliverables:**
- Log-log plot: relative error vs n, three methods × three inputs (9 curves or 3 panels).
- Short write-up mapping observed slopes to Higham's bounds: naive ~O(n·u), pairwise
  ~O(log n · u), Kahan ~O(u).
- Dot-product experiment: n = 4096, fp16 inputs; accumulate in fp16 vs fp32; 1000 random
  trials; report max/mean relative error vs fp64 reference for both. One-paragraph conclusion
  connecting this to tensor-core fp32 accumulation and fp8 GEMM design.

**Acceptance:**
- [ ] Plot shows the three regimes clearly; Kahan beats naive by ≥ 10³ in relative error at
      n = 10⁸ on the constant-0.1 and adversarial inputs.
- [ ] Adversarial case: naive returns ~1.0, Kahan returns 2.0 ± 1e-6 (relative).
- [ ] fp16-accumulate error exceeds fp32-accumulate error by ≥ 10² at n = 4096 (typical; report
      your actual factor).
- [ ] The `-ffast-math` Kahan-destruction demonstration is documented.
