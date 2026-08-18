# Exercise 07 — CUTLASS Template Read-Through (literacy test, not a GPU exercise)

**Day:** 12 · **Est. time:** 2 h · **Language:** reading C++

## Goal
Prove your C++ template literacy on the real thing. You are NOT learning GEMM, GPUs, or CUTLASS
architecture today — you are verifying that CUTLASS-grade template code parses in your head as
*syntax with known meaning*, leaving only the domain concepts unknown. That separation is the
point: when the CUDA modules arrive, you'll spend your attention on GPUs, not on C++.

## Task
1. Clone https://github.com/NVIDIA/cutlass (pin the current release tag in your notes).
2. Read `include/cutlass/gemm_coord.h` end to end. Then pick ONE more header — good choices:
   `include/cutlass/matrix_shape.h`, `include/cutlass/layout/matrix.h`, or any small header
   under `include/cutlass/gemm/threadblock/`. (If the tree has moved things, pick any header
   under `include/cutlass/` that defines a Shape- or Layout-like template — the exercise is
   unchanged. CuTe headers under `include/cute/` are a harder optional extra.)
3. Produce an annotated copy (comments inline) identifying, for EVERY template construct:
   - class vs function template; what each parameter is (type vs **non-type**);
   - why sizes are non-type template parameters and not runtime arguments (compile-time
     constants → unrolling, register allocation, `static_assert`able invariants);
   - every nested `using X = ...;` alias and what downstream code gets from it (the
     "traits/type-function" idiom);
   - every `static constexpr` member and `constexpr` function — what's computed at compile
     time;
   - any partial/full specialization — what case it carves out;
   - `CUTLASS_HOST_DEVICE` and similar macros — what they expand to and why they exist
     (host/device dual compilation; fine to note as "CUDA thing, later").
4. Write a ≤ 1-page summary: "the three template idioms CUTLASS uses everywhere"
   (compile-time shapes as non-type params; nested type aliases as a traits system;
   constexpr computation + static_assert as compile-time checking).

## Acceptance criteria
- [ ] Annotated header(s) committed.
- [ ] Oral test (drill block): open your annotated header, cover the annotations, and explain
      each construct aloud, fluently. Any construct you can't explain syntactically → 30 min
      targeted patching via cppreference/learncpp, then retest.
- [ ] Honest list of what remains opaque — it should contain ONLY domain concepts
      (threadblocks, warps, layouts' GPU meaning, pipelines), zero C++ mechanisms.
