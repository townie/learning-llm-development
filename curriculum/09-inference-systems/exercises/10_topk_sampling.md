# Exercise 10 — Warp-Level Top-k Over a 128k Vocab (half day)

## Why this exercise exists
Every decode step ends the same way: one row of logits per sequence, `[B, V]` with V ≈ 128k, and the sampler needs the top-k of each row before it can do anything else (top-k/top-p filtering, or plain argmax at k=1). At B=1 that is a single 256 KB row — a pure bandwidth problem where kernel launch overhead and a sloppy reduction can cost you more than the read itself — and `torch.topk` is a general-purpose sort-ish kernel, not a decode-tuned one. The same selection primitive shows up in MoE top-k routing (day 14: k of E per token) and in speculative verification (day 8–9: top candidates for draft trees). This is the day 16 "fused sampling kernel" bullet, taken seriously as a kernel problem.

## Part A — Two implementations (CUDA or Triton, your call — justify it)
Target: `topk(logits [B, V], k) -> (values [B, k], indices [B, k])`, fp16/bf16 logits, V = 128k (use a real vocab: Llama-3's 128256 — handle the non-power-of-two tail), k ∈ {1, 50, 2048}, B ∈ 1…64.

1. **Per-warp heap (or register-resident selection):** each warp (or CTA) streams its stripe of the row, maintaining k running candidates — a min-heap in registers/shared memory, or for small k a sorted register list with warp-shuffle merges; cross-warp merge at the end. This is the "k is tiny, V is huge" design: one pass over the logits, O(k) state. Expect it to win at k ∈ {1, 50} and die at k = 2048 (state where and why the heap stops fitting / the merge stops being cheap).
2. **Radix-select / bucket approach:** histogram passes over the exponent/mantissa bits (or coarse value buckets) to find the k-th value's threshold, then a compaction pass collecting everything above it. Multi-pass but O(k)-independent: this is the design that scales to k = 2048 and is what production libraries do for large k.

Both must return indices, not just values, and handle ties at the k-th value *somehow deterministic* (see gate below).

## Part B — Correctness
Verify against `torch.topk(float32_upcast)` across the full matrix (k × B × two dtypes × adversarial inputs: all-equal rows, ±inf, denormal-heavy, and a real logits row captured from your 8B engine):
- **Values:** the returned k values must match `torch.topk`'s values exactly as a multiset (after the same upcast) — selection is exact, there is no tolerance on *which values* are in the top-k.
- **Ties/indices:** when the k-th value is tied, `torch.topk`'s choice of *indices* is not a contract you can match. Define your tolerance precisely: sorted values equal element-wise; indices must be a valid top-k set (every returned index's value ≥ the true k-th value; set difference vs torch only among indices whose value == the k-th value). Test that definition, don't hand-wave it.

## Part C — Benchmark
Module 05 hygiene (locked clocks, L2 flush between reps, ≥ 100 reps, CUDA-event timing, medians). Full matrix: {heap, radix, `torch.topk`} × k ∈ {1, 50, 2048} × B ∈ {1, 4, 16, 64}.
- Report µs and **achieved bandwidth** (bytes read ≈ B·V·2 for single-pass; count your real pass count for radix) vs your GPU's peak — at B=1 a good kernel should be within striking distance of the read-the-row bound; compute that bound first and put it on the plot.
- One `ncu` capture of the B=1, k=50 cell for your best kernel and for `torch.topk`: DRAM bytes, kernel count (torch may launch several), achieved occupancy. Attribute the gap.
- One paragraph mapping the results onto the three places this matters: sampling at large vocab (B small, k small), MoE routing (V = E = 64–256, k = 8 — does either design even apply at that shape, or is a warp-per-token sort better?), speculative verification (top-k per tree node).

## Acceptance
- [ ] Both implementations pass the Part B gate across the full matrix, including the tie-handling definition tested explicitly.
- [ ] **Beat or match `torch.topk` at B=1, k=50 on your GPU** — or document exactly why not with `ncu` evidence (which resource you're bound on, which bytes torch avoids that you don't), not prose.
- [ ] Bandwidth-vs-peak reported for every cell; the B=1 numbers sit against the read-the-row bound on one plot.
- [ ] Crossover analysis: which design wins at which (k, B), one paragraph on the mechanism, committed to `analysis/`.
