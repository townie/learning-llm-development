# Exercise 07.2 — Annotated HLO for a small JAX transformer

**Day:** 5. **Deliverable dir:** `xplatform/jaxland/hlo/`

## Task

1. Take your pure-JAX GPT reduced to 2 layers, d_model 256, seq 128, batch 8. Target function: `loss_fn(params, batch)` (forward + cross-entropy), jitted.
2. Dump three artifacts: (a) the jaxpr (`jax.make_jaxpr`); (b) unoptimized StableHLO (`jit(loss_fn).lower(...).as_text()`); (c) the optimized HLO module (`.compile().as_text()` and/or `XLA_FLAGS=--xla_dump_to=...`, after-optimizations file).
3. Write `HLO_ANNOTATED.md`: for **every** `fusion` op in the optimized module — its fusion kind (loop/input/output), the source-level ops it contains (name them in transformer terms: "QK^T-scale-mask-softmax numerator chain", "residual add + RMSNorm mean-of-squares", ...), input/output shapes, and hand-computed bytes read+written.
4. Mark every GEMM: `dot` vs `custom-call` (cuBLAS/cuDNN on GPU backend); record which and why it matters.
5. Validate: for 3 fusions, compare your hand byte counts against `compiled.cost_analysis()` — within 10%.
6. Perturbation experiments (before/after dumps committed for each):
   - insert a copy-forcing `reshape`/transpose in the residual stream — document the fusion split;
   - replace naive RMSNorm with your `custom_vjp` — document how the HLO changes;
   - change seq len at call time — measure and report the per-shape recompile cost (wall-clock of first call vs cached).

## Acceptance criteria

- [ ] Every fusion in the optimized module annotated; none skipped.
- [ ] 3 byte counts within 10% of `cost_analysis()`.
- [ ] All three perturbation experiments documented with dumps.
- [ ] A closing table: "fused by XLA but not by Inductor (day 2)" — at least 2 entries — and one thing XLA refused to fuse, with your hypothesis why.
