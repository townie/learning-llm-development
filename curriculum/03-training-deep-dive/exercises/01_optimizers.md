# Exercise 01 — Optimizer suite from scratch

**Days:** 1–3. **Deliverable:** `optim/` package + `experiments/optimizers/` results.

## Spec

Implement, behind a single interface compatible with `torch.optim.Optimizer` (param groups, `step()`, `zero_grad()`, state dict save/load):

1. `SGD` (plain)
2. `SGDMomentum` (classic heavy-ball AND Nesterov, flag-selected)
3. `Adam` (with bias correction implemented explicitly — no `1 - beta**t` hidden in a library call you didn't write)
4. `AdamW` (decoupled decay, matching PyTorch's order of operations exactly; document that order in a comment)
5. `Lion`
6. `Muon`: momentum buffer → Newton–Schulz orthogonalization (5 iterations, quintic, coefficients (3.4445, −4.7750, 2.0315), bf16, pre-normalized by Frobenius norm) → `sqrt(max(1, n/m))` shape scaling. Constructor takes two param groups: `muon_params` (2-D hidden matrices only) and `adamw_params` (embeddings, head, norms, biases) handled by your AdamW.

No `torch.optim` internals may be imported. `foreach`/fused tricks optional at the end (time them if you do).

## Tests (all must pass)

- **T1 parity:** on `tiny` (fixed seed, fixed data order), your SGD-momentum and AdamW match `torch.optim.SGD`/`torch.optim.AdamW` parameter-for-parameter, max relative error ≤ 1e-6, after 200 steps.
- **T2 state dict:** save at step 100, reload into a fresh optimizer, continue to step 200 → bitwise-identical params vs uninterrupted run.
- **T3 NS sanity:** for random Gaussian matrices of shapes (768,768), (768,3072), (3072,768), all singular values of the NS output lie in [0.7, 1.3].
- **T4 Muon parity:** on identical inputs (weights, grads, momentum state), your Muon update matches the modded-nanogpt reference implementation to bf16 tolerance.

## Experiments (each = plot + 5-line conclusion in the results README)

- **E1 conditioning:** 2-D trajectory plots on an ill-conditioned quadratic: SGD vs momentum vs Adam.
- **E2 bias correction ablation** on `tiny`: with/without, first 500 steps.
- **E3 AdamW vs Adam+L2** on `small`, matched settings: final loss + per-layer weight-norm plot.
- **E4 decay partition:** decay-everything vs decay-2D-matrices-only on `small`.
- **E5 the shootout:** `small`, fixed 1-hour token budget, per-method LR sweep (≥ 6 log-spaced points), 2 seeds at each winner: AdamW vs Lion vs Muon(+AdamW). Report steps-to-fixed-loss and wall-clock-to-fixed-loss separately. **Accept:** Muon reaches AdamW's final loss in ≤ 0.8× steps, and NS overhead measured < 5% of step time (CUDA events).

## Ban list

Copying the reference Muon before T1–T3 pass; comparing optimizers at a single un-swept LR; single-seed conclusions.
