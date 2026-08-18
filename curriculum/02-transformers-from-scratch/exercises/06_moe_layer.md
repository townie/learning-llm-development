# Exercise 06 — Mixture-of-Experts layer from scratch (day 15)

## Spec

- `MoELayer(dim, n_experts, top_k, capacity_factor=None, balance={'switch','zloss','bias_free','none'})`.
- Router: linear -> softmax -> top-k; gate values renormalized over selected experts (know that both
  conventions exist; pick one, document it).
- Dispatch: sort token indices by expert, run each expert (SwiGLU MLP) on its contiguous slice,
  scatter-add back weighted by gates. A per-token Python loop version exists ONLY as the correctness oracle.
- Losses: Switch aux loss `alpha * N * sum_i f_i * P_i` (alpha=0.01) and router z-loss
  `beta * mean(log(sum(exp(router_logits)))^2)` (beta=1e-3).
- Aux-loss-free variant (DeepSeek-V3 style): per-expert bias added to routing scores for SELECTION only
  (not gate values), updated outside autograd by a sign rule on per-batch expert load.

## Acceptance criteria

1. Vectorized dispatch == loop oracle to float64 exactness on random inputs (forward AND backward).
2. Gradcheck (float64) passes; test that gradients flow only through selected experts + gates.
3. Degenerate test: top_k = n_experts with a frozen uniform router == mean of expert outputs.
4. Char-GPT with 8 experts / top-2, 5k steps:
   - `balance='none'`: collapse observed — at least one expert < 2% token share (log shares every 100 steps);
   - `balance='switch'` (+z-loss): all experts within 2x of uniform share for the last 1k steps;
   - the balanced MoE beats the FLOP-matched dense baseline (same ACTIVE params) on val loss.
5. Capacity factor implemented; dropped-token fraction measured at cf=1.0 vs 1.25 over the first 500 steps.
6. `bias_free` variant also balances (same 2x-uniform criterion) with no aux loss term in the loss.
7. Written derivations: why the aux loss is minimized at uniform routing; why f_i alone is not differentiable
   and P_i carries the gradient; one paragraph on what changes operationally at scale (expert parallelism,
   all-to-all — placeholder for the distributed module).
