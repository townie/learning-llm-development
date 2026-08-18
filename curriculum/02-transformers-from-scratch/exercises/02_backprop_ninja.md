# Exercise 02 — Backprop ninja (day 5)

Manual backprop through every intermediate tensor of the makemore MLP+BatchNorm network
(context-3 char model: Embedding -> flatten -> Linear -> BatchNorm1d -> tanh -> Linear -> cross-entropy).
Use the Part-4 exercise notebook from karpathy/nn-zero-to-hero as the harness, but derive
everything on paper FIRST (morning block).

## Tasks

1. **Exercise 1 (node-by-node).** Backprop manually through all of:
   `logprobs, probs, counts_sum_inv, counts_sum, counts, norm_logits, logit_maxes, logits,
   h, hpreact, bngain, bnbias, bnraw, bnvar_inv, bnvar, bndiff2, bndiff, bnmeani, embcat, emb, C`.
   Match autograd via the notebook's `cmp` in float64.
2. **Exercise 2 (fused CE).** Derive and implement `dlogits = (softmax(logits) - onehot(y)) / B` directly;
   verify vs the chain from Exercise 1. Explain in writing: rows of `dlogits` sum to 0; interpretation as
   pull-up/push-down forces on logits.
3. **Exercise 3 (fused BN).** Derive the single-expression BatchNorm backward
   (the `gamma*bnvar_inv/B * (B*dhpreact - dhpreact.sum(0) - B/(B-1)*bnraw*(dhpreact*bnraw).sum(0))` family —
   derive it yourself; the exact form depends on your biased/unbiased variance choice, know which you made).
4. **Exercise 4 (train with your gradients).** Delete `loss.backward()`; train the full network for 5k steps
   using only your manual gradients.

## Acceptance criteria

- Every tensor: exact match where float64 allows, maxdiff < 1e-8 otherwise; no tensor "approximately close but shrugged at".
- Fused CE and fused BN each verified against the step-by-step versions.
- Manual-gradient training run's loss curve overlays the autograd run within seed noise.
- Whiteboard test (evening): reproduce the BN backward and CE backward from blank paper, 20 minutes, no notes.
- Journal entry naming the 3 hardest tensors and exactly why (usually: `counts_sum_inv` broadcasting,
  `bnvar` through the two paths, `logit_maxes` and why its gradient is ~0 and what that means).
