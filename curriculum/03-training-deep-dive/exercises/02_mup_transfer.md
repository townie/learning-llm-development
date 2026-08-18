# Exercise 02 — muP: coord check and hyperparameter transfer

**Days:** 5–6. **Deliverable:** `--param=SP|muP` flag in your GPT + `experiments/mup/` figures.

## Spec

Implement muP in your own model, no `mup` library in the training path (use microsoft/mup only to diff against afterwards):

- Width-scaled init for hidden matrices (∝ 1/√n), output layer ∝ 1/n, embeddings O(1).
- Per-parameter-group LR scaling for Adam (hidden ∝ 1/n relative to base width; embeddings O(1)); base width n₀ = 128.
- Attention logits scaled by 1/d_head (not 1/√d_head).
- Output logit multiplier as per the Tensor Programs V table.

## Part A — Coord check

For widths {128, 256, 512, 1024, 2048}: 10 training steps on identical data; log mean |activation| for every layer at steps {1, 4, 10}; plot activation scale vs width (log-log), one line per layer per step, SP and muP side by side.

**Accept:** muP curves flat — |slope| < 0.1 for every layer/step; SP panel shows visible drift. Any non-flat muP curve is a bug you must find (common: forgot the attention 1/d, forgot per-group LR, decayed the wrong params).

## Part B — Transfer

LR sweep (≥ 7 log-spaced points) at widths {128, 512, 1024}, SP vs muP, fixed small token budget, 2 seeds at each curve's minimum.

**Accept:** muP optimal LR shifts < 2× over the 8× width range; SP shifts ≥ 4×; the width-128 muP optimum is within noise of the width-1024 optimum. Produce the classic two-panel figure (loss vs log-LR, one curve per width).

## Writeup (1 page)

Reproduce the muP table from memory (then check it); one sentence per row on which desideratum forces it; the economic argument for HP transfer at a lab, with your own sweep's GPU-hours as the unit.
