# Exercise 06 — memcalc: predict peak training memory within 10%

**Day:** 14 (used again in the distributed module). **Deliverable:** `memcalc.py` + `experiments/memory/`.

## Spec

`memcalc.py` takes (d_model, n_layers, n_heads, seq, batch, vocab, optimizer ∈ {adamw, muon+adamw, sgdm}, precision recipe, checkpointing ∈ {none, per-layer, sqrt-n, selective}, tied/untied embeddings) and prints an itemized byte budget:

- Model states: weights, grads, optimizer states, master weights (derive the 16 bytes/param mixed-precision AdamW figure; derive the Muon variant).
- Activations: per-layer formula derived term-by-term (your derivation reproduced in the docstring, following Korthikanti et al. `sbh(34 + 5as/h)` for vanilla attention, and your own reduced formula for a FlashAttention layer).
- The stuff everyone forgets: logits (batch×seq×vocab), fp32 softmax/loss copies, embedding grads, cuDNN/cuBLAS workspaces (estimate), allocator overhead (state your assumption).

## Validation

Measure with `torch.cuda.max_memory_allocated()` + memory-history snapshots on ≥ 4 configs:
1. GPT-2 124M, ctx 1024, batch sweep {8, 16, 32};
2. wide-vs-deep pair at matched params;
3. ctx 4096 config;
4. one config with per-layer checkpointing on.

**Accept:** |predicted − measured| / measured ≤ 10% on all; a residual-attribution note per config (what the gap is and why).

## Checkpointing by hand

Implement recompute-in-backward for one transformer block as a custom `torch.autograd.Function` (not `torch.utils.checkpoint`): stash inputs + RNG state, recompute forward in backward, correct dropout behavior.

**Accept:** passes `gradcheck` (fp64, small dims); loss curve identical (bitwise, determinism mode) to non-checkpointed at same seed; measured memory drop matches memcalc's prediction; demonstrate a config where checkpointing unlocks ≥ 2× batch and wins net tokens/s despite ~30% step-time overhead.

## Whiteboard gate

Closed book: itemize memory for a 7B model, bf16 + fp32-master AdamW, seq 4096, batch 1M tokens, with and without full recomputation — under 10 minutes, numbers within 15% of your calculator.
