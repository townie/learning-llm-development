# Exercise 08 — `mygpt2.c`: GPT-2 forward pass in C, no PyTorch (day 20)

Reference and oracle: karpathy/llm.c (`train_gpt2.c` CPU path and its debug/reference state files,
checkpoint `gpt2_124M.bin` produced by llm.c's export script).

## Spec

Write your own C program (do not copy llm.c's function bodies — you may reuse its checkpoint/file formats):
- Load params from `gpt2_124M.bin` into one contiguous buffer with your own offset bookkeeping.
- Ops, each written by you: `encoder_forward` (wte+wpe), `layernorm_forward`, `matmul_forward`
  (naive triple loop AND an OpenMP-parallel version), `attention_forward` (causal, stable softmax via
  running max subtraction), `gelu_forward` (tanh approximation — the one GPT-2 checkpoints assume),
  `residual_forward`, final `softmax` + greedy argmax decode loop.
- No BLAS, no external libs beyond libc/OpenMP. Compile with `-O2 -fopenmp -Wall -Wextra` warning-clean.

## Acceptance criteria

1. Per-layer activations match llm.c's reference forward state < 1e-3 (use its debug state file mechanism).
2. Greedy generation matches your PyTorch GPT-2 token-for-token for 64 tokens from 3 different prompts.
3. Measured and reported in the README: tokens/sec single-thread and OpenMP; achieved GFLOP/s inside
   `matmul_forward` vs your CPU's theoretical peak (clock x cores x SIMD width x 2 for FMA — show the
   arithmetic). Expect 1-5% of peak for the naive loop; report honestly — this number is the motivation
   for the performance modules.
4. A committed memory-layout diagram: every activation buffer for one layer at (B=4, T=1024), which
   dominates (the (B,H,T,T) attention buffers), and one paragraph on why FlashAttention exists to avoid
   materializing them.

## Stretch

- `layernorm_backward` and `matmul_backward` in C, checked against llm.c's backward to 1e-3.
- A blocked/tiled `matmul_forward` — measure the speedup and explain it with cache math (preview of the
  CPU-performance module).
