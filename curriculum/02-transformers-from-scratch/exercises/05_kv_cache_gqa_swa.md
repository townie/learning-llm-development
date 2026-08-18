# Exercise 05 — KV cache, GQA/MQA, sliding-window & sinks (days 13–14)

## Part A: KV-cached generation (day 13)

Prefill + decode loop with a pre-allocated cache (B, L, H, T_max, hs) for your GPT-2.

**Acceptance criteria**
1. Cached greedy generation identical to uncached, token-for-token, 200 tokens.
2. Measured tokens/sec vs context length for both paths (plot); uncached shows the quadratic cliff.
3. Prefill vs decode tokens/sec measured, with the compute-bound vs bandwidth-bound explanation written out
   including an arithmetic-intensity estimate for each phase.

## Part B: GQA/MQA (day 13)

One attention module with `n_kv_heads` in {1..n_heads} (MQA/GQA/MHA), K/V expanded via views (`expand`),
diffed against HF's `repeat_kv`.

**Acceptance criteria**
1. Gradcheck passes; n_kv_heads = n_heads reproduces your MHA exactly.
2. KV-cache byte formula implemented + evaluated for GPT-2 124M, Llama-2-7B, Llama-3-8B, Llama-3-70B;
   the Llama numbers cross-checked against the papers' config tables.
3. GQA uptraining replication at toy scale: (val loss before, after mean-pool conversion to 2 KV groups,
   after 500-step finetune) reported.

## Part C: Sliding window, hybrid, sinks (day 14)

**Acceptance criteria**
1. Banded causal mask unit-tested (band exactly W, causal).
2. Rolling ring-buffer KV cache (`pos % W`, positions still increment for RoPE) matches full cache exactly
   whenever the attention span < W.
3. Hybrid 3-local:1-global char-GPT vs all-global vs all-local at T=512: val loss + step time table.
4. Streaming experiment: generation far past train length with (a) naive eviction — degradation measured,
   (b) 4 sink tokens kept — stable; perplexity numbers for both. Stretch: learned per-head sink logit.
5. Written: receptive field = W x depth derivation, computed for Mistral-7B (W=4096, 32 layers).
