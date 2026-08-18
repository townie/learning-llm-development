# Exercise 03 — Attention from first principles + positional encodings (days 7–9)

## Part A: Attention three ways (day 7)

Implement single-head causal self-attention as:
(a) explicit Python double loop over query/key positions;
(b) batched matmul + `masked_fill(-inf)` + softmax;
(c) the tril-matmul aggregation view (uniform averaging first, then softmax weights).

Then multi-head as one batched op: `(B,T,C) -> (B,H,T,hs)` via view/transpose, output projection.

**Acceptance criteria**
1. (a) == (b) == (c) to < 1e-6; gradcheck (b) in float64.
2. MHA matches `F.scaled_dot_product_attention(is_causal=True)` < 1e-5 and `nn.MultiheadAttention`
   (handle its packed in_proj and batch_first) < 1e-5.
3. Hand-derived FLOP count (projections + scores + AV, exact expression in B,T,C) matches
   `torch.utils.flop_counter.FlopCounterMode` on 3 configs.
4. On paper: Var(q.k) = d_k derivation; why mask before softmax with -inf (show the wrong-denominator
   formula for masking after); softmax JVP.

## Part B: char-GPT (day 8)

Full pre-norm GPT (your blocks, learned PE, weight tying) on tiny Shakespeare.

**Acceptance criteria**
1. val loss <= 1.50 with ~10M params (e.g. 6L/6H/384d, ctx 256), < 15 min on one GPU.
2. Ablation curves + one-paragraph interpretations: no-residual (depth 6 vs 12), no-LN,
   post-norm vs pre-norm at depth 12 with/without warmup.
3. Line-by-line diff vs nanoGPT `model.py` with every difference explained.

## Part C: Positional encodings (day 9)

Implement learned, sinusoidal, RoPE (both complex `view_as_complex` form and rotate-half form), and
(stretch) ALiBi, behind one interface.

**Acceptance criteria**
1. Complex and rotate-half RoPE agree < 1e-6; you can state which layout (interleaved vs half-split)
   each of Meta/HF uses and your test would catch mixing them.
2. Relative-shift invariance: shifting all q,k positions by Delta=1000 leaves attention scores unchanged
   (float64, exact to ~1e-12).
3. Paper derivation committed: the invariance requirement, complex solution `x e^{im theta}`,
   block-diagonal real form, theta_j = 10000^(-2j/d).
4. 4-way ablation table (learned/sinusoidal/RoPE/NoPE) at matched budget + the T=256 -> 512
   extrapolation experiment, with a paragraph connecting the RoPE result to YaRN/base-scaling.
