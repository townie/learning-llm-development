# Exercise 07 — Multi-head Latent Attention (MLA), both forms (day 16)

Source: DeepSeek-V2 (arXiv:2405.04434) section 2; cross-check config numbers against DeepSeek-V3
(arXiv:2412.19437).

## Part A: Paper work (morning, mandatory before code)

On paper, with shapes at every step:
1. Low-rank joint KV compression: `c_KV = W_DKV h` (d -> d_c); per-head decompression via W_UK, W_UV;
   also the query-side compression `c_Q`.
2. Weight absorption: show `q^T k = c_Q^T (W_UQ^T W_UK) c_KV`, so `(W_UK^T W_UQ)` precomputes into one
   matrix per head, and W_UV absorbs into W_O — at inference nothing per-head is cached or decompressed.
3. Why RoPE breaks absorption: the position-dependent rotation R_m sits between W_UK and c_KV, making the
   product position-dependent — hence decoupled RoPE: extra per-head rope'd query dims + one SHARED rope'd
   key of dim d_R cached alongside c_KV; scores are the sum of the compressed part and the rope part.
4. Cache-per-token table (elements per layer): MHA 2*h*d_h | GQA 2*g*d_h | MQA 2*d_h | MLA d_c + d_R.
   Evaluate for DeepSeek-V3 (d_c=512, d_R=64 -> 576) and compare to a hypothetical GQA-8 at the same d_h.

## Part B: Implementation

- **Training form:** compress -> decompress -> standard multi-head attention with concatenated rope parts.
- **Inference form:** cache only (c_KV, k_rope); absorbed score matrix; absorbed output projection;
  incremental decode.

## Acceptance criteria

1. Training form passes gradcheck (float64).
2. With d_c = h*d_h and suitably initialized (identity-like) compression, MLA reproduces your standard MHA
   outputs < 1e-6.
3. Inference form matches training form logits < 1e-4 (fp32) across 5 random configs; cached incremental
   decode matches full recompute token-for-token.
4. Measured cache bytes/token vs your GQA implementation at matched model dim; a paragraph, with GEMM shapes
   before/after absorption, on where the FLOPs moved and why trading FLOPs for bandwidth wins on 2026
   hardware.
5. Evening diff: read a production MLA implementation (DeepSeek's HF modeling code or vLLM's MLA path);
   note which form it uses for prefill vs decode and why.
