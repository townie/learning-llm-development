# Exercise 03 — FlashAttention in Triton, Complete

**Days:** 7–12. **Hard rule:** Triton tutorial 06, the flash-attention repo, and all walkthrough blogs/videos are BANNED until your own forward passes its tests (day 9 unlocks the tutorial; day 13 unlocks the repo).

## Stage 0 — Derivations + oracle (day 7)
- On paper: online softmax with associativity proof of the merge; the (m, l, o) recurrence with the alpha rescale; FA forward tiling with HBM traffic arithmetic for (N=8192, d=128, Br=128, Bc=64, fp16); the logsumexp storage trick.
- `oracle.py`: pure-PyTorch chunked attention (fwd, later bwd) with the recurrence, fp64. Every kernel below is debugged against this, tile by tile.
- **Accept:** `notes/fa-derivation.md` written from memory then corrected; oracle matches dense fp64 attention to accumulation tolerance.

## Stage 1 — Forward (`flash_fwd.py`, days 8–9)
- FA2-style: grid (ceil(N/BLOCK_M), B·H); Q tile resident; KV streamed; fp32 acc; deferred rescale (normalize by l once at the end); exp2 throughout (fold log2(e) into the scale); writes O and L = m + log(l).
- Causal via two-phase loop: unmasked full blocks + masked diagonal blocks; blocks above the diagonal skipped entirely.
- Head dims {64, 128}; fp16/bf16; correct at non-multiple N (tested at 1000, 4097) and fully-masked rows (no NaN).
- Autotune (BLOCK_M, BLOCK_N, num_warps, num_stages) keyed on (d, causal, dtype).
- **Accept:** matches oracle and SDPA <= 1e-2 rel bf16 across the test matrix; L matches a reference logsumexp; **>= 85% of pip flash-attn fwd** at N=4096, d=64, causal, bf16 on Ampere; causal ~2x non-masked-everything at N=4096.

## Stage 2 — Backward (`flash_bwd.py`, days 10–11)
- Preprocess kernel: D = rowsum(dO * O).
- Main kernel parallel over KV tiles: dK_j, dV_j in fp32 registers; recompute S, P from Q, K and L; dS = P * (dP − D); dQ via `tl.atomic_add` fp32.
- ALSO implement the no-atomics variant (second kernel parallel over Q tiles for dQ) and race them at N in {1K, 4K, 16K}; document the determinism difference with bitwise evidence.
- `autograd.Function` saves only (O, L) — assert no N^2 tensor saved via `max_memory_allocated`.
- **Accept:** dQ/dK/dV <= 2e-2 rel vs fp64 oracle in bf16; gradcheck clean (fp64 small); **bwd >= 60% of pip flash-attn bwd** at N=4096, d=64, causal, bf16.

## Stage 3 — The honest benchmark (kept current through day 14)
- Fixed token budget B·H·N ~ 64K; N in {512, 1K, 2K, 4K, 8K, 16K}; d in {64, 128}; causal and not; bf16; fwd and bwd separately.
- Baselines, each pinned explicitly with `torch.nn.attention.sdpa_kernel`: SDPA-flash, SDPA-mem-efficient, SDPA-math (report its OOM/collapse at long N), pip flash-attn. TFLOPS with the FLOP formula (incl. causal /2) derived in the table header. Log-log runtime-vs-N plot.

## Stage 4 — Variants, unified (`flash_unified.py`, day 12)
One kernel, `tl.constexpr` flags: CAUSAL, GQA (H_q/H_kv groups, bwd accumulation handled), WINDOW (sliding window W composed with causal), ALIBI (per-head slopes, bias pre-max), SOFTCAP (cap·tanh(s/cap), bwd chain through recompute).
- **Accept:** PTX for disabled flags shows zero variant overhead; pairwise variant-combination tests green; adversarial gauntlet green (N in {1,2,127,128,129,4095,4096,4097}, fully-masked rows, fp16 edge magnitudes); GQA decode-shaped speedup ~ KV-bytes ratio; window runtime linear in N at fixed W (plot to 32K); per-variant cost row added to the Stage 3 table.
