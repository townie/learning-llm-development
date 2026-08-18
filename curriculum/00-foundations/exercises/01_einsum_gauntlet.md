# Exercise 01 — The Einsum Gauntlet

**Day:** 4 · **Est. time:** 3 h + drill · **Language:** Python (NumPy; PyTorch only as checker)

## Goal
Total fluency translating between (a) index-notation math, (b) explicit loops, (c) `einsum`
strings, (d) vectorized NumPy. This is the notation you will use to specify every kernel you
ever write.

## Rules
- For each operation implement THREE versions: explicit Python loops over indices; `np.einsum`;
  vectorized NumPy without einsum (`@`, broadcasting, `sum`, `transpose`).
- All three must agree with each other and with a `torch` reference to rel. error ≤ 1e-6 in fp64,
  on randomized shapes (draw dims from [1, 7] so broadcasting/degenerate cases get exercised).
- No peeking at einsum docs after the first five — recall the notation.

## The 20 operations
Shapes use: b=batch, h=heads, q/k=query/key positions, d=head dim, i/j/l=generic.

1. Matrix–vector: `ij,j->i`
2. Matrix–matrix: `ij,jk->ik`
3. Transpose via einsum: `ij->ji`
4. Trace: `ii->` (and understand why repeated index with no output sums the diagonal)
5. Diagonal extraction: `ii->i`
6. Outer product: `i,j->ij`
7. Inner product: `i,i->`
8. Elementwise (Hadamard) product then sum: `ij,ij->`
9. Frobenius inner product of two matrices (same as 8 — say why)
10. Batched matmul: `bij,bjk->bik`
11. Bilinear form xᵀAy: `i,ij,j->`
12. Batch of quadratic forms: `bi,ij,bj->b`
13. Sum over rows / columns: `ij->j` and `ij->i`
14. Attention scores: `bhqd,bhkd->bhqk` (note: contract d, keep q,k — say aloud which axes are
    batch, contracted, free)
15. Attention output: `bhqk,bhkd->bhqd`
16. Per-head weighted combine (GQA-style share): `bhqk,bgkd->...` — design the correct string
    yourself for h heads sharing g=h/G KV groups (hint: you must reshape h into (g, h/g) first;
    write out why einsum alone can't express the grouping)
17. Gram matrix of a batch of feature maps: `bic,bjc->bij`
18. Rank-1 update accumulated over batch: `bi,bj->ij`
19. Tensor contraction: `ijl,ljk->ik` (contract two indices at once)
20. Mean-centering via einsum + broadcasting: compute row means with `ij->i` then subtract —
    then explain why pure einsum cannot express subtraction (einsum = multiply + sum only).

## Timed drill (pass/fail)
Have a partner (or a script with prompts, or an LLM used ONLY as quizmaster) give you 10 English
descriptions like "for each batch and head, contract the key dimension of the attention
probabilities against the values." You write the einsum string on paper. **Pass: 10/10 correct,
each in under 60 seconds.**

## Acceptance criteria
- [ ] 20/20 ops, three implementations each, differential-tested (fp64, rtol 1e-6) over ≥ 50
      random shape draws per op.
- [ ] A `README.md` table mapping each op to its einsum string and a one-line "which indices are
      batch / contracted / free" note.
- [ ] Timed drill passed and logged in your notebook.

## Notes
- After finishing, redo ops 10, 14, 15 using `einops.rearrange`/`einsum` to learn that notation
  too — modern codebases (including many open LLM repos) use einops heavily.
