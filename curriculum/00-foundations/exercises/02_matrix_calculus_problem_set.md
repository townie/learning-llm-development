# Exercise 02 — Matrix Calculus Problem Set

**Day:** 3 (checker reused Day 9) · **Est. time:** 4–5 h · **Language:** paper + NumPy fp64

## Goal
Derive by hand, then verify numerically, the vector-Jacobian products (VJPs) that constitute
backprop for a transformer. Convention: **denominator layout** — `dL/dX` has the shape of `X`
(matches PyTorch `.grad`).

## Part A — Build the oracle
Write `numgrad(f, X, h=None)`: central finite differences in fp64,
`(f(X + h e_ij) − f(X − h e_ij)) / 2h` per element, default `h = cbrt(eps) * max(1, |x|)`.
Unit-test it on `f(x)=sum(x**2)` (grad `2x`, agreement rtol 1e-8). Document its two failure
modes in the docstring: non-smooth points (relu at 0) and too-small `h` (cancellation).

## Part B — The twelve derivations
For each: (1) derive on paper the VJP — given `G = dL/dY`, express `dL/dinputs`; (2) implement
the VJP in NumPy; (3) verify against `numgrad` on a scalarized loss `L = sum(Y * R)` for random
fixed `R` (this makes `G = R`), rtol 1e-5, ≥ 20 random shapes.

1. `Y = A @ B` → `dL/dA = G @ B.T`, `dL/dB = A.T @ G`. Derive with index notation, not memory.
2. `Y = X + b` with `b` broadcast over rows → `dL/db = G.sum(axis=0)`. Derive why broadcast
   forward ⇒ sum backward (adjoint of duplication is summation).
3. General broadcast binary ops: write `unbroadcast(G, shape)` that sums over expanded axes —
   this exact function goes into your Day 9 autograd.
4. Elementwise: `relu`, `exp`, `log`, `tanh` (derive tanh' = 1 − tanh² from scratch).
5. `Y = X.sum(axis=k)` and `mean(axis=k)`.
6. `Y = X.reshape(...)`, `X.T` — pure index bookkeeping; say why no arithmetic appears.
7. `p = softmax(z)` (vector): full Jacobian `J = diag(p) − p pᵀ`; then the VJP shortcut
   `dz = p * (g − (g·p))`. Show they agree numerically; explain why you never materialize J.
8. `y = log_softmax(z)`: `dz = g − softmax(z) * g.sum()`.
9. Cross-entropy from logits, `L = −log softmax(z)[y]`: derive `dz = softmax(z) − onehot(y)`
   TWICE — (a) chain rule through #8, (b) direct differentiation. Batch version with mean
   reduction: divide by batch size — verify.
10. `Y = LayerNorm(x)` (per row: `(x − μ)/σ * γ + β`, `σ = sqrt(var + eps)`): derive
    `dL/dx = (1/σ) [ g̃ − mean(g̃) − x̂ * mean(g̃ * x̂) ]` with `g̃ = g*γ`, `x̂` the normalized
    input; plus `dγ`, `dβ`. This is THE hard one; allow 60–90 min.
11. `Y = RMSNorm(x)` (`x / rms(x) * γ`): derive and verify; note what disappears vs LayerNorm
    (no mean subtraction ⇒ cheaper backward — one reason Llama-family models use it).
12. Scaled dot-product attention forward `O = softmax(QKᵀ/√d) V` — do NOT derive the full thing
    today; instead compose it from pieces 1 and 7 and verify end-to-end with `numgrad` on tiny
    shapes (b=1, q=k=3, d=2). The full manual derivation returns in the FlashAttention module.

## Acceptance criteria
- [ ] Paper derivations for all 12, filed (photograph into your notebook repo).
- [ ] All numerical checks pass at rtol 1e-5, ≥ 20 random cases each; relu tested away from 0.
- [ ] `numgrad` and `unbroadcast` land in `common/` — Day 9 imports them.
- [ ] Closed-book whiteboard rederivation of #7 and #9 (Day 3 drill block) with fluent narration.
