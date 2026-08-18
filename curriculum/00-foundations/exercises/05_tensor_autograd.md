# Exercise 05 — `minigrad`: a tensor-valued autograd engine

**Day:** 9 · **Est. time:** 6–7 h · **Language:** Python + NumPy (PyTorch only as checker)

## Goal
Build reverse-mode automatic differentiation at the tensor level — micrograd's idea, but with
real shapes, broadcasting, and reductions. After this, `loss.backward()` is never magic again.

## Spec

### Core
- `Tensor` wrapping an `np.ndarray` (fp64 for testing), with `requires_grad`, `.grad`
  (accumulated, same shape as data), `_parents`, `_backward_fn`.
- `backward()`: build topological order of the graph (iterative DFS — recursive will blow the
  stack on deep graphs; test with a 10,000-op chain), seed with `dL/dL = 1` (scalar output
  only — assert this), traverse in reverse, **accumulating** (`+=`) into `.grad` (a tensor used
  twice must receive the sum — dedicated test: `y = x + x`, `dy/dx == 2`).
- `zero_grad()`, `no_grad()` context manager (ops inside record no graph).

### Ops (each with its VJP from Exercise 02)
`add, sub, mul, neg, matmul (2-D and batched 3-D), relu, exp, log, pow (scalar exponent),
sum(axis, keepdims), mean(axis, keepdims), max(axis) [subgradient: route to argmax],
reshape, transpose/permute, getitem (basic slicing), softmax(axis), log_softmax(axis),
cross_entropy_from_logits(logits, targets) as a fused op`.

**Broadcasting is first-class:** every binary op broadcasts like NumPy; backward calls your
Exercise-02 `unbroadcast(grad, original_shape)` (sum over prepended and expanded axes). This is
where most implementations are wrong — write targeted tests: shapes (3,1)+(1,4), (5,)+(2,3,5),
scalar+(2,3), and confirm `.grad.shape == data.shape` ALWAYS.

### Training layer (thin)
`Linear` (Kaiming-uniform init), `SGD(params, lr, momentum)`, and a training loop.

## Validation

1. **Per-op:** finite differences (your `numgrad`, fp64, rtol 1e-5) on ≥ 20 random shapes/op.
2. **Cross-check:** identical random inputs into minigrad and PyTorch graphs; compare every
   leaf `.grad` (rtol 1e-6 fp64). Include a 5-op composite with two broadcasts and a reduction.
3. **End-to-end:** 2-layer MLP (2→64→64→3... choose 2→64→3), cross-entropy, on a 3-arm spiral
   dataset (generate it; 300 points/class). Train with your SGD.

## Acceptance criteria
- [ ] All per-op and cross-check tests green.
- [ ] Gradient-accumulation test (`y = x + x`; also diamond graph `z = f(x)+g(x)`) green.
- [ ] Deep-chain test (10k ops) runs without recursion error.
- [ ] Spiral MLP reaches training loss < 0.1 and ≥ 95% train accuracy, minigrad only.
- [ ] Loss-curve plot committed; `README` explains in ≤ 1 page: topological order, VJP vs full
      Jacobian (why you never build J), why broadcasting ⇒ sum in backward, and what PyTorch
      adds that you skipped (in-place versioning, dtype promotion, dispatch, kernels).

## Stretch
- `checkpoint(fn, *args)`: recompute-in-backward wrapper; verify identical gradients and
  (with a memory counter on saved tensors) reduced peak saved-activation count on a 20-layer MLP.
