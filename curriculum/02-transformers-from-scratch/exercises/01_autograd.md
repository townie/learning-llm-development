# Exercise 01 — Autograd engines: `micrograd+` and `mytensor` (days 1–2)

## Part A: `micrograd+` (scalar)

Build a scalar reverse-mode autograd engine from a blank file. No reference code open.

**Spec**
- `Value` class: data, grad, `_backward` closure (or your own design), parent pointers, op tag.
- Ops: `+ - * / ** neg`, right-variants, `tanh, exp, log, relu`.
- `backward()`: topological sort, seed `grad=1.0`, gradients ACCUMULATE (`+=`).
- `Neuron / Layer / MLP` on top; plain SGD loop.

**Acceptance criteria**
1. Central-difference check `(f(x+h)-f(x-h))/2h`, h=1e-6: relative error < 1e-6 for every op at 20 random points each.
2. A node used twice in the graph (e.g. `b = a*a + a.exp(); b uses a twice`) gets the correct summed gradient — write this as an explicit test.
3. 2-16-16-1 MLP reaches 100% train accuracy on XOR-with-noise (200 points).
4. Two deliberate-bug reports in your journal: (a) missing `zero_grad`, (b) `=` instead of `+=` — symptom, detection method, fix.

## Part B: `mytensor` (NumPy tensor autograd)

The step micrograd skips: reverse-mode over tensors with broadcasting. This makes PyTorch stop being magic.

**Spec**
- `Tensor` wrapping `np.ndarray` (float64), with: `matmul`, broadcast `add/mul/sub`, `relu`, `tanh`, `sum`, `mean`, `logsumexp` (stable), fused `cross_entropy(logits, targets)`, integer-index embedding lookup.
- Broadcasting backward: gradient summed over broadcast dims, then reshaped (implement a general `unbroadcast(grad, shape)` helper).
- `gradcheck.py`: compares your grads vs float64 central differences AND vs PyTorch on random shapes including broadcast cases (e.g. (4,1,5)+(3,5), bias add (B,D)+(D,)).

**Acceptance criteria**
1. Every op passes gradcheck, rtol 1e-6, on 10 random shape configurations each.
2. 784-256-10 MLP on MNIST (10k subset acceptable) trained with YOUR engine only: >= 95% test accuracy.
3. On paper, committed as `notes/derivations.md` photos or LaTeX: softmax Jacobian; softmax+CE collapse to `p - y` (two derivations); matmul backward via index notation; broadcasting-sum rule argued from the copy interpretation.

**Diff step (end of day 2):** read karpathy/micrograd and PyTorch's autograd mechanics notes; list 5 design differences and one thing you'd change in yours.
