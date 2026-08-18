# Exercise 04 — `PureTensor`: a stride-based tensor library in pure Python

**Day:** 8 · **Est. time:** 4–5 h · **Language:** pure Python (list or `array.array` storage;
NumPy/PyTorch allowed ONLY in the test harness)

## Goal
Own the storage/shape/strides/offset model so completely that PyTorch views, GPU coalescing
analysis, and tensor-core fragment layouts (later modules) are all "just strides."

## Spec
`PureTensor` fields: `storage` (flat list, possibly shared between tensors), `shape: tuple`,
`strides: tuple` (in ELEMENTS, like PyTorch, not bytes like NumPy — note the difference),
`offset: int`.

Required methods — **no data copying anywhere except `contiguous()`**:

- `index(idx_tuple) -> storage position` = `offset + sum(i_k * stride_k)` — the one formula
  everything else uses.
- `__getitem__` supporting integers (dim removal), slices with steps (stride multiplication,
  offset shift), and mixes thereof.
- `permute(*dims)` / `transpose(d0, d1)` — permute shape and strides together.
- `expand(*sizes)` — broadcasting via **stride 0** on size-1 dims; reject illegal expands.
- `reshape(*sizes)` — return a view when stride-compatible (implement the real contiguity/
  merge-split check, not just `is_contiguous()`); otherwise raise `NeedsCopy` (mirroring what
  `view` does; then implement `reshape` = try-view-else-`contiguous().view`).
- `is_contiguous()` — computed from shape/strides, no flags.
- `contiguous()` — materialize into fresh row-major storage.
- `broadcast_to_common(a, b)` + elementwise `add`/`mul` over arbitrary broadcast views
  (iterate via index arithmetic; slow is fine).
- `matmul(a, b)` for 2-D — triple loop through `index()`; must work on transposed/expanded
  views without materializing them.

## Differential test harness (the actual grade)
Randomized program generator: start from a random (2–4)-D tensor, apply a random sequence of
3–8 ops from {getitem, permute, expand, reshape-or-view, contiguous, add-broadcast}, mirroring
every op on a `torch.Tensor`. After each op assert: same shape, same strides (where defined —
torch may differ on size-1 dims; document any divergence you accept), same values.

**Mutation test for view semantics:** after building a view chain, write through the base
tensor's storage and assert the view sees the change exactly when the torch view does.

## Acceptance criteria
- [ ] ≥ 1000 random op-sequences, 0 failures.
- [ ] Mutation tests pass (views share, `contiguous()` results don't).
- [ ] `reshape` correctly returns views for cases like `(2,3,4) -> (6,4)` on contiguous, raises
      `NeedsCopy` for `(2,3,4).permute(2,0,1).view(4,6)`-style cases — with a comment deriving
      why from the stride-merge rule.
- [ ] Written answers (in the exercise README) to: (1) why is `expand` free but `repeat` not?
      (2) what are the strides of a contiguous (2,3,4) tensor, and of its `permute(2,0,1)`?
      (3) why does iteration order over a transposed matrix change cache behavior even though
      "the data is the same"? (You'll measure this on Day 13.)
