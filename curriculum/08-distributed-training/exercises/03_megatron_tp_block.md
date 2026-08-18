# Exercise 03 — Megatron-Style Tensor Parallelism, Hand-Rolled (days 9–10)

Implement tensor parallelism for the full transformer block using raw collectives and your own autograd.Functions — no DTensor until the final verification step.

## Part 1 — Conjugate ops

In `tp/ops.py`, implement as `torch.autograd.Function`s over a TP process group:

- `f`: forward = identity; backward = all-reduce(grad).
- `g`: forward = all-reduce; backward = identity.
- `g_tilde` (SP entry): forward = all-gather along sequence dim; backward = reduce-scatter.
- `g_bar` (SP exit): forward = reduce-scatter along sequence dim; backward = all-gather.

Property tests (4 gloo ranks): for random tensors, `g(f(x)) == N·x`? No — write down what each composition actually does, then test gradients with `torch.autograd.gradcheck` (fp64) through each op, and prove f/g adjointness numerically: ⟨g(x), y⟩-style identities across ranks.

## Part 2 — Parallel layers

`tp/layers.py`:

- `ColumnParallelLinear(in, out)`: weight shard [out/t, in] per rank; input passes through `f`; optional `gather_output`.
- `RowParallelLinear(in, out)`: weight shard [out, in/t]; output passes through `g`; input assumed already split.
- `TPMLP`: column → GeLU/SwiGLU → row. (SwiGLU: both up-projections column-split with *consistent* shard alignment so the elementwise product is rank-local — this detail is a classic bug.)
- `TPAttention`: QKV column-split by heads (h/t heads per rank; GQA: assert kv_heads % t == 0 or implement KV replication and account its memory), attention rank-local per head, output projection row-split.
- `VocabParallelEmbedding`: vocab range per rank, out-of-range tokens contribute 0, `g` to combine.
- `vocab_parallel_cross_entropy`: no rank materializes full [b·s, V] logits; exchange per-position max (all-reduce MAX) and sum-exp (all-reduce SUM); returns loss and correct d_logits locally.

## Part 3 — Sequence parallelism

Convert the block: LayerNorm and dropout operate on sequence-sharded [s/t, b, h] activations; `g_tilde`/`g_bar` bracket the TP regions replacing `f`/`g`. Residual stream stays sequence-sharded end to end.

## Acceptance criteria

1. **Gradient equality:** for t ∈ {2, 4} on gloo ranks, every weight-shard gradient equals the corresponding slice of a single-rank reference model's gradient, and dX matches, fp32 rtol 1e-5 — for MLP, attention, embedding, and CE separately, then the assembled block. Run the attention test once **with dropout enabled** using a Megatron-style dual RNG tracker (same seed across TP ranks inside TP regions, different across DP) — the test must fail if you swap the seeding, and you must show that failing run in your log.
2. **End-to-end:** GPT-2 124M with TP=4 (+SP) trains 200 steps on 4 ranks; loss curve matches single-GPU reference within documented tolerance.
3. **SP memory:** measured per-rank activation bytes at (b=4, s=1024) with and without SP match the derived ratio for the LN/dropout regions.
4. **Vocab-parallel CE:** matches full-vocab CE at V=50257, t=4, to fp32 tolerance in loss and d_logits; peak memory shows no [b·s, V] allocation on any rank.
5. **DTensor cross-check:** the same block built with `parallelize_module` (ColwiseParallel/RowwiseParallel/SequenceParallel + loss parallel) produces numerically identical outputs and gradients to your hand-rolled version on the same mesh.
6. **Comm audit:** with `NCCL_DEBUG=INFO` or profiler, count collectives per layer per step: without SP exactly 2 all-reduces fwd + 2 bwd; with SP exactly 4 all-gathers + 4 reduce-scatters — no extras (extras mean a hidden `f` misplacement).

## Traps

- dX wrong while loss looks fine: the missing all-reduce in `f`'s backward. The per-tensor gradient test is the only reliable detector.
- Bias handling: column-parallel bias is sharded; row-parallel bias must be added *after* `g` on exactly one logical copy (or divided) — decide and test.
- Weight init: initialize the full weight on rank 0 with the reference seed, then shard — otherwise "matches reference" is untestable.
- CE max-exchange: subtract the *global* max before exp, or bf16 overflows at exactly the vocab positions your tests don't cover. Use fp32 for the reduction.
