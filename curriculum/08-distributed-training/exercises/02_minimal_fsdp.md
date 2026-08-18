# Exercise 02 — Minimal FSDP (days 6–7)

Build `fsdp/min_fsdp.py`: a from-scratch ZeRO-3-style wrapper that trains your GPT-2 identically to DDP while holding only 1/N of params, grads, and optimizer state per rank.

## Spec

**Unit of sharding:** one wrapper per transformer block (plus one for embedding+head). For each wrapped module:

1. **Init:** flatten each parameter (or a per-module flat buffer — document the choice and its alignment padding), split into N equal shards; rank r retains shard r as the storage of truth; free the full tensor. Params are re-materialized into their original shapes via views on gather.
2. **Pre-forward hook:** all-gather shards → full params for this block only. Must run on a dedicated comm stream with an event the compute stream waits on.
3. **Post-forward hook:** if `reshard_after_forward=True`, free full params (keep shards). Else keep them for backward (ZeRO-2-like memory, saves the backward all-gather).
4. **Pre-backward hook:** re-gather if resharded (register via `Tensor.register_hook` on the block output or `module.register_full_backward_pre_hook`).
5. **Post-accumulate-grad hooks:** when all grads of the block are ready, reduce-scatter them; each rank keeps only its grad shard; free full grads. Divide by N (decide pre- vs post-divide; justify w.r.t. bf16 range).
6. **Optimizer:** plain Adam holding fp32 master/m/v **for the local shard only**; after `step()`, the updated fp32 shard is cast back to the bf16 param shard.
7. **Prefetch:** explicit — during forward of block i, launch the all-gather of block i+1; during backward of block i, launch the gather of block i−1 and the reduce-scatter of block i+1's grads. Bounded in-flight gathers (limit 2) to cap memory.
8. **Mixed precision policy:** params gathered in bf16; grads reduce-scattered in fp32 or bf16 (flag); document what FSDP2's `MixedPrecisionPolicy` does and where you differ.
9. **`no_sync()` analog** for gradient accumulation: skip reduce-scatter on non-final microsteps, accumulate into full grads (state the memory cost: full grads resident — this is the real FSDP trade too).

**Instrumentation:** `torch.cuda.memory_allocated` snapshot at every hook boundary; support `torch.cuda.memory._record_memory_history` dumps; NVTX range per hook.

## Acceptance criteria

1. **Correctness:** on 4 gloo ranks, GPT-2 124M: (a) forward loss equals the unwrapped single-process model exactly (same init broadcast); (b) after backward, each rank's grad shard equals the corresponding slice of the reference model's grads (fp32 rtol 1e-5 with dropout off; run once with dropout on using per-rank-correct seeding to prove the plumbing); (c) 200-step loss curve matches your day-5 my_ddp to documented tolerance.
2. **Memory:** on the ~1.3B config, 4+ GPU ranks: measured per-rank peak for {my_ddp, min_fsdp reshard=False, min_fsdp reshard=True, FSDP2} — min_fsdp's param+grad+optimizer component must match the ZeRO table (2Ψ+14Ψ/N and 16Ψ/N) within 10% after subtracting your separately-computed activation estimate. The memory-timeline plot must show the per-block gather/free sawtooth.
3. **Throughput:** ≥ 70% of FSDP2 (`fully_shard`, same mesh, same mixed precision, same wrapping) tokens/s on the 1.3B config on the rented node. File a trace-backed account of where the remaining gap lives.
4. **Overlap:** Nsight Systems screenshot with annotations showing (a) block i+1's all-gather under block i's forward compute, (b) reduce-scatters under backward. No annotation, not done.

## Traps

- Freeing storage while a view is alive in autograd's graph → use `param.data` swaps carefully or reconstruct params as views into the gathered flat buffer each iteration (the FSDP paper explains why FlatParameter; read after building).
- Hook ordering: post-accumulate-grad fires per-param; you need a countdown latch per block before reduce-scatter.
- The comm stream must record an event that the *optimizer* also waits on for the last block's reduce-scatter — the classic missed-sync produces rare, seed-dependent divergence. Find it the hard way once, then write the regression test.
- Prefetch + reshard_after_forward=False on a tight memory budget OOMs at the *second* block — your in-flight limiter must count bytes, not blocks, for uneven layers (embedding!).
