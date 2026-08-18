# Exercise 01 — Collective Simulator + Ring All-Reduce from P2P Ops

## A. The α–β simulator (day 1)

Build `collectives/simulator.py`, a discrete-event simulator of collective algorithms over explicit topologies.

**Inputs**
- Topology: `ring(N, link_bw, link_lat)`, `switch(N, link_bw, link_lat)` (full crossbar), `fattree(N, leaf_bw, spine_bw, oversub)`.
- Algorithm: `ring`, `recursive_doubling`, `recursive_halving`, `binary_tree`, `double_binary_tree`.
- Collective: broadcast, reduce, all-reduce, all-gather, reduce-scatter, all-to-all.
- Message size n (bytes), rank count N.

**Requirements**
1. Algorithms are expressed as *per-step chunk schedules* (rank r sends chunk c to rank r' at step t), not closed-form formulas. The simulator executes the schedule, tracks which chunks (and partial reductions) each rank holds, and **asserts the collective's postcondition programmatically** (e.g. after all-reduce, every rank holds the sum of all inputs — model chunks symbolically as sets of contributing ranks).
2. Time accounting per the α–β model with link contention: two transfers sharing a link serialize.
3. Ring all-reduce chunk indexing must be the canonical schedule: at reduce-scatter step t ∈ [0, N−2], rank r sends chunk (r − t) mod N, receives chunk (r − t − 1) mod N.

**Acceptance criteria**
- Ring all-reduce on a ring topology matches T = 2(N−1)α + 2(N−1)/N·nβ **exactly** for ≥ 10 (N, n) pairs.
- Rabenseifner (recursive halving + doubling) matches 2·log₂N·α + 2(N−1)/N·nβ for power-of-2 N.
- Postcondition assertions pass for every (collective, algorithm, N ∈ {2,3,4,8,16}) combination you support (non-power-of-2 at least for ring).
- Deliverable plot: all-reduce time vs message size (1 KB → 4 GB, log-log) for ring vs Rabenseifner vs double-binary-tree at N ∈ {8, 64, 1024, 16384}, with latency/bandwidth regime crossovers annotated.

## B. Ring all-reduce with torch.distributed P2P (day 2)

Implement `ring_allreduce(tensor: torch.Tensor, group=None) -> None` (in-place) in `collectives/ring_allreduce.py`, using **only** `dist.isend` / `dist.irecv` / `dist.batch_isend_irecv` (no `dist.all_reduce`, no `all_gather`).

**Requirements**
1. Two phases: reduce-scatter (N−1 steps, in-place accumulate into the receiving chunk) then all-gather (N−1 steps, copy). Handle tensor numel not divisible by N (pad or uneven chunks — document your choice).
2. Pre-post the receive of step t+1 where possible; avoid gratuitous copies (views into the flat tensor, one staging buffer per direction max).
3. Also implement, as standalone functions: `ring_reduce_scatter`, `ring_all_gather`, `recursive_doubling_all_gather`. Stretch: `double_tree_broadcast` with construction of two edge-disjoint binary trees and a test proving edge-disjointness.
4. Correctness harness: N ∈ {2, 4, 8} ranks (gloo/CPU), random tensors, 20 seeds. fp64 sum must be bitwise equal to a manually-ordered reference that mimics your reduction order; fp32 compared to `dist.all_reduce` within a tolerance you compute from the reduction-order analysis (justify the bound in a comment, Higham-style).
5. GPU benchmark mode: CUDA-event timing, 5 warmup + 20 timed iters, barrier before each timed region, sizes 1 KB → 4 GB powers of 2, CSV output with algbw and busbw columns (busbw = algbw × 2(N−1)/N).

**Acceptance criteria**
- Correctness harness green on CPU and on ≥ 4 GPU ranks.
- On an NVLink node (4× or 8× A100/H100 SXM): **busbw ≥ 80% of nccl-tests `all_reduce_perf`** at every size ≥ 256 MB.
- Overlay plot (yours vs NCCL, algbw vs size) plus fitted (α, β) for both from the measured curves, with a written paragraph explaining the small-message gap (your per-step launch/python overhead and NCCL's LL protocol) and the large-message gap if any.
- A `README` table row per size: size, yours busbw, NCCL busbw, ratio.

**Hints / traps**
- NCCL P2P: every `isend` must have a matching `irecv` posted on the peer or you deadlock; use `batch_isend_irecv` to make the pairing explicit per step.
- Don't `torch.cuda.synchronize()` inside the step loop when benchmarking the pipelined variant; synchronize once at the end and let events measure.
- If two ranks share one GPU for functional testing, keep tensors tiny; NCCL on shared devices can deadlock under memory pressure. Performance numbers only from real multi-GPU.
