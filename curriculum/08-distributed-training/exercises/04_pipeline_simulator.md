# Exercise 04 — Pipeline Schedule Simulator + Real 1F1B (days 12–13)

## Part 1 — Simulator (`pp/schedule_sim.py`)

Event-driven simulator of pipeline schedules.

**Model:** p stages, m microbatches, per-stage per-microbatch times t_f (forward), t_b (backward-input, "B"), t_w (backward-weight, "W"; fold into t_b for schedules that don't split), per-hop P2P transfer time t_c (may be 0). Dependencies: F(s, j) requires F(s−1, j) delivered; B(s, j) requires B(s+1, j) delivered and F(s, j) done; W(s, j) requires B(s, j).

**Schedules to implement:**
1. GPipe (all F, then all B, flush).
2. 1F1B / PipeDream-Flush (warmup p−1−s forwards on stage s, then alternate, then cooldown).
3. Interleaved 1F1B with v virtual stage chunks per GPU (Megatron-2 §2.2 ordering).
4. ZB-H1 (split B/W; W passes fill what would be bubble, memory capped to 1F1B's).
5. DualPipe (bidirectional injection, 2 chunks per GPU, per DeepSeek-V3 §3.2 figure).

**Outputs:** total step time; bubble fraction = 1 − (ideal busy time / (p · makespan)) per your definition (state it precisely — published papers differ; reconcile explicitly); peak in-flight activation count per stage; a rendered stage×time Gantt chart (matplotlib, F/B/W color-coded) that visually matches the papers' figures.

**Acceptance criteria**
- 1F1B and GPipe bubble fraction equals (p−1)/(m+p−1) exactly (t_w folded, t_c=0) on ≥ 10 (p, m) combos; GPipe peak in-flight = m, 1F1B peak in-flight ≤ p — asserted, not eyeballed.
- Interleaved matches the (p−1)/(v·m+p−1)-style reduction for the paper's example configs.
- ZB-H1 bubble matches the Zero-Bubble paper's reported comparison vs 1F1B for their table configs.
- DualPipe: reproduce the bubble and per-GPU parameter/activation memory relations from the DeepSeek-V3 comparison table (1F1B vs ZB1P vs DualPipe rows) symbolically with your t_f/t_b/t_w inputs.
- The money plot: bubble fraction vs m/p ∈ [1, 16] for all five schedules on one figure.
- Sensitivity study: rerun everything with t_b = 3t_f (full recompute) and with t_c = 0.1·t_f; two paragraphs on what changed and why.

## Part 2 — Real 1F1B (`pp/pipeline_1f1b.py`)

GPT-2 partitioned into p stages, explicit `batch_isend_irecv` for activations (fwd) and activation-grads (bwd), 1F1B order per rank, gradient accumulation across microbatches, single optimizer step per global batch.

**Acceptance criteria**
1. p=4, m=8, gloo: 200-step loss matches single-process same-effective-batch reference within documented tolerance.
2. PP×DP composition (p=2 × dp=2 on 4 ranks) with per-stage DP subgroups: matches pure dp=4 run.
3. On GPUs (p=4, 1.3B config): measured step time vs m ∈ {4, 8, 16, 32}; feed measured t_f, t_b, t_c into the simulator — **prediction within 10% of measurement at every m**. If not, identify and model the missing cost (stage imbalance is the usual culprit: measure per-stage times separately, rebalance layer counts, re-verify).
4. Nsight traces at m=4 and m=32 with the bubble annotated on both.

## Traps

- Activation stash: store forward inputs (and RNG states if dropout) per in-flight microbatch in a FIFO; popping the wrong one produces subtly wrong grads that still decrease loss for a while. Test grads per microbatch against a no-pipeline run before trusting the loss curve.
- `torch.autograd.backward(outputs, grad_tensors)` with received grad_outputs — retain nothing you don't need; memory grows with in-flight count, and 1F1B's whole point is capping it. Assert the cap.
- Deadlock at stage boundaries when both neighbors send before receiving: fixed ordering (even ranks send-then-recv, odd recv-then-send) or batch_isend_irecv everywhere.
- The last stage owns the loss; scale by 1/m *once* (in loss or in optimizer, not both — a silent LR-scaling bug).
