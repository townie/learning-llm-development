# Exercise 07 — Prefill/Decode Disaggregation Simulator (Day 13)

## Goal
A calibrated discrete-event simulator that answers, with numbers: when does splitting prefill and decode onto separate pools beat colocated continuous batching with chunked prefill?

## Spec: `analysis/pd_sim.py` (~300 lines, stdlib + numpy only)

Cost model (calibrated, not invented):
- Iteration time = f(prefill_tokens_in_step, decode_seqs_in_step, mean_ctx) — fit a simple additive model to *your measured* nanovLLM per-iteration timings from days 6–7 (log them: the engine already has the instrumentation). Validation gate below keeps you honest.
- KV transfer for a prompt of length L: bytes = L · kv_bytes_per_token; time = bytes / link_BW + latency; support layer-wise pipelining (transfer overlapped with prefill, exposed time = max(0, transfer − prefill_after_first_layer)).

Scenarios:
1. **Colocated:** one pool of `n_gpus`, continuous batching, chunked prefill with token budget as a parameter.
2. **Disaggregated:** `n_p` prefill GPUs (each runs whole prompts, batch-1 or small batch) + `n_d` decode GPUs (large persistent batch); FCFS queues; transfer delay between; decode-pool admission blocked on KV arrival.

Workload: Poisson arrivals, (Lp, Lg) sampled from ShareGPT (seeded).

Outputs: TTFT p50/p99, TPOT p99, goodput under CLI-given SLOs, per-pool utilization; sweep driver producing (a) goodput vs QPS for both scenarios at fixed hardware, (b) the QPS × prompt-length phase diagram with the crossover contour, (c) sensitivity: crossover shift for link_BW ∈ {25, 50, 100, 200} GB/s — the cross-platform punchline (IB vs NVLink vs TPU/Trainium-class interconnect constants).

## Calibration & validation gates
- [ ] Colocated arm vs your real engine at QPS {1, 2, 4}: goodput and p99 TTFT within **20%**. If not, the cost model is wrong — fix it, don't tune the sim.
- [ ] KV-transfer arithmetic vs one real measurement (2-GPU rental: `torch.distributed` P2P send of a 4k-token 8B KV cache, report achieved GB/s) — model uses the measured, not theoretical, link number. If no rental: use published NCCL p2p benchmarks and say so.

## Writeup `analysis/disagg_report.md`
1. The constant ratio transfer_time/prefill_time per (model, dtype, link) — derived symbolically, evaluated for 4 links.
2. Phase diagram + one paragraph per region explaining the *mechanism* (interference vs transfer overhead vs pool imbalance).
3. Half a page: how Mooncake's KV-store tiering and DistServe's per-phase parallelism choices map onto your simulator's knobs; which knob your sim lacks that matters most (be honest).

## Acceptance
All gates above, plus: closed-book, you can state the three colocation-interference mechanisms and reproduce the transfer/prefill ratio derivation.
