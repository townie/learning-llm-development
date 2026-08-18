# Exercise 03 — Continuous Batching, Chunked Prefill, Prefix Caching (Days 3, 6–7)

## Part A — Benchmark harness `bench/loadgen.py` (Day 3)
- Async OpenAI-compatible client; Poisson interarrivals at target QPS; prompt/output lengths sampled (seeded) from a ShareGPT dump; streaming; records per-request arrival, first-token, every token timestamp.
- Reports: TTFT p50/p90/p99, ITL p50/p99, E2E p99, input/output tok/s, requests/s, and **goodput** given (TTFT_SLO, TPOT_SLO) CLI args. JSON out + Pareto plot (x = offered QPS, y = p99 TTFT and goodput).
- Calibration: run against vLLM on the 1B model; your TTFT/ITL numbers must agree with `vllm bench serve` within noise for one identical config.

## Part B — Iteration-level scheduler `engine/scheduler.py` (Day 6)
- States: WAITING → RUNNING → (PREEMPTED → WAITING) → FINISHED.
- Each step: (1) free finished; (2) schedule RUNNING decodes (1 token each); (3) admit/continue prefills into the remaining `max_num_batched_tokens` budget while `block_manager.can_allocate` holds; (4) on allocation failure, preempt by recompute (free blocks, requeue at front).
- Output of `schedule()`: flat `token_ids`, `positions`, `slot_mapping`, per-seq `cu_seqlens` split into prefill-part and decode-part for the two attention paths. No GPU syncs inside `schedule()`.
- Forward: one model call per iteration on the flattened ragged batch (varlen prefill attention + paged decode attention), one sampler call.

Required measurement: goodput vs static batching (day 3 baseline) at TTFT SLO = 1s, QPS ∈ {1,2,4,8} — target ≥ **3×**.

## Part C — Chunked prefill + prefix caching (Day 7)
- Chunking: requests carry `num_computed_tokens`; scheduler slices prompts to the token budget; attention over (cached prefix + chunk). Logit equivalence test vs unchunked (atol bf16-appropriate).
- Prefix cache: hash-block scheme on top of Exercise 02 hooks; full blocks only; LRU eviction; metric counters (hit tokens / total prefill tokens).
- Measurements: (1) p99 ITL at QPS 4 with 4k prompts, chunked (budget 2048) vs unchunked — ≥ **5×** better; (2) 50 requests sharing a 1k system prompt: warm TTFT ≥ **60%** lower, outputs exact-match cold vs warm.

## Soak test (gate for capstone)
30 minutes at 80% of saturation QPS with mixed lengths: zero block leaks (pool accounting exact at end), preemption counter reported, no monotonic throughput decay (linear fit slope of per-minute tok/s not significantly negative).

## Acceptance
- [ ] Harness calibrated against vLLM's own tool.
- [ ] ≥ 3× goodput vs static batching; Pareto figure committed.
- [ ] Chunked-prefill and prefix-cache targets hit with correctness gates green.
- [ ] Soak test clean.
