# Exercise 08 — CAPSTONE: nanovLLM, the Honest Benchmark, and the Upstream Contribution (Days 16–18)

## What nanovLLM must be by tag `nanovllm-v1`
A single-GPU OpenAI-compatible inference server for Llama-3.1-8B (and the 1B), built by you, containing:
- Paged KV cache with CoW + prefix caching (Ex. 02/03), block table consumed inside your Triton kernels.
- Iteration-level continuous batching with chunked prefill and recompute-preemption (Ex. 03).
- Sampling: temperature/top-k/top-p fused kernel; per-request seeds; streaming.
- CUDA graphs for decode (bucketed batch sizes), no hot-path GPU→CPU syncs, overlap scheduling (document the one-step-delay design and its correctness argument in `docs/overlap.md`).
- At least one quantized path end-to-end (fp8, int8, or W4A16 — Ex. 05) and quantized KV.
- Stretch: n-gram speculative decoding in-engine (Ex. 04 Part D); draft-model speculation if time allows.
- Test suite: exact-match generation vs HF at T=0 (20 prompts × 200 tokens, both models); scheduler property tests; 30-min soak (Ex. 03) green.

Rule: `GeeeekExplorer/nano-vllm` and vLLM's model-runner internals stay unread until your day 16 afternoon diff session. Log what you take from them.

## The honest benchmark (Day 17) — `REPORT.md`
Protocol (pre-registered in the report before running):
- Hardware: rented H100 (primary) + your local card (secondary). Same driver/CUDA env, exclusive GPU.
- Systems: nanovLLM, vLLM (latest release, defaults + one tuned config — document flags), SGLang optional.
- Conditions: {bf16, your quant path} × {spec on/off where applicable}; offline batch-256 run + serving at 3 QPS points (0.5×, 1×, 1.5× of vLLM's saturation); fixed-seed ShareGPT trace; 3 repeats; report medians with min/max whiskers.
- Correctness precondition: all systems produce identical greedy outputs on 20 probe prompts (else stop and fix before benchmarking).

Required results:
1. Full metric table (TTFT/ITL p50/p99, goodput, offline tok/s) for every cell.
2. Pareto plot per hardware: every engine revision of yours (days 3→16) plus vLLM — the module's headline figure.
3. **Gap table** — for each metric where vLLM leads by > 5%: component (from paired nsys traces + per-iteration decomposition) | root cause | evidence link | cost to close | expected recovery. Zero rows may say "unknown" or "probably".

Gate: offline throughput ≥ **50%** of vLLM on the same hardware (day 16 interim gate: 40%).

## The upstream contribution (Day 18)
Pick ONE, driven by evidence you already have:
- **Lane A — benchmark/perf report:** a reproducible issue against vLLM/SGLang/FlashInfer (regression, shape-regime pathology, or misleading default) with profiles, minimal repro script, and hardware details.
- **Lane B — kernel PR:** a measured improvement to a Triton/CUDA kernel (fused-MoE, paged decode, sampling, quant path) in a regime you can demonstrate with *their* benchmark suite, before/after tables per their contributing guide.
- **Lane C — scheduler/docs investigation:** demonstrated scheduling pathology (e.g., chunked-prefill budget interaction with prefix-cache hits) with your harness, plus a proposed fix or documentation PR.

Gate: PR opened and CI-green, or issue opened with maintainer engagement (a response, label, or linked fix). "Submitted and under active review" passes; drive-by low-effort issues do not — read the project's recent merged perf PRs first and match their evidence standard.

## Final acceptance checklist
- [ ] All component-exercise gates (01–07) green at capstone tag.
- [ ] ≥ 50% of vLLM offline throughput, gap table complete with zero guesses.
- [ ] REPORT.md reproducible by a stranger: one script rebuilds every table.
- [ ] Upstream artifact linked in REPORT.md.
- [ ] The 5-minute architecture walkthrough delivered aloud, recorded, and reviewed once.
