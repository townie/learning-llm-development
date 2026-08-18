# Exercise 06 — MoE Inference: Grouped GEMM + Expert-Parallel Arithmetic (Day 14)

## Part A — Analysis first (paper, then `analysis/moe_decode_model.md`)
For OLMoE-1B-7B (64 experts, top-8) on your GPU, derive and plot the *predicted* decode tok/s vs batch B:
- Bytes/step = attention weights + shared params + (experts touched)·(expert bytes) + KV, with E[experts touched] = E·(1 − (1 − k/E)^B) under a uniform-routing assumption (state why real routing is worse and better).
- Mark the regimes: B where bytes still grow with B (MoE tax) vs saturated (all experts resident every step).
- EP cost model: dispatch/combine volume per step = 2 · B · k · hidden · b_act; with Module 08's α-β numbers compute all-to-all time for 8×NVLink and 2-node IB at B ∈ {32, 128, 512}; compare against the grouped-GEMM time to find where comm dominates.

## Part B — Triton grouped GEMM `kernels/grouped_gemm.py`
- Host side: from router topk output build `sorted_token_ids` (stable argsort by expert), `expert_offsets` (histogram prefix-sum), inverse permutation for the combine.
- Kernel: single launch; a flat tile work-list over all experts' (m_e × N) output tiles; each program binary-searches (or table-looks-up) its expert from the tile id, loads that expert's weight pointer, computes over the token slice. No padding of m_e to block multiples beyond the last partial tile.
- Fused variant: gate·up SiLU-mul epilogue (two grouped GEMMs + elementwise fused into the second's epilogue, or a dual-pointer single kernel — your choice, justify it).
- Correctness: exact vs per-expert `torch.matmul` loop (fp32 accum tolerance) across ragged distributions including empty experts and one-token experts.

## Part C — Measurements
1. OLMoE end-to-end decode tok/s at B ∈ {1, 8, 32, 128}: HF naive loop / your grouped GEMM / vLLM `fused_moe` (as reference ceiling). Gate: ≥ **3×** over naive at B=32.
2. `ncu` on naive vs grouped at B=32: kernel count per layer, mean occupancy, DRAM throughput — one paragraph tying each to the speedup.
3. Measured tok/s vs B overlaid on Part A's predicted curve; annotate where the "experts-touched" regime change appears.
4. Expert load imbalance: histogram of tokens/expert over 1k ShareGPT requests; compute max/mean ratio; one paragraph: implied step-time inflation under hypothetical EP8 and what DeepSeek-V3's redundant-experts scheme does about it.

## Acceptance
- [ ] Correctness fuzz green including degenerate distributions.
- [ ] ≥ 3× at B=32 with ncu-backed explanation.
- [ ] Prediction-vs-measurement overlay committed; imbalance analysis written.
- [ ] Closed-book: dispatch/combine volume formula and the two reasons NCCL all-to-all is the wrong tool for wide-EP decode (latency floor, SM contention) — write them from memory in the log.
