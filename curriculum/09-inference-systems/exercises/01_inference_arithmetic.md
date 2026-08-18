# Exercise 01 — Inference Arithmetic: Calculator + Validation (Day 1)

## Goal
Build an analytical performance model of transformer inference and prove it against your own GPU. This is the reasoning tool every later day (and every inference interview) leans on.

## Spec: `analysis/infer_calc.py`

Inputs:
- Model config (HF `config.json` path or dict): layers, hidden, heads, kv_heads, head_dim, intermediate, vocab, (MoE: n_experts, top_k, expert_intermediate).
- Dtypes: weights `b_w`, KV `b_kv`, activations.
- GPU spec (name → {HBM bytes, HBM BW GB/s, peak dense FLOPS by dtype}); ship entries for your card, A100-80G, H100-SXM, B200 (public numbers).
- Workload: batch B, prompt length Lp, generated length Lg.

Outputs (as a dataclass + pretty table):
1. Params (computed from config, not read from metadata) and weight bytes.
2. Prefill: FLOPs (linear + exact attention quadratic term), lower-bound time at peak FLOPS, achieved-MFU needed to hit a target TTFT.
3. Decode per step at context L: bytes = weights + B·KV(L) + activations (state which you count); FLOPs = 2·N·B + attention; time = max(bytes/BW, FLOPs/peak); flag which bound is active.
4. KV bytes/token; max resident tokens and max B at (Lp+Lg) given VRAM minus weights minus a stated activation reserve.
5. Predictions: TTFT, TPOT, per-request tok/s, aggregate tok/s, and the critical batch B* = (peak_FLOPS/BW)·(b_w/2).

Unit tests: hand-computed Llama-3.1-8B numbers (params ≈ 8.03e9; KV/token = 2·32·8·128·b_kv; check B* for your GPU) must match to 3 significant figures.

## Validation experiments (required plots in `analysis/day01/`)
1. **Decode vs context:** measured B=1 tok/s at L ∈ {128, 1k, 4k, 8k} vs prediction, one chart.
2. **Decode vs batch:** measured aggregate tok/s and per-request TPOT for B ∈ {1..256}, ctx 1k; mark predicted B*.
3. **Prefill vs Lp:** measured prefill latency 128→8k vs prediction; report achieved MFU per point.

## Acceptance
- [ ] Predictions within 1.3× of measurement for decode at B=1 and B=64; residual attributed with an nsys trace (name the top-3 time sinks that the model doesn't capture).
- [ ] Measured throughput knee within 2× of predicted B*.
- [ ] You can re-derive every formula in the calculator on paper, closed-book.

## Anti-goals
No fitting fudge factors into the model to make plots agree. The model stays first-principles; disagreement gets *explained*, in text, next to the plot.
