# Exercise P5 — Scaling laws & compute economics calculator (Days 6–7)

The deliverable is a small, defensible calculator plus tables you can reproduce on a whiteboard. Every constant gets a comment with its source.

## Part A — Scaling (Day 6): `scaling_calc.py`

1. `train_flops(N, D) -> float` using C ≈ 6·N·D.
   The module docstring must contain YOUR derivation of the 6: forward ≈ 2N FLOPs/token (each of ~N params participates in one multiply-accumulate = 2 FLOPs), backward ≈ 2× forward (grads w.r.t. activations + grads w.r.t. weights), total ≈ 6N per token. Also note what it ignores (attention FLOPs at long context, embedding lookups) and when that matters.
2. `chinchilla_optimal(C) -> (N_opt, D_opt)` with equal exponents (N_opt ∝ C^0.5, D_opt ∝ C^0.5), anchored so that C = 5.76e23 → (70e9, 1.4e12). Check: the returned pair satisfies 6·N·D ≈ C and D/N ≈ 20.
3. `budget_table()`: for C ∈ {1e21, 1e22, ..., 1e26}: N_opt, D_opt, GPU-hours = C / (peak_flops × MFU × 3600), and cost at $/GPU-hour. Defaults: H100 dense BF16 peak ≈ 9.89e14 FLOP/s, MFU = 0.40, $2.50/GPU-hour — all overridable kwargs.
4. `tokens_per_param` report for: GPT-3 (175e9, 300e9), Chinchilla (70e9, 1.4e12), Llama-3-8B (8e9, 15e12), Llama-3-70B (70e9, 15e12), Llama-3-405B (405e9, 15e12). One sentence per row: which regime (under/at/over Chinchilla-optimal) and the deployment logic behind it.

### Part A acceptance
- `chinchilla_optimal(5.76e23)` within 20% of (70B, 1.4T).
- `train_flops(405e9, 15e12)` ≈ 3.65e25, within 2× of Llama 3's reported ~3.8e25 — and a written sentence on why 6ND underestimates (long-context attention terms, MoE/architecture details, rejected/repeated tokens).
- You can re-derive the whole thing on paper without the file open.

## Part B — Economics (Day 7): `economics.py`

1. `training_cost(N, D, n_gpus, peak_flops, mfu, dollars_per_gpu_hour)` → wall-clock days and total dollars.
   Required runs:
   - 405B dense, 15T tokens, 16,384 H100s, MFU 0.40 vs 0.45, $2.50/hr. Report both dollar figures and the delta. Label the delta: "value of a 5-point MFU improvement on ONE run."
   - Same at $4/hr to bracket cloud pricing.
2. `decode_tokens_per_sec(model_bytes_per_gpu, kv_bytes_per_token, context, batch, hbm_bw)` — bandwidth-bound estimate: per decoding step each GPU streams (weight shard + batch·KV(context)) bytes; tokens/s/GPU ≈ batch / (bytes_streamed / HBM_bw). State the assumptions (perfect overlap, no comms, bandwidth-bound) as comments.
   Required run: 70B-class dense model, fp8 weights, 8-way tensor parallel over H100s (3.35 TB/s HBM each), GQA KV as computed on Day 4, contexts {4k, 32k, 128k}, batch {1, 8, 64}. Produce the tokens/s/GPU grid.
3. `cost_per_mtok(tokens_per_sec_per_gpu, dollars_per_gpu_hour)` — and the comparison paragraph vs. public API prices (look up current prices; account for the gap: real MFU, margins, prefill cost, failures, idle capacity).
4. Sensitivity table: cost/Mtok while toggling {fp16 vs fp8 KV cache, GQA 8 heads vs MHA 64 heads, batch 1 vs 64, context 4k vs 128k}. One sentence per row connecting the toggle to a kernel/memory-engineering decision.
5. `fleet.md` (half a page): why Anthropic-scale heterogeneity (NVIDIA GPUs + Google TPUs + AWS Trainium, per public statements) multiplies performance-engineering work: per-platform kernels/compilers (CUDA vs XLA vs Neuron), different memory hierarchies and interconnect topologies, numerics parity across platforms. End with the one-line thesis of the module: compute is the scarce input; efficiency is fungible with capex; that is why kernel engineers get hired.

### Part B acceptance
- The MFU-delta dollar figure exists and is defensible; you can reproduce the calculation orally in under 2 minutes.
- The tokens/s grid shows (and you can explain) batch-size linearity until KV streaming dominates, and the context-length penalty at large batch.
- Numbers cross-checked for sanity against at least one public source (an Epoch AI dashboard figure, a SemiAnalysis estimate, or a vendor spec sheet) with the source named in comments.

## Explicit non-goals

- No fitting of scaling-law exponents from your own training runs (that's a later module's experiment).
- No modeling of pipeline/tensor-parallel comms overhead beyond the MFU fudge factor — you'll earn the right to model that in the distributed-training module.
