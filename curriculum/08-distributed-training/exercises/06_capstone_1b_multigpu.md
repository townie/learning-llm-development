# Exercise 06 — Capstone: ~1B Model, Multi-GPU, Your Own FSDP+TP, Target MFU (days 19–21)

Train a ~1B-parameter model on a rented 8-GPU node with a parallelism stack you assembled yourself, hit a numeric MFU bar, and produce a postmortem whose every claim is trace-backed.

## Fixed parameters

- **Model:** Llama-style, 1.0–1.4B params. Reference config: h=2048, 24 layers, 16 heads, 8 kv-heads (GQA), SwiGLU h_ff=5504, V=32000 (or your Module 03 tokenizer's 50k — recompute the FLOPs either way), RoPE, RMSNorm, s=4096, bf16 compute + fp32 Adam master states.
- **Data:** FineWeb-Edu sample (or equal-quality open corpus), ≥ 10B tokens on disk, your Module 03 loader (deterministic, resumable — the checkpoint test depends on it).
- **Hardware:** 8×A100-80GB-SXM or 8×H100-SXM, single node, NVLink. Run the day-3 `comm_bench --expect` acceptance gate + 10-min burn-in before accepting the node.
- **Stack:** PyTorch ≥ 2.6. Parallelism: **FSDP2 (`fully_shard`) + TP/SP via DTensor `parallelize_module` on a 2D DeviceMesh**, wired by you — reading torchtitan is encouraged, copying its code is not (you must be able to defend every line). Fallback if irrecoverably stuck by mid-day-20: nanotron or torchtitan configs, with the README stating exactly which parts are yours (the MFU bar still applies; the analysis bar rises to compensate).
- **Training length:** ≥ 5B tokens by end of day 21. LR schedule and hyperparameters from your Module 03 experience (document; the loss target below assumes sane choices).

## Acceptance criteria (all required)

1. **MFU:** ≥ 38% on A100 (peak 312 TFLOPs bf16) or ≥ 33% on H100 (peak 989 TFLOPs bf16), computed with your day-15 calculator (model FLOPs, attention counted, no recompute FLOPs), **sustained over a ≥ 2-hour window that includes checkpointing** — i.e. this is goodput-adjacent MFU, not a burst number. Report MFU, HFU, tokens/s/GPU, and goodput separately.
2. **Prediction ledger:** planner predictions (step time, memory, MFU) for ≥ 3 candidate configs written down *before* first node run; final doc grades predictions vs measurements with itemized error sources.
3. **Loss sanity:** final loss within your pre-registered band (from Module 03 scaling-curve reasoning for ~1B params at your token count) — a parallelism bug that silently degrades training fails the capstone even at high MFU.
4. **Overlap analysis:** Nsight Systems + Kineto/HTA on the *production* config: comm/compute overlap percentage per rank; annotated screenshots of (a) FSDP all-gather prefetch under compute, (b) reduce-scatter under backward, (c) TP collectives and their cost per layer, (d) the largest exposed-comm gap with a written explanation and either a fix or a justification for leaving it.
5. **Step-time budget closed within 5%:** measured step time = Σ {GEMM time (from kernel table, with achieved-vs-peak efficiency), attention kernels, elementwise/norm kernels, optimizer, exposed comm (itemized per collective), dataloader, Python/launch overhead, other (named)}. Each term measured independently, not backed out.
6. **Fault drill:** kill -9 a rank during the long run; torchelastic restart + DCP resume; loss continuity verified (overlay plot); downtime and lost work measured and compared to your Daly-interval prediction. Async checkpoint stall < 0.5 s per save at your interval.
7. **Determinism check:** a 100-step rerun from a checkpoint with pinned NCCL algo/proto and deterministic algorithms reproduces losses bitwise (or you document precisely which op breaks it and why you accepted that).
8. **Postmortem** (`capstone/POSTMORTEM.md`): setup & predictions; bring-up log (with the bugs); config selection evidence; the MFU-push change-log (hypothesis → trace evidence → change → ΔMFU, including the failures); all of the above analyses; limitations (single node, no IB, 1B-scale caveats); and "at 128 nodes I would..." backed by day-16 planner numbers.

## Budget guidance

~20–30 node-hours. Spend order: 1–2 h acceptance + bring-up at tiny scale; 3–4 h config search (100-step windows only); the rest split between the long run and the instrumented profiling runs. Profile with schedule-limited captures (a few steps) — a full-run nsys trace is gigabytes of nothing. If the node dies or underperforms the acceptance gate, get a different one; do not spend capstone hours diagnosing a provider's bad NVLink beyond the evidence needed for the refund email (save that evidence in the postmortem's ops appendix — it's a war story worth having).

## Stretch goals (only after all acceptance criteria pass)

- torch.compile the transformer block; report ΔMFU and compile-time cost.
- float8 GEMMs via torchao/torchtitan-style float8 linear on H100: ΔMFU and the new step-time budget (peak changes! restate MFU against fp8 peak *and* bf16 peak; the honest one is the one matching your dominant GEMM dtype).
- Async-TP (symmetric-memory micro-pipelined TP) if TP ≥ 2 made the cut: measure whether it recovers the TP all-gather exposure your trace showed.
- A second short run at dp=4 restored from the dp=8 checkpoint (DCP reshard) to prove sharding-agnostic checkpoints end to end.
