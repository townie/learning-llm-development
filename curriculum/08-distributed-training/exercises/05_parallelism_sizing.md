# Exercise 05 — The Two Cluster Designs (day 16)

Using `sizing/planner.py` (validated against your own measured runs first), produce two defensible training-run designs. These documents are portfolio pieces and interview rehearsals: every number must have a visible derivation, every choice a stated alternative it beat.

## Design A — 70B dense on 1024 H100s

**Given:** Llama-70B shapes (h=8192, 80 layers, 64 heads / 8 kv-heads GQA, h_ff=28672 SwiGLU, V=128k), s=8192, global batch 16M tokens, bf16 params/compute with fp32 Adam master states. Cluster: 128 nodes × 8 H100-SXM-80GB, NVLink4 (900 GB/s/GPU), 8 × 400 Gb/s NDR IB per node, rail-optimized 2-level fat tree, no SHARP (then: with SHARP, as a variant).

**Deliver:**
1. Chosen (dp, tp, pp, v, m, microbatch size, ZeRO stage on the dp axis, recompute policy) with the constraint checklist applied line by line (t | heads and kv_heads; p | 80 ± imbalance note; m vs bubble; global batch identity dp·m·b_micro·s = 16M tokens).
2. Per-GPU memory table: params, grads, optimizer, activations (Korthikanti formulas, with your recompute policy), buffers/fragmentation allowance. Must fit in 80 GB with ≥ 10% headroom. Show one *rejected* config that OOMs and one that fits but wastes.
3. Per-step comm table: for each parallelism axis — collective type, bytes, fabric it rides, α–β time estimate, overlappable? (with what). Identify the single largest comm term.
4. Bubble fraction from your simulator for the chosen (p, v, m).
5. Predicted step time and MFU with the three biggest loss terms quantified (e.g. bubble X%, exposed DP all-gather Y%, kernel efficiency Z%). State MFU with your day-15 flags (model FLOPs, attention counted).
6. Reconciliation vs Llama-3 §3.3: their TP/CP/PP/DP choices and MFU at comparable scale; explain every divergence between your design and theirs (their s and batch differ — normalize before comparing).
7. Variants, one paragraph each: (a) SHARP enabled — which term shrinks, new MFU; (b) ZeRO-3/FSDP instead of ZeRO-1+TP+PP — where the 3Ψ bites at dp across nodes; (c) s=32768 with CP — pick c, recost.

## Design B — ~700B MoE on 2048 H800s

**Given:** DeepSeek-V3-like shapes: 671B total / 37B active, 61 layers, MLA attention (treat as ~dense-attention-equivalent FLOPs for sizing; note the KV memory win), 256 routed experts + 1 shared, top-8, node-limited routing ≤ 4 nodes, fp8 forward/backward GEMMs with bf16/fp32 where DSV3 keeps them. Cluster: 256 nodes × 8 H800 (NVLink ~400 GB/s effective — the export-limited part — and reduced IB; state your assumed NIC config).

**Deliver:**
1. The EP-centric design: (ep, pp, dp, m) with DualPipe; justify **why no TP** from the numbers (37B active in fp8/bf16 sharded over pp×ep×zero — show it fits; TP's per-layer all-reduces on nerfed NVLink cost what?).
2. MoE comm: per-layer all-to-all bytes per rank (top-8, h=7168), dispatch+combine, fwd+bwd; time on NVLink within node + IB across ≤ 4 nodes; what fraction DualPipe must hide, and the compute time available to hide it (per-microbatch expert GEMM time — grouped GEMM at your Module 05-informed efficiency).
3. Memory table per GPU as in Design A (don't forget expert params dominate: 671B/ep-sharded; plus DualPipe's 2× stage params).
4. Load-balancing risk analysis: expected all-to-all skew with aux-free balancing, capacity headroom you'd provision.
5. Reconciliation vs the DSV3 report's actual config and their reported GPU-hours (2.788M H800-hours for pretraining): back out their effective MFU from 6·37e9·14.8e12 FLOPs (state fp8-peak vs bf16-peak accounting explicitly — this is exactly the honesty drill) and compare to your prediction.

## Cross-platform page

Re-cost Design A on a TPU v5p pod slice (state assumed chip count): which axes map to the 3D torus dims, what replaces the IB fat-tree terms (ICI all-reduce on a torus — scaling-book formulas), where the design *changes* (e.g. larger practical "TP" domains, no rail-optimization concept, per-chip HBM differences). One page, quantitative for the two biggest comm terms. One paragraph on Trainium2: NeuronLink intra-node, EFA inter-node, what stays the same in the math.

## Acceptance criteria

- Every table cell traceable to an equation in `sizing/equations.md` or a measured constant (your α, β fits; your kernel-efficiency numbers from Module 05).
- The planner reproduces both designs' predictions programmatically from config files checked into `sizing/`.
- A 15-minute recorded whiteboard run-through of Design A from memory, self-graded against the doc.
- Both reconciliation sections engage with the published numbers (no "close enough" — quantify every gap or mark it honestly unexplained).
