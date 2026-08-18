# Syllabus — the whole program on one page

**214 twelve-hour study days ≈ 36 six-day weeks ≈ 8 months.**
That is: **180 module days** (day-by-day plans live in each module's README) + **10 buffer days**
(one at each module boundary) + a **24-day consolidation block** (Module 10) for landing the OSS
contribution, the public portfolio, and the interview final pass.

Day numbers below are *study days* (Sundays off, not counted). Buffer days are real schedule,
not decoration: straggler exercises, the module retrospective (a public-facing README for that
module's deliverable repo), and unmet self-assessment items go there. Module 00's "2-day maximum
overflow" rule generalizes: if a module's gates are still unmet after its buffer day, take at most
one more day, write down exactly what's unmet, and move on — the consolidation block is the
backstop for closing gates.

## Day map

| Days | What | Gate to move on |
|------|------|-----------------|
| 1–15 | **Module 00 — Foundations** | cache-blocked C matmul ≥10× naive, ≥30% single-thread OpenBLAS @ N=2048; autograd engine passes gradient checks |
| 16 | buffer + M00 retrospective | |
| 17–23 | **Module 01 — LLMs from the top down** | BPE tokenizer matches tiktoken cl100k token-for-token; scaling/economics calculator done; "State of the Field" briefing written from memory |
| 24 | buffer + M01 retrospective | |
| 25–45 | **Module 02 — Transformers from scratch** | GPT-2 124M reproduced (HellaSwag parity); MoE + MLA implemented and gradient-checked; C forward pass matches llm.c |
| 46 | buffer + M02 retrospective | |
| 47–67 | **Module 03 — Training deep dive** | GPT-2 124M ≤3.28 val loss on budget with training report; memory equation derived and verified against profiler |
| 68 | buffer + M03 retrospective | |
| 69–89 | **Module 04 — GPU architecture & CUDA** | SGEMM ladder ≥70% cuBLAS fp32; every kernel has a pre-registered roofline prediction vs measured table |
| 90 | buffer + M04 retrospective | |
| 91–111 | **Module 05 — Performance kernels** | fp32 GEMM ≥90% cuBLAS; tensor-core HGEMM ladder; Hopper TMA+WGMMA GEMM ≥60% cuBLAS bf16 (≥80% stretch); memory-bound suite ≥90% peak BW |
| 112 | buffer + **calibration checkpoint 1**: post GEMM worklog to GPU MODE for critique | worklog posted; feedback triaged |
| 113–133 | **Module 06 — Triton & attention kernels** | FlashAttention-2 in Triton: fwd within ~20%, bwd ≥60% of official flash-attn on target shapes; fused cross-entropy; paged-decode kernel |
| 134 | buffer + **calibration checkpoint 2**: publish the FlashAttention worklog publicly | published; review requested |
| 135–148 | **Module 07 — Compilers & accelerators** | RMSNorm four ways (CUDA/Triton/Pallas/NKI) with written comparison; nanoGPT torch.compile audit with every graph break accounted for |
| 149 | buffer + M07 retrospective | |
| 150–170 | **Module 08 — Distributed training** | ring all-reduce from P2P ops matches theory; minimal FSDP + Megatron TP block; 1B multi-GPU run ≥38% MFU (A100) / ≥33% (H100) with overlap-trace postmortem |
| 171 | buffer + M08 retrospective | |
| 172–189 | **Module 09 — Inference systems** | nanovLLM (paged KV + continuous batching) benchmarked vs vLLM with every gap explained; speculative decoding losslessness verified statistically |
| 190 | buffer + M09 retrospective | |
| 191–214 | **Module 10 — Consolidation & landing** (below) | |

## Module 10 — Consolidation & landing (days 191–214)

The tail is part of the program. Job outcomes are decided here.

| Days | Focus |
|------|-------|
| 191–197 | **OSS landing.** Drive the Project 11 contribution (started back in Module 08/09) to merged: respond to review, re-benchmark, split the PR if asked. In parallel: close any module gates deferred to the backstop (the Hopper ≥80% stretch belongs here if you want it). |
| 198–205 | **Portfolio (Project 12).** The public writeup series: the GEMM journal, the FlashAttention journal, the nanovLLM gap analysis. Polish every curriculum repo README to hiring-manager standard: benchmark tables, roofline plots, honest baselines, methodology notes. |
| 206–214 | **Interview final pass.** Work `interview/anthropic-interview-prep.md` end to end: question bank re-derivations from memory, the four 4-hour mock screens under real timing, re-verify the hardware table against current vendor spec sheets, **at least two mock interviews with a live human** (calibration checkpoint 3 — a peer from GPU MODE, or paid), then applications and referral outreach. |

## Standing weekly rhythm (all 36 weeks)

- **Mon–Sat:** curriculum days per the map above. **Sunday:** off + 30-min reconcile-and-replan (METHOD.md §4).
- **Daily:** Anki (30–45 min), journal entry, tomorrow's plan.
- **Weekly:** one explain-aloud recording; from Module 06 onward, one PR-read summary from a serious repo (vLLM/SGLang/flash-attention/Liger/torchtitan).

## Logistics that must be scheduled ahead (don't discover these late)

| When | Action |
|------|--------|
| Day 1 | Environment + accounts per SETUP.md; billing alarms on every cloud account |
| Day ~80 (mid-M04) | Decide the module 05–06 H100 rental plan; pre-book if using a reserved provider |
| Day ~91 (start of M05) | **Apply to Google TPU Research Cloud** — approval lead time is weeks; you need it by Module 07 |
| Day ~135 (start of M07) | Spin up the AWS account/quota for a `trn1.2xlarge` (Trainium) — quota requests take days |
| Day ~144 (late M07) | Reserve the multi-GPU node (4–8× A100/H100 SXM) for Module 08's hands-on weeks |
| Day ~150 (start of M08) | Pick the Project 11 target repo and issue; introduce yourself in its dev channel |

## External calibration checkpoints (non-negotiable)

Self-grading drifts. Three points where outside eyes are mandatory before proceeding:

1. **Day 112** — GEMM optimization worklog posted to GPU MODE for critique before Module 06 begins.
2. **Day 134** — FlashAttention worklog published (blog or long-form post) with review requested.
3. **Days 206–214** — at least two live human mock interviews, recorded, before any application goes out.

If a checkpoint's feedback says you're not where the gates claim you are, believe the feedback,
not the gates: schedule the gap into the consolidation block and adjust applications accordingly.
