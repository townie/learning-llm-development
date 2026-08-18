# Interviewing for Performance / Kernel Roles at Frontier Labs (Target: Anthropic)

Written 2026. Everything here is built from **public information plus labeled inference** — job
postings, Anthropic's published policies and blog posts, papers, and widely reported facts about
frontier-lab hiring. Nothing in this document is insider information, because we have none.

Every claim carries one of three labels when it matters:

- **[documented]** — stated publicly by Anthropic or verifiable in public sources.
- **[reported]** — widely reported/discussed publicly (candidate accounts, press), plausible but
  not officially confirmed in detail.
- **[inferred]** — our reasoned guess from the role's nature and industry norms. Could be wrong.
  Treat as planning assumptions, not facts.

Interview processes change. Re-verify against current postings and your recruiter's description
the week you interview. When this document and your recruiter disagree, the recruiter is right.

---

## 1. The role landscape at Anthropic, circa 2025–2026

Anthropic's engineering organization hires several distinct-but-overlapping performance roles.
Titles and team boundaries shift; what follows is the shape visible from public postings
**[documented]** with team-boundary details **[inferred]**.

### 1.1 Performance Engineer

The broadest title. Public postings have emphasized: making Anthropic's models train and serve
efficiently across the fleet; profiling and optimizing large distributed workloads; deep
familiarity with PyTorch and/or JAX; comfort going down the stack from Python framework code to
kernels and communication libraries; and — repeatedly and explicitly — the fact that Anthropic's
compute spans **NVIDIA GPUs, Google TPUs, and AWS Trainium** **[documented]** (the Amazon and
Google partnerships and Trainium commitments are public). Cross-platform depth is a stated
differentiator: someone who can only think in CUDA is less useful than someone who can reason
about a systolic array, an XLA compilation pipeline, and a warp scheduler with equal comfort.

What they appear to want **[documented, from posting language]**: strong low-level performance
skills (roofline reasoning, memory-hierarchy fluency, profiler literacy), strong practical
software engineering, and the ability to own an optimization end-to-end — find it in a trace,
build the fix, prove the speedup, land it in production training or serving code.

### 1.2 GPU Kernel Engineer / Kernels

The specialist version: writing and optimizing the kernels themselves. Postings and public talks
reference **CUDA, Triton, Pallas (TPU), and NKI (Trainium)** as the kernel-authoring stack
**[documented]** — note that this is exactly one language per platform plus Triton as the
portable layer. Emphases: attention and GEMM-adjacent kernels, low-precision formats (FP8 on
H100/Blackwell-class hardware; FP4/MX formats increasingly relevant on Blackwell **[documented
as industry direction]**), communication/compute overlap, and correctness discipline (a wrong
kernel that's fast is a catastrophe in training).

### 1.3 Inference

Serving Claude at scale. Public postings emphasize: throughput/latency/cost optimization,
batching and scheduling (continuous batching), KV-cache management, quantization, speculative
decoding, prefix caching, and multi-platform serving **[documented as themes]**. By 2025–2026 the
public state of the art includes disaggregated prefill/decode serving, paged KV caches, and
very long contexts (Claude has shipped 200k+ contexts; the industry has shipped 1M+), so expect
inference interviews to probe long-context and disaggregation reasoning **[inferred]**.

### 1.4 Pretraining / Training Infrastructure

Making the big runs go: distributed training systems, parallelism strategy, fault tolerance at
cluster scale, throughput debugging (stragglers, network, storage), numerics at scale (loss
spikes, low-precision training). Postings emphasize distributed-systems strength plus ML-systems
knowledge rather than kernel authorship per se **[documented as themes]**, though the boundary
with Performance Engineering is porous **[inferred]**.

### 1.5 What all of these share

From posting language across roles **[documented]**: practical coding strength ("we care that
you can build things"), low-level performance depth, PyTorch/JAX, distributed systems, and —
this is Anthropic-specific — explicit interest in your reasons for working at a safety-focused
lab. Anthropic's careers material says directly that they hire people who care about the mission
and that they don't expect everyone to arrive as an AI-safety expert **[documented]**.

### 1.6 Seniority calibration

Anthropic historically hires senior-leaning for these teams **[reported]**. Coming from this
curriculum without prior professional ML-systems experience, your realistic entry points are:
(a) a strong mid-level performance/inference role on the strength of an exceptional public
portfolio; (b) adjacent roles (tooling, infrastructure) as a beachhead; (c) a year or two at a
company doing adjacent work (inference providers, GPU cloud companies, HFT, teams contributing
to vLLM/SGLang) then lateral in. All three paths are real; (a) is rare but happens — the public
examples are people whose open-source performance work was undeniable **[inferred + reported]**.
Peer labs and the broader ecosystem (OpenAI, Google DeepMind, Meta, xAI, NVIDIA, inference
startups: Together, Fireworks, Baseten, Modal, etc.) interview on substantially the same
material, so this preparation is portable.

---

## 2. How the interviews run

### 2.1 The pipeline shape

Typical shape for these roles **[reported; details vary by role and year]**:

1. **Recruiter screen** (30 min) — background, motivation, logistics, timeline. Non-technical
   but not throwaway: a crisp two-minute story of "what I've built and why this role" matters.
2. **Technical screen** (60–90 min, sometimes a timed take-home) — practical coding. Anthropic
   has publicly said their interviews avoid LeetCode-style algorithm puzzles in favor of
   realistic engineering tasks **[documented — their careers page has said their process
   focuses on practical skills; multiple public candidate accounts describe building a small
   working system under time pressure, iterating on requirements]**. The bar is high on
   *velocity and correctness*: fluent Python, tests-as-you-go, clean incremental development
   while narrating.
3. **Onsite / virtual loop** (a day, 4–6 sessions) **[reported]**, typically including:
   - **More coding** — same practical style, harder, longer.
   - **Performance / systems deep dive** — the heart of the loop for these roles. Formats seen
     across frontier labs **[reported + inferred]**: optimize a slow PyTorch training loop live;
     implement or optimize a kernel (Triton or CUDA); "here's a profiler trace / training log,
     find the problem"; roofline reasoning on the fly; "how would you make this model train 20%
     faster" open-ended design.
   - **ML knowledge** — transformer math from memory: parameter counting, FLOPs counting,
     memory accounting, KV-cache sizing, why architectural choices exist (§4 below).
   - **System design** — design an inference service / a training system / a benchmarking
     harness, with numbers.
   - **Values / behavioral** — see §5. At Anthropic this is a genuine gate **[documented — they
     say mission alignment matters in hiring]**.
4. **References, team matching, offer.** End-to-end timelines of 3–6 weeks are typical when the
   process moves well **[reported]**.

### 2.2 What "no LeetCode" actually means

It does **not** mean easy. It means the axis of difficulty is different: instead of "find the
clever invariant", it's "build a correct, working thing — often multi-file, with evolving
requirements — fast, and keep it clean while you go." Public candidate accounts of Anthropic's
coding screens consistently describe practical tasks with staged requirements under real time
pressure **[reported]**. Train for it by: building small systems (a rate limiter, a batching
queue, a token-bucket scheduler, a simple cache with eviction) in 45–60 minutes each, with
tests, while talking out loud. Your Module 09 inference-server work is nearly ideal preparation.

### 2.3 The performance deep dive: what's being scored

Across every format, interviewers for these roles are scoring **[inferred, but confidently]**:

- **Do you measure before you optimize?** The candidate who immediately says "first I'd check
  whether we're compute-, memory-, or overhead-bound, here's how" outperforms the candidate who
  jumps to "I'd fuse the kernels."
- **Can you do the arithmetic?** Bandwidth × time = bytes. FLOPs / peak = lower-bound time.
  If you can't produce numbers, you can't rank hypotheses.
- **Do you know what's big and what's small?** ns for L2, µs for kernel launch, ms for a
  collective, GB/s vs TB/s. Order-of-magnitude fluency is the tell of real experience.
- **Honesty under uncertainty.** Saying "I don't remember H200 bandwidth exactly — it's HBM3e,
  so call it ~5 TB/s and I'll carry that" is a *good* answer. Bluffing precise numbers you
  don't have is a fail signal.

### 2.4 AI-assisted interviews

Anthropic publicly updated its stance on AI use in hiring during 2025: after initially asking
candidates not to use AI on applications, they moved to permitting/encouraging Claude use in
parts of the process, with interviews designed to still measure the candidate's own
understanding **[documented in broad strokes — Anthropic discussed this publicly; exact rules
per interview vary, so ask your recruiter what's allowed in each session]**.

How to prepare honestly for a Claude-allowed session:

- **Practice the pairing workflow now.** Do your mock screens twice: once solo, once with Claude.
  The with-Claude skill is real and distinct: decomposing the task into verifiable chunks,
  writing precise prompts, *reading the generated code critically*, and testing it before
  trusting it. Interviewers can see the difference between someone who directs an assistant and
  someone who pastes and prays **[inferred]**.
- **Expect "explain it" follow-ups.** The obvious interview design (and one Anthropic has
  publicly gestured at) is: use whatever tools you like, then defend every line. If you can't
  explain why the generated kernel is correct, tool access hurt you.
- **Never violate the stated rules.** If a session is designated no-AI, treat that as absolute.
  A lab whose values interview is real will treat covert AI use as disqualifying — and they are
  better positioned than anyone on earth to detect it.

---

## 3. The technical bar, concretely

For the deep-dive sessions, you should walk in with the following **cold** (all built in
Modules 02–09; this is the consolidation list):

**Hardware numbers (memorize this table; update it when you interview):**

| Chip | BF16 dense | FP8 dense | HBM | Bandwidth | Notes |
|------|-----------|-----------|-----|-----------|-------|
| A100 SXM | 312 TF/s | — | 80 GB | ~2.0 TB/s | fp16 same as bf16 |
| H100 SXM | 989 TF/s | 1979 TF/s | 80 GB | ~3.35 TB/s | NVLink 900 GB/s |
| H200 | 989 TF/s | 1979 TF/s | 141 GB | ~4.8 TB/s | same compute, more HBM |
| B200 | ~2.25 PF/s | ~4.5 PF/s | 192 GB | ~8 TB/s | FP4 ~9 PF/s dense; NVLink5 1.8 TB/s |
| TPU v5p | 459 TF/s (bf16) | — | 95 GB | ~2.77 TB/s | ICI 3D torus |
| Trainium2 | ~650 TF/s (bf16, per chip, approx) | yes (fp8) | 96 GB | ~2.9 TB/s | NeuronLink |

(NVIDIA figures are dense, non-sparsity numbers — always say "dense" out loud; marketing sheets
quote 2× sparse numbers. Non-NVIDIA figures are approximate public numbers; verify current ones
before interviewing.)

*Sources: re-verify every figure against the vendor's spec sheet before interviewing — NVIDIA
datasheets/whitepapers for A100/H100/H200/B200, Google Cloud TPU docs for v5p, AWS Neuron docs for
Trainium2; Trainium2's bf16 number in particular is approximate/reported, not from a published
datasheet.*

**Derivations you can do on a whiteboard in ≤5 minutes each:**
parameter count of a given transformer config; FLOPs/token ≈ 2N forward, 6N training and where
attention's O(L) term starts to matter; KV cache bytes/token; decode-latency lower bound from
weights+KV bytes over bandwidth; prefill-latency lower bound from FLOPs over peak; ridge point
(peak FLOPs ÷ bandwidth) and where a given GEMM shape sits; ring all-reduce cost
2·(p−1)/p·bytes/bw; training memory (weights, grads, Adam states, activations) with and without
ZeRO/FSDP sharding; MFU from a log line. Worked examples in §4 and in
[`practice-problems.md`](practice-problems.md).

**Systems fluency:** TP/PP/DP/FSDP/EP/CP trade-offs with communication volumes; continuous
batching and paged KV; prefill/decode disaggregation; speculative decoding math; MoE routing and
all-to-all; FP8 scaling recipes (delayed vs current scaling, per-tensor vs block/MX);
determinism sources; failure modes at cluster scale.

---

## 4. ML-knowledge worked examples (the arithmetic they will ask)

These four are the canonical family. Do them with real numbers until the pattern is reflexive.
The question bank has 30 more.

### 4.1 Parameter counting: Llama-3.1-70B from its config

Config: L=80 layers, d=8192, 64 query heads × head_dim 128, **8 KV heads (GQA)**, FFN d_ff=28672
with SwiGLU (three matrices), vocab 128,256, untied embeddings.

Per layer:
- Attention: W_Q is d×d = 8192² = 67.1M. W_K, W_V are d×(8·128)=8192×1024 = 8.4M each (GQA —
  this is the step people miss). W_O is d×d = 67.1M. Subtotal ≈ 151.0M.
- MLP (SwiGLU = gate, up, down): 3 × 8192 × 28672 = 3 × 234.9M = 704.6M.
- RMSNorm ×2: 2 × 8192 ≈ 0.02M. Negligible.
- **Per layer ≈ 855.6M** → × 80 layers = **68.4B**.

Embedding + output head: 2 × 128,256 × 8192 = 2 × 1.05B = 2.1B.

**Total ≈ 70.5B.** ✓ (Matches the advertised 70.6B within rounding.)

Rules of thumb to state: per-layer params ≈ 12d² for MHA+4d MLP; SwiGLU with d_ff=3.5d gives
~4d² attention (less with GQA) + 10.5d² MLP; embeddings matter only for small models.

### 4.2 FLOPs: training cost and the 6ND rule

Forward pass ≈ 2N FLOPs/token (every parameter participates in one multiply-accumulate = 2
FLOPs). Backward ≈ 2× forward. **Training ≈ 6N FLOPs/token.**

Attention scores add 4·L·d·L_ctx FLOPs per token forward (QKᵀ and A·V, one MAC = 2 FLOPs
each), so 12·L·d·L_ctx in training. For 70B at 8k context: 12 × 80 × 8192 × 8192 ≈ 6.4e10 vs
6N ≈ 4.24e11 per token — about **15%**, already non-negligible. Since N ≈ 12·L·d² for this
architecture class, the ratio ≈ L_ctx/(6d): attention FLOPs *equal* parameter FLOPs at
L_ctx ≈ 6d ≈ 49k tokens for this model, and dominate ~20× at 1M context. Knowing this ratio
rule (ctx/6d) cold is worth real interview points.

Worked: Llama-3.1-70B trained on 15T tokens ⇒ 6 × 70.6e9 × 15e12 ≈ **6.4e24 FLOPs**. On 16,384
H100s at 40% MFU: 16384 × 989e12 × 0.4 = 6.48e18 FLOP/s ⇒ ~9.8e5 s ≈ **11.4 days per epoch of
that budget** — actually 6.4e24 / 6.48e18 ≈ 9.9e5 s ≈ 11.4 days. Sanity-check habit: always end
with a "does this look like a real training run?" check (it does; public runs of this class took
weeks including restarts).

### 4.3 Memory accounting: training and inference

**Training, mixed-precision Adam, per parameter:** bf16 weights (2) + bf16 grads (2) + fp32
master weights (4) + fp32 Adam m (4) + fp32 Adam v (4) = **16 bytes/param** (some stacks keep
fp32 grads: 18–20). 70B model ⇒ 1.13 TB of state before activations ⇒ *must* be sharded (ZeRO-3
/FSDP over 64 GPUs ⇒ ~18 GB/GPU of state). Activations: per token per layer ≈ (roughly)
15–34 × d bytes depending on recomputation choices; with full activation checkpointing you store
only layer inputs (2·d bytes/token/layer) and pay ~33% more compute.

**Inference:** weights (N × bytes/param) + KV cache + activations (small). KV per token =
2 × L × n_kv × head_dim × bytes. For Llama-3.1-70B fp16: 2 × 80 × 8 × 128 × 2 = **320 KiB/token**
(fp8 KV: 160 KiB). Batch 64 × 8192 ctx: 64 × 8192 × 320 KiB = **160 GiB** — exceeds any single
GPU; this single number is why paged KV, GQA, KV quantization, and MLA exist. Compare: MHA (64
KV heads) would be 2.56 MiB/token — 8× worse; DeepSeek-V3-style MLA compresses to ~70 KiB/token
class **[documented in the DeepSeek-V3 report, arXiv:2412.19437]**.

### 4.4 Decode latency: 70B in fp8 on H100s

Question: "Lower-bound the per-token decode latency for a 70B dense model, fp8 weights, batch 1,
8k context, on H100."

Decode at batch 1 is memory-bound: every generated token must stream all weights + this
sequence's KV once. Weights: 70.6 GB (fp8 = 1 byte/param). KV at 8k, fp8: 8192 × 160 KiB ≈
1.3 GB. Total ≈ 72 GB per token.

- Single H100 (80 GB — it barely fits, no headroom; unrealistic but a fine bound):
  72 GB ÷ 3.35 TB/s ≈ **21.5 ms/token ⇒ ~46 tok/s** ceiling.
- TP=4: 18 GB/GPU ⇒ 5.4 ms of HBM time, plus 2 all-reduces × 80 layers of a batch-1 activation
  (8192 fp8/bf16 values — tiny, so you pay *latency* not bandwidth: 160 collectives × ~5–10 µs
  ≈ 1–1.6 ms over NVLink). ⇒ **~6.5–7 ms/token, ~145 tok/s** per replica. Real systems land at
  60–80% of these ceilings.

State the moral unprompted: batch-1 decode wastes ~99% of the FLOPs (arithmetic intensity ≈ 2
FLOPs/byte vs ridge ≈ 590 for fp8 on H100), which is why serving batches aggressively and why
speculative decoding (turning 1 memory pass into k verified tokens) works.

### 4.5 MFU from a training log

Log: `8.03B model | 512 × H100 | 4.61M tokens/s global | bf16`.
Per-GPU: 4.61e6/512 = 9,004 tok/s. FLOPs/token = 6 × 8.03e9 = 48.2 GF. Achieved = 9004 × 48.2e9
= 4.34e14 = 434 TF/s. Peak bf16 dense = 989 TF/s. **MFU = 43.9%.** Say the definitional caveats
out loud: MFU uses the theoretical 6N (no recompute credit — recomputation *lowers* MFU even
though HFU rises), dense peak, and model FLOPs only. Good H100-era dense-model MFU: ~35–45%;
>50% is exceptional; <25% means something is broken (or it's MoE/long-context where lower MFU is
structural).

---

## 5. The values / behavioral interview

### 5.1 Why it's different at Anthropic

Anthropic states publicly that it is a safety-focused company and that mission alignment matters
in hiring **[documented]**. Treat this interview with the same seriousness as the kernel one.
The goal is not to perform enthusiasm; it is to demonstrate that you have actually engaged with
what the company believes and reached your own position.

### 5.2 Required reading (do this properly — several evenings)

1. **"Core Views on AI Safety: When, Why, What, and How"** (Anthropic, 2023, on their site) —
   the closest thing to a company thesis: why they think transformative AI may come soon, why
   safety is unsolved, and why they build frontier models at all ("you can't do safety research
   on models you don't have" is the argument — engage with it, including its critics).
2. **The Responsible Scaling Policy (RSP)** — the ASL framework: capability thresholds trigger
   required safeguards. Know the structure, not every clause.
3. **Constitutional AI (arXiv:2212.08073)** — the technique: critique-and-revision supervised
   phase + RLAIF against a written constitution. Be able to sketch it.
4. Skim: Anthropic's interpretability line (e.g., "Scaling Monosemanticity", 2024) and their
   published takes on model welfare/economic impacts — not to recite, but so the landscape is
   familiar.

### 5.3 Questions to have real answers for

- Why a safety-focused lab, and why does *performance engineering* serve that mission? (A real
  answer exists: compute efficiency determines how much safety research, interpretability, and
  evaluation the lab can afford; inference efficiency determines whether the safest model is
  also the cheapest to deploy. Say it in your own words, only if you believe it.)
- What in Anthropic's public positions are you unsure about? (Prepared, honest disagreement is
  a strength. "I'm not fully convinced the race dynamics argument nets out positive, here's my
  reasoning, here's what would change my mind" is a strong answer *if it's yours*.)
- Standard behavioral evidence: a time you were wrong publicly and corrected; a conflict about
  a technical direction; the accomplishment you're proudest of and *your specific role*; a time
  you shipped something you weren't proud of and what you did.
- "What would you do if asked to ship an optimization you believed compromised a safety
  property?" — think this through beforehand; the honest answer involves escalation paths and
  the RSP, not heroics.

### 5.4 What not to do

Don't recite EA/safety vocabulary you don't use naturally. Don't claim to have always cared
about AI safety if you haven't. Don't trash-talk other labs. The interviewers do this every
week; calibrated honesty is the only strategy that works, and it is also the right thing to do.

---

## 6. Portfolio strategy: making this curriculum legible

### 6.1 Which artifacts to surface (pick 4–6, not 15)

Priority order for performance/kernel roles:

1. **Your FlashAttention implementation** (Module 06) — fwd+bwd, benchmarked against FA-2/FA-3
   on named hardware, with the honest gap analysis.
2. **Your GEMM ladder** (Module 05) — naive → tiled → tensor-core, with the %-of-cuBLAS table
   per shape and Nsight screenshots.
3. **Your inference server** (Module 09) — paged KV + continuous batching, with a
   throughput/latency curve vs vLLM on one model. Losing to vLLM by 2× *with a correct
   explanation of why* is a strong artifact.
4. **One cross-platform piece** (Module 07) — the same kernel in Triton and Pallas (or NKI),
   with a paragraph on what the platforms made easy/hard. Rare signal, Anthropic-relevant.
5. **A distributed-training writeup** (Module 08) — MFU you achieved, what limited it, one
   fixed straggler/overlap story with traces.
6. **One upstream OSS contribution** (§6.3).

### 6.2 How to write about performance work credibly

The genre has rules. Violating them marks you as a tourist:

- **Name the hardware and software exactly.** "H100 SXM 80GB, CUDA 12.4, torch 2.5.1, driver
  550.x, lock clocks noted" — reproducibility details are the credential.
- **Honest baselines.** Compare against the *strong* baseline (cuBLAS, FA-3, vLLM), not your
  own naive version only. Never benchmark your fp16 kernel against someone's fp32.
- **Tables and rooflines, not adjectives.** Every claim is a number in a table: shape, dtype,
  achieved TF/s or GB/s, % of peak, % of reference. Include a roofline plot with your kernel
  as a point — it proves you know *why* it's fast.
- **Report the misses.** "I plateaued at 78% of cuBLAS on K=512; Nsight shows shared-memory
  bank conflicts in the epilogue I couldn't eliminate" is the most senior sentence in any
  writeup.
- **Methodology hygiene:** medians over ≥100 iterations after warmup, CUDA events or Nsight
  (never `time.time()` around async launches), fixed clocks or reported variance, correctness
  checks vs reference with stated tolerances.

### 6.3 OSS contributions as signal

A merged performance PR in a project the interviewer's team actually uses is worth more than
any certificate. Targets, in rough order of accessibility:

- **Liger-Kernel** (github.com/linkedin/Liger-Kernel) — Triton kernels for LLM training;
  small surface area, welcoming to new kernel contributors.
- **vLLM** (github.com/vllm-project/vllm) and **SGLang** (github.com/sgl-project/sglang) —
  serving engines; start with "good first issue"/perf-bench issues, graduate to kernel or
  scheduler work. High visibility.
- **FlashAttention** (github.com/Dao-AILab/flash-attention) — harder to land, but even
  benchmarking/head-dim-support issues teach a lot.
- **PyTorch / Triton themselves** — deepest signal, slowest to land.

Strategy: pick **one** project, spend 2–3 weeks reading its perf-critical paths, reproduce an
open performance issue, post the profile in the issue, then PR the fix. One merged,
benchmarked PR beats ten drive-by doc fixes.

### 6.4 The "do the work publicly" path

- **Blog** every capstone (your own site; cross-post the good ones). Target: the writeup you
  wish had existed when you started the module.
- **GPU MODE** — join the Discord, do the lectures' problem sets, and climb the kernel
  leaderboard; a top placement on a named kernel is a public, ranked, cheat-resistant
  credential and the community is exactly the hiring pool for these roles.
- **KernelBench** (github.com/ScalingIntelligence/KernelBench) problems as practice with
  publishable results.
- Answer performance questions in vLLM/SGLang/PyTorch issue trackers. Interviewers do read
  GitHub histories **[inferred, safely]**.

---

## 7. Application logistics

- **Referrals help but are not required** **[reported; true industry-wide]**. The GPU MODE
  community, OSS maintainers you've worked with, and meetups are legitimate referral paths that
  don't require knowing anyone today. A cold application with an undeniable portfolio gets read
  at Anthropic **[reported — they've said applications are human-reviewed; verify current
  process]**.
- **The application itself:** Anthropic's postings often include short essay-ish questions
  (why Anthropic, notable work). Write these yourself, specifically, with links to your two
  best artifacts. Follow their stated AI-use policy for applications exactly — it has changed
  over time and is printed on the posting **[documented that a policy exists; check current]**.
- **Timeline:** expect ~3–6 weeks from screen to offer when things move **[reported]**;
  concurrent processes at peer companies are normal and improve your negotiating position —
  be transparent with recruiters about timelines (not numbers) when asked.
- **Compensation:** frontier-lab performance roles are among the best-paid IC engineering jobs
  in the world; use public aggregate data (levels.fyi) to calibrate, and don't negotiate
  against yourself in the recruiter screen.
- **If you're rejected:** the standard re-application window is ~12 months **[reported;
  verify]**. The plan in that case is written above: adjacent industry role or heavy OSS for a
  year, then reapply with the portfolio a year stronger. Multiple current frontier-lab
  engineers took exactly that path **[reported]**.

---

## 8. Final-week checklist

- [ ] Hardware-numbers table (§3) re-verified against current spec sheets and memorized.
- [ ] All 30 questions in [`practice-problems.md`](practice-problems.md) done cold, out loud, ≤4 min each.
- [ ] All 4 mock screens passed under honest conditions (once solo, once with Claude).
- [ ] Core Views + RSP re-read; your three values-interview stories rehearsed out loud once.
- [ ] Portfolio page: 4–6 artifacts, each with a one-line numeric claim and a link.
- [ ] Asked the recruiter: exact session formats, AI-use rules per session, what to install.
- [ ] Sleep. Fluency degrades faster than knowledge.
