# Interview Preparation — Performance / Kernel Engineering at Frontier Labs

**This is a reference module, not a day-planned one (0 scheduled days of its own).** You use it in
two modes: continuously (the drills and question bank feed your daily 1800–1900 drill block from
Module 03 onward) and intensively (the final pass, which lives in the second half of the "Module
10: Consolidation & landing" block — days 191–214 in SYLLABUS.md, with days 206–214 as the
interview final pass — before you apply).

## Why this module exists

Everything else in this curriculum builds ability. This module converts ability into a signed
offer. Frontier-lab performance interviews are unusual: they are less about algorithm puzzles and
more about whether you can do transformer arithmetic on a whiteboard without hesitation, reason
from a roofline in real time, debug a slow or broken system while narrating your thinking, and
write working code fast. Those are trainable skills distinct from the underlying knowledge — a
person who *can* derive KV-cache sizing in ten quiet minutes will still fail the interview if it
takes ten minutes. The question bank here is a fluency trainer: the target is correct answers,
out loud, with arithmetic, in under five minutes each.

The second reason this module exists: for Anthropic specifically, the values interview is a real
gate, not a formality, and preparing for it honestly (reading Core Views on AI Safety, the RSP,
and the Constitutional AI paper, and forming your own actual opinions) takes deliberate time that
no other module allocates.

## Prerequisites

- Modules 00–06 completed before you use the question bank seriously (many answers assume you
  have written a GEMM and a FlashAttention kernel yourself).
- Modules 07–09 completed before mock screens and before applying.
- At least 4 capstone projects from [`projects/`](../projects/) finished with writeups — the
  portfolio strategy section assumes you have artifacts to show.

## Contents

| File | What it is |
|------|------------|
| [`anthropic-interview-prep.md`](anthropic-interview-prep.md) | The main guide: role landscape at Anthropic and peer labs, how the interview process runs, ML-knowledge worked examples (parameter/FLOPs/memory/KV arithmetic), values-interview prep, portfolio strategy, application logistics, AI-assisted interview formats. |
| [`practice-problems.md`](practice-problems.md) | 30 performance-engineering interview questions with fully worked answers, plus four 4-hour mock screen simulations with rubrics. |

## Prior art & canonical resources

Resources specific to interviewing for these roles (the technical prior art lives in each
module and in [`resources/reading-list.md`](../resources/reading-list.md)):

- **Anthropic careers page and public job postings** (anthropic.com/careers). The primary source
  for what the roles actually require. Re-read the current postings for "Performance Engineer",
  "GPU Kernels", "Inference", and "Pretraining" the week you apply — requirements drift.
- **Anthropic, "Core Views on AI Safety: When, Why, What, and How"** (anthropic.com/news/core-views-on-ai-safety).
  Required reading for the values interview. Read it all, twice, and form disagreements.
- **Anthropic's Responsible Scaling Policy** (published on anthropic.com; updated over time).
  Know what ASL levels are and what the policy commits the company to.
- **Bai et al., "Constitutional AI: Harmlessness from AI Feedback"** — arXiv:2212.08073. The
  foundational Anthropic alignment technique; you should be able to sketch the RLAIF loop.
- **kipply (Carol Chen), "Transformer Inference Arithmetic"** — https://kipp.ly/transformer-inference-arithmetic/.
  The single closest public document to the arithmetic questions these interviews ask. Re-derive
  every number in it.
- **Horace He, "Making Deep Learning Go Brrrr From First Principles"** — https://horace.io/brrr_intro.html.
  The compute/memory/overhead-bound taxonomy interviewers expect you to use unprompted.
- **Pope et al., "Efficiently Scaling Transformer Inference"** — arXiv:2211.05102. Canonical
  inference-scaling analysis (TPU-flavored — useful for Anthropic's multi-platform fleet).
- **"How to Scale Your Model" (the JAX/TPU scaling book)** — https://jax-ml.github.io/scaling-book/.
  Rooflines, sharding, and inference arithmetic in the TPU idiom; excellent interview drilling
  material, especially since Anthropic runs on TPUs as well as GPUs.
- **Hugging Face, "The Ultra-Scale Playbook"** — https://huggingface.co/spaces/nanotron/ultrascale-playbook.
  Parallelism and memory accounting with real measurements; the memory-accounting sections map
  directly onto interview questions.
- **GPU MODE community** — Discord, plus lecture recordings at https://github.com/gpu-mode/lectures.
  The de-facto public square for kernel engineers; its kernel leaderboard is a legible
  do-the-work-publicly credential.
- **KernelBench** — https://github.com/ScalingIntelligence/KernelBench. Benchmark of kernel-writing
  tasks; useful both as practice material and as a shared vocabulary.
- **Chip Huyen, "Machine Learning Interviews" materials** (huyenchip.com) and her *Designing
  Machine Learning Systems* (O'Reilly, 2022). The general ML-interview landscape; use selectively —
  the systems-design framing is useful, the classical-ML parts are not your lane.
- **Jane Street / trading-firm style "explain your reasoning aloud" practice** — no specific text;
  the skill of narrating arithmetic under observation is the same one, and you train it by doing
  the question bank out loud with a timer.

## How to use the question bank (the standing drill)

From Module 03 onward, your daily 1800–1900 drill block draws from
[`practice-problems.md`](practice-problems.md):

1. Pick 2 questions you have not seen in ≥1 week. Answer **out loud, on paper, timed** (5 min cap).
2. Compare against the worked answer. Log misses in your journal.
3. Once per week, do one question at a whiteboard with no paper notes.

Final pass (the second half of the Module 10 consolidation block, days 206–214 in
SYLLABUS.md): all 30 questions cold in ≤4 minutes each; all four mock screens under real 4-hour
conditions on separate days; values-interview prep per the main guide.

## Self-assessment: you may apply when...

- [ ] You can answer any 5 randomly chosen questions from the bank, out loud, in under 20 minutes
      total, with correct arithmetic and no notes.
- [ ] You can reconstruct the Llama-3.1-70B parameter count (±2%) and its KV-cache-per-token size
      from the config numbers, from memory, in under 5 minutes.
- [ ] You scored ≥ "hire" on all four mock screens under honest 4-hour conditions (graded against
      the rubrics by you-one-week-later or a peer, not by you-that-evening).
- [ ] You have ≥4 portfolio writeups that pass the credibility checklist in the main guide
      (honest baselines, hardware specified, profiler evidence, reproduction commands).
- [ ] You can speak for 10 minutes about why you want to work at a safety-focused lab without
      reciting anyone else's words, and you can name one thing in Anthropic's public positions
      you are unsure about or disagree with, and defend the disagreement.

## Common pitfalls

- **Grinding LeetCode.** Anthropic has publicly said their coding interviews are practical, not
  puzzle-based. The failure mode they screen for is "can't build working software quickly", not
  "doesn't know the trick". Practice building small correct systems fast, under a timer.
- **Knowing the material but not at conversation speed.** Interviews price fluency. If deriving
  decode latency takes you 15 quiet minutes, you don't have it yet.
- **Memorizing answers instead of derivations.** Interviewers perturb the question ("same model,
  but on a B200", "same kernel, but fp8"). Only the derivation transfers.
- **Faking the values interview.** Experienced interviewers detect recited talking points
  immediately. Genuine engagement — including honest uncertainty and disagreement — reads far
  stronger than polished agreement.
- **A portfolio of unbenchmarked code.** "I wrote a FlashAttention kernel" is noise. "My kernel
  hits 61% of FA-2 on H100 head_dim=128, here's the Nsight table and the three things I couldn't
  fix" is signal.
- **Treating the AI-assisted interview as a threat.** If the format allows Claude, the skill being
  measured is directing and verifying AI-produced work. Practicing *without* assistance and then
  being handed an assistant on the day is a plan to look slow.
