# From Software Engineer to Frontier-Lab Kernel Engineer

**A 214-day, 12-hours-a-day, no-shortcuts curriculum for becoming an LLM GPU-kernel / performance
engineer capable of interviewing at and contributing to a frontier lab (target: Anthropic) —
180 days of core modules, 10 buffer days, and a 24-day consolidation-and-landing block.**

This repository is a complete study system: a roadmap, per-module lesson plans planned to the hour,
an annotated collection of the field's prior art, a capstone project ladder that doubles as an
interview portfolio, and an interview-preparation guide specific to performance/kernel roles.

---

## Who this is for

You are a competent software engineer. You can program in Python, you've touched C, you know
big-O and basic CS. You are **not** yet fluent in: matrix calculus, PyTorch internals, CUDA,
GPU microarchitecture, distributed training, or inference systems. You are willing to study
full-time — twelve hours a day, six days a week, for roughly eight months — and to do everything
**the hard way**: implement before importing, derive before memorizing, measure before claiming.

The target role is real and hiring: frontier labs employ engineers whose job is to make
transformers train and serve faster on NVIDIA GPUs, Google TPUs, and AWS Trainium — writing
and optimizing kernels (CUDA, Triton, Pallas, NKI), squeezing out memory bandwidth, overlapping
communication with compute, and turning profiler traces into landed speedups. Compute efficiency
is one of the highest-leverage jobs in AI: a 10% end-to-end speedup at frontier-lab scale is
worth an enormous amount of money and research velocity.

## The map

Total: **214 study days** (~36 six-day weeks ≈ 8 months): 180 core module days below, plus one
buffer day at every module boundary (10 days), plus the 24-day consolidation block (Module 10).
Every module has a day-by-day plan inside; the full day map is in [SYLLABUS.md](SYLLABUS.md).

| # | Module | Days | You come out able to... |
|---|--------|------|--------------------------|
| 00 | [Foundations](curriculum/00-foundations/) | 15 | do matrix calculus, reason about floating point, write cache-aware C, read production C++ |
| 01 | [LLMs from the top down](curriculum/01-llms-top-down/) | 7 | explain the whole LLM pipeline and why labs hire kernel engineers |
| 02 | [Transformers from scratch](curriculum/02-transformers-from-scratch/) | 21 | build GPT-2 from nothing; derive backprop through every layer on paper |
| 03 | [Training deep dive](curriculum/03-training-deep-dive/) | 21 | reproduce GPT-2 124M; account for every byte of training memory; debug loss spikes |
| 04 | [GPU architecture & CUDA](curriculum/04-gpu-architecture-cuda/) | 21 | write correct CUDA; read Nsight traces; predict kernel performance with roofline math |
| 05 | [Performance kernels](curriculum/05-performance-kernels/) | 21 | take a matmul to ≥85% of cuBLAS and prove every step with profiler data |
| 06 | [Triton & attention kernels](curriculum/06-triton-attention-kernels/) | 21 | implement FlashAttention-2 (fwd+bwd) yourself; write production-grade fused kernels |
| 07 | [Compilers & accelerators](curriculum/07-compilers-and-accelerators/) | 14 | work across torch.compile, XLA/JAX/Pallas, TPUs, and Trainium/NKI — not just CUDA |
| 08 | [Distributed training](curriculum/08-distributed-training/) | 21 | derive and implement every parallelism; size a training run; hit a target MFU |
| 09 | [Inference systems](curriculum/09-inference-systems/) | 18 | build a paged-KV continuous-batching inference server; reason about TTFT/TPOT ceilings |
| — | Buffer days (1 per module boundary) | 10 | catch up, write module retrospectives, close unmet gates |
| 10 | [Consolidation & landing](SYLLABUS.md#module-10--consolidation--landing-days-191214) | 24 | land the OSS contribution, publish the portfolio, run the interview final pass |

Cross-cutting material:

- **[The Method](METHOD.md)** — the daily structure, the hard-way rules, and the study system. **Read this first.**
- **[Setup](SETUP.md)** — hardware access (you will need GPU time), software environment, cost budgeting.
- **[Master reading list](resources/reading-list.md)** — the field's prior art, annotated, in reading order.
- **[Capstone project ladder](projects/README.md)** — 12 portfolio projects with numeric acceptance criteria.
- **[Interview preparation](interview/anthropic-interview-prep.md)** — role landscape, question bank with worked answers, mock screens, portfolio strategy.
- **[Syllabus](SYLLABUS.md)** — the whole 180 days on one page, week by week.

## The dependency graph

```mermaid
graph TD
    M00[00 Foundations] --> M01[01 LLMs top-down]
    M01 --> M02[02 Transformers from scratch]
    M02 --> M03[03 Training deep dive]
    M00 --> M04[04 GPU arch & CUDA]
    M03 --> M04
    M04 --> M05[05 Performance kernels]
    M05 --> M06[06 Triton & attention]
    M06 --> M07[07 Compilers & accelerators]
    M06 --> M08[08 Distributed training]
    M07 --> M08
    M08 --> M09[09 Inference systems]
    M09 --> M10[10 Consolidation: OSS landing, portfolio, interview pass]
```

Modules 00→03 build the *model* understanding; 04→06 build the *kernel* craft; 07→09 build the
*systems* breadth. Interview prep and capstones are woven throughout (each module feeds the
project ladder), and Module 10 is the explicit landing strip: the OSS contribution merged,
the portfolio published, the mock interviews done.

## Reality check, up front

- **This is a floor, not a ceiling.** 214 twelve-hour days is ~2,570 hours. That is enough to be
  a credible junior-to-mid performance engineer with a strong portfolio — comparable to a very
  intense master's degree focused on one thing. It does not make you Tri Dao. What gets you hired
  is the portfolio plus demonstrated taste: honest benchmarks, landed OSS contributions, and the
  ability to derive the transformer memory/FLOPs math cold.
- **You need GPU access.** Budget for it (see [SETUP.md](SETUP.md)). Most of modules 04–09 are
  meaningless without real hardware to profile.
- **Frontier-lab hiring is brutally selective.** Doing everything here makes you a real candidate,
  not a guaranteed hire. The fallback outcomes are still excellent: this same skill set is hired
  by NVIDIA, the inference startups, trading firms, and every serious ML platform team.
- **Nothing here is insider information.** Everything is assembled from public prior art: papers,
  docs, open-source code, and public statements. Claims about specific companies are labeled as
  public knowledge or inference.

## How to start

1. Read [METHOD.md](METHOD.md) end to end. Adopt the journal and the spaced-repetition habit on day 1.
2. Do [SETUP.md](SETUP.md): environment, accounts, GPU access plan.
3. Open [curriculum/00-foundations](curriculum/00-foundations/) and begin Day 1.
4. Track your days in `journal/` (template in METHOD.md). The journal is portfolio material too.
