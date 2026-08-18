# The Capstone Project Ladder

**Twelve portfolio projects, ordered by difficulty, with numeric acceptance criteria.
This is where the curriculum stops being study and becomes evidence.**

---

## Why this ladder exists

Nobody at a frontier lab will ask for your course notes. They will ask: *what have you built,
what did it score, and can you defend every number in the README?* A kernel/performance engineer
is hired on demonstrated ability to (a) make specific things measurably faster, (b) explain the
mechanism of every speedup, and (c) be honest about baselines. Each project below produces a
public artifact — a repo with code, benchmarks, and an optimization journal — that you can put
in front of an interviewer and walk through commit by commit.

The ladder is also your forcing function against tutorial-hopping. Every module in the
curriculum ends in one of these projects; if the project's acceptance criteria aren't met, the
module isn't done, no matter how many chapters you read. Numbers, not vibes.

Most of these projects are **embedded in the curriculum modules** — the module lesson plans
schedule the build days. This document is the authoritative spec: goals, acceptance criteria,
what each project proves, and how to package it. Projects 11 and 12 land in the consolidation
block — days 191-214, "Module 10: Consolidation & landing" in SYLLABUS.md — in parallel with
interview prep, though Project 11 *starts* no later than the end of Module 08.

One more framing note: Anthropic's fleet (and the fleets of the other frontier labs) spans
NVIDIA GPUs, Google TPUs, and AWS Trainium. A CUDA-only portfolio is good; a portfolio that
shows you can carry a performance mindset across programming models (Project 8) is rarer and
more valuable.

## How to use this ladder

1. **Every project ships as a public Git repo** with: a README that leads with a results table,
   a `bench/` directory with runnable benchmark scripts, and a `JOURNAL.md` optimization
   journal (template below). If a result can't be reproduced by `git clone && ./bench/run.sh`
   plus documented hardware, it doesn't count.
2. **Do them in order.** Each project's prerequisites list the curriculum modules that must be
   complete. Skipping ahead produces cargo-culted code you can't defend in an interview.
3. **The acceptance criteria are gates, not suggestions.** When a number in this ladder and a
   number in a module README differ, the module README is authoritative and the discrepancy is
   a bug in this document — report it. If you miss a numeric target, the
   correct move is to profile, form a hypothesis, and iterate — that loop *is* the skill being
   trained. Only after a genuinely exhausted effort do you write up the gap honestly and move on
   (and "why I plateaued at 78% of cuBLAS and what I'd need to close it" can itself be a strong
   interview artifact — but only if the analysis is airtight).
4. **Targets are stated for reference hardware** (A100 80GB SXM or H100 SXM for GPU projects,
   a modern x86 core with AVX2+ for CPU projects). If you rent different hardware (a 4090 is a
   fine budget choice for Projects 5-7), re-derive the roofline targets for that chip and state
   them in your README. The *relative* targets (e.g. "% of cuBLAS on the same machine") transfer
   directly; absolute TFLOP/s numbers do not.
5. **Estimated days assume your full 12-hour days** and assume the prerequisite modules are
   actually complete. They include writeup time. Roughly 100-130 of the curriculum's 180 days
   are spent inside these projects; that is by design.

## The ladder at a glance

| # | Project | Needs modules | Est. days | Headline gate |
|---|---------|--------------|-----------|---------------|
| 1 | CPU cache-blocked matmul | 00 | 5 | ≥10x naive and ≥30% of single-thread OpenBLAS SGEMM at n=2048 (stretch: 50%) |
| 2 | micrograd+ (tensor autodiff engine) | 00, 02 (partial) | 6 | gradcheck ≤1e-6 rel. err (fp64); MNIST MLP ≥97% test acc |
| 3 | GPT-2 124M reproduction | 02, 03 | 10 | HellaSwag ≥0.29; ≥40% MFU on A100-class hardware |
| 4 | BPE tokenizer at production speed | 01 | 5 | exact-match vs tiktoken; within 10x of tiktoken in Python, 2.5x in Rust/C++ (optional) |
| 5 | CUDA matmul ladder | 04, 05 | 15 | ≥85% of cuBLAS fp16 TC on 4096³, Nsight-documented journal |
| 6 | Bandwidth suite (fused elementwise/reduction kernels) | 04, 05 | 7 | ≥90% of achievable DRAM BW on memory-bound kernels |
| 7 | FlashAttention-2 clone in Triton (fwd+bwd) | 05, 06 | 14 | geomean ≥85% (fwd) / ≥60% (bwd) of official flash-attn; causal + GQA |
| 8 | Same-kernel-4-ways portability study | 06, 07 | 10 | one kernel in CUDA/Triton/Pallas/NKI, ≥70% of per-platform roofline + essay |
| 9 | Toy FSDP + tensor parallel framework | 03, 05, 08 | 18 | 1B params on 8 GPUs, ≥38% MFU (A100) / ≥33% (H100), loss parity with DDP baseline |
| 10 | nanovLLM (paged-KV, continuous batching) | 06, 09 | 20 | ≥50% of vLLM offline throughput on a 7-8B model; exact greedy-match correctness |
| 11 | Landed OSS contribution | 5-10 (any two) | 15 (elapsed: weeks) | merged perf PR with before/after benchmarks in a major repo |
| 12 | Public capstone writeup series | all | 8 | 4-6 published posts; one ≥3000 words with reproducible numbers |

Total: ~133 project days, most of them scheduled inside modules 00-09; Projects 11 and 12
land in the Module 10 consolidation block (days 191-214).

---

## Benchmark honesty rules

These rules are **binding for every number you publish** in this curriculum. Frontier-lab
performance teams live and die by measurement discipline; a benchmark that flatters your kernel
is worse than no benchmark, because it teaches you the wrong mechanism and it will be
demolished in an interview. Print this list and tape it to your monitor.

1. **Lock your clocks.** GPU: `nvidia-smi -lgc <clock>` (and `-lmc` where supported) to pin SM
   and memory clocks below the boost range, so thermals don't turn your A/B test into noise.
   Record the pinned clocks in every results table. CPU: disable turbo
   (`/sys/devices/system/cpu/intel_pstate/no_turbo` or equivalent), pin the benchmark to one
   core with `taskset`, set the performance governor. If you cannot lock clocks (some cloud
   instances), interleave A/B runs (ABABAB, not AAABBB) and report variance.
2. **Warm up, then measure.** First calls pay for CUDA context creation, JIT/autotuning
   (Triton!), cuBLAS heuristic selection, page faults, and cold instruction caches. Discard at
   least 10 warmup iterations; time ≥100 iterations or ≥1 second, whichever is longer. Time GPU
   work with CUDA events (or `torch.cuda.synchronize()` + wall clock around the whole batch),
   never with un-synchronized wall clock.
3. **Decide the cache story and state it.** For a kernel whose real workload streams from DRAM
   (most of them), flush L2 between timed iterations (rotate through input buffers larger than
   L2, or write a flush kernel) — otherwise a 40 MB L2 on H100 will happily serve your "DRAM
   bandwidth" benchmark. For a kernel that genuinely runs back-to-back on resident data, hot-L2
   is the honest setting. Either is defensible; silently benefiting from the wrong one is not.
4. **Compare against the strongest baseline that exists**, configured by someone who wants you
   to lose. For matmul that is cuBLAS/cuBLASLt (right epilogue, right layout, TF32/fp16 as
   appropriate) or CUTLASS-tuned; for attention it is the official flash-attn package (correct
   version, correct flags) and cuDNN attention; for inference it is vLLM with tuned flags, not
   default `transformers.generate`; for CPU GEMM it is OpenBLAS/BLIS/MKL pinned to the same
   single thread. "2x faster than naive PyTorch eager" is a warm-up sentence, never a headline.
5. **Report a shape suite and its geomean, not your best shape.** Fix a published grid of
   shapes/sequence lengths/batch sizes *before* optimizing, report per-shape numbers plus the
   geometric mean, and never delete a shape because it embarrasses you. If your kernel loses on
   small shapes, the table says so and the analysis explains why.
6. **Report the full environment**: GPU/CPU SKU, driver, CUDA/ROCm version, library versions
   (PyTorch, Triton, flash-attn, cuBLAS), clocks, dtype, and the exact command. A number
   without its methodology is a rumor.
7. **Report variance.** Median of N runs plus min/max or a percentile spread. If run-to-run
   spread exceeds ~2%, find out why before publishing.
8. **Verify correctness before speed, every time.** A results table without an adjacent
   numerics table (max abs / rel error vs a float64 or float32 reference, over random *and*
   adversarial inputs) is inadmissible. Fast-but-wrong is a career-limiting genre of kernel.
9. **No benchmark-only code paths.** The measured configuration is the shipped configuration:
   same accumulation dtype, same bounds checks, same epilogue. If you special-case the
   benchmarked shape, say so in bold.
10. **Perf claims name the mechanism.** Every "1.3x faster" in your writeups is accompanied by
    the profiler evidence for *why* (occupancy, achieved bandwidth, instruction mix, bank
    conflicts, warp stalls). "It's faster because tiling" without an Nsight screenshot is a
    hypothesis, not a result.

## The optimization journal

Every project keeps a `JOURNAL.md`. This is the artifact interviewers care about most — it
shows how you think when the number is bad. It complements (does not replace) your daily study
log at [`journal/TEMPLATE.md`](../journal/TEMPLATE.md). One entry per optimization step:

```markdown
## Step N: <one-line name of the change>
- **Baseline:** <current number, with units and methodology reference>
- **Observation:** <what the profiler showed — the specific metric that is bad>
- **Hypothesis:** <the mechanism you believe explains it>
- **Prediction:** <the number you expect after the change, and why — commit BEFORE measuring>
- **Change:** <what you did; link to the commit>
- **Result:** <the number you got>
- **Verdict:** <prediction vs result; if wrong, what your mental model missed>
- **Evidence:** <Nsight/perf screenshot or metric dump path>
```

The **prediction-before-measurement** discipline is non-negotiable. Being wrong in the journal
is fine — it's the fastest way to fix your mental model. Publishing the journal with wrong
predictions left in is a feature: it demonstrates calibration and honesty.

---

# The Projects

---

## Project 1 — CPU cache-blocked matmul, vs OpenBLAS

**Goal.** Take single-threaded SGEMM from a naive triple loop to ≥30% of OpenBLAS on the same
core (stretch: 50%), and write up the journey as a memory-hierarchy case study.

**Prerequisites.** Module 00 (C, cache hierarchy, SIMD basics, roofline model).

**Why it's first.** Every idea in GPU matmul optimization — blocking for each level of the
memory hierarchy, register tiling, packing, vectorization, arithmetic-intensity accounting —
exists on CPU in simpler form, with better profiling tools (`perf`) and no driver between you
and the hardware. If you can't explain CPU GEMM, GPU GEMM will be incantations.

**Spec.**
- Language: C (or C++ without libraries beyond the standard one). Column-major or row-major —
  pick one and be consistent; document the choice.
- Implement, as separately benchmarkable stages: (1) naive ijk; (2) loop-order study — measure
  all six permutations and explain the ranking from cache behavior; (3) blocked/tiled for L1
  and L2 with block sizes derived from your actual cache sizes (`lscpu`, then verified by
  sweep); (4) an inner micro-kernel using SIMD intrinsics (AVX2 FMA at minimum; AVX-512 or NEON
  as your hardware dictates) with register blocking (e.g. 6x16 or 8x8 accumulator tile); (5)
  packing of A and B panels into contiguous buffers; (6) a final version organized in the
  Goto/BLIS five-loop structure.
- Benchmark suite: square n ∈ {256, 512, 1024, 2048, 4096}, fp32, plus one skinny shape
  (M=4096, N=4096, K=64) to show where blocking assumptions break.
- Baseline: OpenBLAS built or configured for exactly one thread (`OPENBLAS_NUM_THREADS=1`),
  same machine, pinned core, turbo off. Also compute and report your core's theoretical fp32
  peak (SIMD width x FMA ports x frequency) and place both your kernel and OpenBLAS on it.
- Profile each stage with `perf stat` (cycles, instructions, L1/LLC misses, FLOPs/cycle) and
  record every stage transition in the journal with prediction-first entries.

**Acceptance criteria.**
- Correctness: max rel. error vs a double-precision reference ≤ 1e-4 for all suite shapes.
- Performance: ≥10x naive and ≥ **30% of single-thread OpenBLAS** at n=2048 on the same
  machine (stretch: 50%) — the Module 00 exercise 06 gate. Still report per-shape numbers
  and the geomean over n ∈ {1024, 2048, 4096}, but the pass/fail gate is the n=2048 number.
  Naive → final speedup documented per stage.
- Writeup: a README section that derives your machine's roofline and explains, with `perf`
  numbers, why each stage helped (or didn't). A reader with your CPU model should be able to
  predict your block sizes before opening the code.

**What it proves to an interviewer.** You understand memory hierarchies quantitatively, can use
intrinsics, can drive `perf`, and you optimize by mechanism rather than by folklore. This is
the project that makes "walk me through how you'd optimize a memory-bound loop" a layup.

**Prior art.** Goto & van de Geijn, *Anatomy of High-Performance Matrix Multiplication* (ACM
TOMS 2008) — read it before stage 5, not before stage 1. The
[flame/how-to-optimize-gemm](https://github.com/flame/how-to-optimize-gemm) wiki and the
[BLIS](https://github.com/flame/blis) papers/repo for the five-loop structure. Agner Fog's
optimization manuals (agner.org) for your micro-architecture's port layout.

**Stretch goals.** Multi-threaded version with OpenMP matching ≥60% of multi-threaded OpenBLAS
on 8 cores; an fp64 and an int8 variant; a one-page comparison of your loop structure to BLIS's
actual kernel for your ISA.

**Estimated days.** 5.

---

## Project 2 — micrograd+: a tensor autodiff engine with tests

**Goal.** A reverse-mode automatic differentiation engine over *tensors* (not scalars), with
broadcasting, a real test suite, and enough ops to train an MLP and a tiny transformer — from
nothing but Python + NumPy.

**Prerequisites.** Module 00 (matrix calculus), Module 02 days 1-7 (backprop theory).

**Spec.**
- Core: a `Tensor` class wrapping a NumPy array, building a dynamic DAG, with topological-sort
  backward pass. No autograd shortcuts from any library.
- Required ops with correct gradients under **full NumPy broadcasting semantics** (this is
  where 90% of the difficulty lives — gradients must sum over broadcast dimensions):
  add/sub/mul/div, matmul (batched), pow, exp, log, tanh, relu, sum/mean/max along axes,
  reshape/transpose/expand, indexing/slicing (getitem), concatenation, softmax, log-softmax,
  cross-entropy (as a fused op with the numerically stable formulation), layernorm, embedding
  lookup.
- Gradient checking harness: central finite differences in float64 against every op, over
  randomized shapes *including* broadcast cases (e.g. `(3,1,5) + (4,5)`), plus comparison of
  every op's gradient against PyTorch autograd on identical inputs.
- Training loop: SGD with momentum and Adam implemented from their update equations; train (a)
  an MLP on MNIST, (b) a 2-layer character-level transformer (using your engine's ops only) on
  a small text corpus until it produces recognizably English-ish samples.
- Tests: pytest suite, ≥60 test cases, run in CI (GitHub Actions).

**Acceptance criteria.**
- Every op passes gradcheck with rel. error ≤ 1e-6 in float64 and matches PyTorch gradients to
  ≤ 1e-5 rel. in float32, including all broadcast test cases.
- MNIST MLP: ≥97% test accuracy in ≤5 minutes on CPU.
- Char-transformer: loss curve within ~2% of an identically-initialized PyTorch reference for
  the first 500 steps (same data order, same init — bitwise-controlled experiment).
- README explains the vector-Jacobian-product view and derives the broadcasting-gradient rule
  (sum over broadcast axes) from first principles.

**What it proves to an interviewer.** You actually understand backprop — not the chain-rule
slogan but the engineering: VJPs, broadcasting gradients, numerical stability, and how a
framework's autograd tape works. "Derive the gradient of softmax cross-entropy" and "why does
the bias gradient sum over the batch axis" become questions you've *implemented*, not memorized.

**Prior art.** [karpathy/micrograd](https://github.com/karpathy/micrograd) (scalar version —
read after your first attempt, not before) and his "spelled-out intro to neural networks and
backpropagation" video; the PyTorch autograd docs section "Autograd mechanics";
[HIPS/autograd](https://github.com/HIPS/autograd) for a NumPy-based design worth studying
after you finish.

**Stretch goals.** Simple graph-level optimizations (dead-node pruning, fusing softmax+CE);
a `no_grad` context and gradient checkpointing (recompute a subgraph in backward — this
directly prefigures FlashAttention's backward); benchmark and explain the overhead vs PyTorch
eager (op dispatch and Python-loop costs — a preview of why kernels and fusion matter).

**Estimated days.** 6.

---

## Project 3 — GPT-2 124M reproduction, with a training report

**Goal.** Train a GPT-2 124M-class model from random init to beyond OpenAI's original 124M
checkpoint quality, on a budget you plan and defend, and publish a training report of the kind
a lab would circulate internally.

**Prerequisites.** Modules 02 and 03 complete (your own transformer implementation exists and
you've derived the memory/FLOPs accounting).

**Spec.**
- Model: GPT-2 architecture, 124M params (12L, 12H, 768d), context 1024, GPT-2 BPE vocab
  (50257, padded to 50304 for tensor-core-friendly dims — measure and report the effect).
- Data: FineWeb-Edu sample (10B token shard) from Hugging Face (`HuggingFaceFW/fineweb-edu`).
  Write your own sharded dataloader with deterministic resume.
- Code: your own PyTorch training loop (you may consult nanoGPT/llm.c *after* your first
  working version — journal the diffs you adopt and why). Mixed precision bf16, `torch.compile`,
  FlashAttention via SDPA, fused AdamW, cosine schedule with warmup, gradient clipping,
  weight decay hyperparameters per GPT-3 paper conventions.
- Compute: one 8xA100 (or 8xH100) node for a few hours, or a smaller rig for longer — cost it
  out in the report. Simple DDP is fine here (you'll build the real thing in Project 9).
- Evaluation: validation loss on held-out FineWeb-Edu; HellaSwag accuracy (implement the
  completion-scoring eval yourself); sample generations at temperatures {0.7, 1.0}.
- Instrumentation: log tokens/s, step time breakdown, MFU (derive the 6ND FLOPs estimate and
  the exact per-layer count; report both), memory high-water mark vs your Module-03 prediction.
- The **training report** (the real deliverable): setup, data, hyperparameters and *why*, loss
  curves, eval table vs OpenAI GPT-2 124M, MFU analysis with a table of where step time goes,
  every instability encountered (loss spikes, grad-norm events) and its diagnosis, total cost
  in dollars, and "what I would do differently at 10x scale."

**Acceptance criteria.**
- HellaSwag ≥ **0.29** (OpenAI's 124M checkpoint scores ≈0.295; match or beat it, or explain
  the gap within 0.5 points with evidence).
- Validation loss ≤ 3.28 on the FineWeb-Edu val split (sanity band for ~10B tokens at this scale).
- MFU ≥ **40%** on A100 bf16 (≥35% on H100 counts — explain why H100 MFU is harder to reach).
- Deterministic resume proven: kill the job mid-run, resume, and show bitwise-identical loss
  for the next 20 steps vs an uninterrupted control run (fixed seeds, deterministic algorithms
  where feasible — document what can't be made deterministic and why).
- The training report exists, is ≥2500 words, and every number in it carries methodology.

**What it proves to an interviewer.** End-to-end ownership: you can take a model from paper to
trained artifact, account for every FLOP and byte, hit a stated MFU, and communicate like an
engineer (the report matters as much as the run). This is the project that grounds every
systems conversation — you've *felt* where the time goes.

**Prior art.** Radford et al. 2019 (GPT-2 paper); Brown et al. 2020, arXiv:2005.14165
(GPT-3 — for the hyperparameter table); [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT),
[karpathy/build-nanogpt](https://github.com/karpathy/build-nanogpt) and
[karpathy/llm.c](https://github.com/karpathy/llm.c) (the llm.c GPT-2 reproduction discussions
set the quality bar for training reports); Zellers et al., HellaSwag, arXiv:1905.07830;
Hoffmann et al., Chinchilla, arXiv:2203.15556 (to justify your token budget);
Horace He, *Making Deep Learning Go Brrrr From First Principles*
(https://horace.io/brrr_intro.html) for the MFU mindset.

**Stretch goals.** An fp8 training run (Transformer Engine or torchao) with a loss-parity
comparison and an honest note on where fp8 helped step time; a 350M run with a scaling
mini-analysis (fit a loss-vs-compute line through your two points plus published ones);
muP-style LR transfer experiment at toy width.

**Estimated days.** 10 (of which ~2 are the report).

---

## Project 4 — BPE tokenizer at production speed

**Goal.** A byte-level BPE tokenizer — trainer and encoder — that is *exactly* compatible with
GPT-2/GPT-4 tokenization, benchmarked honestly against tiktoken, first in pure Python, then
(optionally but strongly recommended) in Rust or C++.

**Prerequisites.** Module 01 (the tokenizer is built on days 2-3).

**Spec.**
- Trainer: byte-level BPE with the GPT-2 regex pre-tokenization split pattern (and the GPT-4
  pattern as a config option). Train a 32k vocab on ≥100 MB of FineWeb text. Handle the
  special-token machinery properly.
- Encoder: load the *actual* GPT-2 and GPT-4 (`cl100k_base`) merge tables and produce
  **byte-identical token streams** to tiktoken. Build a differential test harness: random
  UTF-8, adversarial cases (emoji, CJK, byte sequences that split multibyte chars, very long
  words, whitespace runs, contractions), plus a few hundred MB of web text — zero mismatches.
- Performance engineering, pure-Python phase: profile with `cProfile`/`py-spy`; the standard
  tricks are precomputed merge-rank dicts, doing the merge loop with a heap or linked list
  instead of O(n²) rescans, caching token→ids for repeated pre-tokens, and pushing the regex
  split into the `regex` module efficiently. Journal each step with predictions.
- Optional Rust/C++ phase: same algorithm, plus real attention to allocation, hashing (FxHash
  or similar), and SIMD-friendly scanning. Expose to Python via pyo3/pybind11 and re-run the
  differential tests through the binding.
- Benchmark: MB/s encoding throughput, single thread, on a fixed 1 GB corpus, vs tiktoken on
  the same machine (tiktoken is Rust under a Python API — say so in the writeup; that's the
  point of the comparison).

**Acceptance criteria.**
- Differential tests: **zero mismatches** vs tiktoken on the full adversarial + web-text suite,
  for both gpt2 and cl100k_base vocabularies.
- Pure Python: within **10x** of tiktoken's single-thread MB/s on your machine (stretch: 5x).
- Rust/C++ (if attempted): within **2.5x** of tiktoken (stretch: 1.5x).
- Trainer: 32k vocab on 100 MB in ≤ 30 min (Python) with a written complexity analysis of your
  merge loop, or ≤ 2 min (Rust/C++).
- Writeup includes a profile-driven breakdown of where encoding time goes (regex split vs merge
  loop vs dict lookups) at each optimization stage.

**What it proves to an interviewer.** You can take a spec with zero ambiguity tolerance
(bit-exact compatibility), test it adversarially, and then do systems-level optimization on
CPU-bound string code — a different performance regime than GPU kernels, and a common
screening topic ("make this Python 10x faster" interviews).

**Prior art.** Sennrich et al., arXiv:1508.07909 (BPE for NMT); the GPT-2 paper's byte-level
BPE section; [karpathy/minbpe](https://github.com/karpathy/minbpe) (read after your v1);
[openai/tiktoken](https://github.com/openai/tiktoken) (the README's throughput plot is your
benchmark model; read the Rust source after your Python phase);
[huggingface/tokenizers](https://github.com/huggingface/tokenizers) for a production Rust
implementation to study.

**Stretch goals.** Multithreaded encoding with document-level parallelism scaling to ≥6x on
8 cores; implement and benchmark the linear-time merge algorithm variants; a short study of
tokenizer effects on model quality (train two 10M-param models with different vocab sizes on
the same bytes).

**Estimated days.** 5 (+2 if you do the Rust/C++ phase to the stretch target).

---

## Project 5 — The CUDA matmul ladder (≥85% of cuBLAS, with the full Nsight journal)

**Goal.** The centerpiece kernel project: climb from a naive CUDA matmul to ≥85% of cuBLAS
with tensor cores, documenting every rung with Nsight Compute evidence and pre-registered
predictions. This is the single most interview-relevant artifact in the ladder.

**Prerequisites.** Modules 04 and 05 (this project *is* the back half of Module 05).

**Spec.** Two tracks, both required:

*Track A — SIMT fp32 (the pedagogy track).* C = AB, fp32, on shapes 4096³ (primary) plus the
suite below. Rungs, each a separate kernel kept in the repo: (1) naive one-thread-per-output;
(2) global-memory coalescing fix; (3) shared-memory tiling; (4) 1D then 2D register blocking
(thread-level tiles, e.g. 8x8 outputs/thread); (5) vectorized 128-bit loads (`float4`);
(6) double-buffered shared-memory pipeline; (7) autotuned tile-size sweep with a written
analysis of the occupancy/register/smem trade-off surface.

*Track B — tensor cores (the job track).* fp16/bf16 inputs, fp32 accumulate. Rungs:
(1) `wmma`-based tiled kernel; (2) raw `mma.sync` PTX with proper shared-memory swizzling to
kill bank conflicts on the ldmatrix path; (3) `cp.async` multi-stage pipeline (Ampere) —
or TMA + `wgmma` warp-group kernel if you're on H100 — with a producer/consumer structure;
(4) epilogue fusion (bias + GELU) and a split-K variant for skinny-K shapes.

- Shape suite (fixed before you start): 4096³, 8192x8192x8192, 4096x4096x{64,256,1024},
  2048x2048x2048, one transformer-realistic set (M=16384, N=K∈{4096, 11008} — a real MLP
  block), fp16 and bf16.
- Baseline: cuBLAS via cublasLt with the best algo it picks (and CUTLASS profiler output for
  the same shapes as a second reference). All benchmark-honesty rules apply: locked clocks, L2
  flush between iterations, geomean over the suite.
- Every rung gets a journal entry with: Nsight Compute metrics (achieved occupancy, smem bank
  conflicts, warp stall breakdown, DRAM & L2 throughput, tensor-core pipe utilization),
  a prediction made before the change, and the measured result.
- Correctness: every kernel validated against cuBLAS fp32 within dtype-appropriate tolerance,
  on random and adversarial (denormal-heavy, large-dynamic-range) inputs.

**Acceptance criteria.**
- Track A final kernel: ≥ **90% of cuBLAS SGEMM** at 4096³ on your GPU.
- Track B final kernel: ≥ **85% of cuBLAS fp16** (fp32 accum) geomean over the square shapes;
  ≥75% geomean over the full suite including skinny shapes (and an analysis of exactly why
  skinny shapes are harder — wave quantization, tile quantization, K-split trade-offs).
- The journal has ≥12 entries, each with prediction-before-measurement and Nsight evidence.
- You can hand-draw, from memory, the memory movement diagram of your best kernel (global → smem
  → registers → tensor core → registers → global) with sizes and reuse factors at each level.

**What it proves to an interviewer.** This is the canonical kernel-engineer artifact. It shows
you can read Nsight, reason about occupancy vs register pressure, use the tensor-core
instruction path (not just wmma toy level), and that your optimization process is scientific.
Most interview loops for these roles contain a matmul-optimization conversation; you'll have
lived every branch of it.

**Prior art.** Simon Boehm, *How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance*
(https://siboehm.com/articles/22/CUDA-MMM) — the definitive Track A walkthrough; follow it
*after* attempting each rung yourself. [NVIDIA/cutlass](https://github.com/NVIDIA/cutlass) —
read the GEMM API docs and the CuTe tutorials for Track B structure; use `cutlass_profiler` as
a reference point. The CUDA C++ Programming Guide chapters on tensor cores, `cp.async`, and
TMA. NVIDIA's Nsight Compute documentation (the "Kernel Profiling Guide"). The
*Programming Massively Parallel Processors* (Kirk & Hwu, 4th ed.) GEMM chapters underpin
Module 04 and this project.

**Stretch goals.** An FP8 GEMM with per-tensor scaling and an accuracy study (Blackwell/Hopper);
beat cuBLAS on at least one skinny shape with a custom split-K kernel and explain why the
library loses there; port your best Track B kernel to CUTLASS 3.x CuTe idioms and compare
line count + performance; a Stream-K scheduling variant.

**Estimated days.** 15.

---

## Project 6 — The bandwidth suite: memory-bound kernels at ≥90% of peak

**Goal.** A library of the memory-bound kernels that dominate non-matmul transformer time —
each within 10% of the speed-of-light bandwidth bound, each beating or matching
`torch.compile`.

**Prerequisites.** Modules 04-05 (can interleave with Project 5).

**Spec.**
- Kernels (CUDA; you may re-do some in Triton in Module 06): (1) elementwise + vectorized
  copy baseline (your measured-peak instrument); (2) softmax over rows (safe, online — both
  variants), rows from 256 to 128k elements; (3) LayerNorm forward *and backward* (the backward
  is the real test: two reduction passes or one recompute-based pass — implement both, compare);
  (4) RMSNorm fwd+bwd; (5) fused residual-add + RMSNorm; (6) fused SwiGLU MLP activation;
  (7) fused cross-entropy (logits → loss + dlogits without materializing softmax, chunked over
  the vocab dimension — the Liger-style memory win); (8) AdamW optimizer step (fused,
  multi-tensor).
- For each kernel: derive the minimum bytes moved (read + write, counting each tensor once),
  compute the speed-of-light time at your GPU's *measured* bandwidth (from kernel 1, not the
  spec sheet), and report achieved-vs-SoL.
- Reduction technique ladder documented in the journal: warp shuffles, block reductions,
  vectorized loads, one-pass Welford for LN statistics, when to use one-block-per-row vs
  multi-block split reductions for very long rows.
- Baselines: PyTorch eager, `torch.compile` (Inductor), and — for LN/RMSNorm/CE —
  [Liger-Kernel](https://github.com/linkedin/Liger-Kernel) and Apex where applicable.
- Shape grid: hidden ∈ {1024, 4096, 8192, 16384}, rows = batch×seq ∈ {512, 8192, 65536};
  vocab 50304 and 128256 for cross-entropy. Geomean reporting, L2-flushed.

**Acceptance criteria.**
- Forward kernels: ≥ **90% of measured speed-of-light** bandwidth on the large-row end of the
  grid; ≥80% geomean across the full grid.
- Backward kernels: ≥ **80% of SoL** (state clearly which bytes-moved model you're scoring
  against — recompute vs save-stats changes the denominator; defend your choice).
- ≥ parity with `torch.compile` geomean per kernel; beat eager by the margin your roofline
  predicts (state the prediction first).
- Cross-entropy: peak-memory measurement showing ≥4x activation-memory reduction vs naive
  logits→softmax→NLL at vocab 128256, with loss/grad exactness ≤1e-3 rel. vs fp32 reference.
- Numerics: LN/RMSNorm backward gradcheck vs PyTorch autograd ≤ 1e-2 rel. in bf16, ≤1e-5 in fp32.

**What it proves to an interviewer.** Most production kernel work is *this*, not matmul:
fusions, reductions, bandwidth accounting. You demonstrate you can derive a bytes-moved bound,
hit it, and know the reduction-pattern toolbox cold. "Why is softmax memory-bound and what's
the minimum number of passes?" becomes a question about code you've shipped.

**Prior art.** Harris, *Optimizing Parallel Reduction in CUDA* (classic NVIDIA slides) and the
NVIDIA developer blog posts on warp-shuffle reductions and grid-stride loops; the online
softmax paper (Milakov & Gimelshein, arXiv:1805.02867); Liger-Kernel repo (read their Triton
CE and RMSNorm after building yours); the torch.compile/Inductor-generated Triton (dump it
with `TORCH_LOGS=output_code` and study what the compiler does that you didn't).

**Stretch goals.** A fused dropout+residual+norm with philox RNG matching PyTorch's dropout
mask semantics; quantized (fp8) norm variants with error analysis; contribute one kernel's
missing optimization to Liger (feeds Project 11).

**Estimated days.** 7.

---

## Project 7 — FlashAttention-2 clone in Triton (forward + backward)

**Goal.** Implement FlashAttention-2 — forward *and* backward — in Triton, with causal masking
and GQA, within ~20% of the official flash-attn implementation on a pre-registered shape suite.

**Prerequisites.** Module 06 (this is its capstone); Projects 5-6.

**Spec.**
- Forward: online-softmax tiled attention per the FA2 paper — Q-block outer loop, K/V-block
  inner loop, running max/denominator (m, l) rescaling, log-sum-exp saved for backward. Causal
  masking with the block-skipping optimization (don't visit fully-masked tiles; handle the
  diagonal tiles' partial mask separately — measure the win). GQA: H_q query heads sharing
  H_kv KV heads via index arithmetic, *not* by materializing repeated K/V.
- Backward: recompute-based FA2 backward — dQ/dK/dV with the row-sum-of-(dO∘O) trick (the `D`
  vector), separate or fused dKdV/dQ passes (implement the two-kernel scheme; document the
  atomics-vs-split-and-reduce decision for dQ). No materialized N×N matrices anywhere,
  verified by memory profiling.
- Numerics: reference implementation in fp32 (naive attention) as ground truth. Test grid must
  include: seq lengths that are not multiples of the block size, head_dim ∈ {64, 128},
  causal/non-causal, GQA ratios {1, 4, 8}, plus adversarial inputs (large logits to stress the
  online softmax, fully-masked rows).
- Autotune block sizes (BLOCK_M, BLOCK_N, stages, warps) per (head_dim, causal) and ship the
  autotuning table with the repo.
- Shape suite (pre-registered): batch×heads×seq×head_dim covering Llama-3-8B-realistic decode
  and prefill shapes — seq ∈ {1k, 4k, 8k, 16k}, hd 128, H_q=32/H_kv=8 — plus hd 64 cases.
- Baselines: official `flash-attn` (Dao-AILab) same version pinned in the README, PyTorch SDPA
  (which routes to cuDNN/FA), and the Triton tutorial's fused attention (as the "did I beat
  the tutorial" sanity bar).

**Acceptance criteria.**
- Correctness: max abs error vs fp32 reference within **2x of official flash-attn's own error**
  on identical inputs (i.e. numerically as good, not just "close"), across the full test grid;
  backward gradcheck vs PyTorch SDPA autograd at fp32 ≤1e-4 rel.
- Performance: geomean over the suite ≥ **85% of official flash-attn forward**; ≥ **60%
  backward** (stretch: 75% — backward parity is genuinely hard; the gap analysis for whatever
  remains must name the mechanism — e.g. atomics contention, recompute FLOPs overhead,
  scheduling).
- Causal block-skipping demonstrated: causal forward ≥1.7x faster than non-causal at 16k seq.
- Memory: measured peak activation memory O(N) — show the flat memory curve vs seq² for naive.
- Journal documents ≥8 optimization steps with ncu evidence (Triton kernels profile fine under
  Nsight Compute — use it, don't fly blind because "Triton is high level").

**What it proves to an interviewer.** Attention kernels are the bread and butter of LLM
inference/training perf. This project shows you can implement a numerically subtle algorithm
(online softmax, LSE bookkeeping, recompute backward) in a tile-based programming model, handle
production concerns (GQA, causal, ragged edges), and benchmark against the strongest baseline
in existence without flinching.

**Prior art.** Dao et al., *FlashAttention* (arXiv:2205.14135) and Dao, *FlashAttention-2*
(arXiv:2307.08691) — implement from the FA2 paper's algorithm boxes; Shah et al.,
*FlashAttention-3* (arXiv:2407.08608) for what Hopper-specific asynchrony adds (read, and
steal the ideas that Triton can express); Rabe & Staats, arXiv:2112.05682 (memory-efficient
attention); Ainslie et al., GQA (arXiv:2305.13245);
[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) (the Triton
implementations in that repo are excellent post-hoc reading);
the official Triton "Fused Attention" tutorial in
[triton-lang/triton](https://github.com/triton-lang/triton).

**Stretch goals.** Paged-KV variant of the forward (block tables — feeds directly into
Project 10); sliding-window and ALiBi/softcap options; a decode-optimized split-KV
(flash-decoding style) kernel benchmarked at batch=1..64, seq 32k; FP8 attention with
per-block descaling and an error study; if on H100, compare against FA3 and write up which
FA3 techniques Triton can and cannot express (warp specialization, TMA, pingpong scheduling).

**Estimated days.** 14.

---

## Project 8 — Same kernel, four ways: CUDA / Triton / Pallas / NKI

**Goal.** One non-trivial kernel implemented natively on four programming models — CUDA,
Triton, JAX Pallas (TPU), and AWS NKI (Trainium) — with a rigorous cross-platform performance
writeup. This is the "Anthropic's fleet is heterogeneous" project.

**Prerequisites.** Modules 06 and 07; Projects 5-7.

**Spec.**
- Kernel choice: **fused residual-add + RMSNorm (fwd + bwd)** — big enough to expose
  reductions, fusion, and memory-system differences; small enough to port in a day per
  platform once understood. (Alternative if you want more ambition: attention forward. Scope
  it honestly — the point is the comparison, not four half-finished kernels.)
- Platforms and access: CUDA + Triton on your rented GPU; Pallas on TPU via Kaggle/Colab TPU
  runtimes or a small Cloud TPU VM (v4/v5e); NKI on a `trn1.2xlarge` spot instance. Budget and
  document the cloud setup pain — that's part of the writeup's value.
- For each platform: (1) derive the roofline — peak HBM bandwidth and the kernel's bytes-moved
  bound on *that* chip (A100/H100 SMs vs TPU's systolic+VPU architecture vs Trainium's
  NeuronCore engines); (2) implement idiomatically (block/grid for CUDA, tile programs for
  Triton, `pallas_call` grid + refs for Pallas, NKI's tile framework for Trainium); (3) profile
  with the native tool (Nsight Compute, XLA/TPU profiler via TensorBoard, neuron-profile);
  (4) hit the acceptance bar; (5) record LoC, development hours, and every footgun.
- The **comparative essay** (the real deliverable, ~3000+ words): programming-model comparison
  (what each abstraction hides, what it exposes — explicit memory hierarchy vs autotuned tiles
  vs XLA's whole-graph view vs NeuronCore's engine model), performance portability results,
  tooling maturity, and "which platform would I choose for kernel X and why." Table of
  achieved %-of-roofline per platform, LoC, dev-hours.

**Acceptance criteria.**
- All four implementations pass an identical numerics test (exported test vectors, ≤1e-2 rel.
  bf16 / 1e-5 fp32 vs reference).
- CUDA and Triton versions: ≥ **90% of speed-of-light** (they should match your Project 6 bar).
- Pallas and NKI versions: ≥ **70% of that platform's derived roofline** (the lower bar is
  honest: you're new to these stacks — but the gap analysis must use the platform profiler,
  not hand-waving).
- Essay published (feeds Project 12), with all raw numbers and profiles in the repo.

**What it proves to an interviewer.** Cross-platform range — the exact shape of a frontier-lab
fleet — and the meta-skill of learning a new accelerator programming model quickly and
producing a defensible performance analysis on unfamiliar silicon. Very few candidates have
touched NKI or Pallas at all; a rigorous four-way study is a standout artifact.

**Prior art.** JAX Pallas documentation (docs.jax.dev, Pallas section — the TPU-specific
"Pallas on TPU" pages); *How to Scale Your Model* (the JAX/TPU scaling book at
jax-ml.github.io/scaling-book) for TPU architecture grounding; AWS Neuron SDK documentation,
NKI section (awsdocs-neuron.readthedocs-hosted.com) including the NKI kernel samples repo
(aws-neuron GitHub org); the Triton language docs; your own Module 07 notes on XLA.

**Stretch goals.** Add a fifth way: AMD ROCm/HIP port on a rented MI300X, or CuTe DSL / Mojo
if you're curious; implement the attention-forward variant on your two strongest platforms;
upstream your NKI kernel as a sample (AWS accepts community NKI samples — feeds Project 11).

**Estimated days.** 10 (2 CUDA/Triton consolidation, 3 Pallas, 3 NKI, 2 essay).

---

## Project 9 — A minimal FSDP + tensor-parallel training framework

**Goal.** From `torch.distributed` primitives (process groups, collectives) and your own
sharding logic — no DeepSpeed, no torch FSDP, no Megatron — build a framework that trains a
1B-parameter Llama-style model on 8 GPUs at ≥38% MFU on A100 (≥33% on H100), with
ZeRO-3-style parameter sharding composed with tensor parallelism.

**Prerequisites.** Modules 03, 05, 08 (this is Module 08's capstone); Project 3.

**Spec.**
- Stage 0 — collectives fluency: benchmark all-reduce/all-gather/reduce-scatter with
  nccl-tests on your node; reproduce the bus-bandwidth numbers with your own
  `torch.distributed` microbenchmarks; derive the ring-allreduce cost model (2(n-1)/n × bytes)
  and validate it against measurement across message sizes. This calibrates every later claim.
- Stage 1 — DDP from scratch: gradient bucketing, allreduce overlapped with backward via
  autograd hooks, gradient-as-view optimization. Prove overlap with a torch profiler trace
  (comm streams behind compute) and quantify: ≥80% of allreduce time hidden at 1B scale.
- Stage 2 — ZeRO/FSDP from scratch: parameter flattening into shards, all-gather before
  forward/backward per layer-group (your own wrapping policy), reduce-scatter of grads,
  sharded Adam states (ZeRO-1 → ZeRO-2 → ZeRO-3 progression, each benchmarked for memory and
  throughput). Prefetching next layer's all-gather during current compute; measure exposure.
- Stage 3 — tensor parallel: Megatron-style column/row-parallel Linear pairs for MLP and
  attention (QKV column-parallel, O row-parallel), the f/g conjugate identity/all-reduce
  autograd functions derived and implemented yourself, sequence-parallel norm/dropout regions
  (reduce-scatter/all-gather instead of all-reduce) as the advanced step.
- Stage 4 — composition and the run: TP=2 × FSDP=4 (and TP=1/FSDP=8, TP=8 comparison) on a
  1B-param model (e.g. 16L×2048d×32H, GQA 8), bf16, seq 4096, on 8xA100 or 8xH100. Memory
  accounting table: predicted vs measured per-rank bytes for params/grads/optimizer/activations
  under each config — within 10%.
- Verification harness: with fixed seeds, loss curves for {1 GPU baseline, DDP, ZeRO-3, TP,
  TP×FSDP} must match within bf16 noise for 200 steps (define the noise band with two
  different-seed baseline runs); grad-norm parity check per step for the first 20 steps.
- Instrumentation: per-step time breakdown (compute / exposed comm / optimizer / dataloader)
  from torch profiler traces; MFU; scaling curve 1→2→4→8 GPUs.

**Acceptance criteria.**
- 1B model, 8 GPUs, best config: ≥ **38% MFU on A100 / ≥33% on H100** — Module 08's capstone
  gate — sustained over ≥500 steps (≥40% stretch on A100; state the number for your hardware
  from your own roofline).
- Weak-scaling efficiency DDP 1→8 GPUs ≥ **85%**; measured comm overlap ≥80% (trace evidence).
- ZeRO-3 memory: measured per-rank param+grad+optimizer memory within **10% of your derived
  formula** (the 16 bytes/param mixed-precision accounting from Module 03, sharded by 8).
- Loss parity across all parallelism configs per the harness above.
- A design doc (≥2000 words) explaining your sharding unit choice, prefetch policy, why
  sequence-parallel exists, and the TP communication cost per layer derived symbolically then
  validated by measurement.

**What it proves to an interviewer.** You understand distributed training at the level of
someone who could work on a training-systems team: not "I used FSDP" but "I implemented the
all-gather/reduce-scatter dance, I know what's on the wire per step to the byte, and I can
read a profiler trace across 8 ranks." Every parallelism interview question now maps to code
you wrote.

**Prior art.** Rajbhandari et al., ZeRO (arXiv:1910.02054); Shoeybi et al., Megatron-LM
(arXiv:1909.08053); Korthikanti et al., sequence parallelism + selective recompute
(arXiv:2205.05198); Zhao et al., PyTorch FSDP (arXiv:2304.11277); the Hugging Face
*Ultra-Scale Playbook* (huggingface.co/spaces/nanotron/ultrascale-playbook) — the best single
modern reference for this project; [huggingface/picotron](https://github.com/huggingface/picotron)
(minimal 4D-parallel educational code — read after your implementation) and
[pytorch/torchtitan](https://github.com/pytorch/torchtitan) (production-grade reference);
[NVIDIA/nccl-tests](https://github.com/NVIDIA/nccl-tests).

**Stretch goals.** Pipeline parallelism (1F1B schedule) as a third axis on 2 nodes; activation
checkpointing with a selective policy and a recompute-vs-memory Pareto plot; a simple MoE layer
(top-2 routing, expert parallelism with all-to-all) trained to loss parity with a dense FLOP-
matched baseline — MoE-at-scale is where the field is, and even a toy EP implementation is a
strong differentiator; async/overlapped optimizer step.

**Estimated days.** 18.

---

## Project 10 — nanovLLM: a paged-KV, continuous-batching inference server

**Goal.** A from-scratch LLM inference engine serving a real 7-8B model (Llama-3.1-8B or
Qwen2.5-7B, bf16) with paged KV cache, continuous batching, and a streaming HTTP API —
benchmarked against vLLM on identical hardware with an honest, mechanism-level gap analysis.

**Prerequisites.** Module 09 (this is its capstone); Projects 5-7.

**Spec.**
- Engine core: (1) model runner — load HF safetensors weights into your own model definition
  (RMSNorm, RoPE, GQA attention, SwiGLU — you have all the kernels); (2) **paged KV cache** —
  fixed-size blocks (start block_size=16), a block manager with allocation/free lists,
  block tables per sequence, prefix sharing via copy-on-write refcounts (stretch:
  hash-based prefix cache); (3) **continuous batching scheduler** — iteration-level admission,
  waiting/running queues, preemption by eviction or recompute when blocks run out, a
  chunked-prefill mode so long prompts don't stall decode (make it a flag; measure both);
  (4) attention: paged decode kernel (your Project 7 stretch kernel, or FlashInfer/
  flash-attn's paged API — *document which*, and benchmark yours against it if you wrote one);
  prefill via your FA2 clone or flash-attn varlen; (5) sampling — temperature/top-k/top-p,
  greedy; (6) server — OpenAI-compatible `/v1/completions` with SSE streaming, plus an offline
  batch mode for clean throughput benchmarking (separate serving overhead from engine limits).
- CUDA graphs for the decode step (per captured batch-size buckets) — measure the win; it is
  large at small batch.
- Correctness: greedy outputs **token-identical to HF transformers** (same weights, eager
  attention, fp32 logits comparison at the argmax boundary — document the one or two
  tie-break/numerics caveats you hit) for a 50-prompt suite; per-step logprob max-diff
  reported. Prefix-cache and preemption paths covered by tests that force those codepaths.
- Benchmarks (all rules apply; same GPU, same model, same dtype for both engines):
  (a) offline throughput — tokens/s on 1000 ShareGPT-derived request pairs, vLLM default vs
  yours; (b) online serving — Poisson arrivals swept over request rates, report TTFT p50/p99,
  TPOT p50/p99, and goodput under an SLO (e.g. TTFT<1s, TPOT<50ms) — reuse/port vLLM's
  benchmark_serving methodology so numbers are comparable; (c) ablations — paged vs naive
  contiguous cache (max concurrent sequences before OOM), continuous vs static batching
  (throughput at fixed p99), CUDA graphs on/off, chunked prefill on/off (TTFT/TPOT trade).
- The **gap analysis** (the deliverable that shows seniority): a table decomposing the
  remaining gap to vLLM — kernel-level (their attention kernels vs yours: microbenchmark
  both), scheduler quality, CPU overhead per step (profile your Python loop; measure their
  multi-step/async advantage), graph coverage, sampler efficiency — each row with measured
  evidence and an estimate of the recoverable fraction.

**Acceptance criteria.**
- Offline throughput ≥ **50% of vLLM** (same hardware/model/dtype; vLLM with default good
  settings, version pinned). Stretch: ≥70%.
- Online: serve 100 concurrent ShareGPT-style streams without OOM or deadlock; p99 TTFT and
  TPOT reported honestly at ≥3 request rates; preemption demonstrably fires and recovers
  correctly under overload (test exists).
- Paged-cache ablation shows ≥ **2x** max-concurrency vs contiguous allocation at seq budget
  8k (report the memory-fragmentation math alongside).
- Greedy exact-match correctness suite passes; the gap analysis document exists, is ≥2000
  words, and every claimed cause carries a measurement.

**What it proves to an interviewer.** Inference is where a large share of frontier-lab perf
work lives. This project shows systems design (scheduler, memory manager), kernel integration,
latency/throughput reasoning under SLOs, and — via the gap analysis — the ability to explain a
production system's advantages precisely rather than hand-waving. "How does vLLM work?" becomes
"here's mine, here's exactly where theirs is better."

**Prior art.** Kwon et al., *Efficient Memory Management for Large Language Model Serving with
PagedAttention* (arXiv:2309.06180) and [vllm-project/vllm](https://github.com/vllm-project/vllm);
Yu et al., *Orca* (OSDI 2022) — the continuous-batching paper; Agrawal et al., Sarathi-Serve
(arXiv:2403.02310) — chunked prefill; Zhong et al., DistServe (arXiv:2401.09670) — prefill/
decode disaggregation (read for the stretch goal and for 2026 context: disaggregated serving
is now the production norm at scale); [sgl-project/sglang](https://github.com/sgl-project/sglang)
(RadixAttention prefix caching); [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer)
(paged attention kernels); GeeeekExplorer/nano-vllm on GitHub — a ~1.2k-line educational
vLLM-style engine; read it *after* your design doc exists, and credit anything you adopt.

**Stretch goals.** Speculative decoding (draft model or self-speculative/EAGLE-style) with
acceptance-rate and end-to-end speedup measurements at batch 1-8; hash-based prefix caching
with hit-rate benchmarks on a multi-turn workload; a two-GPU **disaggregated prefill/decode**
prototype with KV transfer over NCCL and a TTFT/TPOT comparison vs colocated; FP8 KV cache
with quality evals (perplexity delta + a task eval); tensor-parallel serving (TP=2) reusing
Project 9 machinery.

**Estimated days.** 20.

---

## Project 11 — A landed open-source contribution (kernel or perf fix, with benchmarks)

**Goal.** At least one **merged** pull request in a major LLM-systems repo that makes something
measurably faster or fixes a real performance/correctness issue, with maintainer-grade
benchmarks. This converts your portfolio from "student work" to "shipped in software the lab
actually runs."

**Prerequisites.** At least two of Projects 5-10 complete (you need real kernel/system skill
and benchmark discipline before maintainers will spend review cycles on you). Runs in parallel
with other work — merged PRs take calendar weeks of review latency.

**Spec.**
- Target repos, in rough order of tractability for a first perf PR:
  [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel) (Triton kernels; good
  first-issue culture, small surface area), [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer),
  [vllm-project/vllm](https://github.com/vllm-project/vllm) (huge and fast-moving; look for
  `performance` and `good first issue` labels, kernel or CPU-overhead issues),
  [sgl-project/sglang](https://github.com/sgl-project/sglang),
  [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) (hard),
  [triton-lang/triton](https://github.com/triton-lang/triton),
  [karpathy/llm.c](https://github.com/karpathy/llm.c),
  [pytorch/pytorch](https://github.com/pytorch/pytorch) (inductor/aten kernels — slow review
  but maximal credibility), CUTLASS examples, or AWS's NKI samples repo (from Project 8).
- Process (follow it in this order): (1) run the repo's own benchmark suite on your hardware
  and reproduce a published number — this alone teaches you their methodology; (2) pick 3
  candidate issues (open perf issues, TODOs in kernel code, shapes where you can beat their
  kernel from your Projects 5-7 work) and validate each with a microbenchmark *before*
  claiming it; (3) open an issue or comment with your measurements and proposed fix — get a
  maintainer nod before writing 2000 lines; (4) implement with their test conventions, add
  benchmarks in their harness, include before/after tables (multiple shapes, geomean,
  hardware/version documented — your honesty rules are exactly what maintainers want);
  (5) shepherd the review: respond within a day, benchmark every requested variant, keep the
  PR small.
- Contribution ideas with historical precedent in these repos: a missing kernel for a new
  model's activation/norm variant in Liger; extending a kernel to a dtype/head-dim/GQA-ratio
  it lacks; fixing an autotune config table that's wrong for a common shape; removing a
  synchronization or a redundant memory round-trip in a hot path found via profile; a
  benchmark-suite fix (wrong warmup/flush) — meta but valuable and very on-brand for you.

**Acceptance criteria.**
- ≥1 PR **merged** (not just opened) in one of the target repos, containing a kernel or
  performance change (docs-only/typo PRs do not count), with before/after benchmarks in the
  PR description that follow this document's honesty rules.
- The measured improvement is ≥5% on at least one realistic configuration (or a correctness
  fix in performance-critical code with a regression test).
- A journal entry documenting the full arc: issue selection, maintainer interaction, review
  rounds, what you'd do differently.
- Fallback (only if 8+ weeks of genuine effort hasn't landed a merge): two high-quality open
  PRs with maintainer engagement plus a published writeup of the work — but treat this as a
  miss and keep shepherding.

**What it proves to an interviewer.** Real-world engineering: working in a large unfamiliar
codebase, meeting someone else's bar, benchmark communication, and collaboration. Frontier-lab
interviewers can *read the PR thread* — it's third-party evidence that your work survives
review by people with no stake in being nice to you.

**Prior art.** Each repo's CONTRIBUTING.md and recent merged perf PRs (read 10 of them in your
target repo before writing a line — learn what their maintainers praise and what they push
back on).

**Stretch goals.** A second merged PR in a different repo (one training-side, one
inference-side is the ideal pair); become the named owner of a kernel or benchmark file;
land something in PyTorch core.

**Estimated days.** 15 working days, spread over 6-10 calendar weeks — start no later than
the end of Module 08; the landing/merge window falls in the consolidation block (days 191-214,
Module 10 in SYLLABUS.md).

---

## Project 12 — The public capstone series: "the making of"

**Goal.** Turn your optimization journals into a public, technically deep blog series that a
hiring manager can read in an evening — the connective tissue that makes the portfolio legible.

**Prerequisites.** Everything above (written incrementally from Module 05 onward; final
assembly in the Module 10 consolidation block, days 191-214).

**Spec.**
- Venue: a personal site (GitHub Pages / a static-site generator is fine) with real
  syntax-highlighted code, tables, and images. Cross-post where the community reads
  (e.g. link posts to the GPU MODE community; share on the relevant subreddits/HN if you
  dare — hostile-reader feedback is a feature).
- 4-6 posts. Required set:
  1. **The matmul journal** (Project 5): the full ladder with Nsight screenshots,
    prediction-vs-actual tables, and the memory-movement diagrams. This is the flagship —
    ≥3000 words, every number reproducible from the public repo.
  2. **FlashAttention from the paper** (Project 7): what the paper says, what it doesn't say,
    and the five bugs everyone writes (rescaling, LSE, masked-tile edge cases, the D-vector,
    non-multiple sequence lengths).
  3. **Four accelerators, one kernel** (Project 8): the comparative essay, polished.
  4. **The making of nanovLLM** (Project 10): scheduler + paged-KV design and the honest gap
    analysis vs vLLM.
  5-6. Optional: the GPT-2 training report (Project 3); "benchmark lies I stopped telling
    myself" (your honesty-rules war stories — this one gets read).
- Standards: every performance claim links to a repo commit + benchmark script; every plot has
  axes, units, hardware, and methodology; prediction-before-measurement excerpts kept intact,
  including the wrong ones; a limitations section per post ("where my kernel loses and why").
- A portfolio landing page: one screen with the 12-project table (like the one atop this
  document) — each row linking repo + post + headline number.

**Acceptance criteria.**
- ≥4 posts published; flagship post ≥3000 words with ≥5 original figures/diagrams.
- A stranger with the stated hardware can reproduce the flagship post's headline number from
  the linked repo in under an hour of setup (test this on a fresh cloud instance yourself).
- At least one round of external feedback sought and incorporated (GPU MODE Discord, r/CUDA,
  a code-review from any experienced engineer you can reach) — documented in the post's
  changelog.
- Landing page live; resume links to it.

**What it proves to an interviewer.** Communication — the most underrated kernel-engineer
skill. Performance work is worthless if you can't convince other engineers the win is real and
teach them the mechanism. The series also pre-answers half the interview: many loops will
simply walk through your posts and probe whether you actually understand them. You do; you
wrote every number.

**Prior art (for the genre).** Simon Boehm's CUDA matmul post (the bar for optimization
narratives); Horace He's *Making Deep Learning Go Brrrr*; the llm.c "reproducing GPT-2"
discussion threads; the Hugging Face Ultra-Scale Playbook (for how to present many-variable
performance data honestly).

**Stretch goals.** A recorded 20-minute talk version of the flagship post (many labs ask for a
presentation round — this is your dry run); a GPU MODE community lecture or lightning talk;
translate the flagship's lessons into a "kernel optimization checklist" one-pager that others
actually star/bookmark.

**Estimated days.** 8 (assembled from journal material written all along; budget 2 days for
the flagship).

---

## Sequencing against the curriculum

| Curriculum point | Ladder work due |
|---|---|
| End of Module 00 | Project 1 shipped |
| Module 01, days 2-3 | Project 4 started (tokenizer build days) |
| Mid Module 02 | Project 2 shipped |
| End of Module 03 | Project 3 shipped (the training run + report) |
| End of Module 05 | Projects 5 and 6 shipped |
| End of Module 06 | Project 7 shipped |
| End of Module 07 | Project 8 shipped (cloud TPU/Trainium time booked in advance) |
| End of Module 08 | Project 9 shipped; **Project 11 candidate issues already filed** |
| End of Module 09 | Project 10 shipped |
| Module 10: Consolidation & landing, days 191-214 (with interview prep) | Project 11 merged (started no later than end of Module 08); Project 12 assembled and published |

If a project misses its gate at module end, the default is: 2 extra days of profiling and
iteration, then an honest-gap writeup and a scheduled return visit — do not let one stubborn
kernel silently eat a month. The journal records the decision either way.
