# Module 00 — Foundations (15 days)

Ruthless gap-filling before the climb. Everything in the rest of this curriculum — CUDA kernels,
FlashAttention, distributed training, inference serving — sits on five load-bearing walls: linear
algebra you can *compute with*, probability/information theory you can *derive from*, floating-point
arithmetic you understand *at the bit level*, PyTorch you understand *at the stride level*, and
C/C++/computer-architecture you understand *at the cache-line level*. This module builds all five,
plus the study machinery (spaced repetition, engineering notebook, paper-reading protocol) that the
next several months of 12-hour days depend on.

---

## 1. Why this module exists

A GPU-kernel/performance engineer at a frontier lab spends their day at the intersection of
mathematics and silicon. When you fuse an attention kernel, you are simultaneously reasoning about
(a) the algebra — which contractions commute, what the softmax Jacobian looks like, why the
log-sum-exp trick makes online softmax possible; (b) the numerics — what error accumulates when you
keep the accumulator in fp32 but the operands in bf16 or fp8, why the rescaling in FlashAttention is
numerically safe; and (c) the machine — whether the tile you chose fits in shared memory, whether
your loads coalesce, whether you are bound by memory bandwidth or FLOPs. Interviewers for these
roles probe exactly these seams: "derive the backward pass of softmax," "why does bf16 exist when
fp16 already did," "here's a matmul, make it faster and tell me what the roofline says." None of
that is CUDA-specific knowledge. All of it is built here.

The single most predictive exercise for the entire GPU arc is in this module: taking a naive
triple-loop matmul in C from ~1 GFLOP/s to tens of GFLOP/s on one CPU core by reasoning about the
memory hierarchy. The mental moves — compute arithmetic intensity, identify the bottleneck, tile
for the cache, vectorize the inner kernel, measure, repeat — are *identical* to the moves you will
make on an H100 or a Trainium chip. If you internalize them here, where the hardware is simple
enough to reason about completely, the GPU version becomes a change of parameters, not a change of
kind. Note also that Anthropic's compute fleet spans NVIDIA GPUs, Google TPUs, and AWS Trainium:
the durable skills are the platform-independent ones — numerics, memory hierarchies, roofline
reasoning — which is exactly why this module is hardware-agnostic on purpose.

Finally: this curriculum is months long at 12 hours/day. Without spaced repetition you will forget
Module 00 by Module 04; without an engineering notebook you will re-run experiments you already ran;
without a paper-reading protocol you will drown when the reading load hits 3 papers/day. Day 1
builds that infrastructure before anything else, because it compounds over everything that follows.

---

## 2. Prerequisites

Before Day 1 you must already have:

- **Python fluency**: comfortable writing classes, decorators, generators, `unittest`/`pytest`
  tests without reference. If not, stop and fix that first (this curriculum assumes it).
- **Some C exposure**: you have written and compiled *a* C program before; you know what a pointer
  is even if you're rusty. Rustiness is fine — Days 10–12 rebuild it properly.
- **CS basics**: big-O, basic data structures, how a process/stack/heap roughly work.
- **Calculus & algebra from university**: you once knew how to differentiate, multiply matrices,
  and compute a determinant. We rebuild the ML-relevant parts from scratch, but not from zero.
- **A Linux (or WSL2) machine you control**, with root, on an x86-64 CPU (for `perf` and AVX
  work). An Apple Silicon Mac is workable but you'll substitute Instruments/`asm` for `perf`/AVX
  intrinsics; prefer x86-64 Linux if you have the choice. A GPU is NOT needed for this module.
- **Tools installed by end of Day 1**: gcc *and* clang, gdb, valgrind, `perf`, CMake ≥ 3.25,
  Python ≥ 3.11 with numpy, PyTorch ≥ 2.4 (CPU build is fine), `ml_dtypes`, matplotlib, Jupyter,
  Anki desktop, git.

---

## 3. Prior art & canonical resources

Collect these now; the day plan references them by short name.

### Study skills
- **S. Keshav, "How to Read a Paper"** (ACM SIGCOMM CCR, 2007). The three-pass method. Two pages;
  you will apply it to every paper in this curriculum. Read all of it.
- **Michael Nielsen, "Augmenting Long-term Memory"** — http://augmentingcognition.com/ltm.html.
  The canonical essay on using Anki for serious technical material (he Anki-fied AlphaGo). Read all
  of it; steal his card-writing rules.
- **Andy Matuschak, "How to write good prompts"** (essay on prompt/card design for spaced
  repetition). Skim for the card-quality heuristics; complements Nielsen.
- **Gerald Weinberg-style engineering daybook practice** — no single canonical text; the concrete
  protocol you'll adopt is specified in Day 1 below.

### Linear algebra & matrix calculus
- **3Blue1Brown, "Essence of Linear Algebra"** — https://www.3blue1brown.com/topics/linear-algebra
  (also on YouTube). 16 short chapters of geometric intuition. Watch ALL of it Day 2; it is the
  intuition layer everything else hangs on.
- **Deisenroth, Faisal, Ong, *Mathematics for Machine Learning*** — free PDF at
  https://mml-book.github.io. The workhorse text. Use Ch. 2 (Linear Algebra), Ch. 3 (Analytic
  Geometry), Ch. 4 (Matrix Decompositions), Ch. 5 (Vector Calculus). Skip the rest for now.
- **Zico Kolter (with Chuong Do), "Linear Algebra Review and Reference"** — the CS229 linear
  algebra notes (Stanford CS229 course site, `cs229-linalg.pdf`). ~30 dense pages; the single best
  compressed reference. Work through all of it, especially §4 (gradients and Hessians).
- **Parr & Howard, "The Matrix Calculus You Need For Deep Learning"** — https://arxiv.org/abs/1802.01528.
  Exactly what the title says. Work through the whole thing with pen and paper.
- **Petersen & Pedersen, *The Matrix Cookbook*** — free PDF, widely mirrored. Not for reading;
  keep it open as a lookup table and use it to *check* your hand derivations.
- **Goodfellow, Bengio, Courville, *Deep Learning*, Ch. 2** — https://www.deeplearningbook.org.
  Free HTML. A second angle on the same material, written for exactly your purpose.
- **Trefethen & Bau, *Numerical Linear Algebra*** — Lectures 1–5 (matrix–vector products, SVD)
  if you want the numerical analyst's view of SVD. Optional depth.
- **Tim Rocktäschel, "Einsum is All You Need"** (blog post, 2018) — the standard tutorial on
  `einsum` for deep learning. Read once, then do the gauntlet exercise.
- **The `einops` library README/tutorial** — https://github.com/arogozhnikov/einops. Read the
  tutorial notebooks; einops notation shows up throughout modern ML codebases.

### Probability & information theory
- **Shannon, "A Mathematical Theory of Communication" (1948)** — Part I, §6 ("Choice, Uncertainty
  and Entropy") for the axiomatic derivation of entropy. A primary source worth the effort.
- **Cover & Thomas, *Elements of Information Theory*, Ch. 2** — entropy, relative entropy (KL),
  mutual information, with the key inequalities. Do the reading plus 4–5 chapter problems.
- **Goodfellow et al., *Deep Learning*, Ch. 3** (Probability and Information Theory) — the
  ML-focused summary; read alongside Cover & Thomas.
- **MML book Ch. 6** (Probability and Distributions) — for the Gaussian manipulation fluency.
- **Chris Olah, "Visual Information Theory"** — https://colah.github.io/posts/2015-09-Visual-Information/.
  The best intuition-builder for entropy/cross-entropy/KL. Read fully.

### Floating point & numerics
- **David Goldberg, "What Every Computer Scientist Should Know About Floating-Point Arithmetic"**
  (Computing Surveys, 1991; widely mirrored, e.g. in the Oracle docs). The classic. Read the first
  half carefully (formats, rounding, cancellation); skim the proofs.
- **CS:APP Ch. 2.4** (see below) — the cleanest textbook treatment of IEEE-754 encoding/rounding.
- **Nicholas Higham, *Accuracy and Stability of Numerical Algorithms* (2nd ed.)** — Ch. 1–2
  (floating point, error analysis) and Ch. 4 (summation: recursive, pairwise, Kahan). The serious
  reference; read those three chapters.
- **Micikevicius et al., "Mixed Precision Training"** — https://arxiv.org/abs/1710.03740. Why
  fp16 training needs loss scaling and fp32 master weights. Read fully (it's short).
- **Micikevicius et al., "FP8 Formats for Deep Learning"** — https://arxiv.org/abs/2209.05433.
  Defines E4M3/E5M2 and per-tensor scaling. Read fully; this is now production reality.
- **"Microscaling Data Formats for Deep Learning"** (OCP MX consortium paper, 2023) —
  https://arxiv.org/abs/2310.10537. Block-scaled MXFP8/6/4 formats; the basis of FP4 support on
  NVIDIA Blackwell. Read §1–4.
- **Google Cloud blog, "BFloat16: The secret to high performance on Cloud TPUs"** — the origin
  story of bf16. Short; read fully.
- **NVIDIA developer blog on TF32** ("TensorFloat-32 in the A100 GPU Accelerates AI Training…") —
  what TF32 actually is (a 19-bit compute mode, not a storage format). Read fully.
- **`ml_dtypes`** — https://github.com/jax-ml/ml_dtypes. NumPy dtypes for bf16/fp8/fp4 formats;
  your ground truth for the float-formats exercise.
- **Float visualizers**: Evan Wallace's "Float Toy" (https://evanw.github.io/float-toy/) and
  float.exposed. Use while doing bit-level work.

### Python / PyTorch internals
- **Edward Z. Yang, "PyTorch internals"** — http://blog.ezyang.com/2019/05/pytorch-internals/.
  THE tour of Tensor/Storage/strides/dispatch/autograd from a (former) core dev. Read it twice:
  once on Day 8, once after finishing the autograd exercise.
- **PyTorch docs, "Autograd mechanics" note** — https://pytorch.org/docs/stable/notes/autograd.html.
  The official semantics: leaf tensors, `requires_grad`, in-place rules, hooks. Read fully.
- **PyTorch docs, "Broadcasting semantics" note** — read fully; then never look it up again.
- **Andrej Karpathy, `micrograd`** — https://github.com/karpathy/micrograd, plus his video
  "The spelled-out intro to neural networks and backpropagation: building micrograd." Watch the
  video at 1.5x; then build the tensor-level version yourself (Exercise 05), which is much harder.
- **Simon Boehm's blog (siboehm.com)** — the CUDA matmul post is for a later module, but bookmark
  the site now; his "Fast Multidimensional Matrix Multiplication on CPU from Scratch" post is
  directly relevant to Days 13–14.
- **NumPy docs, "Internal memory layout of an ndarray"** — strides in NumPy; same model as
  PyTorch, cleaner docs.

### C, C++, build systems
- **CS:APP: Bryant & O'Hallaron, *Computer Systems: A Programmer's Perspective* (3rd ed.)** —
  https://csapp.cs.cmu.edu. The backbone book of this module. Use Ch. 2 (representations),
  Ch. 3 (machine-level code — §3.1–3.8 minimum), Ch. 5 (optimizing performance), Ch. 6 (memory
  hierarchy), Ch. 7 (linking). The associated CMU 15-213 lecture videos are public and excellent.
- **K&R, *The C Programming Language* (2nd ed.)** — for idiom. Skim Ch. 5 (pointers & arrays)
  and Ch. 6 (structs) as a refresher; do 5–6 exercises from Ch. 5.
- **Jens Gustedt, *Modern C*** — free PDF from the author. The C17/C23-era view: `restrict`,
  alignment, `_Atomic`. Use as reference during Days 10 and 13–14.
- **Bjarne Stroustrup, *A Tour of C++* (3rd ed., C++20)** — the fastest respectable route to
  modern C++. Read Ch. 1–7 and Ch. 12–13 (containers, algorithms); that covers RAII, move
  semantics, templates, concepts.
- **Scott Meyers, *Effective Modern C++*** — Items 1–4 (type deduction), 14–17 (special member
  functions), 23–25 (move semantics/forwarding). Reference-read these specific items.
- **learncpp.com** — free, current, exercise-driven; use it to patch any specific C++ hole fast.
- **cppreference.com** — your daily driver. Learn to read its function/template signatures early.
- **NVIDIA CUTLASS** — https://github.com/NVIDIA/cutlass. You are NOT learning CUTLASS yet; on
  Day 12 you will read a small header from it as a template-literacy test (see Exercise 07).
- **"An Introduction to Modern CMake"** — https://cliutils.gitlab.io/modern-cmake/. Read the
  first chapters ("Do's and Don'ts", basics through `target_link_libraries`). Craig Scott's
  *Professional CMake* is the deep reference if you want one.
- **Ian Lance Taylor's 20-part linker essay** (airs.com blog, 2007) — parts 1–5 for how linkers
  actually work. David Drysdale's "Beginner's Guide to Linkers" (lurklurk.org) is a gentler
  single-page alternative; read at least one of the two.
- **Matt Godbolt, Compiler Explorer** — https://godbolt.org. You will live here from Day 10 on.

### Computer architecture & CPU performance
- **CS:APP Ch. 5 & 6** — see above; these two chapters ARE Days 13–14's theory.
- **Ulrich Drepper, "What Every Programmer Should Know About Memory"** (2007) —
  https://people.freedesktop.org/~drepper/cpumemory.pdf. Read §1–4 and §6 (caches, and what
  programmers can do). Some hardware details are dated; the model is not.
- **"Latency Numbers Every Programmer Should Know"** — the Jeff Dean / Peter Norvig table;
  Colin Scott's interactive year-adjusted version is the best form of it. Memorize it (Anki).
- **Goto & van de Geijn, "Anatomy of High-Performance Matrix Multiplication"** (ACM TOMS, 2008)
  — the paper behind GotoBLAS/OpenBLAS/BLIS. Read §1–4 for the blocking hierarchy
  (GEBP/GEPP, packing). This paper is the intellectual ancestor of every GPU GEMM you will write.
- **BLIS papers / FLAME project** ("BLIS: A Framework for Rapidly Instantiating BLAS
  Functionality," ACM TOMS 2015) — optional second pass on the same ideas, cleaner taxonomy.
- **Sergey Slotin, *Algorithms for Modern Hardware*** — https://en.algorithmica.org/hpc/. A free
  web book; superb on caches, SIMD, and CPU matmul optimization. Use the chapters on memory,
  SIMD, and the matmul case study during Days 13–14.
- **Williams, Waterman, Patterson, "Roofline: An Insightful Visual Performance Model for
  Multicore Architectures"** (CACM 2009) — the roofline model's original paper. Read fully; you
  will draw rooflines for the rest of your career.
- **Agner Fog's optimization manuals** — https://www.agner.org/optimize/. Manual 1 (C++
  optimization) §§ on caches and SIMD; the instruction tables when you get to microkernels.
  Reference, not cover-to-cover.
- **Brendan Gregg, "perf Examples"** — https://www.brendangregg.com/perf.html. Your `perf`
  cookbook for Days 13–15.

---

## 4. Day-by-day lesson plan (15 days × 12 hours)

Daily rhythm (adjust clock times to taste, keep the shape):
**0800–1100** theory · **1100–1400** implementation · *1400–1500 break* ·
**1500–1800** implementation/experiments · **1800–1900** drills · **1900–2000** review, notebook, Anki authoring.

Every day ends with: (1) write the day's log entry (what you did, what surprised you, open
questions), (2) author 10–25 Anki cards from the day's material, (3) clear your Anki review queue.
From Day 2 onward the review queue is non-negotiable — it is the first thing in the 1800–1900 block.

---

### Day 1 — Study infrastructure, toolchain, and baseline measurement

- **0800–0930 · Paper-reading protocol.** Read Keshav's "How to Read a Paper" completely. Then
  apply it live: do a first pass (5–10 min) and second pass (~1 h total) on Vaswani et al. 2017,
  "Attention Is All You Need" (https://arxiv.org/abs/1706.03762). You are *not* expected to
  understand it yet — the point is to practice the protocol on a paper you will re-read in a later
  module, and to record what you couldn't follow (that list is your curriculum's ground truth).
- **0930–1100 · Spaced repetition setup.** Read Nielsen's "Augmenting Long-term Memory" fully.
  Install Anki. Create one deck (`llm-curriculum`), no sub-deck sprawl. Write your first 20 cards
  from Keshav + Nielsen themselves (e.g., "What are the three passes and the goal of each?").
  Adopt these rules, written on an index card next to your monitor: atomic cards; always ask
  "why", not just "what"; every formula card gets a companion "derive it" card; delete cards that
  feel dead.
- **1100–1230 · Engineering notebook.** Create the repo structure you will use for the whole
  curriculum: `notebook/YYYY-MM-DD.md` daily logs, `experiments/` with one directory per
  experiment containing a `README.md` (hypothesis → method → result → conclusion), everything in
  git, committed daily. Write the Day 1 entry now, including your machine's spec sheet: CPU model,
  core count, base/boost clock, L1d/L2/L3 sizes (`lscpu`, `getconf -a | grep CACHE`), RAM speed,
  and *computed* theoretical peaks: single-core fp32 GFLOP/s (clock × SIMD width × FMA ports × 2)
  and DRAM bandwidth (from memory spec). You will test these numbers on Day 13.
- **1230–1400 · Toolchain install & smoke test.** Install everything in the Prerequisites list.
  Smoke-test each: compile hello.c with `gcc -O2 -Wall`, step through it in gdb, run it under
  valgrind, record a `perf stat` of it; `python -c "import torch; print(torch.__version__)"`.
  Fix `perf_event_paranoid` now, not on Day 13.
- **1500–1630 · Baseline benchmarks.** Write and run: (a) a NumPy matmul benchmark script — time
  fp32 `A@B` at N=1024, 2048, 4096, convert to GFLOP/s (2N³ FLOPs), pin to one thread with
  `OMP_NUM_THREADS=1` and also run multithreaded; (b) STREAM-triad-style bandwidth test in Python
  (`a = b + 2*c` on 1-GB arrays, timed). Record all numbers in the notebook. These are the walls
  your Day 14 C code will be measured against.
- **1630–1800 · Benchmarking methodology.** Learn and write down the rules you'll follow all
  curriculum: warm-up iterations, median of ≥ 10 runs not mean of 3, fixed CPU frequency
  (`cpupower frequency-set` or at least noting governor state), report variance, never benchmark
  in a VM without saying so, always record compiler flags and library versions. Wrap this into a
  small Python `bench.py` helper (timer + stats + JSON output) you will reuse for months.
- **1800–1900 · Drills.** Anki: author cards for the latency-numbers table (Colin Scott's
  version): L1 ~1 ns, L2 ~4 ns, main memory ~100 ns, etc. First review session.
- **1900–2000 · Review.** Day log; list of open questions from the Vaswani second pass; commit.

### Day 2 — Linear algebra I: geometric intuition and computational fluency

- **0800–1100 · Theory.** Watch ALL of 3Blue1Brown's "Essence of Linear Algebra" (chapters 1–16,
  ~3 h at 1.25x). Take notes as *questions* ("why is det(AB)=det(A)det(B) geometrically?") — these
  become Anki cards tonight.
- **1100–1400 · Theory→paper.** Work through Kolter's "Linear Algebra Review and Reference"
  §§1–3 (through matrix inverse, orthogonality, range/nullspace, quadratic forms) with pen and
  paper: reproduce every boxed identity yourself, don't just read it. MML book Ch. 2 as backup
  where Kolter is terse.
- **1500–1800 · Implementation.** In pure Python + NumPy (no `@`, no `np.dot` except as a
  checker): implement `matmul` three ways — (i) triple loop over scalars, (ii) as "rows of A dot
  columns of B", (iii) as a sum of outer products (rank-1 updates). Verify all three agree with
  NumPy to 1e-6. Then time them at N=256 and compute how many times slower than NumPy each is
  (expect 3–4 orders of magnitude; write down *why* in one paragraph — this is the module's
  thesis statement). Implement matrix–vector as both "linear combination of columns" and "dot
  products with rows" and convince yourself they're the same computation with different loop
  orders — this duality is exactly the GPU question of "which loop does a thread own."
- **1800–1900 · Drills.** Re-derive from memory on paper: column-space picture of `Ax=b`; why
  rank(AB) ≤ min(rank A, rank B); the four fundamental subspaces and their dimensions. Anki cards.
- **1900–2000 · Review.** Log + commit.

### Day 3 — Linear algebra II: matrix calculus (the backprop prerequisite)

- **0800–1100 · Theory.** Parr & Howard, "The Matrix Calculus You Need For Deep Learning",
  §1 through the chain-rule sections, on paper: reproduce the Jacobian of every worked example
  before reading their answer. Convention decision (write it in your notebook and never waver):
  you will use *numerator layout or denominator layout* — pick denominator layout (gradients have
  the shape of the thing you differentiate with respect to; this is what PyTorch's `.grad` does)
  and note how to translate when a source uses the other.
- **1100–1400 · Theory.** Kolter §4 (gradients, Hessians, least squares gradient, eigen-things
  as optimization). MML Ch. 5.1–5.5. Derive on paper, from scratch: ∂/∂X of tr(AX), tr(XᵀAX),
  ‖Ax−b‖²; the gradient of least squares; ∂(x ᵀ A x)/∂x for non-symmetric A.
- **1500–1800 · Implementation.** Exercise 02 (see `exercises/02_matrix_calculus_problem_set.md`):
  derive by hand, then verify numerically with central finite differences in fp64, the
  vector-Jacobian products for: matmul (∂L/∂A and ∂L/∂B given ∂L/∂C for C=AB), elementwise ops,
  sum/mean/broadcast (gradient of broadcast is sum — derive why), softmax (full Jacobian
  diag(p)−ppᵀ, then the VJP shortcut), log-softmax, cross-entropy-from-logits (the famous
  `softmax(z) − onehot(y)` result — derive it twice, once by chain rule through log-softmax, once
  directly), LayerNorm (the hard one; take your time), and RMSNorm.
- **1800–1900 · Drills.** Closed-book: derive softmax VJP and cross-entropy-from-logits gradient
  on a whiteboard, speaking aloud as if in an interview. If you stumble, that's tomorrow's first
  drill too. Anki: one "derive" card per gradient from today.
- **1900–2000 · Review.** Log + commit; file the finite-difference checker into your utils — you
  will use it against your autograd on Day 9.

### Day 4 — Linear algebra III: eigen/SVD intuition + einsum fluency

- **0800–1030 · Theory.** MML Ch. 4.1–4.5 (determinant, eigenvalues, Cholesky, eigendecomposition,
  SVD). Goodfellow Ch. 2.7–2.12 as a second pass. On paper: prove that symmetric matrices have
  real eigenvalues and orthogonal eigenvectors (spectral theorem statement + the 2-line
  realness proof); derive SVD from the eigendecomposition of AᵀA; state Eckart–Young (best rank-k
  approximation) and why it matters (LoRA, KV-cache compression, quantization error analysis all
  lean on it).
- **1030–1100 · Theory.** Read Rocktäschel's "Einsum is All You Need" and the einops tutorial
  intro.
- **1100–1400 · Implementation.** Power iteration from scratch in NumPy: top eigenvalue/vector of
  a random symmetric 512×512 matrix; add deflation for the top-5; compare to `np.linalg.eigh`
  (agree to 1e-6 rtol on eigenvalues). Then compute SVD of a real grayscale image via `eigh` of
  AᵀA (NOT `np.linalg.svd`), reconstruct at ranks 1, 5, 20, 50, plot reconstruction error vs rank
  against the singular-value tail (they must match — that's Eckart–Young made visible).
- **1500–1800 · Implementation.** Exercise 01, the einsum gauntlet
  (`exercises/01_einsum_gauntlet.md`): ~20 operations (batched matmul, bilinear forms, attention
  scores `bhqd,bhkd->bhqk`, traces, outer products, tensor contractions…) each written three ways:
  explicit loops, `np.einsum`, and vectorized NumPy — all agreeing to 1e-6. Timed drill at the
  end: given an English description, write the einsum string in under 60 seconds, 10 in a row.
- **1800–1900 · Drills.** Closed book: write the einsum for multi-head attention scores and
  output (`bhqk,bhkd->bhqd`); explain aloud what SVD does geometrically (rotate–scale–rotate);
  re-derive gradient-of-broadcast-is-sum. Anki.
- **1900–2000 · Review.** Log + commit.

### Day 5 — Probability & information theory: entropy to perplexity

- **0800–1000 · Theory.** Chris Olah, "Visual Information Theory" (fully). Then Shannon 1948
  Part I §6: the three axioms and the proof sketch that H = −Σ p log p is forced. Derive on paper:
  H is maximized by the uniform distribution (Lagrange multipliers or Jensen).
- **1000–1200 · Theory.** Cover & Thomas Ch. 2: entropy, joint/conditional entropy, KL
  divergence, mutual information, Jensen's inequality, Gibbs' inequality (KL ≥ 0 — derive it).
  Goodfellow Ch. 3.13 as the ML summary. Derive: cross-entropy H(p,q) = H(p) + KL(p‖q), and
  therefore why minimizing cross-entropy with fixed data distribution = minimizing KL = maximum
  likelihood. This chain of equalities is an interview staple — own it.
- **1200–1400 · Implementation.** From scratch in NumPy: `entropy(p)`, `cross_entropy(p, q)`,
  `kl(p, q)` handling zeros correctly (0 log 0 = 0; q=0 where p>0 → ∞ — test these edge cases).
  Then the numerics: implement `softmax` and `log_softmax` naively, find the exact fp32 logit
  value where naive softmax overflows (exp overflows fp32 just above 88.72 — find it empirically),
  implement the max-subtraction trick and log-sum-exp, and show they are exact where the naive
  version fails. Write a one-paragraph note: this same trick is the mathematical heart of online
  softmax and FlashAttention.
- **1500–1730 · Implementation.** Perplexity end-to-end: take a public-domain text (e.g.
  Shakespeare from Karpathy's char-rnn data), build character-level unigram and bigram models with
  add-α smoothing, compute cross-entropy in bits/char and perplexity on a held-out split. Verify:
  bigram beats unigram; perplexity of a uniform model over V symbols is exactly V (unit test).
  Then connect to LLMs: write the formula for perplexity of an autoregressive LM (exp of mean
  token NLL) and note the subtleties (per-token vs per-byte, context length dependence).
- **1730–1800 · Experiment.** Temperature: show how scaling logits by 1/T changes the entropy of
  softmax output; plot entropy vs T for a fixed logit vector. (You'll meet this in sampling and
  in distillation.)
- **1800–1900 · Drills.** Closed book: derive KL ≥ 0 via Jensen; state and explain the
  cross-entropy = entropy + KL decomposition; compute H of a coin with p=0.9 mentally (~0.47
  bits — practice the log2 arithmetic). Anki.
- **1900–2000 · Review.** Log + commit.

### Day 6 — Floating point I: IEEE-754 and the ML format zoo

- **0800–1100 · Theory.** CS:APP §2.4 completely (fractional binary, IEEE-754 encoding,
  normalized/denormalized, special values, rounding modes). Then Goldberg 1991 first half. With
  Float Toy open, decode by hand (paper first, tool to check): 0.5, −0.15625, 1/3, the largest
  finite fp32, the smallest positive normal and subnormal fp32, NaN vs ±Inf encodings. Derive the
  machine epsilon of fp32 (2⁻²³) and fp64 (2⁻⁵²) from the format, and the "~7 vs ~16 decimal
  digits" rule.
- **1100–1400 · Theory→formats.** Build the format table from first principles — for each of
  fp64, fp32, tf32, fp16, bf16, fp8-E4M3, fp8-E5M2: sign/exponent/mantissa bits, bias, max
  finite, min normal, min subnormal, epsilon, decimal digits. Then read: the Google bf16 blog
  (why bf16 = fp32's exponent range with 8 mantissa bits → no loss scaling needed, gradients
  don't underflow), the NVIDIA TF32 blog (a compute mode inside tensor cores, not a storage
  type), and Micikevicius et al. FP8 paper §1–4 (why E4M3 for forward/weights, E5M2 for
  gradients; per-tensor scaling). Skim the MX microscaling paper §1–4 (block-of-32 shared scales;
  MXFP4 — the Blackwell-era direction). Anki-card the whole table.
- **1500–1800 · Implementation.** Exercise 03 part A (`exercises/03_float_formats.md`): in
  Python first, write bit-exact encode/decode between fp32 and each of fp16, bf16, E4M3, E5M2 —
  handling round-to-nearest-even, subnormals, overflow-to-inf (and E4M3's quirk: no inf, S.1111.111
  is NaN, max finite 448). Verify exhaustively: all 65,536 fp16 bit patterns and all 256 patterns
  of each fp8 format round-trip against `ml_dtypes` exactly. This is fiddly and that is the point
  — you will handle these bit patterns again inside kernels.
- **1800–1900 · Drills.** From memory: fill in the full format table on paper; explain aloud
  "why does bf16 exist" in 60 seconds (answer must mention dynamic range vs precision, gradient
  underflow in fp16, and loss scaling); explain E4M3 vs E5M2 role split.
- **1900–2000 · Review.** Log + commit.

### Day 7 — Floating point II: error analysis, summation, and mixed-precision reality

- **0800–1030 · Theory.** Higham Ch. 1–2: the (1+δ) rounding model, forward vs backward error,
  conditioning, catastrophic cancellation. Work his small examples by hand. Derive: relative
  error of fl(a+b); why subtracting nearby numbers destroys relative accuracy; condition number
  of summation.
- **1030–1200 · Theory.** Higham Ch. 4 (summation): recursive summation error bound
  ~(n−1)u·Σ|xᵢ|, pairwise summation ~log₂(n)·u, Kahan compensated summation ~2u. Understand *why*
  Kahan works (the compensation term recovers the low bits) — you will re-derive it tonight.
- **1200–1400 · Implementation.** Exercise 03 part B: in C (fp32), implement naive, pairwise,
  and Kahan summation. Test harness: sum n = 10³…10⁸ samples designed to be hostile (uniform
  randoms; the constant 0.1; 1.0 followed by 10⁸ copies of 1e-8 — naive fp32 gets this badly
  wrong). Reference = fp64 naive sum. Plot relative error vs n, log-log, all three methods.
  Acceptance: your plot shows naive error growing ~O(n), pairwise ~O(log n), Kahan flat near
  machine epsilon.
- **1500–1700 · Experiments.** (a) Dot products: fp16 inputs with fp16 accumulation vs fp16
  inputs with fp32 accumulation, at n = 4096 (the K-dimension of a real matmul tile). Measure
  error against fp64. Write the takeaway: this is exactly why tensor cores accumulate in fp32,
  and why an fp8 GEMM's accumulator precision is a first-class design decision. (b) Demonstrate
  fp32 `(a+b)+c ≠ a+(b+c)` with a concrete triple, then write one paragraph on the consequence:
  parallel reductions are non-deterministic unless you fix the reduction tree — a real
  reproducibility issue in training runs.
- **1700–1800 · Reading.** Micikevicius et al. "Mixed Precision Training" (1710.03740) fully:
  loss scaling, fp32 master weights, which ops stay in fp32. Second pass over your Day 6 notes:
  you now have the vocabulary to say precisely *why* each design choice exists.
- **1800–1900 · Drills.** Re-derive Kahan summation from memory in pseudocode and explain the
  compensation step aloud. State the three summation error bounds. Anki.
- **1900–2000 · Review.** Log + commit.

### Day 8 — PyTorch I: tensors, storage, strides, broadcasting

- **0800–1000 · Theory.** ezyang's "PyTorch internals" post, first read (through the
  strides/views/dispatch sections). NumPy's "Internal memory layout of an ndarray" doc. PyTorch
  broadcasting-semantics note.
- **1000–1400 · Implementation.** Exercise 04 (`exercises/04_stride_tensor.md`): build
  `PureTensor`, a pure-Python tensor with a flat `array` storage, `shape`, `strides`, `offset`.
  Implement WITHOUT copying data: `reshape` (only when contiguous-compatible — detect it),
  `transpose`/`permute`, slicing with steps, `expand` (stride-0 broadcasting), `__getitem__`,
  `contiguous()` (the one place copying is allowed), and a general `broadcast_binary_op`.
  Every behavior must match `torch` on randomized tests: same shapes, same values, same
  "view vs copy" behavior (verify via mutation: change a view element, check the base changed).
- **1500–1730 · Experiments.** With real `torch` now: (a) predict, then verify, `stride()` after
  each of ten operations (`t()`, `unsqueeze`, `expand`, `narrow`, `permute`, …); (b) find three
  ops that silently copy vs return views and prove it with `data_ptr()`; (c) measure the cost of
  contiguity: time `x.sum(dim=0)` vs `x.t().contiguous().sum(dim=1)` and a matmul on contiguous
  vs non-contiguous inputs at 4096²; explain results in terms of memory access patterns (this is
  Day 13 foreshadowed); (d) memory-format experiment: channels-last vs contiguous on a conv
  (just observe and note — this is the CPU version of "layout matters for kernels").
- **1730–1800 · Reading.** PyTorch "Autograd mechanics" note, first pass (prep for tomorrow).
- **1800–1900 · Drills.** On paper, from memory: given shape (3,1,5) op shape (4,5), write the
  broadcast result shape and the stride tricks that implement it; compute the strides of a
  contiguous (2,3,4) tensor and of its permute(2,0,1). Explain aloud why `view` can fail after
  `transpose` but `reshape` doesn't (and what reshape does instead). Anki.
- **1900–2000 · Review.** Log + commit.

### Day 9 — PyTorch II: autograd, inside and out

- **0800–1000 · Theory.** Watch Karpathy's micrograd video (2.5 h at 1.5x ≈ 1.7 h). Skim the
  micrograd repo (it's ~150 lines).
- **1000–1400 · Implementation.** Exercise 05 (`exercises/05_tensor_autograd.md`): build
  `minigrad` — a *tensor-valued*, NumPy-backed autograd engine. Reverse-mode, topological sort,
  accumulation into `.grad`. Ops: add/mul/matmul with full broadcasting support (the gradient
  must un-broadcast by summing over broadcast dimensions — you derived this on Day 3), relu,
  exp/log, sum/mean along dims, reshape/transpose, and a fused
  `cross_entropy_from_logits`. This is a real engineering task; budget the full block.
- **1500–1700 · Implementation.** Validate `minigrad`: every op's gradient against your Day 3
  finite-difference checker (fp64, rtol 1e-5) AND against PyTorch on identical random inputs.
  Then train a 2-layer MLP on a toy 2-class spiral dataset with your engine only; loss must
  decrease monotonically-ish to < 0.1.
- **1700–1800 · Theory.** ezyang post, second read (autograd/dispatch sections now that you've
  built one). PyTorch autograd-mechanics note, second pass: leaf vs non-leaf, `retain_graph`,
  in-place ops and version counters, `torch.no_grad`, hooks. Read the docs for
  `torch.utils.checkpoint` and write three sentences on the recompute-vs-store tradeoff
  (activation checkpointing is a Module-on-training topic; plant the seed now).
- **1800–1900 · Drills.** Whiteboard, closed book: draw the autograd graph for
  `loss = ((W2 @ relu(W1 @ x)) - y).pow(2).sum()` and annotate every backward edge with its VJP.
  Explain aloud why reverse mode (not forward mode) is right for scalar-loss/many-params.
  Anki.
- **1900–2000 · Review.** Log + commit; tag the `minigrad` repo v0.1.

### Day 10 — C: pointers, memory, and undefined behavior (the honest rebuild)

- **0800–1000 · Theory.** CS:APP §3.1–3.5, 3.8–3.9 (machine code, registers, addressing modes,
  arrays/structs in memory) — read with Compiler Explorer open, checking each C construct against
  the asm gcc -O1 emits. K&R Ch. 5 refresher on pointer/array duality.
- **1000–1400 · Implementation.** Pointer bootcamp, in C, compiled with
  `-Wall -Wextra -fsanitize=address,undefined`: (a) implement `memcpy`, `memset`, `strlen`,
  and a `swap` via pointers; (b) implement a growable array (`vec_push`/`vec_get`, amortized
  doubling, proper `realloc` handling); (c) implement an *aligned arena allocator*
  (`arena_alloc(arena, size, align)` bumping a pointer with alignment fix-up, `arena_reset`) —
  arenas are how serious ML systems manage scratch memory, and you'll want this on Day 14;
  (d) a 2-D row-major matrix type as one flat allocation + index arithmetic `a[i*ld + j]` —
  understand *leading dimension* now, it's in every BLAS and cuBLAS signature.
- **1500–1700 · Implementation.** Break things on purpose: write 6 tiny programs each containing
  one classic bug — use-after-free, off-by-one heap overflow, uninitialized read, double free,
  stack buffer overflow, signed overflow UB. For each: observe the raw crash (or worse, silent
  wrong answer), then diagnose with ASan, then with valgrind, then in gdb. Write one line per
  tool on what it caught and missed.
- **1700–1800 · Theory.** Struct layout & alignment: predict `sizeof` for five structs with mixed
  members, verify, reorder members to shrink them. Read Gustedt (*Modern C*) on `restrict` and
  alignment; write the two-line summary of what `restrict` promises the compiler (this matters
  for matmul codegen on Day 14).
- **1800–1900 · Drills.** From memory: draw the address space of a process (text/data/heap/stack);
  explain `T *p; p+1` arithmetic; explain aloud the difference between an array and a pointer in
  C. Anki: alignment rules, UB list, tool capabilities.
- **1900–2000 · Review.** Log + commit.

### Day 11 — C++: RAII, move semantics, and ownership

- **0800–1100 · Theory.** *A Tour of C++* Ch. 1–6 (basics through essential operations: RAII,
  copy/move, resource management). Meyers Items 14–17 (special member functions) and 23–25
  (std::move, forwarding). Take notes as rules ("rule of five/zero", "moved-from = valid but
  unspecified").
- **1100–1400 · Implementation.** Build `Tensor`, a C++ RAII class owning an aligned fp32 buffer:
  destructor frees; copy ctor/assignment deep-copies; move ctor/assignment steals (and you verify
  with instrumented counters that a `std::vector<Tensor>` `push_back` sequence moves rather than
  copies after `reserve`); shape/strides members; `operator()(i, j)` indexing. Then re-implement
  ownership three ways and articulate when each is right: raw owning pointers (never, and say
  why), `std::unique_ptr<float[]>` with custom aligned deleter, `std::shared_ptr` (and its cost:
  atomic refcount — measure a tight loop of shared_ptr copies vs raw pointer passes).
- **1500–1730 · Implementation.** RAII beyond memory: write a `ScopedTimer` (RAII benchmark
  timer logging on destruction — you'll use it constantly), and a `File` wrapper around `FILE*`.
  Exceptions vs error codes: read Tour Ch. 4's error-handling section; write your policy note
  (kernels and hot paths: no exceptions; tooling: fine). Then const-correctness pass over
  `Tensor`: every method const that can be, `const&` parameters, understand `const float*` vs
  `float* const`.
- **1730–1800 · Reading.** Browse the PyTorch C++ source for 15 minutes (aten/src/ATen) not to
  understand it, but to observe: RAII everywhere, `TensorImpl`/intrusive refcounting, macros for
  dtype dispatch. Write down three idioms you recognized.
- **1800–1900 · Drills.** Closed book: write the rule-of-five signatures for a resource-owning
  class on paper; explain aloud what happens (ctors/dtors called, in order) for
  `f(Tensor t)` vs `f(const Tensor& t)` vs `f(Tensor&& t)`. Anki.
- **1900–2000 · Review.** Log + commit.

### Day 12 — C++ templates (enough to read CUTLASS) + build systems, compilers, linkers

- **0800–1000 · Theory.** Tour Ch. 7–8 (templates, concepts) and Meyers Items 1–4 (deduction).
  Focus list, because CUTLASS uses all of it: class/function templates, *non-type template
  parameters* (`template<int M, int N>` — compile-time tile shapes, THE CUTLASS idiom),
  specialization, `constexpr`/`static_assert`, `using` aliases, CRTP (recognize it, don't master
  it), and reading multi-page template error messages without panic.
- **1000–1200 · Implementation.** Write: (a) `template<typename T, int Rows, int Cols> class
  TileMatrix` with compile-time size, `static_assert`ed alignment, and a `constexpr` size
  calculation; (b) a `dot<T, N>` with the loop unrolled via template recursion or
  `if constexpr` — inspect on godbolt that -O2 fully unrolls and vectorizes it; (c) a trait
  `is_supported_dtype<T>` used with `static_assert`. These three patterns are 80% of the template
  literacy CUTLASS demands.
- **1200–1400 · Reading test.** Exercise 07: clone CUTLASS. Read
  `include/cutlass/gemm_coord.h` and skim `include/cutlass/gemm/threadblock/` headers. You will
  understand almost none of the GPU semantics — fine. Your task: for one header, annotate every
  *template mechanism* you see (non-type params carrying tile shapes, nested `using Shape = ...`
  aliases, static constexpr members, partial specialization). Success = the C++ no longer looks
  like line noise, only the GPU concepts do.
- **1500–1700 · Build systems.** Make first: write a `Makefile` for your Day 10–11 code by hand
  (pattern rules, automatic variables, header-dependency handling with `-MMD`), understand
  exactly what `make` rebuilds and why. Then Modern CMake (cliutils guide, first chapters):
  re-build the same project with `CMakeLists.txt` using targets
  (`add_library`/`add_executable`/`target_link_libraries`/`target_compile_options`), build both
  Debug and Release from separate build dirs, and add a CTest that runs your test binary.
- **1700–1800 · Compilers & linkers.** The pipeline by hand on a two-file program: `gcc -E`
  (preprocess), `-S` (asm), `-c` (object), link — inspect each stage; use `nm` and `objdump -d`
  on the .o files; create an undefined-reference error on purpose and read it *with
  comprehension*; static vs shared: build your Day 11 `Tensor` as `.a` and `.so`, observe
  `ldd`, understand `-fPIC`. Read Drysdale's "Beginner's Guide to Linkers" (or Taylor essays
  1–5) tonight if this felt shaky. Also learn the flags you'll use for months:
  `-O2/-O3 -march=native -ffast-math` (and write three sentences on why `-ffast-math` is
  *dangerous* for numerics you now understand — it licenses reassociation, breaking Kahan).
- **1800–1900 · Drills.** Closed book: sketch the compile→link pipeline and what each stage
  consumes/produces; explain aloud what a non-type template parameter is and why CUTLASS shapes
  are template parameters instead of function arguments (answer: compile-time tiling → full
  unrolling and register allocation). Anki.
- **1900–2000 · Review.** Log + commit.

### Day 13 — Memory hierarchy: caches, measurement, and the naive matmul autopsy

- **0800–1100 · Theory.** CS:APP Ch. 6 in full (storage technologies fast-skim; §6.2–6.7 —
  locality, cache organization (sets/ways/lines), write policies, "cache-friendly code", the
  memory mountain — carefully). Cross-reference Drepper §3–4 for deeper cache detail. On paper:
  given your actual CPU's L1d (e.g. 48 KB, 12-way, 64 B lines), compute sets, index/tag bit
  split, and how many fp32 matrix rows of N=1024 fit.
- **1100–1300 · Implementation.** Measure your own memory mountain: write the classic
  stride/size sweep (read an array of size S with stride k, GB/s heatmap) in C; identify L1/L2/L3
  capacity cliffs and the stride at which bandwidth collapses (= line size). Verify against
  `lscpu` truth. Also write a pointer-chasing latency benchmark (dependent loads through a
  shuffled permutation) to measure *latency* (not bandwidth) per level; compare with the Anki
  latency table you memorized on Day 1.
- **1300–1400 · Theory.** The roofline model: read Williams et al. (CACM 2009). Compute, for
  your machine: single-core peak GFLOP/s (from Day 1), measured DRAM bandwidth (from today), and
  the ridge-point arithmetic intensity. Then compute AI for: dot product (~0.25 FLOP/byte in
  fp32 — memory bound, forever), naive matmul as implemented (streams B N times), ideally-blocked
  matmul (~N/… → compute bound). Draw the roofline, place these points. This one chart is the
  most reused mental object in the entire curriculum.
- **1500–1730 · Implementation.** Exercise 06 phase 1 (`exercises/06_blocked_matmul.md`): naive
  fp32 matmul in C (i-j-k triple loop), correctness-checked against a NumPy-generated golden
  file. Benchmark properly (Day 1 methodology) at N=256…2048. Then the autopsy with `perf stat
  -e cycles,instructions,cache-references,cache-misses,L1-dcache-load-misses,LLC-load-misses`:
  all six loop orders (ijk, ikj, jik, jki, kij, kji) at N=1024 — a table of GFLOP/s and miss
  rates. Explain every row in terms of which matrix is streamed with stride N. (ikj wins among
  naive orders; know exactly why: B is read along rows, C accumulates along rows, unit stride.)
- **1730–1800 · Experiment.** The power-of-two pathology: benchmark naive matmul at N=1024 vs
  N=1040. If your machine shows the associativity/aliasing dip, explain it with your set/index
  computation from this morning; if not, provoke it with a strided column sweep. Either way,
  write the note: dimension padding exists for a reason (and reappears as shared-memory bank
  conflicts on GPUs).
- **1800–1900 · Drills.** From memory: latency table recital; sketch a 4-way set-associative
  cache lookup (index/tag/offset); define arithmetic intensity and place dot-product and matmul
  on a roofline. Anki.
- **1900–2000 · Review.** Log + commit.

### Day 14 — The climb: cache-blocked, vectorized matmul

- **0800–0930 · Theory.** Goto & van de Geijn, "Anatomy of High-Performance Matrix
  Multiplication" §1–4: the blocking hierarchy (which block lives in which cache level), packing,
  and the microkernel concept. Map their picture to your machine's cache sizes (choose Mc, Kc,
  Nc, and microkernel MR×NR candidates for YOUR L1/L2/L3 — show the arithmetic in your
  notebook).
- **0930–1000 · Theory.** Slotin (Algorithmica) matmul chapter and/or Boehm's CPU matmul post —
  a modern worked example of the same climb you're about to do. First pass only; don't copy code.
- **1000–1400 · Implementation.** Exercise 06 phases 2–3: (2) loop-reorder + single-level
  blocking: tile i/j/k with block sizes chosen from your cache math; sweep block sizes
  empirically (script it; heatmap GFLOP/s over (Mc, Kc)) and compare the empirical optimum with
  your prediction — reconcile any gap in writing. (3) Packing: copy A- and B-panels into
  contiguous buffers (your Day 10 arena) before the inner loops; measure the win and explain it
  (TLB + conflict misses + prefetch friendliness).
- **1500–1800 · Implementation.** Exercise 06 phase 4: the microkernel. Write an MR×NR register
  microkernel — first in plain C with `restrict` and fixed trip counts (check on godbolt that
  the compiler vectorizes and keeps the C-tile in registers), then, if compiler codegen
  disappoints, with AVX2/FMA intrinsics (`_mm256_fmadd_ps`) directly. Wire it into the blocked
  loop nest. Benchmark the full ladder: naive → reordered → blocked → packed → microkernel, at
  N=1024/2048/4096, single-threaded, plotted as GFLOP/s bars with the roofline peak and
  single-thread OpenBLAS as horizontal lines. Acceptance criteria in the exercise file (headline:
  ≥ 10× naive and ≥ 30% of single-thread OpenBLAS at N=2048; stretch ≥ 50%).
- **1800–1900 · Drills.** Explain the whole ladder aloud, from memory, with numbers from your own
  runs ("blocking bought 4× because…"). This narration IS a kernel-interview answer; rehearse it
  until it's 5 fluent minutes. Anki: Goto blocking picture, your final GFLOP/s numbers.
- **1900–2000 · Review.** Log + commit. If you're short of the acceptance bar, note hypotheses —
  Day 15 has a buffer block to close it.

### Day 15 — Consolidation, assessment, and the bridge to Module 01

- **0800–1000 · Buffer / polish.** Finish anything red: matmul below the bar (common fixes:
  microkernel too small → register underutilization; no packing; block sizes off by 2×), flaky
  float round-trip edge cases, minigrad broadcast gradients. If everything's green, do the
  stretch goals: OpenMP-parallel outer loop of your matmul (then re-benchmark and compute
  scaling efficiency vs cores), or add fp16-storage/fp32-accumulate to your matmul and measure
  error against fp64 reference (tying Day 7 to Day 14 — this is literally what tensor cores do).
- **1000–1300 · Written self-exam, closed book.** Full interview simulation; grade yourself
  honestly against the answer notes you wrote during the module: (1) derive
  cross-entropy-from-logits gradient; (2) derive the softmax Jacobian and give the VJP trick;
  (3) fill in the complete float-format table and explain bf16-vs-fp16 and E4M3-vs-E5M2 in
  words; (4) explain Kahan summation with pseudocode from memory; (5) given shape/stride
  puzzles, predict views vs copies; (6) draw the autograd graph and VJPs for a 2-layer MLP;
  (7) state the latency table; (8) draw your machine's roofline, place naive and blocked matmul
  on it, and narrate the optimization ladder with your measured numbers; (9) write the einsum
  for multi-head attention scores/output; (10) explain what a non-type template parameter is and
  why tile shapes are template parameters in CUTLASS. Pass bar: 8/10 without hesitation.
- **1400–1600 · Oral exam.** Rubber-duck (or a friend, or record yourself): 20 minutes on "take
  me from a naive matmul to 50% of BLAS," 10 minutes on "why does bf16 exist," 10 minutes on
  "how does autograd work." Listen to the recording; note every hedge and um; re-record the
  weakest one.
- **1600–1800 · Repo & notebook hygiene.** Every exercise: README with results tables/plots,
  reproducible `make`/`cmake` build, pinned versions. Write the module retrospective (1 page):
  what was hardest, what you'd redo, open questions going into Module 01 (and into CUDA-land, come Module 04). Prune your Anki deck:
  delete dead cards, fix leeches; deck should be ~250–400 cards, all reviewed at least once.
- **1800–1900 · Bridge reading.** First pass (Keshav-style, 10 min each) on the GPU arc ahead:
  the PMPP book's table of contents (Programming Massively Parallel Processors, Kirk & Hwu/El
  Hajj), and the CUDA C Programming Guide's chapter list. Modules 01–03 (LLMs top-down,
  transformers from scratch, the training deep dive) come first, but this module's matmul climb
  pays off most directly in Module 04 (GPU architecture & CUDA) — write down five questions you
  expect Module 04 to answer. Note explicitly, in your log, the mapping you now own: cache blocking ↔
  shared-memory tiling; microkernel registers ↔ register tiles/tensor-core fragments; packing ↔
  coalesced global→shared loads; roofline ↔ roofline (unchanged!).
- **1900–2000 · Final review.** Log, commit, tag `module-00-complete`.

---

## 5. Exercises & projects

Detailed specs live in `exercises/`. Summary with acceptance criteria:

| # | Exercise | Acceptance criteria |
|---|----------|---------------------|
| 01 | **Einsum gauntlet** (`01_einsum_gauntlet.md`) | 20/20 ops implemented as loops + einsum + vectorized, all agreeing ≤ 1e-6 rel. err (fp64); timed drill: 10/10 English→einsum strings in < 60 s each. |
| 02 | **Matrix-calculus problem set** (`02_matrix_calculus_problem_set.md`) | All 12 gradients derived on paper AND verified by your central-difference checker at rtol 1e-5 (fp64), including LayerNorm and cross-entropy-from-logits. |
| 03 | **Float formats & summation lab** (`03_float_formats.md`) | Part A: bit-exact round-trip vs `ml_dtypes` for all 65,536 fp16 and all 256 patterns of E4M3 & E5M2 (0 mismatches, subnormals and NaN/Inf included). Part B: log-log error plot showing naive O(n) / pairwise O(log n) / Kahan ~flat; Kahan beats naive by ≥ 10³ at n=10⁸ on the hostile inputs. |
| 04 | **Stride-tensor library** (`04_stride_tensor.md`) | Pure-Python `PureTensor` passes randomized differential tests vs PyTorch for reshape/permute/slice/expand/broadcast ops (≥ 1000 random cases, 0 failures), with zero data copies except `contiguous()` — verified by mutation tests. |
| 05 | **`minigrad` tensor autograd** (`05_tensor_autograd.md`) | Every op's grad matches finite differences AND PyTorch (rtol 1e-5, fp64); trains a 2-layer MLP on spiral data to loss < 0.1 using only your engine; handles broadcasting gradients correctly (dedicated tests). |
| 06 | **Cache-blocked matmul** (`06_blocked_matmul.md`) | Correctness vs golden file ≤ 1e-4 max rel. err at N=2048 (fp32). Performance, single-thread, N=2048: ≥ 10× your naive ijk AND ≥ 30% of single-thread OpenBLAS `sgemm` on the same machine. Stretch: ≥ 50% of OpenBLAS; OpenMP version ≥ 70% parallel efficiency at 8 cores. Deliverables: 6-loop-order `perf` table, block-size heatmap, ladder bar chart with roofline. |
| 07 | **CUTLASS template read-through** (`07_cutlass_reading.md`) | One CUTLASS header annotated line-by-line for template *mechanisms* (not GPU semantics); you can explain aloud what every template construct in it does syntactically. |
| — | **Study infrastructure** (Day 1, ongoing) | Anki deck ≥ 250 cards by Day 15 with 100% review compliance from Day 2; daily notebook entries all 15 days, committed to git. |

---

## 6. Self-assessment: you may move on when…

- [ ] You can derive, on a whiteboard with no notes, the gradients of: matmul (both operands),
  softmax (Jacobian + VJP), log-softmax, cross-entropy-from-logits, LayerNorm, and RMSNorm.
- [ ] Given any tensor contraction described in English, you write the correct einsum string in
  under a minute, and can state which axes are batch, contracted, and free.
- [ ] You can state Eckart–Young and explain in two minutes how SVD intuition connects to
  low-rank ideas in ML (LoRA-style factorization), plus implement power iteration cold.
- [ ] You can explain the chain cross-entropy = entropy + KL = (up to constants) negative log
  likelihood, derive KL ≥ 0, and compute a perplexity by hand for a toy distribution.
- [ ] You can fill in the full format table (fp32/tf32/fp16/bf16/E4M3/E5M2: bits, bias, max,
  min normal, epsilon) from memory, and answer "why bf16?", "why is E5M2 for gradients?", and
  "what is a microscaling (MX) format?" fluently.
- [ ] You can write Kahan summation from memory, state the error bounds of naive/pairwise/Kahan,
  and explain why fp32 accumulation for fp16/fp8 GEMMs is non-negotiable — with error numbers
  from your own experiments.
- [ ] Given a PyTorch tensor op sequence, you predict shapes, strides, and view-vs-copy without
  running it — and you can explain what `contiguous()` costs and when it's worth it.
- [ ] Your `minigrad` exists, passes its differential tests, and you can explain reverse-mode AD
  (topological order, VJPs, gradient accumulation, why broadcasting needs sum-reduction in
  backward) to a rubber duck in five minutes.
- [ ] You can write correct, ASan-clean C with manual memory management; you know what UB is and
  can name six examples; you can explain RAII, the rule of five, and move semantics with code.
- [ ] You can read a CUTLASS header and parse every template mechanism in it; you can write a
  `Makefile` and a modern `CMakeLists.txt` from scratch; you can narrate compile→assemble→link
  and use `nm`/`objdump` to debug an undefined reference.
- [ ] You can recite the latency numbers table, sketch set-associative cache lookup, and compute
  arithmetic intensity for dot/matmul/elementwise ops.
- [ ] Your blocked matmul hits the acceptance bar, and you can narrate the full optimization
  ladder — with your own measured numbers and a roofline — as a fluent 5-minute answer.
- [ ] Your Anki deck is alive (≥ 250 cards, reviews current) and your notebook has 15 daily
  entries in git.

If more than two boxes are unchecked, spend up to 2 extra days closing them before Module 01 —
but no more than 2; some consolidation happens naturally via Anki during later modules.

---

## 7. Common pitfalls

1. **Watching instead of deriving.** 3Blue1Brown feels like understanding. It isn't, yet. The
   test is always: blank paper, closed book, derive it. If a day's drill block gets skipped, the
   day didn't happen.
2. **Skipping the study-infrastructure day because it "isn't real content."** It is the highest
   ROI day in the module. People who skip Anki re-learn floating-point formats three times over
   the following months; people who skip the notebook re-run benchmarks they've already run.
3. **Layout-convention chaos in matrix calculus.** Half your gradient "errors" will be transposes
   caused by mixing numerator- and denominator-layout sources. Pick denominator layout on Day 3,
   write it on the wall, and translate all sources into it.
4. **Verifying gradients only against PyTorch.** PyTorch agrees with PyTorch. Finite differences
   are the independent oracle; use fp64 and central differences, and know their failure modes
   (kinks in relu at 0, catastrophic cancellation if h is too small — h ≈ cbrt(eps)·scale).
5. **Believing benchmarks taken with turbo/thermal noise, single runs, or debug builds.** Fixed
   frequency governor, warm-ups, medians, `-O3 -march=native`, record everything. A benchmark
   without recorded compiler flags is a rumor.
6. **Testing float conversions on "nice" values only.** The bugs live in subnormals,
   round-to-nearest-*even* ties, negative zero, NaN payloads, and E4M3's missing infinity.
   Exhaustive enumeration (all 2¹⁶ fp16 values) is cheap — do it.
7. **Treating strides as PyTorch trivia.** Strides are the module's secret protagonist: they are
   how you'll reason about coalescing, bank conflicts, and tensor-core fragment layouts later.
   If `expand` via stride-0 doesn't feel obvious, redo Exercise 04.
8. **Blocking the matmul with copy-pasted block sizes.** Block sizes derived from *your* cache
   sizes, then swept empirically, then the discrepancy explained — that loop (predict → measure →
   reconcile) is the actual skill. Copying Mc=256 from a blog teaches nothing.
9. **Trying to learn "all of C++."** You need a specific, bounded subset: RAII, ownership, moves,
   const, and template *reading* fluency. Depth beyond that is procrastination at this stage;
   you'll grow the subset when CUDA C++ demands it.
10. **`-ffast-math` everywhere.** It reassociates floating point, silently destroying Kahan
    summation and reproducibility. Know exactly when you're licensing that and why. (Same story
    later with GPU fast-math intrinsics.)
11. **Racing through Days 13–14 to "get to the GPU stuff."** This CPU matmul *is* the GPU stuff,
    with a simpler machine. Every hour here repays itself several times over in the CUDA
    modules; students who shortcut it hit a wall at shared-memory tiling.
12. **Letting the Anki queue die during hard implementation days.** The queue is 20–30 minutes.
    It is load-bearing. Do it before the drills block, every day, including Day 14.
