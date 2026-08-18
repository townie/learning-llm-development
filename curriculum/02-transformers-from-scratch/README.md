# Module 02 — Transformers from Scratch

**Duration:** 21 days × 12 hours
**Prerequisite modules:** Module 00 (environment, math), Module 01 (LLMs top-down: tokenization, sampling, evals, scaling laws)
**Deliverables:** a scalar autograd engine + a NumPy tensor autograd engine; the complete makemore arc culminating in fully-manual backprop through an MLP+BatchNorm network; a from-scratch GPT with learned/sinusoidal/RoPE positions; a trained GPT-2 124M-class model matching OpenAI's checkpoint on HellaSwag; from-scratch implementations of RMSNorm, SwiGLU, GQA/MQA, sliding-window/hybrid attention, a top-k MoE layer with load balancing, and MLA (DeepSeek-style) verified equivalent in training and inference forms; a C-language GPT-2 forward pass validated against llm.c; and a "nanoLlama-MoE" modernized trainer with an ablation table.

---

## 1. Why this module exists

A GPU-kernel engineer at a frontier lab spends their days making one specific computation fast: the transformer forward and backward pass. You cannot optimize what you cannot write from memory. When you later stare at an Nsight Compute trace of a fused RMSNorm kernel, or debate whether MLA's absorbed-weight inference form changes the GEMM shapes your kernel must serve, the difference between "I've read about attention" and "I have implemented attention five ways, differentiated it by hand, and diffed my version against three production codebases" is the difference between guessing and knowing. This module is where you earn that knowledge, the hard way: every component implemented in pure PyTorch, every gradient re-derived on paper and checked numerically against autograd, every implementation diffed against a production one afterward.

The module also builds the skill interviews actually probe. Frontier-lab interviews for performance roles routinely include: derive backprop through softmax + cross-entropy on a whiteboard; write causal multi-head attention from a blank editor; explain why the KV cache exists and compute its size for a given config; explain what MLA buys over GQA and where the FLOPs move. Every one of those is a day in this module. And the architecture menu matters directly for kernels: RMSNorm vs LayerNorm changes what you fuse; GQA changes the shape and arithmetic intensity of decode attention; MoE turns an MLP into a grouped-GEMM-plus-routing problem that dominates modern training fleets; MLA is a bet that re-computing (FLOPs) is cheaper than re-reading (bandwidth) — the central trade of your future job. Anthropic's fleet spans NVIDIA GPUs, Google TPUs, and AWS Trainium; the architecture-level understanding you build here is the platform-neutral layer that transfers across all three, which is exactly why it comes before any CUDA.

Finally, this module is the Karpathy path done fully and honestly. The "Neural Networks: Zero to Hero" sequence is the best pedagogical artifact our field has produced, and the internet is full of people who watched it at 2x and retained nothing. You will do it differently: watch a segment, close the video, implement from your own understanding, and only then diff against his code. The arc — micrograd → makemore → GPT → nanoGPT → llm.c — recapitulates 30 years of the field (Rumelhart's backprop → Bengio 2003 → Vaswani 2017 → GPT-2/3 → the 2023–2026 architecture menu) in three weeks, with your hands on the keyboard the entire time.

## 2. Prerequisites

Before day 1 you must have:

- **Module 01 complete**: your BPE tokenizer, sampler suite, and mini eval harness working — all three get reused here (days 11–12 and 19).
- **Calculus fluency**: chain rule for multivariable functions, partial derivatives, the Jacobian. You will differentiate matmul, softmax, LayerNorm, and BatchNorm by hand. If ∂(Ax)/∂x makes you hesitate, spend a half-day with index notation first.
- **Linear algebra**: matrix multiplication as sums over indices AND as composition of linear maps; outer products; why `(AB)^T = B^T A^T`. Complex numbers as rotations (`e^{iθ}` = rotate by θ) — needed for the RoPE derivation on day 9.
- **PyTorch basics**: tensors, broadcasting, `view`/`reshape`/`transpose`/`permute` and when each copies, `nn.Module`, `loss.backward()`, `torch.no_grad()`. You do NOT need experience with `nn.Transformer` — you will never use it.
- **Hardware**: days 1–7 run on CPU. Days 8–21 want a CUDA GPU (a single RTX 4090 / A10 class card suffices for everything except the 124M run). For the GPT-2 124M reproduction (days 12–14) budget one rented 8×A100-80GB or 8×H100 node for ~2–4 hours (≈ $30–80 at 2026 spot prices), or accept ~20–30 h on a single A100 / ~2–3 days on a 4090. Reserve the node during day 11's review block.
- **Data on disk**: tiny Shakespeare (~1 MB); `names.txt` from karpathy/makemore; a FineWeb-Edu 10B-token sample (`HuggingFaceFW/fineweb-edu`, `sample-10BT` config — ~20 GB tokenized; start the download on day 10); HellaSwag validation set.
- **The drill deck from Modules 00–01** live and reviewed daily — this module adds ~200 cards.

Rules of the module (in addition to METHOD.md): every video is watched in segments with the code closed, then implemented cold; Karpathy's repo is consulted only at day's end as a diff. Every component you build gets (a) a finite-difference or autograd gradient check, (b) a shape/dtype unit test, (c) an eventual diff against a named production implementation.

## 3. Prior art & canonical resources

This is the full bibliography. Read/watch exactly what each day assigns; the rest is reference.

### The Karpathy canon (videos + repos)

- **"Neural Networks: Zero to Hero"** playlist — https://karpathy.ai/zero-to-hero.html — the spine of days 1–12. Individual videos below.
- **"The spelled-out intro to neural networks and backpropagation: building micrograd"** (~2 h 25 m). Scalar autograd from nothing. Day 1.
- **"The spelled-out intro to language modeling: building makemore"** (~1 h 55 m). Bigram counting + neural bigram. Day 3.
- **"Building makemore Part 2: MLP"** (~1 h 15 m). Bengio 2003 in code. Days 3–4.
- **"Building makemore Part 3: Activations & Gradients, BatchNorm"** (~1 h 55 m). The single best treatment of initialization pathology and normalization ever recorded. Day 4.
- **"Building makemore Part 4: Becoming a Backprop Ninja"** (~1 h 55 m). Manual backprop through every tensor in a real network. Day 5. Do the exercise notebook; do not just watch.
- **"Building makemore Part 5: Building a WaveNet"** (~55 m). Hierarchical dilated architecture; also a masterclass in shape debugging. Day 6.
- **"Let's build GPT: from scratch, in code, spelled out."** (~2 h). Attention → full GPT on Shakespeare. Day 8.
- **"Let's reproduce GPT-2 (124M)"** (~4 h, June 2024). The full production training loop: weight loading, mixed precision, torch.compile, fused AdamW, gradient accumulation, DDP, FineWeb-Edu, HellaSwag. Days 11–12.
- **karpathy/micrograd** — https://github.com/karpathy/micrograd — ~150-line reference. Diff target for day 1.
- **karpathy/makemore** — https://github.com/karpathy/makemore — reference for days 3–6, plus `names.txt`.
- **karpathy/nanoGPT** — https://github.com/karpathy/nanoGPT — the canonical minimal GPT-2 trainer (`model.py`, `train.py`). Diff target for days 8 and 11.
- **karpathy/build-nanogpt** — https://github.com/karpathy/build-nanogpt — the step-by-step commit history matching the GPT-2 video, incl. `fineweb.py` sharding script and HellaSwag eval. Days 11–12.
- **karpathy/llm.c** — https://github.com/karpathy/llm.c — GPT-2 training in pure C/CUDA. `train_gpt2.c` (CPU reference) is your day-12 study text and day-20 validation oracle. Its README documents the reference 124M FineWeb runs and their HellaSwag scores.
- **karpathy/nn-zero-to-hero** — https://github.com/karpathy/nn-zero-to-hero — lecture notebooks, incl. the Backprop Ninja exercise notebook used on day 5.
- **Karpathy, "Yes you should understand backprop"** (Medium, 2016). Why "autograd handles it" is not an excuse; the dead-tanh and exploding-gradient war stories. Day 2 reading.

### Foundational papers (implement-from arc)

- **Bengio, Ducharme, Vincent, Jauvin, "A Neural Probabilistic Language Model"**, JMLR 2003 — https://www.jmlr.org/papers/v3/bengio03a.html — the MLP language model with learned word embeddings; makemore Part 2 is this paper. Read §1–3 fully (day 3); note Figure 1 is exactly the model you build.
- **Ioffe & Szegedy, "Batch Normalization"** — arXiv:1502.03167. Read §1–3 (day 4); the "internal covariate shift" framing is disputed, the algorithm box is what matters.
- **He et al., "Delving Deep into Rectifiers"** (Kaiming init) — arXiv:1502.01852. Read §2.2's variance derivation (day 4); you re-derive it for tanh.
- **Glorot & Bengio, "Understanding the difficulty of training deep feedforward neural networks"**, AISTATS 2010. Skim for the fan-in/fan-out compromise (day 4).
- **van den Oord et al., "WaveNet: A Generative Model for Raw Audio"** — arXiv:1609.03499. Read §1–2.3 + Figures 2–3 (day 6): dilated causal convolutions, receptive-field growth.
- **Vaswani et al., "Attention Is All You Need"** — arXiv:1706.03762. THE paper. Read §3.1–3.5 + §5 closely on day 7; re-read end-to-end on day 21 and note what changed in your understanding.
- **Radford et al., "Language Models are Unsupervised Multitask Learners"** (GPT-2, 2019; PDF on OpenAI's site, no arXiv). Read fully on day 11; §2.3's architecture deltas (pre-norm, final LN, scaled residual init) are implementation requirements.
- **Brown et al., "Language Models are Few-Shot Learners"** (GPT-3) — arXiv:2005.14165. Day 12: read §2.1 (architecture: alternating sparse/dense attention, and Table 2.1's configs — you'll compute head dims from it).
- **Kingma & Ba, "Adam"** — arXiv:1412.6980 — and **Loshchilov & Hutter, "Decoupled Weight Decay Regularization"** (AdamW) — arXiv:1711.05101. Read the algorithm boxes + why L2 ≠ weight decay under Adam (day 11).

### Positional encodings

- **Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding"** — arXiv:2104.09864. Read §3 with pen and paper (day 9): the derivation from the relative-invariance requirement, the complex-number solution, the block-diagonal real form.
- **Shaw, Uszkoreit, Vaswani, "Self-Attention with Relative Position Representations"** — arXiv:1803.02155. Skim §1–3 (day 9) for the pre-RoPE relative-position lineage.
- **Press, Smith, Lewis, "Train Short, Test Long: Attention with Linear Biases (ALiBi)"** — arXiv:2108.12409. Read §1–3 (day 9, stretch implementation).
- **Peng et al., "YaRN: Efficient Context Window Extension"** — arXiv:2309.00071. Skim §1–3 (day 9) — the NTK/frequency-scaling view of why raw RoPE fails to extrapolate and how base-scaling fixes it (Llama-3 uses θ=500,000 for this reason).
- **EleutherAI blog, "Rotary Embeddings: A Relative Revolution"** — https://blog.eleuther.ai/rotary-embeddings/ — the best secondary source on RoPE; read AFTER your own derivation to check it (day 9).

### Norms, activations, block structure

- **Ba, Kiros, Hinton, "Layer Normalization"** — arXiv:1607.06450. Read §1–3 (day 10).
- **Zhang & Sennrich, "Root Mean Square Layer Normalization"** — arXiv:1910.07467. Read §1–4 (day 10); note the invariance analysis (RMSNorm keeps scale-invariance, drops re-centering).
- **Hendrycks & Gimpel, "Gaussian Error Linear Units (GELUs)"** — arXiv:1606.08415. Short; read fully (day 10), incl. the tanh approximation GPT-2 uses.
- **Shazeer, "GLU Variants Improve Transformer"** — arXiv:2002.05202. Read fully — 4 pages (day 10); SwiGLU and the 2/3-scaling of the hidden dim come from here, as does the immortal "divine benevolence" closing line.
- **Xiong et al., "On Layer Normalization in the Transformer Architecture"** — arXiv:2002.04745. Read §1–3 (day 10): the gradient-magnitude-at-initialization argument for pre-LN vs post-LN and why post-LN needs warmup.
- **Nguyen & Salazar, "Transformers without Tears"** — arXiv:1910.05895. Skim (day 10): early pre-norm evidence.

### Efficient attention variants

- **Shazeer, "Fast Transformer Decoding: One Write-Head is All You Need"** (MQA) — arXiv:1911.02150. Read fully — short (day 13). The performance model in it (memory access vs arithmetic ratios) is proto-roofline analysis of decode; this paper thinks exactly like the engineer you're becoming.
- **Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"** — arXiv:2305.13245. Read §1–3 (day 13), incl. mean-pool uptraining — you replicate it at toy scale.
- **Child et al., "Generating Long Sequences with Sparse Transformers"** — arXiv:1904.10509. Read §4 (day 14): strided/fixed factorized attention patterns.
- **Beltagy, Peters, Cohan, "Longformer"** — arXiv:2004.05150. Read §3 (day 14): sliding-window + global tokens; receptive field = layers × window.
- **Jiang et al., "Mistral 7B"** — arXiv:2310.06825. Read §2 (day 14): SWA in a production model + rolling-buffer KV cache.
- **Xiao et al., "Efficient Streaming Language Models with Attention Sinks"** (StreamingLLM) — arXiv:2309.17453. Read §1–3 (day 14): why the first tokens hoard attention mass and what breaks without them.
- **Gemma Team, "Gemma 2"** — arXiv:2408.00118. Skim architecture section (day 14): interleaved local/global attention in production. (OpenAI's 2025 gpt-oss models alternate sliding-window and dense layers the same way and add a learned per-head sink term — read their model card after the StreamingLLM paper if you want the 2026 state of practice.)

### Mixture of Experts

- **Shazeer et al., "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer"** — arXiv:1701.06538. Read §1–2 + Appendix A (load balancing) (day 15).
- **Lepikhin et al., "GShard"** — arXiv:2006.16668. Skim §2 (day 15): the aux-loss formulation most implementations actually use.
- **Fedus, Zoph, Shazeer, "Switch Transformers"** — arXiv:2101.03961. Read §2 (day 15): top-1 routing, capacity factor, the aux loss in Eqs. 4–6 that you implement verbatim.
- **Zoph et al., "ST-MoE: Designing Stable and Transferable Sparse Expert Models"** — arXiv:2202.08906. Read §2–3 (day 15): router z-loss, stability lore.
- **Dai et al., "DeepSeekMoE: Towards Ultimate Expert Specialization"** — arXiv:2401.06066. Read §1–3 (day 15): fine-grained experts + shared experts — the design DeepSeek-V3 scales up.
- **Wang et al., "Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts"** — arXiv:2408.15664. Read §1–3 (day 15): the bias-adjustment routing used by DeepSeek-V3.

### Architecture case studies (the 2023–2026 menu)

- **Touvron et al., "LLaMA: Open and Efficient Foundation Language Models"** — arXiv:2302.13971. Read §2 (day 17): the canonical modern recipe (RMSNorm pre-norm, SwiGLU, RoPE) in one place.
- **Touvron et al., "Llama 2"** — arXiv:2307.09288. Read §2.2 + Appendix A.2.1 (day 17): GQA ablation at scale.
- **Grattafiori/Dubey et al., "The Llama 3 Herd of Models"** — arXiv:2407.21783. Read §3 (day 17): architecture choices, 128K-vocab tokenizer, RoPE θ=500k, scaling-law-driven sizing; skim the infrastructure sections (they return in the distributed module).
- **Yang et al., "Qwen2 Technical Report"** — arXiv:2407.10671 — and **"Qwen2.5 Technical Report"** — arXiv:2412.15115. Skim architecture tables (day 17).
- **Qwen Team, "Qwen3 Technical Report"** — arXiv:2505.09388. Read the architecture section (day 17): QK-Norm replacing QKV-bias — connect to attention-logit-explosion stability lore.
- **DeepSeek-AI, "DeepSeek-V2"** — arXiv:2405.04434. Read §2 slowly, twice, with paper (day 16): MLA — low-rank joint KV compression, weight absorption, decoupled RoPE. The single most technically dense architecture section of the era; day 16 exists for it.
- **DeepSeek-AI, "DeepSeek-V3 Technical Report"** — arXiv:2412.19437. Read §2 (day 17): MLA + DeepSeekMoE + aux-loss-free balancing + multi-token prediction; skim §3 (infra) noting what you don't yet understand — it becomes a checklist for later modules.
- **Chowdhery et al., "PaLM"** — arXiv:2204.02311. Skim §2 (day 17): SwiGLU, parallel block, MQA, no-bias — several "modern menu" items shipped here first.

### Production implementations (diff targets)

- **HuggingFace `transformers`, `modeling_llama.py`** — https://github.com/huggingface/transformers — the de-facto reference for Llama-family blocks (note the fp32 upcast inside RMSNorm, the rotate-half RoPE convention, `repeat_kv` for GQA). Diff target days 10, 13, 17.
- **meta-llama/llama** — https://github.com/meta-llama/llama — `llama/model.py`: Meta's own ~300-line reference implementation using complex-number RoPE. Diff target days 9 and 17.
- **Lightning-AI/litgpt** — https://github.com/Lightning-AI/litgpt — clean single-file implementations of ~20 architectures; useful to cross-check config tables on day 17.
- **KellerJordan/modded-nanogpt** — https://github.com/KellerJordan/modded-nanogpt — the NanoGPT speedrun: what the 124M-class reproduction looks like when every trick (architecture + optimizer) is applied. Read the README + record history on day 18 after your own ablation; humbling and instructive.
- **PyTorch `F.scaled_dot_product_attention` documentation** — the dispatch to flash/mem-efficient/math backends; your parity oracle from day 7 onward.

### Secondary sources (orientation only, never a substitute)

- **Harvard NLP, "The Annotated Transformer"** (Rush et al., 2018; updated 2022) — Vaswani 2017 as literate code; skim after day 7 to cross-check.
- **Jay Alammar, "The Illustrated Transformer"** — https://jalammar.github.io/illustrated-transformer/ — if you want pictures on day 7 evening, this is the sanctioned source.
- **Peter Bloem, "Transformers from scratch"** — https://peterbloem.nl/blog/transformers — good on the "why self-attention at all" intuition.

## 4. Day-by-day lesson plan

Twenty-one working days, three weeks of six days plus three capstone days (take your rest day after each six; the plan numbers only working days). Blocks follow METHOD.md: 0800–1100 theory, 1100–1400 build, 1400–1500 break, 1500–1800 build/experiments, 1800–1900 drills, 1900–2000 review.

---

### Part A — Autograd and the makemore arc (days 1–6)

#### Day 1 — micrograd: a scalar autograd engine

- **0800–1100 Theory.** Watch "building micrograd" in ≤ 20-minute segments; after each segment, close the video and reproduce the idea on paper. On paper: for `L = tanh(w1*x1 + w2*x2 + b)`, draw the expression DAG and hand-compute every local derivative and every chained gradient for concrete values (x1=2, x2=0, w1=−3, w2=1, b=6.88). Then write the general rule: a node's grad = Σ over consumers of (consumer grad × local derivative) — and explain to the wall why it's a sum.
- **1100–1400 Implementation.** With the video and karpathy/micrograd CLOSED: implement `Value` with `+`, `*`, `tanh`, `**`, `backward()` via topological sort, gradient accumulation with `+=`. Then a finite-difference checker: `(f(x+h)−f(x−h))/2h`, relative error < 1e-6 for every op at 20 random points.
- **1500–1800 Implementation.** Add `exp`, `log`, `relu`, true division, negation, right-ops (`__radd__` etc.); build `Neuron`/`Layer`/`MLP`; train a 2-16-16-1 MLP on a hand-made XOR-plus-noise dataset with plain SGD to 100% training accuracy. Break it on purpose: forget `zero_grad`, watch the loss; forget `+=` accumulation on a reused node, find the wrong gradient with your checker.
- **1800–1900 Drills.** From memory: derivatives of tanh, sigmoid, relu, log, exp; why topological order is required; why gradients accumulate; the two bugs from the afternoon and their symptoms. Author 15 flashcards.
- **1900–2000 Review.** NOW open karpathy/micrograd; diff design decisions (his `_backward` closures vs whatever you did); journal; plan day 2.

#### Day 2 — Backprop on paper; a tensor autograd engine

- **0800–1100 Theory.** Pen and paper only: (1) derive softmax's Jacobian `∂p_i/∂z_j = p_i(δ_ij − p_j)`; (2) derive that softmax + cross-entropy collapses to `∂L/∂z = p − y` — do it twice, once via the Jacobian, once via log-sum-exp directly; (3) derive matmul backward `∂L/∂A = G B^T`, `∂L/∂B = A^T G` using index notation, from scratch; (4) derive the broadcasting rule: the gradient of a broadcast add must be **summed** over the broadcast dimensions (argue from the copy interpretation). Read Karpathy's "Yes you should understand backprop". Read about log-sum-exp numerical stability and derive why subtracting the max changes nothing.
- **1100–1400 Implementation.** Build `mytensor.py`: a NumPy-backed `Tensor` with autograd supporting `matmul`, broadcast `add`/`mul`, `relu`, `tanh`, `sum`, `mean`, `logsumexp`, `cross_entropy` (fused, stable), indexing/one-hot embedding lookup. This is the conceptual step micrograd skips — reverse-mode over tensors with broadcasting — and it is the exercise that makes PyTorch stop being magic.
- **1500–1800 Implementation.** Write `gradcheck.py` — the harness you will use all module: compares your tensor grads against both central differences (float64) and PyTorch on random shapes including broadcast cases. Then train a 784-256-10 MLP on MNIST (or 10k-subset) with YOUR engine to ≥ 95% test accuracy. Every op must pass gradcheck at rtol 1e-6 (float64) first.
- **1800–1900 Drills.** Whiteboard, timed 15 min: softmax+CE backward from a blank page. Then matmul backward. Explain aloud why `∂L/∂z = p − y` means "logit gradients sum to zero per row" and what that pulls up / pushes down.
- **1900–2000 Review.** Journal; flashcards (broadcasting-backward rule, LSE trick); skim PyTorch's autograd notes page for how the real thing structures the same ideas.

#### Day 3 — makemore I: bigram → Bengio 2003 MLP

- **0800–1100 Theory.** Watch "building makemore" (Part 1) in segments. Then read Bengio et al. 2003 §1–3 completely; on paper, map every symbol in the paper's Eq. 1 and Figure 1 to a tensor shape you will allocate (C ∈ R^{27×d}, H, U, b, d...). Note what the paper already knew in 2003 (distributed representations fight the curse of dimensionality) and what it lacked (attention, depth, compute).
- **1100–1400 Implementation.** From scratch in PyTorch (allowed now — you built the engine): counting bigram model on `names.txt` with add-α smoothing, sampling, and mean NLL; then the neural bigram trained with gradient descent; verify the two converge to the same NLL (~2.45) and explain why one-hot @ W is exactly a lookup — so the neural bigram IS the count table in disguise. Show smoothing ↔ L2-on-logits equivalence empirically.
- **1500–1800 Implementation.** Build the Bengio MLP: context 3, embedding dim 10, hidden 200; proper train/dev/test split (80/10/10); minibatching; the LR-sweep protocol from the video (exponential sweep, pick from the loss-vs-lr plot); step-decay schedule. Target: dev NLL ≤ 2.20. Then overfit a 32-example batch to ~0 loss as a sanity ritual you will repeat for every model this module.
- **1800–1900 Drills.** From memory: why NLL = cross-entropy here; perplexity of the uniform model over 27 chars (= 27, NLL = ln 27 ≈ 3.30) as your "is it learning anything" floor; embedding-lookup-as-matmul.
- **1900–2000 Review.** Diff vs karpathy/makemore; journal; flashcards.

#### Day 4 — Activations, gradients, initialization, BatchNorm

- **0800–1100 Theory.** Watch makemore Part 3 in segments. Read Ioffe & Szegedy §1–3 and He et al. §2.2. On paper: derive the fan-in variance argument — for `y = Wx`, `Var(y_i) = fan_in · Var(w) · Var(x)`, hence `std(w) = 1/√fan_in` to preserve variance; derive where tanh's 5/3 gain comes from (contraction of variance through the nonlinearity, argued qualitatively + verified numerically in a notebook).
- **1100–1400 Implementation.** Instrument the day-3 MLP (rebuilt with your own `Linear`/`Tanh` module classes): per-layer forward-activation histograms, saturation fraction (|t| > 0.97), gradient histograms, grad-to-data ratio, and the update-to-data ratio (`lr·grad.std()/param.std()`, healthy ≈ 1e-3) logged per step. Reproduce the pathologies: init with std=1 (saturated tanh, dead units), init with 0 (symmetry), then fix with your derived init and watch the histograms flatten. Screenshot everything into your journal.
- **1500–1800 Implementation.** Implement `BatchNorm1d` from scratch: batch mean/var normalization, learnable γ/β, running-stats with momentum, train/eval mode split. Gradcheck the training-mode forward (float64, rtol 1e-6) — note the mean/var depend on the batch, so the Jacobian couples examples: verify your check catches this (perturb one example, other examples' outputs change). Insert BN into a deliberately mis-initialized 6-layer MLP and show it trains anyway. Document BN's footguns in writing: train/eval divergence, batch-size sensitivity, the bug class where running stats are computed over the wrong axes.
- **1800–1900 Drills.** Re-derive Kaiming fan-in from memory (5 min); recite BN forward equations incl. ε placement; explain aloud why BN acts as a regularizer (batch coupling = noise) and why that same property makes inference nondeterministic if you get modes wrong.
- **1900–2000 Review.** Journal; flashcards; read the `torch.nn.BatchNorm1d` docs and note the two places its defaults differ from your implementation (momentum convention, ε default).

#### Day 5 — Becoming a backprop ninja (manual backprop through the full network)

- **0800–1100 Theory + setup.** Watch makemore Part 4 intro; open the Part-4 exercise notebook from karpathy/nn-zero-to-hero. On paper first, derive backward for each stage you're about to do in code: cross-entropy from logits; linear layer (weights, bias, input); tanh; batchnorm (the full chain through mean and variance — expect this to take an hour; it should produce the classic `dxhat`, `dvar`, `dmean`, `dx` cascade).
- **1100–1400 Implementation.** Exercise 1: backprop manually through EVERY intermediate tensor of the 2-layer MLP+BN+tanh makemore network — `logprobs, probs, counts, norm_logits, logit_maxes, logits, h, hpreact, bnraw, bnvar_inv, bnvar, bndiff2, bndiff, bnmeani, embcat, emb, C` — matching autograd EXACTLY (`cmp` maxdiff 0 in float64 where achievable, < 1e-8 otherwise). No peeking at the video solutions until a tensor has cost you 30 minutes.
- **1500–1800 Implementation.** Exercise 2: derive + implement the fused CE backward (`dlogits = (softmax − onehot)/B`) and verify against your step-by-step chain. Exercise 3: the single-expression BatchNorm backward; verify. Exercise 4: train the network end-to-end using ONLY your manual gradients — `loss.backward()` deleted — and match the autograd-trained loss curve to within noise. This is the day interviews are made of.
- **1800–1900 Drills.** Whiteboard from memory, timed: BN backward single expression; CE backward; explain the row-sums-to-zero property of `dlogits` and Karpathy's "pull up / push down" force interpretation.
- **1900–2000 Review.** Journal (record exactly which tensors' backward cost you the most and why); 20 flashcards; mark BN backward for aggressive spaced repetition — it is the #1 forgotten derivation.

#### Day 6 — WaveNet + week-1 consolidation

- **0800–1100 Theory.** Read WaveNet paper §1–2.3, Figures 2–3; on paper compute receptive field growth for dilation 1,2,4,8 (= 16) vs 4 stacked non-dilated convs (= 5). Watch makemore Part 5. Understand the makemore version as "WaveNet topology without convolutions": pairwise fusion via reshape.
- **1100–1400 Implementation.** Implement the hierarchical model with your own module kit: `Embedding`, `FlattenConsecutive`, `Linear`, `BatchNorm1d`, `Tanh`; context length 8, three fusion levels. You WILL hit the makemore Part-5 BatchNorm bug (running stats reduced over dim 0 only while activations are 3-D — silently wrong shapes/stats): find it yourself with shape asserts before checking the video. This bug is the module's first lesson in "production bugs are shape bugs".
- **1500–1800 Implementation.** Tune to dev NLL ≤ 1.99 on names (beating the flat MLP's ~2.10 at equal params); ablate hierarchy vs flat at matched parameter count and matched FLOPs (two different comparisons — do both, report both). Week-1 consolidation: clean the repo (`week1/` with micrograd, mytensor, makemore suite), write the results-table README, push public.
- **1800–1900 Drills.** Timed 20-min re-derivation: softmax-CE backward AND BN backward, from blank paper. If either fails, it goes back in the deck at daily frequency.
- **1900–2000 Review.** Week-1 retrospective in journal: what actually slowed you down; reconcile plan-vs-reality per METHOD.md; preview attention readings.

---

### Part B — Attention, GPT, and the 124M reproduction (days 7–12)

#### Day 7 — Attention from first principles

- **0800–1100 Theory.** Read Vaswani et al. §3.1–3.5 and §5 with pen and paper. Derive scaled dot-product attention yourself including the √d_k argument: for q, k with i.i.d. components of mean 0 and variance 1, show Var(q·k) = d_k, hence the softmax saturates and gradients vanish at large d_k without the 1/√d_k. Then write the "soft dictionary" framing in your own words: attention(Q,K,V) as content-addressed lookup with softmax as differentiable argmax. Derive the softmax-with-temperature connection. Finally: why masking must be applied BEFORE softmax as −inf (post-hoc zeroing leaves the denominator wrong — write the two formulas and show they differ).
- **1100–1400 Implementation.** Implement single-head causal self-attention three ways and prove them identical (< 1e-6): (a) explicit Python double loop over (query position, key position) — slow but unarguable; (b) batched matmul with `masked_fill(mask == 0, float('-inf'))`; (c) the lower-triangular-matmul weighted-aggregation view from the GPT video (start from uniform averaging via `tril`, then swap in softmax weights). Gradcheck (b) in float64.
- **1500–1800 Implementation.** Multi-head attention as ONE batched computation: (B,T,C) → view (B,T,H,hs) → transpose → (B,H,T,hs); scores (B,H,T,T); output projection. Verify numerical parity against `F.scaled_dot_product_attention(is_causal=True)` and against `nn.MultiheadAttention` (mind its in_proj packing and batch_first). Count FLOPs of your implementation by hand (4·B·T·C² for projections + 2·B·T²·C for scores+AV... derive the exact expression) and verify with `torch.utils.flop_counter.FlopCounterMode`.
- **1800–1900 Drills.** From memory: write full MHA pseudocode with every shape annotated; the √d_k variance derivation; softmax Jacobian-vector product (`dL/dz = p ⊙ (g − (g·p))`).
- **1900–2000 Review.** Skim The Annotated Transformer to cross-check; journal; flashcards (shapes, FLOP formula).

#### Day 8 — The full GPT block; train char-GPT on Shakespeare

- **0800–1100 Theory.** Watch "Let's build GPT" in segments, code closed. On paper, draw the complete decoder-only architecture with every tensor shape for (B,T,C,H) symbolic: token emb + pos emb → N × [LN → MHA → residual → LN → MLP(4×, GELU) → residual] → final LN → tied unembedding. Annotate where the parameters live and count them symbolically: `P ≈ 12·L·C² + 2·V·C (untied) or V·C (tied)` — derive it.
- **1100–1400 Implementation.** With nanoGPT closed: assemble `Block` and `GPT` from your day-7 attention; learned positional embeddings; weight-tied LM head; train char-level on tiny Shakespeare. Acceptance: val loss ≤ 1.50 with a ~10M-param config (e.g. 6L/6H/384d/256ctx) on one GPU in < 15 min. Sample 500 chars — it should be unmistakably Shakespeare-shaped.
- **1500–1800 Experiments.** Three ablations, curves logged, one paragraph of interpretation each: (1) delete residual connections at depth 6 and 12 — watch depth-12 fail to train; (2) delete LayerNorm — instability; (3) post-norm (Vaswani placement) vs pre-norm (GPT-2 placement) at depth 12 with and without warmup — reproduce in miniature the Xiong et al. result you'll read on day 10.
- **1800–1900 Drills.** Draw the GPT diagram from memory including all shapes (5 min target); recite param-count formula; explain why the causal mask makes training "T parallel next-token problems".
- **1900–2000 Review.** Line-by-line diff of your `GPT` vs nanoGPT `model.py`; list EVERY difference (init scheme, bias flags, dropout placement, the `0.5*x*(1+tanh(...))` GELU, generation cropping) and write why his choice was made; journal.

#### Day 9 — Positional encodings: learned, sinusoidal, RoPE (and the complex-number view)

- **0800–1100 Theory.** Read Vaswani §3.5; derive the sinusoidal PE's relative-shift property: PE(pos+k) is a fixed linear transform (block-rotation) of PE(pos) — write the 2×2 rotation matrix per frequency pair. Read RoFormer §3 slowly. On paper, complete the RoPE derivation: REQUIRE ⟨f(q,m), f(k,n)⟩ = g(q,k,m−n); in 2-D, identify vectors with complex numbers and verify f(x,m) = x·e^{imθ} satisfies it since ⟨f(q,m),f(k,n)⟩ = Re[q k̄ e^{i(m−n)θ}]; generalize to d dims as d/2 independent rotations with θ_j = 10000^{−2j/d}; write the real-valued rotate-half form and prove it equals the complex form. Skim Shaw et al. for lineage, then read the EleutherAI rotary post to audit your derivation.
- **1100–1400 Implementation.** Implement RoPE twice: (a) `torch.view_as_complex` / `polar` (Meta-style), (b) rotate-half with cached cos/sin (HF-style). Tests: (1) the two match < 1e-6; (2) the RELATIVE property numerically — shift all positions of q and k by Δ=1000 and show attention scores are bit-for-bit unchanged (float64); (3) RoPE applied to q,k only — write in your journal why rotating v would corrupt the output's positional invariance. Beware the two layouts (interleaved pairs vs half-split) — implement both, know which HF Llama uses.
- **1500–1800 Experiments.** Four-way positional ablation in char-GPT at matched budget: learned, sinusoidal, RoPE, none (NoPE) — train each 3k steps, report val loss. Then the extrapolation experiment: train at T=256, evaluate perplexity at T=512 with each scheme (learned PE can't even index; sinusoidal degrades; RoPE degrades gracefully but still degrades — connect to YaRN §1–3 which you now skim). Stretch: implement ALiBi and add it to the table.
- **1800–1900 Drills.** Re-derive RoPE from the invariance requirement, blank paper, 15 min; state θ_j formula; explain to the wall what "increasing the RoPE base to 500k" does to wavelengths and why long-context models do it.
- **1900–2000 Review.** Diff your complex-form RoPE against meta-llama/llama `model.py` (`precompute_freqs_cis`, `apply_rotary_emb`); journal; flashcards.

#### Day 10 — Norms and activations: LayerNorm vs RMSNorm, GELU vs SwiGLU, pre vs post

- **0800–1100 Theory.** Read (they're all short): Ba et al. §1–3, Zhang & Sennrich §1–4, Hendrycks & Gimpel (full), Shazeer GLU-variants (full), Xiong et al. §1–3. On paper: derive LayerNorm's backward completely (through μ and σ² — structurally the same cascade as BN but per-row, so no batch coupling; note why that makes LN inference-safe and BN not); derive the SwiGLU parameter-matching rule (gated MLP has 3 matrices, so hidden = (2/3)·4·d keeps params equal to a 2-matrix 4d MLP — hence Llama's 8/3·d ≈ 11008 for 4096).
- **1100–1400 Implementation.** Implement `LayerNorm` (forward + MANUAL backward as a `torch.autograd.Function`), verify vs autograd < 1e-10 in float64. Implement `RMSNorm` the same way — its backward is meaningfully simpler; write out exactly which terms vanished (no mean-centering path). Microbenchmark both plus `F.layer_norm` at (32, 1024, 4096) on GPU with proper timing (warmup, `torch.cuda.synchronize`, 100 reps): record elementwise-op counts and wall clock. Note the production detail from HF `modeling_llama.py`: RMSNorm upcasts to fp32 internally — write down why (variance of many small bf16 numbers).
- **1500–1800 Experiments.** Implement GELU exact (erf) and tanh-approx; measure max abs deviation over [−6,6] and confirm which one GPT-2 checkpoints assume. Implement `SwiGLU` MLP. Run the 2×2 grid {LayerNorm, RMSNorm} × {GELU-4d, SwiGLU-8/3d} on char-GPT at matched params, 3k steps each; results table with val loss and step time. Expected: differences are small at this scale — write down honestly that these wins compound at scale and cite where each paper measured them.
- **1800–1900 Drills.** LayerNorm backward from memory (whiteboard); the 8/3 rule derivation; the Xiong et al. argument for why post-LN gradients explode with depth at init (one-sentence version: gradients pass through every LN's ∂, scaling with depth, unless the residual path is identity-clean).
- **1900–2000 Review.** Read HF `modeling_llama.py` `LlamaRMSNorm` + `LlamaMLP` end to end; journal; flashcards.

#### Day 11 — GPT-2 for real: exact architecture, weight loading, production training loop

- **0800–1100 Theory.** Read the GPT-2 paper fully (§2.3 twice: pre-norm move, final LN, residual-scaled init `w ∝ 1/√N_layers`). Read Adam + AdamW algorithm boxes; on paper, write both update rules and mark exactly where decoupled weight decay differs from L2-in-the-gradient, and why the distinction matters under adaptive scaling. Watch "Let's reproduce GPT-2 (124M)" first ~90 min (architecture + weight loading + precision sections), segmented.
- **1100–1400 Implementation.** Make your GPT exactly GPT-2 124M: 12L/12H/768d, ctx 1024, vocab 50257, learned PE, GELU-tanh, weight tying, `c_proj` init scaled by 1/√(2L), bias flags matching. Load OpenAI's 124M weights from the HF checkpoint into YOUR module (handle the Conv1D-vs-Linear transpose trap). Acceptance: max |logit diff| vs HF `GPT2LMHeadModel` < 1e-4 (fp32) on 10 random prompts, and greedy generations identical token-for-token for 100 tokens.
- **1500–1800 Implementation.** The production training loop, each item measured before/after on your GPU (tokens/sec table): bf16 autocast; `torch.compile`; flash attention via `F.scaled_dot_product_attention`; vocab padded 50257→50304 (explain why powers-of-2 matter — a preview of your kernel life); fused AdamW; param groups (no decay on norms/biases/embeddings); cosine schedule with linear warmup; grad-norm clipping at 1.0; gradient accumulation to reach 524,288 tokens/step. Compute your achieved MFU by hand: `6·N·tokens_per_sec / peak_FLOPs` — write the derivation of 6N (fwd 2N + bwd 4N) in your journal.
- **1800–1900 Drills.** Recite the 124M config and derive its param count to within 1% by hand; the 6N derivation from memory; AdamW update rule from memory.
- **1900–2000 Review.** Reserve the multi-GPU node for day 12. Kick off FineWeb-Edu `sample-10BT` tokenization into shards (build-nanogpt `fineweb.py` as reference — but you wrote a BPE tokenizer in Module 01; use tiktoken here for speed and note the difference). Journal.

#### Day 12 — Launch the 124M run; read llm.c while it trains

- **0800–1100 Theory + final prep.** Finish the GPT-2 video (DDP, HellaSwag eval, results sections). Fix hyperparameters to the reference recipe (max_lr 6e-4, warmup 715 steps, cosine to 6e-5, ~19,073 steps ≈ 10B tokens, batch 524,288 tokens). PREDICT IN WRITING per METHOD.md rule 5: final val loss, final HellaSwag accuracy, wall-clock, cost, MFU — with your reasoning. (Reference points to beat/meet: OpenAI GPT-2 124M gets ~29.4% HellaSwag; llm.c's 10B-token FineWeb run slightly exceeds it.)
- **1100–1400 Implementation.** Launch: DDP across the rented node (torchrun), checkpointing every 1000 steps to durable storage, val loss every 250 steps, HellaSwag every 2500, sample generations logged. Single-GPU fallback: same recipe, expect 1–3 days — start now and shift day-19's eval accordingly, OR cut to 2.5B tokens and grade against a compute-matched expectation (val loss ~3.4-ish; document the trade). Babysit the first 30 min: loss at init should be ≈ ln(50257) ≈ 10.82 — if it isn't, kill it and find the bug.
- **1500–1800 Theory-as-code.** While it trains: read llm.c `train_gpt2.c` top to bottom (the CPU reference). Produce a two-column mapping table, committed to the repo: every forward/backward function (`encoder_forward`, `layernorm_forward`, `matmul_forward`, `attention_forward`, `gelu_forward`, `residual_forward`, `softmax_forward`, `crossentropy_forward`, and each `*_backward`) ↔ the exact lines of your PyTorch model that it corresponds to, with the memory layout of every activation buffer (llm.c materializes `preatt` and `att` — note the O(T²) memory and connect it forward to why FlashAttention will exist in your life). Read GPT-3 §2.1 + Table 2.1; compute head_dim for each config row and note the alternating dense/banded attention detail everyone forgets.
- **1800–1900 Drills.** From memory: FLOPs-per-token ≈ 6N + attention correction (derive the 12·L·T·C term and compute at what T it stops being negligible for 124M); MFU arithmetic for YOUR hardware.
- **1900–2000 Review.** Check run health (loss curve vs the video's); journal; flashcards on llm.c function names ↔ math.

---

### Part C — The modern architecture menu (days 13–18)

#### Day 13 — KV cache, MQA, GQA

- **0800–1100 Theory.** Read Shazeer 2019 (MQA) in full — reproduce its performance model on paper: for batch b, length n, dims d, compute the memory-access-to-arithmetic ratio of incremental decoding and identify the `n·d²`-ish KV-reload term that MQA divides by h. This paper IS the roofline analysis of decode; internalize it. Then GQA §1–3. Derive the KV-cache formula: `bytes = 2 (K,V) · L · n_kv_heads · head_dim · T · bytes_per_elem · batch`; evaluate for GPT-2 124M, Llama-2-7B (MHA, 32 heads), Llama-3-8B (GQA, 8 KV heads), Llama-3-70B — check the 8B/70B numbers against the Llama 3 paper's config table.
- **1100–1400 Implementation.** Add KV-cached generation to your GPT-2: `prefill(prompt) → loop decode(token)`, cache pre-allocated (B, L, H, T_max, hs). Acceptance: greedy generation IDENTICAL to the uncached path (token-for-token, 200 tokens), and tokens/sec vs context-length curve measured for both paths (uncached goes quadratic; cached stays ~flat until memory bandwidth says otherwise). Also measure prefill vs decode tokens/sec and write the one-sentence explanation of the gap (parallel compute-bound vs serial bandwidth-bound) — this sentence is your future job description.
- **1500–1800 Implementation.** Generalize attention to `n_kv_heads ∈ {1..n_heads}` covering MQA/GQA/MHA in one module (use `expand` — views, not copies — and note why `repeat_interleave` materializes; diff against HF's `repeat_kv`). Gradcheck. Then replicate GQA's uptraining at toy scale: take your day-8 Shakespeare MHA model, mean-pool K/V heads into 2 groups (the paper's conversion), measure the immediate val-loss hit, finetune 500 steps, measure recovery. Report the triple (before, after conversion, after uptrain).
- **1800–1900 Drills.** KV-cache formula from memory + compute for a novel config in < 2 min; arithmetic intensity of a decode step's attention (FLOPs/byte ≈ O(1)) vs prefill (O(T)) — derive, don't recite.
- **1900–2000 Review.** Check 124M run (multi-GPU: it may be done — snapshot final metrics; single-GPU: check curve). Journal; flashcards.

#### Day 14 — Sliding-window, hybrid attention, attention sinks

- **0800–1100 Theory.** Read Child et al. §4 (factorized patterns), Longformer §3 (window × depth = receptive field), Mistral 7B §2 (SWA + rolling buffer), StreamingLLM §1–3 (why softmax dumps surplus mass on early tokens; what breaks when they're evicted), Gemma 2 architecture section (1:1 local:global interleave, window 4096 / span 8192). Skim the gpt-oss model card's attention description (alternating dense and 128-token sliding window, learned per-head sink) as the 2025–26 state of practice. On paper: for window W and depth D, show information can flow ≈ W·D positions; compute for Mistral (W=4096, D=32).
- **1100–1400 Implementation.** Implement SWA as a banded causal mask (unit test: band width exactly W, still causal), then the rolling-buffer KV cache (ring buffer of size W with correct position bookkeeping under RoPE — positions keep incrementing; the buffer index is `pos % W`). Acceptance: rolling-buffer decode matches full-cache decode exactly whenever attention span < W; memory measured flat vs linear in T.
- **1500–1800 Experiments.** Build a hybrid char-GPT: alternate 3 SWA layers (W=64) : 1 global layer at depth 8; compare val loss + step time vs all-global and all-local at T=512. Then the streaming experiment: generate far past train length while evicting cache with (a) naive sliding window — perplexity/generation degrades sharply, (b) window + 4 kept sink tokens (StreamingLLM) — stable. Stretch: add a learned sink logit per head (an extra softmax slot that attends to nothing) and verify it stabilizes the same way.
- **1800–1900 Drills.** Explain aloud, precisely, why evicting the first tokens breaks a pretrained model but truncating from the middle is survivable; window/depth math cold; which production models use what (Mistral, Gemma 2, gpt-oss, Longformer).
- **1900–2000 Review.** Run check; journal; flashcards. If the 124M run finished: run final HellaSwag now and record it next to your day-12 prediction, but save analysis for day 19.

#### Day 15 — Mixture of Experts from scratch

- **0800–1100 Theory.** Read Shazeer 2017 §1–2 + Appendix A; Switch §2 with the aux loss (Eqs. 4–6: `L_aux = α·N·Σ_i f_i·P_i` — on paper, show why it's minimized at uniform routing, and why `f_i` alone isn't differentiable so `P_i` carries the gradient); ST-MoE §2–3 (router z-loss: `log²Σe^{logits}`, and why logit explosion in routers specifically); GShard §2 skim; DeepSeekMoE §1–3 (fine-grained slicing + shared experts, and the argument for each).
- **1100–1400 Implementation.** Build `MoELayer`: router (linear → softmax → top-k), efficient dispatch — sort tokens by expert assignment, run each expert on its contiguous slice, scatter back weighted by gate values. NO per-token Python loop (write the loop version first as the correctness oracle, then the vectorized version, assert equal). Gradcheck the whole layer (float64) — top-k's hard selection means gradients flow only through selected experts and gate values; verify that's what autograd gives and explain why the straight-through question doesn't arise here. Unit test: E experts with top-k=E and uniform router ≡ average of experts.
- **1500–1800 Experiments.** MoE char-GPT: 8 experts, top-2, with (a) Switch aux loss (α=0.01) + z-loss (1e-3), (b) no aux losses. Train both 5k steps; log per-expert token share every 100 steps. Acceptance: (b) shows collapse (≥1 expert < 2% share) while (a) keeps all experts within 2× of uniform; (a) beats the FLOP-matched dense baseline (same active params) on val loss. Implement capacity factor + token dropping as an option and measure how many tokens drop at cf=1.0 vs 1.25 early in training. Then read the aux-loss-free paper §1–3 and implement its bias-based balancing (per-expert bias added to routing scores, updated by a sign rule outside autograd, bias excluded from gate values) — confirm it also balances, without the aux gradient interference.
- **1800–1900 Drills.** Aux-loss formula from memory + the minimization argument; define: active vs total params, capacity factor, expert parallelism (one sentence — the all-to-all lives in a later module); DeepSeek-V3's MoE shape from memory after today's reading of DeepSeekMoE (256 routed + 1 shared, top-8 — verify tomorrow).
- **1900–2000 Review.** Journal (esp. the dispatch indexing bugs you hit — there will be several); flashcards.

#### Day 16 — MLA: multi-head latent attention, derived carefully

- **0800–1100 Theory.** Read DeepSeek-V2 §2 (MLA) twice, deriving as you go, on paper: (1) low-rank joint compression `c_KV = W_DKV · h` (d → d_c, e.g. 512), with K and V decompressed per-head via `W_UK`, `W_UV`; (2) the weight-absorption identity — in the attention score `q^T k = (W_UQ c_Q)^T (W_UK c_KV)`, associate the matrices so `(W_UK)^T W_UQ` becomes ONE precomputable matrix, so at inference you never materialize per-head K (and similarly absorb `W_UV` into the output projection) — write out the shapes at every step; (3) why RoPE breaks this: rotation R_m is position-dependent and sits between `W_UK` and the cached latent, so the product can't be precomputed — hence the decoupled design: a small extra per-head rope'd query + a SHARED rope'd key (d_R = 64) cached alongside c_KV, concatenated into the score. (4) Build the cache-per-token table: MHA `2·h·d_h`, GQA `2·g·d_h`, MQA `2·d_h`, MLA `d_c + d_R` (= 512+64 = 576 for DeepSeek-V3) — elements per layer per token; compute actual KV bytes for DeepSeek-V3 (61 layers, fp8/bf16) at 128K context and compare against a hypothetical GQA-8 version of the same model.
- **1100–1400 Implementation.** Implement MLA "training form" (naive): compress → decompress → standard MHA over the decompressed K,V + concatenated rope parts. Gradcheck. Sanity test: with d_c = h·d_h and identity-initialized compression, MLA reproduces standard MHA outputs.
- **1500–1800 Implementation.** Implement MLA "inference form": cache only (c_KV, k_rope); score via absorbed `(W_UK)^T W_UQ`; output via absorbed `W_UV` into `W_O`. Acceptance: inference form matches training form logits < 1e-4 (fp32) across random configs, and cached generation matches uncached. Measure: cache bytes/token vs your GQA implementation at matched model dim; note where the FLOPs went (absorption changes GEMM shapes — count them; this is a kernel-engineering observation: MLA trades cache bandwidth for larger per-step matmuls, which is exactly the right trade on modern hardware).
- **1800–1900 Drills.** Re-derive weight absorption from memory with shapes; explain the RoPE incompatibility in ≤ 3 sentences without notes; the 576-elements number and its decomposition.
- **1900–2000 Review.** Read a production MLA implementation (DeepSeek's released modeling code on HF, or vLLM's MLA path) and diff: which form does each use for prefill vs decode, and why might they differ? Journal.

#### Day 17 — Case studies: Llama, Qwen, DeepSeek-V3; load real weights

- **0800–1100 Theory.** Read Llama 1 §2, Llama 2 §2.2 + GQA ablation appendix, Llama 3 §3. Track the deltas: L1 = RMSNorm+SwiGLU+RoPE consolidation; L2 = GQA at 70B; L3 = GQA everywhere, 128K vocab, θ=500k, 8B/70B/405B scaling-law sizing.
- **1100–1400 Theory.** Read Qwen2 + Qwen2.5 architecture tables (QKV-bias as their historical quirk), Qwen3 architecture section (QK-Norm replaces it — connect to logit-explosion stability), DeepSeek-V3 §2 fully (MLA recap + DeepSeekMoE at 256 experts + aux-loss-free + multi-token prediction; skim §3 infra and write the "I don't understand this yet" checklist: DualPipe, fp8 GEMM accumulation, all-to-all overlap — future-module hooks). Produce the master architecture table (commit it): rows = GPT-2, GPT-3, Llama-1/2/3, Mistral-7B, Qwen-2.5/3, Gemma-2, DeepSeek-V2/V3; columns = params (total/active), L, d, heads/kv-heads or MLA dims, pos-enc + base, norm + placement, activation, attention pattern, vocab, context.
- **1500–1800 Implementation.** Implement an exact Llama-3-style model (RMSNorm ε placement, SwiGLU, RoPE rotate-half with HF's layout, GQA, no biases, tied-or-untied per config) and load real weights: Llama-3.2-1B or Qwen2.5-0.5B (handle QKV bias for Qwen). Acceptance: logits match HF < 1e-3 in fp32 (document bf16 tolerance separately), greedy generation identical for 100 tokens. This is the module's second "your code runs a real frontier-family model" moment.
- **1800–1900 Drills.** Reconstruct the architecture table for GPT-2, Llama-3-8B, DeepSeek-V3 from memory; for each column, one sentence on WHY the modern choice won.
- **1900–2000 Review.** Diff your Llama block against BOTH HF `modeling_llama.py` and meta-llama `model.py` (note where THEY differ from each other: RoPE layout, complex vs rotate-half); litgpt configs as cross-check; journal.

#### Day 18 — Integration: "nanoLlama-MoE", the modern menu in one trainer

- **0800–1100 Design + theory.** Write a 2-page design doc (commit it): modernize your GPT-2 trainer into a config-driven architecture covering {LN|RMS} × {GELU|SwiGLU} × {learned|RoPE} × {MHA|GQA|MQA|MLA} × {dense|SWA|hybrid} × {dense-MLP|MoE}, with parameter-budget accounting so any config can be FLOP- or param-matched. Read the modded-nanogpt README + speedrun history for calibration on what architecture+optimizer changes have bought at 124M scale — list which of its tricks are architecture (in scope today) vs optimizer/kernels (later modules).
- **1100–1400 Implementation.** Build it from your existing verified components; unit-test suite: gradcheck per component, a "GPT-2 mode" config that reproduces day-11 logits exactly (regression test), shape tests across 12 random configs, MoE balance test.
- **1500–1800 Experiments.** The ablation run: on 200M tokens of FineWeb-Edu at ~50M params (fits a single GPU in hours), train (a) GPT-2 recipe, (b) + RMSNorm+SwiGLU+RoPE ("Llama-ization"), (c) + GQA-4, (d) (b) + MoE 8×top-2 FLOP-matched. Report: val loss at equal tokens, tokens/sec, MFU, and steps-to-reach-baseline-final-loss for (b) vs (a) — expect the Llama-ization to reach GPT-2's final loss in ~25–40% fewer steps; whatever you get, write down the honest number with error bars from 2 seeds.
- **1800–1900 Drills.** For each menu item: cost, benefit, who ships it, one-sentence mechanism — rapid-fire aloud, full menu in < 10 min.
- **1900–2000 Review.** Push the repo; journal; plan capstone days.

---

### Part D — Capstone (days 19–21)

#### Day 19 — The 124M postmortem: eval, analysis, public writeup

- **0800–1100 Analysis.** Final metrics of your 124M run: val loss curve, HellaSwag accuracy (target: ≥ 29% — i.e., match OpenAI's released 124M — on the 10B-token budget; llm.c's reference run shows this is achievable), 20 sample generations. Score your day-12 written predictions: where were you wrong and why? Compute the run's actual MFU and cost; compare against nanoGPT-era and llm.c reference throughputs and list three hypotheses for every gap (these hypotheses become experiments in the GPU modules).
- **1100–1400 Evaluation.** Run your Module-01 mini eval harness against your checkpoint AND against OpenAI's GPT-2 124M: NLL on a held-out FineWeb-Edu shard, HellaSwag protocol (completion logprob, length-normalized — you built this), a sampling-quality sweep (temperature/top-p) using your Module-01 sampler. Error analysis: read 20 HellaSwag misses; categorize (world knowledge / parsing / tokenization artifacts / genuinely ambiguous).
- **1500–1800 Writeup.** The public README: config, data, exact recipe, curves, final table (yours vs OpenAI 124M vs llm.c reference), MFU/cost accounting, "what I'd do differently", link to the day-18 ablation table. Per METHOD.md rule 8, this is a portfolio artifact — write it like a lab report, not a diary. Push.
- **1800–1900 Drills.** Mock-interview set A, aloud, timed: derive √d_k scaling; KV cache for a given config in 2 min; why decode is bandwidth-bound; pre-norm vs post-norm; what BN's backward couples that LN's doesn't.
- **1900–2000 Review.** Journal; update the prediction-vs-reality log; flashcards from the postmortem.

#### Day 20 — llm.c capstone: GPT-2 forward pass in C, no PyTorch

- **0800–1100 Theory.** Re-read llm.c `train_gpt2.c` with your day-12 mapping table: this time, memory layout only — the single contiguous parameter buffer and activation buffer, the offset bookkeeping, why `preatt`/`att` are materialized per layer (B·H·T·T floats), row-major GEMM loop ordering in `matmul_forward`. Plan your own `mygpt2.c`: same checkpoint format (`gpt2_124M.bin` written by llm.c's export script), your own code for every op: `layernorm_forward`, `matmul_forward` (naive triple loop + an OpenMP-parallel version), `attention_forward` (causal, with the online max-subtraction for stable softmax), `gelu_forward` (tanh approx), `residual_forward`, `encoder_forward`, final softmax + greedy argmax.
- **1100–1400 Implementation.** Write it. C only, no BLAS today (you will meet BLAS properly in the CPU-performance module; today is about owning the computation). Get it compiling clean with `-O2 -fopenmp -Wall` and running end-to-end on a 64-token prompt.
- **1500–1800 Validation + measurement.** Acceptance: (1) per-layer activations match llm.c's reference forward < 1e-3 (llm.c ships a debug state file for exactly this comparison; use it); (2) greedy generation matches your PyTorch GPT-2 token-for-token for 64 tokens; (3) measured: end-to-end tokens/sec single-thread and with OpenMP, achieved GFLOP/s in `matmul_forward` vs your CPU's theoretical peak (compute the peak from clock × cores × SIMD width × FMA — Module 00 math). Write the number down without shame — naive C hitting 1–5% of peak is the correct, humbling result that motivates the entire rest of the curriculum. Stretch: implement `layernorm_backward` and `matmul_backward` in C and check against llm.c.
- **1800–1900 Drills.** Whiteboard the activation-memory budget of one layer's forward at (B=4, T=1024): which buffer dominates and by how much; explain why FlashAttention's whole point is to never materialize `att`.
- **1900–2000 Review.** Journal; push `mygpt2.c` with its benchmark table; flashcards.

#### Day 21 — Synthesis, closed-book exam, oral defense

- **0800–1100 Written exam (closed book).** From blank paper: (1) softmax+CE backward, full derivation; (2) BatchNorm backward to the single-expression form; (3) LayerNorm backward and the one structural difference from BN; (4) RoPE from the relative-invariance requirement through the real rotate-half form; (5) MLA weight absorption with shapes, + why RoPE needs decoupling; (6) param count and training FLOPs for GPT-2 124M and Llama-3-8B from their configs; (7) KV cache for Llama-3-70B at 8K context, batch 32, and for DeepSeek-V3 at the same, from memory; (8) Switch aux loss + why it balances; (9) MHA pseudocode with shapes; (10) the 6N FLOPs/token derivation. Three hours, no notes.
- **1100–1400 Grade + repair.** Grade against your notes ruthlessly. Every failure goes into the drill deck at daily frequency and gets re-derived correctly NOW. Then re-read Vaswani et al. 2017 end-to-end and write one page: everything the paper means to you now that it didn't on day 7 (post-norm! no RoPE! encoder-decoder! label smoothing! — see the 2017 defaults with 2026 eyes).
- **1500–1800 Oral defense + portfolio.** Oral exam with an AI interviewer (sanctioned use per METHOD.md rule 7 — it critiques, you produce): 90 minutes covering the micrograd→llm.c arc, the architecture menu with costs/benefits, and adversarial follow-ups ("why not rotate V?", "your MoE aux loss is zero — what happened?", "MLA cache is smaller but is decode always faster?"). Then finalize the portfolio: all repos public, READMEs with results tables, the architecture master table, the module's ~200-card deck cleaned.
- **1800–1900 Drills.** Speed round, timed: the five derivations most likely in interviews (CE backward, √d_k, KV cache math, RoPE sketch, 6N) in 25 minutes total.
- **1900–2000 Review.** Module retrospective per METHOD.md: plan vs reality, honest gap list, what to re-drill weekly. Preview Module 03. Rest day tomorrow — take it fully.

## 5. Exercises & projects

Specs with full acceptance criteria live in `exercises/`. Summary:

| # | Deliverable | Acceptance criteria (abridged) |
|---|-------------|-------------------------------|
| 1 | `micrograd+` scalar engine (day 1–2) | Every op passes central-difference check, rel. err < 1e-6 at 20 random points; XOR MLP to 100% train acc; diff-vs-karpathy writeup |
| 2 | `mytensor` NumPy autograd (day 2) | matmul/broadcast/CE all pass gradcheck vs float64 finite differences AND vs PyTorch (rtol 1e-6); MNIST MLP ≥ 95% test acc trained with your engine |
| 3 | makemore suite (days 3–6) | Bigram NLL ≈ 2.45; MLP dev NLL ≤ 2.20; WaveNet dev NLL ≤ 1.99; BN implemented with train/eval modes and running stats verified |
| 4 | Backprop-ninja notebook (day 5) | All ~20 intermediate tensors match autograd (float64 maxdiff < 1e-8; exact where achievable); network trains to matching loss curve with `loss.backward()` deleted |
| 5 | Attention from scratch (day 7) | Loop, matmul, and tril versions agree < 1e-6; MHA matches `F.scaled_dot_product_attention` < 1e-5; hand FLOP count matches `FlopCounterMode` |
| 6 | char-GPT + positional ablation (days 8–9) | Shakespeare val loss ≤ 1.50 at ~10M params; RoPE relative-shift property verified numerically at Δ=1000; 4-way PE ablation table incl. T=256→512 extrapolation |
| 7 | Norms/activations kit (day 10) | Manual LayerNorm backward < 1e-10 vs autograd (float64); RMSNorm ditto; GELU exact-vs-tanh max-err reported; 2×2 ablation table |
| 8 | GPT-2 124M reproduction (days 11–12, 19) | OpenAI weight port: logits < 1e-4 vs HF, greedy identical 100 tokens; trained model: HellaSwag ≥ 29% on the 10B-token FineWeb-Edu recipe (or documented compute-matched fallback); MFU computed and reported; public writeup |
| 9 | KV cache + GQA (day 13) | Cached = uncached greedy, token-for-token; tokens/sec-vs-context curves; GQA mean-pool conversion + uptrain triple reported |
| 10 | SWA/hybrid/sinks (day 14) | Rolling buffer ≡ full cache within window; streaming-with-sinks stable where naive eviction degrades (measured perplexity) |
| 11 | MoE layer (day 15) | Vectorized dispatch ≡ loop oracle; gradcheck passes; without aux loss ≥ 1 expert collapses < 2% share, with aux loss all within 2× uniform; beats FLOP-matched dense on val loss; aux-loss-free bias variant also balances |
| 12 | MLA (day 16) | Training form gradchecks; inference (absorbed) form matches training form < 1e-4; cache-per-token table (MHA/GQA/MQA/MLA) with DeepSeek-V3 numbers verified against the paper |
| 13 | Llama-3-style weight port (day 17) | Llama-3.2-1B or Qwen2.5-0.5B logits < 1e-3 fp32 vs HF; greedy identical 100 tokens |
| 14 | nanoLlama-MoE + ablation (day 18) | GPT-2-mode regression test exact; 4-config ablation on 200M tokens, 2 seeds, honest table with tokens/sec + MFU |
| 15 | `mygpt2.c` (day 20) | Activations match llm.c reference state < 1e-3; greedy matches PyTorch 64 tokens; GFLOP/s vs CPU peak reported |
| 16 | Closed-book exam + oral (day 21) | All 10 written questions producible without notes; failures logged into drill deck |

## 6. Self-assessment: you may move on when...

- [ ] You can write a scalar autograd engine (ops, topo sort, accumulation) from a blank file in under an hour, and explain why gradients accumulate rather than assign.
- [ ] You can derive on a whiteboard, from memory, cold: softmax+CE backward; matmul backward via index notation; the broadcasting-backward summing rule; BatchNorm backward; LayerNorm backward; and state the structural difference between the last two.
- [ ] You can write causal multi-head attention (with shapes annotated) in a blank editor in under 15 minutes, and derive the √d_k scaling from the variance argument.
- [ ] You can derive RoPE from the relative-invariance requirement through the complex-number solution to the rotate-half real form, and explain decoupled RoPE in MLA without notes.
- [ ] You can state and derive: param count and 6N FLOPs/token for a given config; KV-cache bytes for MHA/GQA/MQA/MLA; the arithmetic-intensity argument for why decode is bandwidth-bound and MQA/GQA/MLA exist.
- [ ] Your trained 124M model matches OpenAI's GPT-2 124M on HellaSwag, and you can account for your run's MFU and where the rest of the FLOPs went (hypotheses count; proof comes in later modules).
- [ ] You have loaded real GPT-2 AND Llama-family weights into code you wrote, matched logits, and can name every place your first attempt disagreed with the production implementation.
- [ ] Your MoE layer balances with the aux loss and collapses without it, and you can write the Switch aux loss and explain its differentiability trick from memory.
- [ ] Your MLA inference form provably equals its training form, and you can explain — with GEMM shapes — what MLA trades (bandwidth for FLOPs) and why that's the right trade on 2026 hardware.
- [ ] You can reconstruct the architecture table (GPT-2 → Llama-3 → DeepSeek-V3) from memory and give a one-sentence mechanism + citation for every column's modern choice.
- [ ] Your C forward pass matches PyTorch token-for-token, and you can sketch llm.c's memory layout and say which activation buffer FlashAttention exists to eliminate.

## 7. Common pitfalls

1. **Watching instead of building.** The Karpathy videos are so good they create an illusion of understanding. The module's rule — segment, close, implement, then diff — is the whole game. If your code matches his too closely, you copied through your eyeballs; delete it and rebuild tomorrow from the paper description.
2. **Gradcheck in float32.** Central differences in fp32 bottom out near 1e-3 relative error and you'll chase ghosts. Always gradient-check in float64, and compare against analytic/autograd, not just finite differences.
3. **Forgetting `+=` (gradient accumulation) in the engine, and `zero_grad` in the loop.** The two classic silent-wrongness bugs. Day 1 makes you produce both on purpose so you recognize the symptoms (loss decreasing but wrong; loss stuck) forever.
4. **Masking after softmax.** Zeroing attention weights post-softmax leaves the denominator counting masked positions. Also: adding −inf can produce NaNs via `-inf − (-inf)` in careless stable-softmax code; know both failure modes.
5. **Shape bugs that don't crash.** Broadcasting will happily "work" with wrong shapes (the makemore Part-5 BN bug; `keepdim=False` in norms; transposing the wrong pair in MHA reshape). Defense: assert shapes at every module boundary; test with B≠T≠C≠H so no accidental compatibility.
6. **RoPE layout confusion.** Interleaved-pairs vs half-split conventions both appear in production (Meta complex form vs HF rotate-half); mixing them "runs fine" and silently destroys the relative property. Your Δ-shift invariance test is the only defense — run it against every implementation you write or port.
7. **Weight-porting traps.** GPT-2's Conv1D stores transposed weights vs `nn.Linear`; Qwen has QKV biases; tied vs untied embeddings differ per model; HF applies RMSNorm in fp32. "Loss looks plausible" is not verification — only logit-matching against the reference is.
8. **Trusting one ablation at toy scale.** RMSNorm-vs-LN or SwiGLU-vs-GELU differences at 10M params are within seed noise. Run 2+ seeds, report variance, and distinguish "no effect at my scale" from "no effect" — the papers measured at scales where it matters.
9. **MoE dispatch by Python loop, and judging balance by eye.** The loop version is your oracle, never your implementation; and log per-expert shares numerically every N steps — collapse can happen in the first 200 steps and partially recover, fooling an end-of-run glance.
10. **Starting the 124M run without the init-loss sanity check.** At init, loss must be ≈ ln(vocab) ≈ 10.82; sample generations must be uniform garbage. Skipping the 30-minute babysit is how people burn a $60 node on a data-loader bug.
11. **MLA hand-waving.** Everyone "gets the idea" of latent compression; almost no one can do the weight-absorption shapes or say precisely why RoPE breaks it. Interviewers know this. The equivalence test (inference form ≡ training form) is what separates you.
12. **Treating this module as PyTorch-specific.** Every derivation here (backprop by hand, FLOP/byte accounting, cache math) is platform-neutral — it's the layer that transfers across NVIDIA, TPU, and Trainium. The framework code is scaffolding; the derivations and the numbers are the asset.
