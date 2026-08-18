# The Master Reading List

**The annotated prior art of LLM training and inference performance engineering.**

This is the "collect all the prior art" document for the whole curriculum. Every module's README
cites its own sources; this file is the union, organized by theme, so you can (a) see the shape of
the field at a glance, (b) find the canonical source for any topic in one place, and (c) fill gaps
during interview prep. Nothing here is filler — if an entry is on this list, a working performance
engineer at a frontier lab has probably read it or knows exactly what is in it.

## How to use this list

- **Do not read this list front to back.** Each curriculum module tells you when to read what.
  Use the **Quick-Start Track** below if you want a self-contained "most essential 25" ordering.
- **Read papers the hard way.** First pass: abstract, figures, conclusions — 15 minutes. Second
  pass: full read with a notebook, re-deriving every equation you can't reproduce cold. Third pass
  (for Tier 3 / starred items): reimplement or reproduce a number from the paper.
- **Difficulty tiers:**
  - **T1** — readable now, with the background you brought to this curriculum.
  - **T2** — requires the corresponding module's prerequisites (you'll bounce off it early).
  - **T3** — expert material; expect multiple passes, and expect to implement to understand.
- **Module pairing** refers to the curriculum modules `00`–`09` (see the repo README), plus
  `INT` (interview prep / capstones) and `ALL` (cross-cutting).
- **Links:** arXiv IDs and URLs are given only where they are certain. Where no link is given, the
  title + authors + venue is precise enough to find in one search. If a link ever 404s, search the
  exact title.

---

## The Quick-Start Track: 25 items, in reading order

If you were stranded with only these, in this order, you would still come out dangerous. The
ordering interleaves model understanding and systems craft the same way the curriculum does.

1. **Karpathy, "Neural Networks: Zero to Hero"** (video series) — builds micrograd → GPT from scratch. Do, don't watch.
2. **Vaswani et al., "Attention Is All You Need"** (2017) — the transformer, from the source.
3. **Radford et al., "Language Models are Unsupervised Multitask Learners"** (GPT-2, 2019) — the decoder-only recipe you will reimplement.
4. **He, "Making Deep Learning Go Brrrr From First Principles"** — the compute/memory/overhead trichotomy; the mental model for this whole career.
5. **EleutherAI, "Transformer Math 101"** — parameter, FLOP, and memory accounting for transformers.
6. **Kaplan et al., "Scaling Laws for Neural Language Models"** (2020) — why scale is the strategy.
7. **Hoffmann et al., "Training Compute-Optimal Large Language Models"** (Chinchilla, 2022) — how Kaplan was corrected; token/parameter tradeoff.
8. **Kirk & Hwu, "Programming Massively Parallel Processors" 4th ed.** — the CUDA textbook. Chapters 1–6 before anything else on GPUs.
9. **Williams et al., "Roofline: An Insightful Visual Performance Model"** (2009) — the performance model you will use daily.
10. **Boehm, "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance"** — the canonical worked example of iterative kernel optimization.
11. **NVIDIA, "CUDA C++ Programming Guide"** + **"CUDA C++ Best Practices Guide"** — the primary source for the programming model.
12. **Milakov & Gimelshein, "Online Normalizer Calculation for Softmax"** (2018) — the trick that makes FlashAttention possible.
13. **Dao et al., "FlashAttention"** (2022) — IO-aware attention; the single most important kernel paper of the era.
14. **Dao, "FlashAttention-2"** (2023) — work partitioning and warp-level thinking; read with the code.
15. **Shah et al., "FlashAttention-3"** (2024) — Hopper-era asynchrony: warp specialization, TMA, FP8.
16. **Shoeybi et al., "Megatron-LM"** (2019) — tensor parallelism derived from the math of the transformer block.
17. **Rajbhandari et al., "ZeRO"** (2019) — sharding optimizer state/gradients/params; the memory model of modern data parallelism.
18. **Hugging Face, "The Ultra-Scale Playbook"** — the best single modern reference on 5D parallelism, with runnable code.
19. **Austin et al., "How To Scale Your Model"** (JAX scaling book) — rooflines-to-collectives systems thinking; TPU depth that generalizes.
20. **Pope et al., "Efficiently Scaling Transformer Inference"** (2022) — the inference-arithmetic paper; latency/throughput tradeoffs from first principles.
21. **Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention"** (vLLM, 2023) — KV-cache paging; the serving-systems landmark.
22. **Yu et al., "Orca: A Distributed Serving System for Transformer-Based Generative Models"** (OSDI 2022) — continuous batching; where modern serving starts.
23. **DeepSeek-AI, "DeepSeek-V3 Technical Report"** (2024) — the most detailed public account of frontier-scale co-design: MLA, MoE, FP8, comm/compute overlap.
24. **Bai et al. (Anthropic), "Constitutional AI: Harmlessness from AI Feedback"** (2022) — the alignment method of the lab you're targeting.
25. **Elhage, Olah et al., "A Mathematical Framework for Transformer Circuits"** + **"In-context Learning and Induction Heads"** — how Anthropic thinks about what's inside the model you're making fast.

---

## Theme 1 — Foundational architecture papers

The lineage from the original transformer to the architectures you will actually be asked to
optimize in 2026 (GQA/MLA attention, RoPE, SwiGLU, RMSNorm, MoE). Read these to know *what* the
workload is before you make it fast: every kernel decision downstream (KV-cache size, GEMM shapes,
expert routing) traces back to choices made in these papers.

- **Attention Is All You Need** — Vaswani et al., NeurIPS 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) — **T1** — Module 02.
  The source. Extract: scaled dot-product attention (including why the 1/sqrt(d_k)), multi-head
  attention as projections, and the encoder-decoder structure you will later strip down to
  decoder-only. Re-derive the attention equations on paper; know Table 1's complexity claims cold.
- **Improving Language Understanding by Generative Pre-Training** — Radford et al., OpenAI, 2018 (GPT-1 report; no arXiv). — **T1** — Module 01.
  Where "pretrain a decoder-only transformer on next-token prediction, then adapt" begins. Skim for
  the recipe; the historical pivot matters more than the details.
- **Language Models are Unsupervised Multitask Learners** — Radford et al., OpenAI, 2019 (GPT-2 report; no arXiv; PDF on OpenAI's site). — **T1** — Modules 02, 03.
  The exact architecture you reimplement in Module 02 and reproduce in Module 03. Extract: the
  architecture deltas from GPT-1 (pre-LN placement, init scaling by 1/sqrt(N)), BPE details, and
  the zero-shot task framing.
- **Language Models are Few-Shot Learners** — Brown et al., NeurIPS 2020 (GPT-3). [arXiv:2005.14165](https://arxiv.org/abs/2005.14165) — **T1** — Module 01.
  Scale as capability thesis; in-context learning. Extract: Table 2.1 (model shapes — you will use
  these for FLOP accounting drills) and the compute analysis in the appendix.
- **BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding** — Devlin et al., NAACL 2019. [arXiv:1810.04805](https://arxiv.org/abs/1810.04805) — **T1** — Module 01.
  Read once for contrast: encoder-only, masked-LM objective, and why this branch lost to
  decoder-only for generative scaling. Useful in interviews when asked to compare objectives.
- **RoFormer: Enhanced Transformer with Rotary Position Embedding** — Su et al., 2021. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864) — **T2** — Module 02.
  RoPE is in essentially every 2026 model. Extract: the derivation of rotation as relative-position
  encoding, and the implementation detail (pairwise dims, precomputed cos/sin) — you will fuse RoPE
  into attention kernels in Module 06.
- **On Layer Normalization in the Transformer Architecture** — Xiong et al., ICML 2020. [arXiv:2002.04745](https://arxiv.org/abs/2002.04745) — **T2** — Modules 02, 03.
  Why pre-LN trains stably without warmup while post-LN doesn't; gradient-scale analysis. Extract
  the argument well enough to explain loss-spike debugging choices in Module 03.
- **Root Mean Square Layer Normalization** — Zhang & Sennrich, NeurIPS 2019. [arXiv:1910.07467](https://arxiv.org/abs/1910.07467) — **T1** — Modules 02, 06.
  RMSNorm drops the mean-centering; cheaper and just as good. You will write fused RMSNorm kernels;
  know exactly what is computed and what the backward looks like.
- **GLU Variants Improve Transformer** — Shazeer, 2020. [arXiv:2002.05202](https://arxiv.org/abs/2002.05202) — **T1** — Module 02.
  SwiGLU: three matmuls in the FFN instead of two, and the 8/3 hidden-dim convention. Four pages;
  also a lesson in Shazeer-style empirical honesty ("we offer no explanation...").
- **Fast Transformer Decoding: One Write-Head is All You Need** — Shazeer, 2019. [arXiv:1911.02150](https://arxiv.org/abs/1911.02150) — **T2** — Modules 02, 09.
  Multi-query attention, motivated *explicitly* by memory-bandwidth arithmetic at decode time. One
  of the best short papers to see an architecture change driven by systems math — the core skill of
  your target job. Reproduce his arithmetic-intensity argument from memory.
- **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** — Ainslie et al., EMNLP 2023. [arXiv:2305.13245](https://arxiv.org/abs/2305.13245) — **T1** — Modules 02, 09.
  Grouped-query attention: the MHA↔MQA interpolation used by Llama-class models. Extract: the
  quality/KV-size tradeoff curve and the uptraining trick.
- **LLaMA: Open and Efficient Foundation Language Models** — Touvron et al., 2023. [arXiv:2302.13971](https://arxiv.org/abs/2302.13971) — **T1** — Module 02.
  The recipe that defined the open-model era: RoPE + SwiGLU + RMSNorm + long training past
  Chinchilla-optimal. Extract the full hyperparameter table; this is your default architecture.
- **Llama 2: Open Foundation and Fine-Tuned Chat Models** — Touvron et al., 2023. [arXiv:2307.09288](https://arxiv.org/abs/2307.09288) — **T1** — Module 01.
  Read for GQA adoption and the RLHF pipeline description; skim the safety sections.
- **The Llama 3 Herd of Models** — Grattafiori et al. (Meta), 2024. [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) — **T2** — Modules 03, 08.
  Read the *infrastructure* sections closely: 16K-GPU training, 4D parallelism, failure statistics
  (the famous interruption table), FP8 considerations, and network topology. This is the most
  detailed public account of a frontier dense-model training run.
- **Mistral 7B** — Jiang et al., 2023. [arXiv:2310.06825](https://arxiv.org/abs/2310.06825) — **T1** — Modules 02, 09.
  Sliding-window attention and rolling KV cache in a production model. Extract what SWA does to
  KV-cache memory and mask structure — you'll support it in your attention kernels.
- **PaLM: Scaling Language Modeling with Pathways** — Chowdhery et al., 2022. [arXiv:2204.02311](https://arxiv.org/abs/2204.02311) — **T2** — Modules 01, 08.
  Read the systems sections: pods, MFU accounting (this paper standardized the "model FLOPs
  utilization" metric), parallel-layers variant. The MFU appendix is drill material for Module 08.
- **GPT-4 Technical Report** — OpenAI, 2023. [arXiv:2303.08774](https://arxiv.org/abs/2303.08774) — **T1** — Module 01.
  Thin on architecture by design; read for the scaling-law-based loss prediction (Figure 1) — the
  clearest public demonstration that frontier training runs are *engineered*, not gambled.
- **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** — DeepSeek-AI, 2024. [arXiv:2405.04434](https://arxiv.org/abs/2405.04434) — **T3** — Modules 06, 09.
  Introduces **Multi-head Latent Attention (MLA)**: KV compressed into a low-rank latent, the
  decoupled-RoPE trick, and the weight-absorption identity that changes decode GEMM shapes. Work
  through Appendix material until you can derive why MLA shrinks KV cache ~10x without MQA's
  quality loss. MLA kernels are a 2026 interview topic.
- **DeepSeek-V3 Technical Report** — DeepSeek-AI, 2024. [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) — **T3** — Modules 03, 06, 08.
  The most important systems paper of 2024–25 for your purposes: fine-grained FP8 training with
  blockwise scaling, DualPipe pipeline schedule, node-limited MoE routing co-designed with the
  network, MTP heads, and the accumulation-precision discussion that led to DeepGEMM. Read it three
  times across the curriculum (Modules 03, 06, 08); extract something new each pass.

### The MoE lineage

- **Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer** — Shazeer et al., ICLR 2017. [arXiv:1701.06538](https://arxiv.org/abs/1701.06538) — **T2** — Module 08.
  Where modern MoE starts: noisy top-k gating, load-balancing auxiliary losses, and — already in
  2017 — the observation that MoE is a *systems* problem (batch shrinking, network bandwidth).
- **GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding** — Lepikhin et al., 2020. [arXiv:2006.16668](https://arxiv.org/abs/2006.16668) — **T2** — Module 08.
  MoE meets sharding annotations + XLA SPMD; top-2 routing, capacity factors, random dispatch.
  Extract the capacity-factor concept — it governs the token-dropping/padding tradeoff that
  determines MoE kernel shapes.
- **Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity** — Fedus, Zoph & Shazeer, JMLR 2022. [arXiv:2101.03961](https://arxiv.org/abs/2101.03961) — **T1** — Module 08.
  Top-1 routing works; selective-precision (bf16 with fp32 router) training stability; distillation
  of sparse into dense. The most readable MoE paper — start the lineage here, then backfill.
- **ST-MoE: Designing Stable and Transferable Sparse Expert Models** — Zoph et al., 2022. [arXiv:2202.08906](https://arxiv.org/abs/2202.08906) — **T2** — Modules 03, 08.
  The router z-loss and a systematic study of MoE training instabilities. Extract the z-loss and
  the stability/quality tradeoff table — this is the paper to cite when your MoE loss spikes.
- **DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models** — Dai et al., 2024. [arXiv:2401.06066](https://arxiv.org/abs/2401.06066) — **T2** — Module 08.
  Fine-grained expert segmentation + shared experts — the design modern MoE converged on (used in
  V2/V3, and echoed across the industry). Extract why many small experts beat few large ones, and
  what that does to grouped-GEMM kernel design.
- **Mixtral of Experts** — Jiang et al., 2024. [arXiv:2401.04088](https://arxiv.org/abs/2401.04088) — **T1** — Modules 08, 09.
  The model that made open MoE mainstream. Read the routing analysis section (expert specialization
  is less semantic than you'd guess); useful when reasoning about expert-parallel load balance.
- **MegaBlocks: Efficient Sparse Training with Mixture-of-Experts** — Gale et al., MLSys 2023. [arXiv:2211.15841](https://arxiv.org/abs/2211.15841) — **T3** — Modules 06, 08.
  MoE computation as block-sparse matmul — no token dropping, no padding. The canonical bridge
  between MoE-as-architecture and MoE-as-kernel-problem; read alongside a grouped-GEMM
  implementation.

---

## Theme 2 — Training & scaling

How to decide what to train, at what size, on how many tokens, with which optimizer, at which
precision — and how to keep it from blowing up. A performance engineer who doesn't understand
scaling laws optimizes the wrong things.

- **Scaling Laws for Neural Language Models** — Kaplan et al., 2020. [arXiv:2001.08361](https://arxiv.org/abs/2001.08361) — **T2** — Modules 01, 03.
  Power laws in N, D, C; the original compute-optimal analysis. Extract: the L(N,D) functional
  form, the C ≈ 6ND rule, and the (later corrected) conclusion about model size vs. data.
- **Training Compute-Optimal Large Language Models** — Hoffmann et al., 2022 (Chinchilla). [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) — **T2** — Modules 01, 03.
  The correction: ~20 tokens/parameter at compute-optimality, via three estimation approaches.
  Re-derive the IsoFLOP argument on paper. Also understand why production models (Llama onward)
  deliberately overtrain past Chinchilla-optimal: inference cost isn't in the objective.
- **Scaling Data-Constrained Language Models** — Muennighoff et al., NeurIPS 2023. [arXiv:2305.16264](https://arxiv.org/abs/2305.16264) — **T2** — Module 03.
  What happens when you run out of tokens: epoching, the diminishing value of repeated data.
  Extract the up-to-4-epochs rule of thumb.
- **An Empirical Model of Large-Batch Training** — McCandlish, Kaplan, Amodei et al., 2018. [arXiv:1812.06162](https://arxiv.org/abs/1812.06162) — **T2** — Modules 03, 08.
  The gradient-noise scale: a principled answer to "how big should my batch be?" — which is also
  "how much data parallelism can I use?". Directly relevant to sizing distributed runs.
- **Adam: A Method for Stochastic Optimization** — Kingma & Ba, ICLR 2015. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980) — **T1** — Modules 02, 03.
  Read the algorithm box until you can write Adam from memory, including bias correction — you will
  implement it (and its sharded variant) more than once in this curriculum.
- **Decoupled Weight Decay Regularization** — Loshchilov & Hutter, ICLR 2019 (AdamW). [arXiv:1711.05101](https://arxiv.org/abs/1711.05101) — **T1** — Module 03.
  Why L2-in-the-gradient is not weight decay under Adam. AdamW is the default optimizer of the LLM
  era; know the exact update rule and its 8 bytes/param (fp32 m,v) memory cost.
- **Shampoo: Preconditioned Stochastic Tensor Optimization** — Gupta, Koren & Singer, ICML 2018. [arXiv:1802.09568](https://arxiv.org/abs/1802.09568) — **T3** — Module 03.
  Full-matrix-ish preconditioning via Kronecker factors. Read for the lineage: Shampoo → SOAP →
  Muon is the 2024–26 optimizer arc, and distributed Shampoo's memory/compute profile is a nice
  systems puzzle.
- **SOAP: Improving and Stabilizing Shampoo using Adam** — Vyas et al., 2024 (arXiv; find by exact title). — **T3** — Module 03.
  Shampoo in the eigenbasis + Adam; a bridge to understanding why Muon works. Skim after Shampoo.
- **Muon optimizer** — Keller Jordan et al., 2024: blog write-up "Muon: An optimizer for hidden layers in neural networks" (kellerjordan.github.io) plus the NanoGPT speedrun records repo ([github.com/KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)). — **T3** — Module 03.
  Orthogonalized momentum via Newton–Schulz iteration — an optimizer whose inner loop is a *matmul
  kernel problem* (NS iterations in bf16 on GPU). Read the blog derivation, then the speedrun
  history: it is the single best case study of measurement-driven training optimization culture.
- **Muon is Scalable for LLM Training** — Liu et al. (Moonshot AI), 2025. [arXiv:2502.16982](https://arxiv.org/abs/2502.16982) — **T3** — Module 03.
  Muon at LLM scale (Moonlight): weight-decay fix, update-RMS matching, and distributed-Muon
  memory/comm accounting. Extract the ~2x computational-efficiency claim and its caveats.
- **Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer** — Yang, Hu et al., 2022 (muP). [arXiv:2203.03466](https://arxiv.org/abs/2203.03466) — **T3** — Module 03.
  muTransfer: parameterize so optimal HPs are width-invariant; tune small, transfer large. The
  theory chain (Tensor Programs I–V) is heavy; extract the practical parameterization table
  (init variance, LR scaling per layer type) and the verification protocol (coord-check).
- **Mixed Precision Training** — Micikevicius et al., ICLR 2018. [arXiv:1710.03740](https://arxiv.org/abs/1710.03740) — **T2** — Modules 03, 04.
  fp16 + fp32 master weights + loss scaling. The template for all reduced-precision training since;
  know why each of the three components exists (and which ones bf16 made unnecessary).
- **FP8 Formats for Deep Learning** — Micikevicius et al. (NVIDIA/Arm/Intel), 2022. [arXiv:2209.05433](https://arxiv.org/abs/2209.05433) — **T2** — Modules 03, 05.
  E4M3/E5M2: the format spec underlying Hopper/Blackwell FP8. Memorize the dynamic ranges and which
  format goes where (E4M3 fwd/weights, E5M2 grads, roughly).
- **FP8-LM: Training FP8 Large Language Models** — Peng et al. (Microsoft), 2023. [arXiv:2310.18313](https://arxiv.org/abs/2310.18313) — **T3** — Module 03.
  End-to-end FP8 training recipe including FP8 gradients, optimizer states, and comm. Read
  alongside the DeepSeek-V3 FP8 section and NVIDIA's Transformer Engine docs
  ([github.com/NVIDIA/TransformerEngine](https://github.com/NVIDIA/TransformerEngine)) — together
  these are the 2026 state of practice; note Blackwell extends the same ideas toward MXFP8/NVFP4
  block-scaled formats.
- **Small-scale proxies for large-scale Transformer training instabilities** — Wortsman et al. (Google DeepMind), 2023. [arXiv:2309.14322](https://arxiv.org/abs/2309.14322) — **T3** — Module 03.
  Reproduce loss-spike mechanisms (attention-logit growth, output-logit divergence) at small scale;
  interventions (qk-layernorm, z-loss). Your Module 03 loss-spike lab is built on this paper.
- **Training Instabilities / edge-of-stability reading around loss spikes** — see also the PaLM §5.1 spike anecdote and ST-MoE's stability study (both cited above). — **T3** — Module 03.
- **The Pile: An 800GB Dataset of Diverse Text for Language Modeling** — Gao et al., 2020. [arXiv:2101.00027](https://arxiv.org/abs/2101.00027) — **T1** — Module 03.
  The first serious open pretraining-mix paper. Extract the mixture/dedup decisions and evaluation
  of component value.
- **Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer** — Raffel et al., JMLR 2020 (T5/C4). [arXiv:1910.10683](https://arxiv.org/abs/1910.10683) — **T2** — Module 03.
  Read §2 for the C4 cleaning pipeline and the ablation-driven methodology; the rest is optional
  encoder-decoder history.
- **The RefinedWeb Dataset for Falcon LLM** — Penedo et al., 2023. [arXiv:2306.01116](https://arxiv.org/abs/2306.01116) — **T2** — Module 03.
  Web data alone, filtered hard, beats curated mixtures. Extract the MacroData Refinement pipeline
  stages and dedup levels.
- **The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale** — Penedo et al. (Hugging Face), 2024. [arXiv:2406.17557](https://arxiv.org/abs/2406.17557) — **T2** — Module 03.
  The current open-data reference: ablation methodology for filtering decisions, FineWeb-Edu
  classifier. The accompanying blog post is one of the best data-engineering write-ups anywhere.
- **Dolma: an Open Corpus of Three Trillion Tokens** — Soldaini et al. (AI2), 2024. [arXiv:2402.00159](https://arxiv.org/abs/2402.00159) — **T1** — Module 03.
  Fully documented corpus + tooling. Skim; use as the reference for what "reproducible data
  pipeline" means.
- **OLMo: Accelerating the Science of Language Models** — Groeneveld et al. (AI2), 2024. [arXiv:2402.00838](https://arxiv.org/abs/2402.00838) — **T1** — Module 03.
  A genuinely open training run (code, data, logs, checkpoints). Use it (and OLMo 2) as the
  ground-truth answer key when your Module 03 reproduction disagrees with expectations.
- **Training language models to follow instructions with human feedback** — Ouyang et al., 2022 (InstructGPT). [arXiv:2203.02155](https://arxiv.org/abs/2203.02155) — **T1** — Module 01.
  SFT → RM → PPO. You are not becoming an RLHF engineer, but you must know the post-training
  pipeline's shape — it changes the inference workload (sampling-heavy RL generation is now a major
  fleet cost, and it is an *inference systems* problem).
- **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** — Rafailov et al., NeurIPS 2023. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) — **T2** — Module 01.
  The elegant RLHF simplification; read the derivation once, extract the loss.

---

## Theme 3 — Attention & kernel papers

The papers behind the kernels you will write. This is the core of your craft: read each of these
*with the corresponding code open*, and consider none of them "read" until you have implemented the
idea.

- **Online Normalizer Calculation for Softmax** — Milakov & Gimelshein (NVIDIA), 2018. [arXiv:1805.02867](https://arxiv.org/abs/1805.02867) — **T2** — Modules 05, 06.
  The single-pass, rescale-as-you-go softmax. Derive the update rule (running max m, running sum l,
  correction factor e^{m_old − m_new}) from scratch, on paper, until it is automatic — it is the
  heart of FlashAttention and of every softmax fusion you will ever write.
- **Self-attention Does Not Need O(n²) Memory** — Rabe & Staats (Google), 2021. [arXiv:2112.05682](https://arxiv.org/abs/2112.05682) — **T2** — Module 06.
  The memory-efficient attention formulation (chunked accumulation), independent of the IO-aware
  framing. Read before FlashAttention to separate "math trick" from "hardware trick".
- **FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness** — Dao, Fu, Ermon, Rudra, Ré, NeurIPS 2022. [arXiv:2205.14135](https://arxiv.org/abs/2205.14135) — **T3** — Module 06.
  Tiling + online softmax + recomputation-in-backward, analyzed in an explicit memory-hierarchy
  model. Extract: the IO complexity theorem (O(N²d²/M) HBM accesses) and the backward-pass
  recomputation strategy. You will implement forward and backward yourself in Module 06.
- **FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning** — Dao, 2023. [arXiv:2307.08691](https://arxiv.org/abs/2307.08691) — **T3** — Module 06.
  The delta paper: fewer non-matmul FLOPs, parallelize over sequence length, split warps over Q
  instead of K/V (eliminating shared-memory communication in the inner loop). Read with the CUTLASS
  implementation in [github.com/Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention).
- **FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision** — Shah, Bikshandi, Zhang, Thakkar, Ramani, Dao, 2024. [arXiv:2407.08608](https://arxiv.org/abs/2407.08608) — **T3** — Modules 06, 07.
  Hopper-native attention: warp specialization (producer/consumer), TMA, pingpong scheduling to
  overlap softmax with WGMMA, FP8 with incoherent processing. This paper *is* the modern-GPU
  asynchrony curriculum in miniature; expect to read it three times.
- **Flash-Decoding for long-context inference** — Dao, Haziza, Massa, Sizov, 2023. Blog post (PyTorch blog / Stanford CRFM; find by exact title). — **T2** — Module 09.
  Split-KV parallelism for decode: when batch×heads doesn't fill the GPU, parallelize over KV
  length and reduce. The idea behind every modern decode-attention kernel's split-k mode.
- **FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving** — Ye et al., MLSys 2025. [arXiv:2501.01005](https://arxiv.org/abs/2501.01005) — **T3** — Module 09.
  Block-sparse unified KV-cache formats, JIT-composable attention variants, load-balanced
  scheduling for ragged batches. The state of the art in *serving* attention; read after building
  your own paged-attention kernel, and study the repo ([github.com/flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer)).
- **Ring Attention with Blockwise Transformers for Near-Infinite Context** — Liu, Zaharia, Abbeel, 2023. [arXiv:2310.01889](https://arxiv.org/abs/2310.01889) — **T3** — Module 08.
  Context parallelism: shard the sequence across devices, ring-pass KV blocks, overlap comm with
  blockwise attention. Extract the overlap condition (compute time ≥ transfer time) and understand
  causal load imbalance (and the zigzag/striped fixes discussed in follow-ups and in Ultra-Scale).
- **Efficiently Modeling Long Sequences with Structured State Spaces** — Gu, Goel, Ré, ICLR 2022 (S4). [arXiv:2111.00396](https://arxiv.org/abs/2111.00396) — **T3** — Module 06 (optional).
  Background for Mamba; skim for the SSM formulation. Don't get lost in the HiPPO theory.
- **Mamba: Linear-Time Sequence Modeling with Selective State Spaces** — Gu & Dao, 2023. [arXiv:2312.00752](https://arxiv.org/abs/2312.00752) — **T3** — Module 06.
  Read primarily as a *kernel case study*: the selective scan is only viable because of a
  hardware-aware implementation (kernel fusion, recompute, parallel scan in SRAM). Section 3.3 +
  appendix are the systems payload. Implementing a parallel associative scan is a Module 06 exercise.
- **Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality** — Dao & Gu, ICML 2024 (Mamba-2). [arXiv:2405.21060](https://arxiv.org/abs/2405.21060) — **T3** — Module 06 (optional).
  The SSD framework: recast the scan as blockwise matmuls to use tensor cores — a beautiful example
  of reshaping math to fit hardware. Extract the block-decomposition picture; skip the full theory.
- **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** — Yuan et al. (DeepSeek), 2025. [arXiv:2502.11089](https://arxiv.org/abs/2502.11089) — **T3** — Modules 06, 09.
  Trainable sparse attention co-designed with GQA-group-coherent block selection so that the
  sparsity is actually realizable as fast kernels. Read as the 2025+ direction for long-context
  attention; note which design choices exist purely to keep tensor cores busy.
- **Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations** — Tillet, Kung, Cox, MAPL 2019. (ACM; no arXiv. Docs: [triton-lang.org](https://triton-lang.org)) — **T2** — Module 06.
  The compiler you'll write half your kernels in. Read the paper once for the tile-level
  programming model, then live in the docs/tutorials (the fused-softmax and matmul tutorials are
  mandatory, to be reimplemented blind).
- **ThunderKittens** — Spector et al. (HazyResearch, Stanford), 2024. Repo: [github.com/HazyResearch/ThunderKittens](https://github.com/HazyResearch/ThunderKittens); paper "ThunderKittens: Simple, Fast, and Adorable AI Kernels" on arXiv. — **T3** — Module 06 (optional).
  A tile-abstraction CUDA library embodying "the GPU wants 16x16 tiles and warp-level ownership."
  Read the accompanying blog posts for a distilled modern-Hopper mental model even if you never use
  the library.
- **CUTLASS / CuTe documentation and Colfax Research tutorial series** — NVIDIA ([github.com/NVIDIA/cutlass](https://github.com/NVIDIA/cutlass)); Colfax Research's CUTLASS/Hopper GEMM tutorial articles (research.colfax-intl.com). — **T3** — Modules 05, 06.
  CuTe layouts/layout algebra, WGMMA, TMA, warp specialization. The Colfax series is the best
  guided path through CUTLASS 3.x internals; work through the GEMM tutorials while building your
  Module 05 matmul. FlashAttention-3's implementation language is CUTLASS — you cannot read that
  code without this.
- **DeepGEMM** — DeepSeek-AI, 2025. [github.com/deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) — **T3** — Module 05.
  Clean-room FP8 GEMM with fine-grained (blockwise) scaling and two-level accumulation, in a few
  hundred lines of JIT-compiled CUDA per kernel. Read the source after Module 05; it is the most
  readable production-quality Hopper GEMM in existence. Also skim sibling repos DeepEP (expert
  parallel comms) and FlashMLA.

---

## Theme 4 — Distributed systems

Parallelism strategies and the systems that implement them. The unit of thought here is
bytes-moved-per-step and where the bubbles are.

- **Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism** — Shoeybi et al. (NVIDIA), 2019. [arXiv:1909.08053](https://arxiv.org/abs/1909.08053) — **T2** — Module 08.
  Tensor parallelism derived from the block structure: column-split then row-split the MLP, split
  attention by heads, one all-reduce per sub-block per pass. Re-derive the f/g conjugate operator
  placement from memory — a standard interview exercise.
- **Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM** — Narayanan et al., SC 2021 ("Megatron 2"). [arXiv:2104.04473](https://arxiv.org/abs/2104.04473) — **T2** — Module 08.
  PTD-P: composing pipeline + tensor + data parallelism, the interleaved-1F1B schedule, and the
  heuristics for choosing degrees ("tensor parallel within a node, then pipeline"). Extract the
  bubble-fraction formula and the end-to-end MFU tables.
- **Reducing Activation Recomputation in Large Transformer Models** — Korthikanti et al. (NVIDIA), 2022 ("Megatron 3"). [arXiv:2205.05198](https://arxiv.org/abs/2205.05198) — **T2** — Module 08.
  Sequence parallelism (shard the norm/dropout activations along sequence, turning all-reduce into
  all-gather + reduce-scatter) and selective activation recomputation. The activation-memory
  formulas in this paper are the ones you'll use in memory-budget drills.
- **ZeRO: Memory Optimizations Toward Training Trillion Parameter Models** — Rajbhandari et al. (Microsoft), 2019. [arXiv:1910.02054](https://arxiv.org/abs/1910.02054) — **T2** — Module 08.
  Stages 1/2/3: shard optimizer state, gradients, parameters across data-parallel ranks. Reproduce
  the per-GPU memory formulas (e.g. 16 bytes/param mixed-precision baseline) and the communication
  volume analysis (stage 3 costs 1.5x). The conceptual basis of FSDP.
- **ZeRO-Offload / ZeRO-Infinity** — Ren et al. 2021 [arXiv:2101.06840](https://arxiv.org/abs/2101.06840); Rajbhandari et al. 2021 [arXiv:2104.07857](https://arxiv.org/abs/2104.07857) — **T2** — Module 08 (skim).
  CPU/NVMe offload of states. Skim for the bandwidth-driven feasibility analysis; the arithmetic
  style (can PCIe keep up with the optimizer step?) is the transferable skill.
- **PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel** — Zhao et al., VLDB 2023. [arXiv:2304.11277](https://arxiv.org/abs/2304.11277) — **T2** — Module 08.
  ZeRO-3 as productionized in PyTorch: units/wrapping, prefetching, rate limiting, and the sharp
  edges. Read together with the FSDP2 docs and the torchtitan codebase
  ([github.com/pytorch/torchtitan](https://github.com/pytorch/torchtitan)) — the modern reference
  implementation of composable 4D parallelism in PyTorch.
- **GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism** — Huang et al., NeurIPS 2019. [arXiv:1811.06965](https://arxiv.org/abs/1811.06965) — **T2** — Module 08.
  Microbatching + recompute; the bubble fraction (p−1)/(m+p−1). Derive it yourself before reading.
- **PipeDream: Generalized Pipeline Parallelism for DNN Training** — Narayanan et al. (Microsoft/MSR + CMU), SOSP 2019. [arXiv:1806.03377](https://arxiv.org/abs/1806.03377) — **T2** — Module 08.
  1F1B scheduling and weight versioning/staleness. Extract 1F1B (which everyone uses, in its
  synchronous "flush" form) and understand why async weight versions lost.
- **Zero Bubble Pipeline Parallelism** — Qi et al. (Sea AI Lab), ICLR 2024. [arXiv:2401.10241](https://arxiv.org/abs/2401.10241) — **T3** — Module 08.
  Split backward into B (grad-input) and W (grad-weight) to fill the bubble; ZB-H1/H2 schedules.
  Read before DeepSeek-V3's DualPipe (which extends the idea to overlap MoE all-to-all).
- **Pathways: Asynchronous Distributed Dataflow for ML** — Barham et al. (Google), MLSys 2022. [arXiv:2203.12533](https://arxiv.org/abs/2203.12533) — **T3** — Modules 07, 08.
  Single-controller, gang-scheduled dataflow across pods — the system underlying Google-scale
  training and the conceptual counterpoint to SPMD-everywhere. Extract the single- vs
  multi-controller tradeoff; relevant to how you think about JAX/XLA vs PyTorch.
- **Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed Deep Learning** — Zheng et al., OSDI 2022. [arXiv:2201.12023](https://arxiv.org/abs/2201.12023) — **T3** — Module 08 (optional).
  Auto-parallelization as a two-level optimization problem. Skim for the taxonomy
  (inter- vs intra-operator) which is a clean vocabulary for interviews.
- **Training Deep Nets with Sublinear Memory Cost** — Chen et al., 2016. [arXiv:1604.06174](https://arxiv.org/abs/1604.06174) — **T1** — Modules 03, 08.
  Gradient checkpointing: O(sqrt(n)) memory via recompute. Implement the sqrt(n) segmenting
  strategy yourself in Module 03.
- **Horovod: Fast and Easy Distributed Deep Learning in TensorFlow** — Sergeev & Del Balso, 2018. [arXiv:1802.05799](https://arxiv.org/abs/1802.05799) — **T1** — Module 08.
  Read for the ring all-reduce explanation and history (Baidu's ring-allreduce post is the
  ancestor). You will implement ring all-reduce from scratch (bandwidth-optimality proof included)
  in Module 08.
- **NCCL documentation & NVIDIA collective communication material** — docs.nvidia.com (NCCL user guide: ring/tree algorithms, protocols LL/LL128/Simple, PXN). — **T2** — Module 08.
  The primary source for what all-reduce/all-gather/reduce-scatter actually do on real fabrics.
  Pair with the "How To Scale Your Model" collectives chapter and measure with nccl-tests
  ([github.com/NVIDIA/nccl-tests](https://github.com/NVIDIA/nccl-tests)).
- **OPT-175B logbook** — Meta AI, 2022. In [github.com/facebookresearch/metaseq](https://github.com/facebookresearch/metaseq) (projects/OPT/chronicles). — **T1** — Modules 03, 08.
  The unvarnished diary of a 175B training run: hardware failures, loss spikes, mid-run decisions.
  Read it to calibrate what production training actually feels like; pair with the BLOOM training
  chronicles (BigScience, on the Hugging Face hub) for a second data point.
- **The Llama 3 Herd of Models, infrastructure sections** — (cited in Theme 1) — **T2** — Module 08.
  Re-listed here deliberately: §3 (infrastructure, 4D parallelism, failure analysis) is the best
  public description of a modern NVIDIA-cluster frontier run.
- **DeepSeek-V3 Technical Report, §3 (infrastructure)** — (cited in Theme 1) — **T3** — Module 08.
  DualPipe, node-limited routing, IB/NVLink co-design, FP8 comm compression. The counterpoint to
  Llama 3: what co-design looks like when compute is scarce.

---

## Theme 5 — Inference

Serving is where most fleet FLOPs go in 2026, and where kernel work meets scheduling, memory
management, and SLOs. The arc: continuous batching → paged KV → speculative decoding →
quantization → disaggregation.

- **Efficiently Scaling Transformer Inference** — Pope et al. (Google), MLSys 2023. [arXiv:2211.05102](https://arxiv.org/abs/2211.05102) — **T3** — Module 09.
  The first-principles paper on inference: prefill vs decode arithmetic intensity, KV-cache
  bandwidth limits, partitioning strategies for latency vs throughput, and the latency floor
  math. Work every equation; this paper is the backbone of Module 09's "TTFT/TPOT ceilings" goal.
- **Orca: A Distributed Serving System for Transformer-Based Generative Models** — Yu et al., OSDI 2022. ([usenix.org/conference/osdi22/presentation/yu](https://www.usenix.org/conference/osdi22/presentation/yu)) — **T2** — Module 09.
  Iteration-level scheduling (continuous batching) + selective batching. Extract exactly why
  request-level batching wastes capacity and how iteration-level scheduling fixes it — then
  implement it in your Module 09 server.
- **Efficient Memory Management for Large Language Model Serving with PagedAttention** — Kwon et al., SOSP 2023 (vLLM). [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) — **T2** — Module 09.
  Virtual-memory-style paging for KV cache: blocks, block tables, copy-on-write for beam/parallel
  sampling. Quantify the fragmentation it eliminates; implement a paged KV allocator + paged
  attention kernel yourself. The repo ([github.com/vllm-project/vllm](https://github.com/vllm-project/vllm))
  is required reading — start from the scheduler and the attention backends.
- **SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills** — Agrawal et al. (Microsoft), 2023. [arXiv:2308.16369](https://arxiv.org/abs/2308.16369) — **T2** — Module 09.
  Chunked prefill: split prompts into chunks and pack decode tokens alongside — the
  stall-free-batching idea now default in vLLM/SGLang/TRT-LLM. Extract the prefill/decode
  interference analysis.
- **SGLang: Efficient Execution of Structured Language Model Programs** — Zheng et al., NeurIPS 2024. [arXiv:2312.07104](https://arxiv.org/abs/2312.07104) — **T2** — Module 09.
  RadixAttention (prefix-cache as a radix tree) + structured-generation runtime. Extract the
  prefix-sharing scheduling policy; study the repo
  ([github.com/sgl-project/sglang](https://github.com/sgl-project/sglang)) — in 2026 it is, with
  vLLM and TensorRT-LLM, one of the three serving stacks you should be able to navigate.
- **Fast Inference from Transformers via Speculative Decoding** — Leviathan, Kalman, Matias (Google), ICML 2023. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192) — **T2** — Module 09.
  The rejection-sampling scheme that preserves the target distribution exactly. Re-derive the
  acceptance probability min(1, p/q) proof on paper; implement two-model speculation in Module 09.
- **Accelerating Large Language Model Decoding with Speculative Sampling** — Chen et al. (DeepMind), 2023. [arXiv:2302.01318](https://arxiv.org/abs/2302.01318) — **T2** — Module 09.
  The concurrent DeepMind formulation; shorter. Read both to see the same idea twice from
  different angles.
- **Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads** — Cai et al., 2024. [arXiv:2401.10774](https://arxiv.org/abs/2401.10774) — **T2** — Module 09.
  Draft-model-free speculation via extra heads + tree attention. Extract the tree-attention mask
  construction — a nice kernel exercise in itself.
- **EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty** — Li et al., 2024. [arXiv:2401.15077](https://arxiv.org/abs/2401.15077) — **T3** — Module 09.
  Autoregress in feature space rather than token space; EAGLE-2/3 (dynamic draft trees,
  training-time test scaling) are the 2025–26 SOTA line of speculative decoding, and what
  production stacks actually ship. Also see the DeepSeek-V3/R1 MTP-as-speculation connection.
- **LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale** — Dettmers et al., NeurIPS 2022. [arXiv:2208.07339](https://arxiv.org/abs/2208.07339) — **T2** — Module 09.
  Discovers emergent activation outliers and handles them with mixed-precision decomposition. The
  outlier phenomenon it documents drives *everything* in the quantization lineage after it.
- **GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers** — Frantar et al., ICLR 2023. [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) — **T3** — Module 09.
  One-shot weight quantization via approximate second-order error compensation (OBS lineage).
  Extract the Hessian-based update rule and the lazy-batch trick; then understand why W4A16
  inference is a *bandwidth* win with a dequant-fused GEMM kernel.
- **SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models** — Xiao et al. (MIT/NVIDIA), ICML 2023. [arXiv:2211.10438](https://arxiv.org/abs/2211.10438) — **T2** — Module 09.
  Migrate activation-outlier difficulty into weights via a per-channel equivalent transform,
  enabling W8A8 with fast int8 GEMMs. Extract the α-migration formula.
- **AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration** — Lin et al. (MIT), MLSys 2024. [arXiv:2306.00978](https://arxiv.org/abs/2306.00978) — **T2** — Module 09.
  Protect the ~1% salient weight channels (identified by *activation* magnitude) via per-channel
  scaling; no backprop needed. Compare against GPTQ: different failure modes, same bandwidth math.
  For 2026, extend the lineage mentally to FP8/NVFP4 serving via TensorRT-LLM/Model Optimizer docs.
- **QLoRA: Efficient Finetuning of Quantized LLMs** — Dettmers et al., NeurIPS 2023. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) — **T2** — Module 09 (optional).
  NF4, double quantization, paged optimizers. Optional here, but the NF4 information-theoretic
  argument is worth 30 minutes.
- **Splitwise: Efficient Generative LLM Inference Using Phase Splitting** — Patel et al. (Microsoft), ISCA 2024. [arXiv:2311.18677](https://arxiv.org/abs/2311.18677) — **T2** — Module 09.
  Prefill and decode have different hardware profiles → run them on different machines, ship KV
  over the fabric. Extract the phase characterization measurements (they're the argument).
- **DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving** — Zhong et al., OSDI 2024. [arXiv:2401.09670](https://arxiv.org/abs/2401.09670) — **T3** — Module 09.
  Formalizes goodput under per-phase SLOs (TTFT/TPOT); placement algorithms for disaggregated
  pools. The paper to cite when reasoning about SLO-driven capacity planning.
- **Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving** — Qin et al. (Moonshot AI), FAST 2025. [arXiv:2407.00079](https://arxiv.org/abs/2407.00079) — **T3** — Module 09.
  Production-scale disaggregation with a distributed KV-cache pool over DRAM/SSD, prediction-based
  early rejection under overload. The best public account of serving economics at scale; in 2026
  this + NVIDIA Dynamo define the disaggregated-serving conversation.
- **NVIDIA TensorRT-LLM and Dynamo documentation** — [github.com/NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM); NVIDIA Dynamo (disaggregated serving framework, announced GTC 2025). — **T2** — Module 09.
  Read TRT-LLM's docs for in-flight batching, KV reuse, and quantized-kernel menus as the
  "hardware vendor's view" of serving; Dynamo for prefill/decode disaggregation productized.
- **kipply (Carol Chen), "Transformer Inference Arithmetic"** — 2022. ([kipp.ly/transformer-inference-arithmetic/](https://kipp.ly/transformer-inference-arithmetic/)) — **T1** — Modules 01, 09.
  Back-of-envelope latency modeling: kv cache bytes, flops vs bandwidth regimes, batch-size
  crossovers. Do every calculation yourself for a model of your choice; this is interview-question
  territory verbatim.

---

## Theme 6 — Hardware & performance literature

What the machines actually are, and how to reason quantitatively about them. Treat vendor docs as
primary sources — reading them cover-to-cover is a genuine competitive advantage.

- **Programming Massively Parallel Processors: A Hands-on Approach, 4th ed.** — Hwu, Kirk, El Hajj. Morgan Kaufmann, 2022. — **T1→T2** — Module 04.
  *The* CUDA textbook. Chapters 1–6 (execution model, memory hierarchy, tiling), 7–12 (patterns:
  convolution, reduction, scan, histogram, sparse), then the performance chapters. Module 04
  assigns it chapter-by-chapter with exercises; do them in real CUDA, not on paper.
- **CUDA C++ Programming Guide** + **CUDA C++ Best Practices Guide** — NVIDIA, continuously updated. ([docs.nvidia.com/cuda](https://docs.nvidia.com/cuda/)) — **T2** — Modules 04, 05.
  Primary source. Read the Programming Guide's chapters on the programming model, hardware
  implementation, and performance guidelines completely; use the Best Practices Guide as a
  checklist against your own kernels. Re-read the asynchronous-copy/TMA and asynchronous-barrier
  sections once you reach Hopper/Blackwell material.
- **PTX ISA reference & "Inline PTX Assembly in CUDA"** — NVIDIA docs. — **T3** — Module 05.
  You will read SASS/PTX in Nsight Compute whether you like it or not. Learn to skim the ISA doc
  for semantics of `ldmatrix`, `mma.sync`, `cp.async`, `wgmma`, `tcgen05` families.
- **NVIDIA architecture whitepapers: Volta (V100), Ampere (A100), Hopper (H100), Blackwell (B100/B200/GB200)** — NVIDIA, 2017–2024. — **T2** — Module 04.
  Read A100 and H100 closely (SM diagram, memory system, tensor-core generations, TMA, thread-block
  clusters, NVLink domains); Blackwell for the 2026 deployment reality (second-gen Transformer
  Engine, NVFP4/MXFP formats, tcgen05 tensor cores with tensor memory, NVL72 rack-scale domains).
  Volta whitepaper for historical grounding on independent thread scheduling.
- **Roofline: An Insightful Visual Performance Model for Multicore Architectures** — Williams, Waterman, Patterson, CACM 2009. — **T1** — Modules 00, 04.
  The operational-intensity model. Build roofline plots for every kernel you write in this
  curriculum; be able to draw an H100's roofline (bf16 tensor core peak vs ~3.35 TB/s HBM3) from
  memory and place attention prefill/decode, GEMM shapes, and elementwise ops on it.
- **Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking** — Jia, Maggioni, Staiger, Scarpazza (Citadel), 2018. [arXiv:1804.06826](https://arxiv.org/abs/1804.06826) — **T3** — Module 04.
  The template for learning what vendors don't document: latencies, cache geometries, instruction
  behavior, measured. Companion Turing report: [arXiv:1903.07486](https://arxiv.org/abs/1903.07486).
  Your Module 04 microbenchmark suite reproduces a subset of these measurements on your own GPU.
- **Benchmarking and Dissecting the Nvidia Hopper GPU Architecture** — Luo et al., 2024 (arXiv; find by exact title). — **T3** — Module 04.
  The Hopper-generation successor to the Citadel reports: wgmma behavior, TMA, distributed shared
  memory, clock/latency measurements. Read after doing your own microbenchmarks, to check answers.
- **Dissecting Tensor Cores via Microbenchmarks: Latency, Throughput and Numeric Behaviors** — Sun et al., 2022. [arXiv:2206.02874](https://arxiv.org/abs/2206.02874) — **T3** — Modules 04, 05.
  What mma instructions actually do cycle-by-cycle, including numeric behaviors (accumulation
  order, subnormals) that matter for FP8 training correctness debates.
- **In-Datacenter Performance Analysis of a Tensor Processing Unit** — Jouppi et al., ISCA 2017. [arXiv:1704.04760](https://arxiv.org/abs/1704.04760) — **T2** — Module 07.
  The original TPU paper: systolic arrays, deterministic execution, the latency-vs-throughput
  design argument, and a masterclass in hardware/workload co-design reasoning. Extract the roofline
  analysis and the "10x rule" economics.
- **TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning** — Jouppi et al., ISCA 2023. [arXiv:2304.01433](https://arxiv.org/abs/2304.01433) — **T2** — Module 07.
  OCS-reconfigurable 3D-torus topology, twisted tori, SparseCores. Extract why topology
  flexibility matters for LLM training partitioning; skim TPU v5/v6 (Trillium) and Ironwood
  announcements for the 2026 picture.
- **How To Scale Your Model** — Austin, Douglas, Frostig, Levskaya, Chen et al. (Google DeepMind), 2025. ([jax-ml.github.io/scaling-book/](https://jax-ml.github.io/scaling-book/)) — **T2** — Modules 07, 08.
  A free online book: rooflines → TPU/GPU architecture → collectives → partitioning transformer
  training and inference, with worked problems. The single best systems-thinking text in the field;
  do the exercises. Its TPU-first perspective is exactly the cross-platform depth an Anthropic
  candidate needs (the fleet spans NVIDIA GPUs, Google TPUs, and AWS Trainium).
- **AWS Trainium / Neuron SDK documentation, incl. NKI (Neuron Kernel Interface)** — AWS. ([awsdocs-neuron.readthedocs-hosted.com](https://awsdocs-neuron.readthedocs-hosted.com)) — **T2** — Module 07.
  Trainium2's architecture guide (NeuronCores, tensor/vector/scalar/GPSIMD engines, SBUF/PSUM
  scratchpads) plus the NKI kernel-programming docs. Write at least one nontrivial NKI kernel;
  scratchpad-managed architectures sharpen your understanding of what CUDA's caches were hiding.
- **XLA / Pallas / Mosaic documentation** — JAX & OpenXLA docs ([docs.jax.dev](https://docs.jax.dev)). — **T2** — Module 07.
  Pallas is the JAX kernel language targeting both TPU (Mosaic) and GPU (Triton/Mosaic-GPU).
  Work through the Pallas quickstart and TPU-specifics pages; port one of your Triton kernels.
- **MLIR: A Compiler Infrastructure for the End of Moore's Law** — Lattner et al., 2020. [arXiv:2002.11054](https://arxiv.org/abs/2002.11054) — **T3** — Module 07 (optional).
  Background for reading Triton/Mosaic/IREE internals; skim the dialect concept.
- **PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation** — Ansel et al., ASPLOS 2024. — **T2** — Module 07.
  The TorchDynamo/TorchInductor paper. Read to understand what torch.compile can and cannot fuse,
  and where custom kernels still win; pair with PyTorch dev-discuss posts on Inductor internals.
- **Making Deep Learning Go Brrrr From First Principles** — Horace He, 2022. ([horace.io/brrr_intro.html](https://horace.io/brrr_intro.html)) — **T1** — Modules 01, 04.
  Compute-bound vs memory-bound vs overhead-bound, with experiments. The most important 30-minute
  read on this list; you should be able to reconstruct its argument on a whiteboard.
- **How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog** — Simon Boehm, 2022. ([siboehm.com/articles/22/CUDA-MMM](https://siboehm.com/articles/22/CUDA-MMM)) — **T2** — Module 05.
  Ten kernels from naive to ~94% of cuBLAS SGEMM, each step profiled and explained. Module 05 has
  you do this blind first, then compare. Also read his ring-allreduce and LLM-training articles.
- **GPU Performance Background User's Guide / Matrix Multiplication Background** — NVIDIA Deep Learning Performance docs. — **T2** — Modules 04, 05.
  Short vendor notes on GEMM shape efficiency, tile/wave quantization, and arithmetic intensity —
  the quantization-effects material explains real-world GEMM cliffs better than anything else.
- **Nsight Compute & Nsight Systems documentation** — NVIDIA. — **T2** — Modules 04–09.
  Learn the sections report (SOL, memory workload analysis, scheduler stats, occupancy) and make
  ncu/nsys reflexive. The kernel-profiling guide doubles as a microarchitecture course.
- **Modal's GPU Glossary** — Modal Labs. ([modal.com/gpu-glossary](https://modal.com/gpu-glossary)) — **T1** — Module 04.
  Concise, accurate, hyperlinked definitions of every GPU term (SM, warp scheduler, TMA, occupancy...).
  Use as your first-stop reference while reading denser material.
- **What Every Programmer Should Know About Memory** — Ulrich Drepper, 2007. — **T2** — Module 00.
  CPU-side memory hierarchy fundamentals. Read Parts 1–6; the cache/bandwidth mental models
  transfer directly to reasoning about GPUs (and the differences are instructive).
- **Computer Architecture: A Quantitative Approach** (6th ed.) — Hennessy & Patterson. — **T2** — Module 00 (reference).
  Reference text; the appendices on memory hierarchy and the DSA chapter (which covers the TPU) are
  the relevant parts. Don't read cover-to-cover.

---

## Theme 7 — Books & long-form

- **The Ultra-Scale Playbook: Training LLMs on GPU Clusters** — Hugging Face (nanotron team), 2025. ([huggingface.co/spaces/nanotron/ultrascale-playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)) — **T2** — Modules 03, 08.
  Interactive book covering memory anatomy, all five parallelisms, overlap, and kernel-level
  concerns, backed by thousands of real benchmark runs. The de facto textbook for Module 08; work
  through it with [github.com/huggingface/picotron](https://github.com/huggingface/picotron)
  (minimal educational 4D parallelism) and nanotron open beside it.
- **Machine Learning Engineering Open Book** — Stas Bekman. ([github.com/stas00/ml-engineering](https://github.com/stas00/ml-engineering)) — **T1→T2** — Modules 03, 08, ALL.
  Field notes from someone who has debugged real large-scale training (BLOOM, etc.): hardware
  failures, NCCL debugging, throughput math, storage, orchestration. Not a narrative read — keep it
  open as an operations bible; the debug and network chapters are gold.
- **Dive into Deep Learning (d2l.ai)** — Zhang, Lipton, Li, Smola. ([d2l.ai](https://d2l.ai)) — **T1** — Modules 00, 02.
  Executable textbook. Use selectively for fundamentals you find shaky (backprop, optimization,
  attention basics) — the curriculum's from-scratch builds replace most of it, but it is the best
  gap-filler with runnable code.
- **Build a Large Language Model (From Scratch)** — Sebastian Raschka, Manning 2024. Code: [github.com/rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) — **T1** — Module 02.
  The cleanest book-form walkthrough of implementing GPT-2-class models. Use as a cross-check for
  your own Module 02 implementation, not as the primary path (you build yours first).
- **Deep Learning** — Goodfellow, Bengio, Courville, MIT Press 2016. ([deeplearningbook.org](https://www.deeplearningbook.org)) — **T2** — Module 00 (reference).
  Use Part I (math) and chapters 6–8 (deep nets, regularization, optimization) as reference when
  derivations in Module 00/02 need backup. Skip the dated Part III.
- **The Little Book of Deep Learning** — François Fleuret. (free PDF at fleuret.org) — **T1** — Module 00.
  ~160 dense pages; the fastest respectable refresher on DL fundamentals. Read in week 1.
- **AI Engineering** — Chip Huyen, O'Reilly 2025. — **T1** — Module 01 (skim).
  Application-layer framing of the LLM stack. Skim to understand what the *customers* of your
  kernels (product/inference API teams) care about: evals, latency SLOs, cost curves.
- **Understanding Deep Learning** — Simon Prince, MIT Press 2023. ([udlbook.github.io/udlbook/](https://udlbook.github.io/udlbook/)) — **T2** — Module 00 (optional).
  Modern DL textbook with excellent figures; the transformer and optimization chapters are a
  stronger theoretical complement than Goodfellow for this curriculum.

---

## Theme 8 — Courses & lecture series

- **Neural Networks: Zero to Hero** — Andrej Karpathy. ([karpathy.ai/zero-to-hero.html](https://karpathy.ai/zero-to-hero.html)) — **T1** — Modules 00, 02.
  micrograd → makemore → GPT → tokenizer, built live from scratch. The curriculum's Module 02
  method (build, then verify against a master) is modeled on this. Do every video with the repo
  closed first; also "Let's reproduce GPT-2 (124M)" for Module 03 and
  [github.com/karpathy/llm.c](https://github.com/karpathy/llm.c) (GPT-2 in pure C/CUDA — read the
  kernels) plus [github.com/karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) and its modern
  successor [github.com/karpathy/nanochat](https://github.com/karpathy/nanochat).
- **CS231n: Deep Learning for Computer Vision** — Stanford (Karpathy-heritage lecture notes at [cs231n.github.io](https://cs231n.github.io)). — **T1** — Module 00.
  The backprop/optimization notes and assignment 1–2 style exercises remain the best drill for
  manual gradient derivation. Use the notes; the vision content is optional.
- **CS336: Language Modeling from Scratch** — Stanford (Percy Liang, Tatsunori Hashimoto et al.). ([stanford-cs336.github.io](https://stanford-cs336.github.io)) — **T2** — Modules 02, 03, 06, 08.
  The single most curriculum-aligned university course in existence: five assignments covering
  from-scratch transformers+BPE, systems/Triton (FlashAttention2 in Triton), scaling laws, data,
  and alignment. 2025 lectures are on YouTube. Do assignments 1 and 2 in full; they are integrated
  into Modules 02/06 as graded milestones.
- **GPU MODE** — community lecture series (Mark Saroufim, Andreas Köpf et al.). ([github.com/gpu-mode/lectures](https://github.com/gpu-mode/lectures), YouTube channel "GPU MODE"). — **T2** — Modules 04–06.
  Weekly lectures by the people who build this stuff (Triton internals, CUTLASS, FlashAttention,
  quantization, NCCL, torch.compile...). The de facto grad seminar of kernel engineering, plus an
  active Discord where beginners get real code review. Specific lectures are assigned in Modules
  04–06; the reference implementations repo and KernelBot leaderboard are exercise venues.
- **PMPP-based university courses (UIUC ECE408/CS483)** and the **PMPP lecture series on GPU MODE** — **T2** — Module 04.
  If you want lectures to accompany the PMPP book, use these rather than random YouTube tutorials.
- **CMU 10-414/714: Deep Learning Systems** — Kolter, Chen. ([dlsyscourse.org](https://dlsyscourse.org)) — **T2** — Modules 02, 07.
  Build "needle": an autograd + NDArray library with CPU/CUDA backends. The public assignments are
  the best structured practice for Module 02's autograd build and Module 07's backend thinking.
- **CMU 11-868: Large Language Model Systems** — (Lei Li et al.; site: llmsystem.github.io). — **T2** — Modules 06, 08, 09.
  Graduate course spanning GPU kernels, distributed training, and serving with paper readings that
  overlap this list heavily. Use its assignment specs (miniTorch-based Triton work) as extra reps.
- **MIT 6.172 / 6.106: Performance Engineering of Software Systems** — Leiserson, Shun et al. (OpenCourseWare: 6.172 Fall 2018 lectures + projects). — **T2** — Module 00.
  CPU performance engineering: Bentley rules, cache-oblivious algorithms, Cilk, vectorization,
  the matmul-optimization opening lecture. Module 00 assigns lectures 1–10; the "performance is a
  currency" mindset is the whole game.
- **Programming Parallel Computers** — Aalto University (open course). ([ppc.cs.aalto.fi](https://ppc.cs.aalto.fi)) — **T2** — Modules 00, 04.
  Short, brutal, benchmark-graded exercises taking one problem through CPU SIMD/OpenMP and CUDA
  versions. The exercise style (beat the reference time or fail) matches this curriculum's ethos.
- **Berkeley CS267: Applications of Parallel Computers** — (Demmel et al.; materials public each spring). — **T2** — Module 08 (optional).
  Classical HPC: communication-avoiding algorithms, collectives cost models (α-β), strong/weak
  scaling. The α-β model lectures underpin Module 08's comm-cost derivations.
- **NVIDIA GTC talks** (free with registration) — especially the annual "CUDA: New Features and Beyond" (Stephen Jones) and CUTLASS/kernel deep dives. — **T2** — Modules 04–06.
  Vendor-canon updates on what the hardware wants; Stephen Jones' talks are the best conceptual
  explanations of GPU execution anywhere.
- **Tiny/educational repos worth treating as course material**: [github.com/karpathy/micrograd](https://github.com/karpathy/micrograd), [github.com/tinygrad/tinygrad](https://github.com/tinygrad/tinygrad) (read the scheduler/codegen), [github.com/pytorch-labs/gpt-fast](https://github.com/pytorch-labs/gpt-fast) (<1000-line native-PyTorch fast inference; read with Horace He's "Accelerating Generative AI" blog posts), and picotron/torchtitan/nanotron (cited above). — **T2** — Modules 02–09.

---

## Theme 9 — Blogs & people to follow

Follow the primary-source people, not aggregators. Read backlogs — most of these have 3–5 posts
that are effectively required reading, called out below.

- **Andrej Karpathy** — [karpathy.ai](https://karpathy.ai), GitHub, X/Twitter. — Modules 00–03.
  Required backlog: "A Recipe for Training Neural Networks" (2019), "The Unreasonable Effectiveness
  of RNNs" (2015, historical), Zero-to-Hero series, llm.c discussions/PRs (read how he benchmarks).
- **Tri Dao** — [tridao.me](https://tridao.me), and the Dao-AILab GitHub. — Modules 06, 09.
  Read every FlashAttention release note and the Mamba/FA3 blog posts; his paper-with-code pattern
  is the professional standard you're training toward.
- **Horace He** — [horace.io](https://horace.io). — Modules 04, 07, 09.
  Required: "Making Deep Learning Go Brrrr" (cited above), "Strangely, Matrix Multiplications Run
  Faster When Given 'Predictable' Data" (with the follow-ups), and the PyTorch-blog gpt-fast
  series. Now at Thinking Machines Lab.
- **Simon Boehm** — [siboehm.com](https://siboehm.com). — Modules 05, 08.
  Required: CUDA matmul worklog (cited above), "Data-Parallel Distributed Training of Deep
  Learning Models" and the ring-allreduce explainer. Also now doing this job at a frontier lab.
- **Aleksa Gordić** — YouTube "The AI Epiphany"; blog. — Modules 08, 09.
  His 2025 "Inside vLLM: Anatomy of a High-Throughput LLM Inference System" deep dive is the best
  guided tour of a production serving stack; the ELI5 Flash Attention post and paper-walkthrough
  videos (Megatron, ZeRO) are solid second passes after your own read.
- **kipply (Carol Chen)** — [kipp.ly](https://kipp.ly). — Modules 01, 09.
  "Transformer Inference Arithmetic" (cited above) and "LLM Parameter Counting". Short, numerate,
  perfect drill material.
- **EleutherAI blog** — [blog.eleuther.ai](https://blog.eleuther.ai). — Modules 03, 08.
  Required: "Transformer Math 101". Also rotary-embeddings explainer and the GPT-NeoX papers/repo.
- **Lilian Weng** — [lilianweng.github.io](https://lilianweng.github.io). — Modules 01, 09.
  Encyclopedic surveys with references: "The Transformer Family v2", "Large Transformer Model
  Inference Optimization". Use as structured maps into the literature, then read the primaries.
- **Zach Mueller / Nathan Lambert (Interconnects) / assorted training-diary writers** — for the
  culture of public, measured deep dives; Interconnects for post-training and open-model industry
  analysis. — Module 01, INT. (In the same spirit: Zach Nussbaum's embedding-training write-ups at
  Nomic.)
- **SemiAnalysis** — Dylan Patel et al. ([semianalysis.com](https://semianalysis.com)) — Modules 01, 04, INT.
  Industry/hardware-economics context: datacenter buildouts, GPU vs TPU vs Trainium TCO, networking.
  Read the free posts (e.g. the GB200/NVL72 and inference-economics analyses) to be able to talk
  about *why* labs make the hardware bets they do. Their ClusterMAX/GPU-cloud ratings explain the
  operational side of the fleet you'd work on.
- **Chip Huyen** — [huyenchip.com](https://huyenchip.com). — Modules 01, 09.
  Systems-design framing of ML products; the blog posts distilled into *AI Engineering*. Read her
  agents and inference-optimization posts for the application-side vocabulary.
- **PyTorch dev blogs & dev-discuss** — [pytorch.org/blog](https://pytorch.org/blog), dev-discuss.pytorch.org. — Modules 07, 09.
  The "Accelerating Generative AI" series (gpt-fast, segment-anything-fast), Inductor/torch.compile
  posts, FSDP2 and DTensor design docs. Reading design discussions teaches you how framework
  maintainers weigh tradeoffs.
- **Company engineering blogs worth the backlog**: Anthropic engineering posts, DeepSeek's GitHub
  release notes (effectively engineering blogs), Character.AI's inference posts (MQA/KV-cache
  economics), Mistral, Together AI (FlashAttention/kernels), Fireworks, Databricks/MosaicML
  (training efficiency), NVIDIA developer blog (kernel/CUTLASS/NCCL posts). — Modules 04–09.
- **Jay Alammar, "The Illustrated Transformer"** — ([jalammar.github.io](https://jalammar.github.io)) — Module 01.
  The classic visual explainer; read once in week 2, then never rely on illustrations again —
  derive instead.

---

## Theme 10 — Anthropic-specific canon

What a candidate should have read before interviewing. None of this is kernel engineering; all of
it is context for *why the company wants kernels*, and interviewers notice who has done this
reading. (Everything here is public.)

- **Core Views on AI Safety: When, Why, What, and How** — Anthropic, 2023. ([anthropic.com/news/core-views-on-ai-safety](https://www.anthropic.com/news/core-views-on-ai-safety)) — **T1** — INT.
  The company's founding thesis: safety at the frontier requires being at the frontier. Read
  closely — it is the honest answer to "why does a safety company need fast kernels?" (compute
  efficiency is safety-relevant capability).
- **Anthropic's Responsible Scaling Policy** — Anthropic, 2023, updated since. ([anthropic.com/news/anthropics-responsible-scaling-policy](https://www.anthropic.com/news/anthropics-responsible-scaling-policy)) — **T1** — INT.
  ASL levels, capability thresholds, and the commitment structure governing training/deployment
  decisions. Know the current version's shape; infra engineers live under these constraints
  (e.g. security and evaluation gates on training runs).
- **Constitutional AI: Harmlessness from AI Feedback** — Bai et al. (Anthropic), 2022. [arXiv:2212.08073](https://arxiv.org/abs/2212.08073) — **T2** — INT.
  The RLAIF method behind Claude: critique-and-revise SFT phase plus AI-preference RL phase. Know
  the two-phase pipeline and how it differs from vanilla RLHF; skim the constitution appendix. Pair
  with "Claude's Constitution" and the "Claude's Character" post on Anthropic's site.
- **Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback** — Bai et al. (Anthropic), 2022. [arXiv:2204.05862](https://arxiv.org/abs/2204.05862) — **T2** — INT (optional).
  The HH-RLHF paper; also documents the helpfulness/harmlessness tension empirically. Skim methods
  + read the discussion; the dataset it released underlies much open post-training work.
- **A General Language Assistant as a Laboratory for Alignment** — Askell et al. (Anthropic), 2021. [arXiv:2112.00861](https://arxiv.org/abs/2112.00861) — **T1** — INT (optional).
  The HHH framing (helpful, honest, harmless) and prompted "context distillation". Historical but
  short-skimmable; the origin of vocabulary you'll hear in interviews.
- **A Mathematical Framework for Transformer Circuits** — Elhage, Nanda, Olah et al. (Anthropic), 2021. ([transformer-circuits.pub/2021/framework/index.html](https://transformer-circuits.pub/2021/framework/index.html)) — **T3** — Modules 02, INT.
  Attention heads as low-rank OV/QK circuits; residual stream as communication bus. Genuinely
  useful for a kernel engineer: this decomposition sharpens your understanding of what the matmuls
  you optimize *are*. Work through the one- and two-layer attention-only model sections.
- **In-context Learning and Induction Heads** — Olsson et al. (Anthropic), 2022. ([transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)) — **T2** — Modules 02, INT.
  The induction-head phase change during training and its link to in-context learning. Extract the
  prefix-matching + copying circuit; reproduce the phase-change plot on your own small model in
  Module 03 if time allows.
- **Toy Models of Superposition** — Elhage et al. (Anthropic), 2022. ([transformer-circuits.pub/2022/toy_model/index.html](https://transformer-circuits.pub/2022/toy_model/index.html)) — **T2** — INT.
  Why models pack more features than dimensions, demonstrated in toy autoencoders. The conceptual
  foundation of the dictionary-learning program; also quietly relevant to why quantization hurts
  where it hurts.
- **Towards Monosemanticity: Decomposing Language Models With Dictionary Learning** — Bricken et al. (Anthropic), 2023. ([transformer-circuits.pub/2023/monosemantic-features](https://transformer-circuits.pub/2023/monosemantic-features)) — **T2** — INT (skim).
  Sparse autoencoders extract interpretable features from a one-layer model. Skim the method and
  browse the feature visualizations.
- **Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet** — Templeton et al. (Anthropic), 2024. ([transformer-circuits.pub/2024/scaling-monosemanticity/](https://transformer-circuits.pub/2024/scaling-monosemanticity/)) — **T2** — INT.
  SAEs at production-model scale (Golden Gate Claude); note the paper's own point that training
  SAEs is a serious *compute/systems* problem — interpretability at scale needs performance
  engineers too.
- **On the Biology of a Large Language Model** (and the companion attribution-graphs methods paper) — Lindsey et al. (Anthropic), 2025. ([transformer-circuits.pub/2025/attribution-graphs/biology.html](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)) — **T2** — INT.
  Circuit-tracing case studies in a production Claude model (multi-step reasoning, planning in
  poetry, refusals). The current face of the interpretability program; read the case studies that
  interest you rather than exhaustively.
- **Predictability and Surprise in Large Generative Models** — Ganguli et al. (Anthropic), 2022. [arXiv:2202.07785](https://arxiv.org/abs/2202.07785) — **T1** — INT (optional).
  Smooth scaling laws + abrupt capability emergence, and the policy consequences. A short read that
  connects Theme 2's scaling laws to the safety worldview.
- **Anthropic engineering & research blog, ongoing** — anthropic.com/news and anthropic.com/research; also the Anthropic economic index and model cards / system cards for recent Claude releases. — **T1** — INT.
  Before interviewing: read the latest Claude model/system card end to end (capabilities, evals,
  RSP determination) and any recent engineering posts. Knowing the current product surface
  (context lengths, caching, batch API) lets you connect kernel work to what actually ships.

---

## Keeping this list alive

The field moves fast; this list is a 2026 snapshot. Standing habits:

1. **Weekly:** skim new GPU MODE lectures, PyTorch dev-discuss, vLLM/SGLang/FlashInfer release notes.
2. **Per-conference:** scan MLSys, OSDI/SOSP (serving papers), ISCA/MICRO (hardware), NeurIPS/ICML
   (architecture/optimizer) accepted-paper lists for the handful that matter to this job.
3. **Per-hardware-generation:** read the vendor whitepaper + the first independent microbenchmark
   dissection + the first "how we hit X% of peak" kernel write-ups.
4. **Log every paper you read** in `journal/` with three bullets: claim, evidence, what you'd steal.
