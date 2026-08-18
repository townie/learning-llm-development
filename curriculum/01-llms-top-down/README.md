# Module 01 — LLMs from the Top Down

**Duration:** 7 days × 12 hours
**Prerequisite modules:** Module 00 (environment setup, Python/C refresher, math prerequisites) — or equivalent
**Deliverables:** a from-scratch BPE tokenizer matching tiktoken, a from-scratch sampler suite, a mini eval harness validated against lm-evaluation-harness, a scaling-law/compute-economics calculator, and a written "State of the Field 2026" briefing

---

## 1. Why this module exists

You are training to become a GPU-kernel / performance engineer at a frontier lab. It is tempting to skip straight to CUDA. Resist that. A kernel engineer who does not understand *what* the workload is optimizes the wrong things. The single most expensive computations humanity runs today are LLM pretraining runs and LLM inference fleets, and every one of their performance characteristics — why attention is quadratic in prefill but bandwidth-bound in decode, why the KV cache is the thing that decides batch size and therefore throughput, why MoE models trade FLOPs for all-to-all communication, why tokenizer choice changes the effective cost of a context window — flows from decisions made at the level this module covers. When an interviewer at a frontier lab asks "why is decode memory-bound?" they expect you to answer from the model level down, not from the kernel level up.

This module also gives you the *economic* frame that explains why your target job exists. Frontier labs spend billions of dollars per year on compute across heterogeneous fleets — Anthropic's publicly-known fleet spans NVIDIA GPUs, Google TPUs, and AWS Trainium, which is precisely why they hire people who understand performance across platforms rather than CUDA-only specialists. A 5% improvement in Model FLOPs Utilization (MFU) on a large pretraining run, or a 10% improvement in decode throughput on the serving fleet, is worth tens of millions of dollars. You will do that arithmetic yourself this week, with real numbers, so that "compute efficiency is the lever" is something you have derived rather than a slogan you repeat.

Finally, this is the last time you will see the whole system at once for several months. The following modules descend: transformer internals, backprop from scratch, GPU architecture, kernels, distributed training, inference systems. Each of those is easy to get lost in. This module builds the map you will navigate by: the pretraining → SFT → RLHF/RLAIF pipeline, the scaling-laws story arc (Kaplan → Chinchilla → the overtraining/inference-optimal era), the 2023–2026 landscape shift (GPT-4-class dense models → RL-on-chain-of-thought reasoning models, long context, multimodality, sparse MoE frontier models, agents), and the eval ecosystem you'll use to know whether anything you build actually works.

## 2. Prerequisites

Before day 1 you must have:

- **Python fluency**: classes, generators, `collections.Counter`, regex, profiling with `cProfile`/`time.perf_counter`. You will write several hundred lines of algorithmic Python this week.
- **NumPy basics**: array indexing, `argsort`, `cumsum`, broadcasting.
- **Probability basics**: what a categorical distribution is, softmax, log-probabilities, cross-entropy, and the identity `perplexity = exp(mean NLL)`. If you cannot derive why cross-entropy in nats/token relates to compression in bits/byte, review before starting.
- **Working environment**: Linux machine, ≥16 GB RAM. **No GPU is required for this module** (GPT-2 124M and 0.5B-class models run fine on CPU; slow is acceptable this week). Install: `torch`, `transformers`, `tiktoken`, `datasets`, `matplotlib`, `regex` (the PyPI package, not stdlib `re` — you need `\p{L}` Unicode categories for GPT-style split patterns).
- **Data on disk**: download ahead of time — tiny Shakespeare (~1 MB, from the char-rnn repo), a ~10–100 MB slice of an English web/wiki corpus (e.g. WikiText-103 raw or a FineWeb sample via `datasets`), and the HumanEval dataset.
- **A paper-notes system**: you will read ~15 papers/reports this week. Keep one Markdown note per paper: claim, method, key figure, one criticism. This habit is non-negotiable for the rest of the curriculum.

## 3. Prior art & canonical resources

Watch/read exactly what is listed per day; this section is the full bibliography.

### Videos (Karpathy — the canonical top-down sequence)

- **Andrej Karpathy, "Intro to Large Language Models"** (Nov 2023, ~1 h, YouTube: https://www.youtube.com/watch?v=zjkBMFhNj_g). The best single-hour overview ever recorded: params-as-lossy-compression, base model vs assistant, scaling, tool use, security. Watch all of it.
- **Andrej Karpathy, "Deep Dive into LLMs like ChatGPT"** (Feb 2025, ~3.5 h, on his YouTube channel). The expanded successor: full pipeline from raw web data through tokenization, pretraining, SFT, RLHF, and reasoning-model RL (covers DeepSeek-R1-era developments). Watch all of it, split across days 1 and 6.
- **Andrej Karpathy, "State of GPT"** (Microsoft Build 2023 keynote, ~45 min). The clearest single diagram of the four-stage pipeline (pretraining → SFT → reward modeling → RLHF) with data/compute proportions for each stage. Watch all of it.
- **Andrej Karpathy, "Let's build the GPT Tokenizer"** (Feb 2024, ~2 h 15 min, on his YouTube channel). Builds minbpe live: byte-level BPE, regex splitting, special tokens, and a tour of tokenizer pathologies. This is your reference implementation walkthrough for days 2–3.

### Repositories

- **karpathy/minbpe** — https://github.com/karpathy/minbpe — clean reference BPE (BasicTokenizer, RegexTokenizer, GPT4Tokenizer). You implement first, then diff against this.
- **openai/tiktoken** — https://github.com/openai/tiktoken — production BPE encoder. You use it as ground truth: its published split-pattern strings and `cl100k_base` merge ranks are your compatibility target.
- **EleutherAI/lm-evaluation-harness** — https://github.com/EleutherAI/lm-evaluation-harness — the de-facto standard eval harness. You validate your own mini-harness against it on day 5.
- **openai/human-eval** — https://github.com/openai/human-eval — the HumanEval dataset + the reference pass@k implementation and sandboxed execution harness.
- **karpathy/nanoGPT** — https://github.com/karpathy/nanoGPT — you will live in this repo in the transformer module; this week you only use its Shakespeare data prep.
- **karpathy/nanochat** (2025) — his full-pipeline "train a ChatGPT clone for ~$100" repo; skim the README on day 1 to see every pipeline stage in one place.

### Papers — pipeline & alignment

- **Radford et al., "Language Models are Unsupervised Multitask Learners"** (GPT-2, OpenAI 2019; PDF on OpenAI's site, no arXiv). Read §2 (approach, byte-level BPE rationale) on day 2.
- **Brown et al., "Language Models are Few-Shot Learners"** (GPT-3) — arXiv:2005.14165. Read §1–2: in-context learning as an emergent interface. Skim the rest.
- **Ouyang et al., "Training language models to follow instructions with human feedback"** (InstructGPT) — arXiv:2203.02155. Read §1–3 and Figure 2; this is the SFT→RM→PPO recipe every chat model descends from.
- **Christiano et al., "Deep RL from Human Preferences"** — arXiv:1706.03741. Skim §1–2 for where RLHF came from.
- **Bai et al., "Constitutional AI: Harmlessness from AI Feedback"** (Anthropic) — arXiv:2212.08073. Read §1–3: the SL-CAI critique/revision loop and RLAIF. Day 7.
- **Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models"** — arXiv:2201.11903. Read the abstract + §1; context for the reasoning-model era.
- **DeepSeek-AI, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"** — arXiv:2501.12948. Read §1–2 (R1-Zero: pure RL on verifiable rewards producing emergent chain-of-thought). Day 6.

### Papers — tokenization

- **Sennrich, Haddow, Birch, "Neural Machine Translation of Rare Words with Subword Units"** — arXiv:1508.07909. The BPE-for-NLP paper. Read all of it (it's short); the algorithm in §3.1 is what you implement.
- **Rumbelow & Watkins, "SolidGoldMagikarp (plus, prompt generation)"** (LessWrong, Feb 2023). The glitch-token investigation: tokens present in the tokenizer's training data but absent from the model's. Read on day 3.

### Papers — sampling

- **Holtzman et al., "The Curious Case of Neural Text Degeneration"** — arXiv:1904.09751. Introduces nucleus (top-p) sampling; read all of it, especially Figures 1–2 (the tail-mass argument).
- **Fan, Lewis, Dauphin, "Hierarchical Neural Story Generation"** — arXiv:1805.04833. Introduced top-k sampling; skim §1 and the sampling discussion.
- **Nguyen et al., "Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs"** — arXiv:2407.01082. The min-p paper (ICLR 2025); read §1–4.

### Papers — evals

- **Hendrycks et al., "Measuring Massive Multitask Language Understanding"** (MMLU) — arXiv:2009.03300. Read all; note the answer-letter logprob evaluation protocol.
- **Chen et al., "Evaluating Large Language Models Trained on Code"** (Codex/HumanEval) — arXiv:2107.03374. Read §2 carefully — the numerically-stable unbiased pass@k estimator is a day-5 implementation target.
- **Cobbe et al., "Training Verifiers to Solve Math Word Problems"** (GSM8K) — arXiv:2110.14168. Skim §1–2.
- **Rein et al., "GPQA: A Graduate-Level Google-Proof Q&A Benchmark"** — arXiv:2311.12022. Skim; this is what replaced MMLU at the frontier when MMLU saturated.
- **Jimenez et al., "SWE-bench: Can Language Models Resolve Real-World GitHub Issues?"** — arXiv:2310.06770. Skim §1–2; the agentic-eval era.
- **Liang et al., "Holistic Evaluation of Language Models" (HELM)** — arXiv:2211.09110. Read §1 only, for the taxonomy of what benchmarks fail to measure.
- **Wei et al., "Emergent Abilities of Large Language Models"** — arXiv:2206.07682 — and **Schaeffer et al., "Are Emergent Abilities of Large Language Models a Mirage?"** — arXiv:2304.15004. Read both abstracts + key figures; this pair is a masterclass in metric-induced illusions.

### Papers — scaling laws & landscape

- **Kaplan et al., "Scaling Laws for Neural Language Models"** — arXiv:2001.08361. Read §1–4 and every figure caption.
- **Hoffmann et al., "Training Compute-Optimal Large Language Models"** (Chinchilla) — arXiv:2203.15556. Read §1–3 (all three estimation approaches) and Table 3.
- **Besiroglu et al., "Chinchilla Scaling: A Replication Attempt"** (Epoch AI) — arXiv:2404.10102. Short; read all — teaches you that even landmark fits have reproducibility issues.
- **Sardana & Frankle, "Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws"** — arXiv:2401.00448. Read §1–2: why serving amortization pushes labs to overtrain small models — the "inference-optimal" era.
- **"Chinchilla's Wild Implications"** — nostalgebraist, LessWrong/AI Alignment Forum, 2022. The essay that made data-boundedness common knowledge; read all.
- **OpenAI, "GPT-4 Technical Report"** — arXiv:2303.08774. Read §1–4: note what is *not* disclosed and the scaling-law-based loss prediction (Figure 1) — predicting final loss from 1/10,000th-scale runs.
- **Grattafiori et al., "The Llama 3 Herd of Models"** — arXiv:2407.21783. Read §1–3: 405B dense, 15T tokens (~7.6× "Chinchilla ratio"), and the infrastructure sections are a preview of your future job.
- **Jiang et al., "Mixtral of Experts"** — arXiv:2401.04088. Read §1–2: the model that made sparse MoE mainstream in open weights.
- **DeepSeek-AI, "DeepSeek-V3 Technical Report"** — arXiv:2412.19437. Read §1–2 and skim the infrastructure section: fine-grained MoE (671B total / 37B active), Multi-head Latent Attention compressing the KV cache, FP8 training — a preview of half this curriculum in one paper.
- **Gemini Team, "Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context"** — arXiv:2403.05530. Skim §1 + the needle-in-a-haystack results; the long-context milestone.
- **Vaswani et al., "Attention Is All You Need"** — arXiv:1706.03762. This week: figures only, 15 minutes, to anchor vocabulary. Deep treatment comes in the transformer module — do not spend time on it now.
- **Zhao et al., "A Survey of Large Language Models"** — arXiv:2303.18223. Reference material, not reading: use it to look up anything from the landscape you don't recognize.

### Papers — inference concepts (conceptual this week; deep dives in later modules)

- **Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention"** (vLLM) — arXiv:2309.06180. Read §1–3 conceptually: why KV-cache fragmentation dominated serving before paging.
- **Leviathan et al., "Fast Inference from Transformers via Speculative Decoding"** — arXiv:2211.17192. Read §1–2 for the concept; the rejection-sampling math comes later.
- **Zhong et al., "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving"** — arXiv:2401.09670 — and **Patel et al., "Splitwise: Efficient generative LLM inference using phase splitting"** — arXiv:2311.18677. Abstracts + intro figures only: prefill/decode disaggregation is how frontier fleets serve in 2026.

### Blogs, sites & essays

- **Rich Sutton, "The Bitter Lesson"** (2019) — http://www.incompleteideas.net/IncIdeas/BitterLesson.html — the ideological foundation of the scaling era. Read on day 6.
- **kipply, "Transformer Inference Arithmetic"** — https://kipp.ly/transformer-inference-arithmetic/ — the canonical back-of-envelope treatment of KV cache size, memory-bandwidth-bound decode, and latency floors. Day 4 core reading; you will redo all of its arithmetic yourself.
- **Lilian Weng, "Large Transformer Model Inference Optimization"** — on lilianweng.github.io — broad, careful survey of inference techniques. Day 4 skim.
- **Brendan Bycroft, "LLM Visualization"** — https://bbycroft.net/llm — interactive 3D walkthrough of nanoGPT internals. 30 minutes on day 1; revisit in the transformer module.
- **Epoch AI** — https://epoch.ai — data on training-compute trends, hardware trends, and data stocks. Use their dashboards on days 6–7 for real numbers.
- **SemiAnalysis (Dylan Patel et al.)** — https://semianalysis.com — the industry-standard public source on AI hardware economics, cluster buildouts, and inference cost modeling. Skim 1–2 recent articles on day 7.
- **Anthropic, "Core Views on AI Safety: When, Why, What, and How"** (anthropic.com, 2023) — why the lab exists; read on day 7.
- **Anthropic, "Responsible Scaling Policy"** (anthropic.com; original Sept 2023, updated since) — the ASL framework tying capability thresholds to security/deployment measures. Read the current version on day 7.
- **Transformer Circuits Thread** — https://transformer-circuits.pub — Anthropic's interpretability program. Day 7: read the intro/summary sections of **"Toy Models of Superposition"** (2022), **"Towards Monosemanticity"** (2023), **"Scaling Monosemanticity"** (2024), and skim **"On the Biology of a Large Language Model"** (2025). You are reading for research direction, not full technical depth.
- **Chatbot Arena / LMSYS** — https://lmarena.ai — Elo-style human-preference leaderboard; understand the methodology and its failure modes (style bias, distribution of prompts) on day 5.

## 4. Day-by-day lesson plan

Schedule convention: 0800–1400 work (theory then implementation), 1400–1500 lunch, 1500–1800 implementation/experiments, 1800–1900 drills, 1900–2000 review + written log. Every day ends with a log entry: what you built, what you measured, what you got wrong.

---

### Day 1 — Next-token prediction and the training pipeline

**0800–1100 — Theory.**
- Watch Karpathy, "Intro to Large Language Models" (1 h) at 1× speed, taking notes on paper. No pausing to browse.
- Watch Karpathy, "State of GPT" (45 min). Reproduce his four-stage pipeline table from memory: for each of {pretraining, SFT, reward modeling, RLHF}, write down the dataset type, dataset scale, algorithm, and rough compute share.
- Spend 30 min in Bycroft's LLM Visualization (https://bbycroft.net/llm) clicking through the nanoGPT walkthrough. You are collecting vocabulary (embedding, attention head, MLP, layernorm, logits), not understanding — that comes in the transformer module.
- Remaining time: read GPT-3 (arXiv:2005.14165) §1–2 and write a 5-sentence answer to: "Why did in-context learning change what a language model *is* as a product?"

**1100–1400 — Implementation: character n-gram language model from scratch.**
- In pure Python + NumPy (no torch), implement the n-gram LM (spec: `exercises/01_ngram.md`): train character-level n-gram models (n = 1, 2, 3, 4) on tiny Shakespeare's train split with add-alpha smoothing and backoff for unseen contexts.
- Implement: `train(text, n)`, `logprob(context, char)`, `sample(prompt, length, temperature)`, and `bits_per_char(val_text)`.
- Measure and tabulate bits/char on the validation split for n = 1..4. You should see monotone improvement from unigram to 4-gram and be able to explain why 6-grams start losing (context sparsity) if you try them.

**1500–1800 — Experiments: meet a real LM through its logits.**
- Load GPT-2 124M via `transformers` (CPU is fine). Write a script that, given a prompt, prints the top-20 next-token candidates with probabilities. Try prompts where you can predict the distribution ("The capital of France is") and ones where you can't. Save 10 annotated examples.
- Compute GPT-2's per-token log-probabilities over one paragraph of held-out text; compute perplexity; compare bits/byte against your 4-gram model on the same paragraph (careful: convert per-token to per-byte using the tokenization — write down exactly how you did the conversion).
- Read InstructGPT (arXiv:2203.02155) §1–3 + Figure 2. In your notes, state precisely what the reward model is trained on and why PPO needs a KL penalty against the SFT policy.

**1800–1900 — Drills.**
- On a blank page: draw the full modern pipeline (web data → filtering → pretraining → base model → SFT → RM → RLHF/RLAIF → deployed assistant; add the 2024+ branch: RL on verifiable rewards → reasoning models). Check against your notes; redraw until perfect.
- Say aloud, as if to an interviewer: (a) why minimizing cross-entropy is equivalent to maximizing compression; (b) why a base model is a "document completer" and what SFT changes; (c) the definition of perplexity and why "perplexity 20" means what it means.
- Start your flashcard deck (Anki or plain files). Today's cards: perplexity formula, cross-entropy vs bits, the four pipeline stages, InstructGPT's three-step recipe.

**1900–2000 — Review + log.** Write the day log. File tomorrow's questions.

---

### Day 2 — BPE from scratch, part 1: the core algorithm

**0800–1100 — Theory.**
- Read Sennrich et al. (arXiv:1508.07909) in full. Hand-execute the merge algorithm from §3.1 on paper for the corpus `{"low":5, "lower":2, "newest":6, "widest":3}` for 6 merges, writing out the pair counts at each step.
- Watch the first half (~70 min) of Karpathy's "Let's build the GPT Tokenizer" — up through the training loop. Do **not** open minbpe's source yet.
- Read GPT-2 paper §2: why byte-level (256-symbol base alphabet, no unknown tokens ever) beat both character-level and word-level, and why naive byte-BPE without splitting produces junk merges like `dog.`/`dog!`.

**1100–1400 — Implementation: `BasicTokenizer`, clean-room.**
- Implement from the paper + your notes only (spec: `exercises/02_bpe_tokenizer.md`): `train(text, vocab_size)`, `encode(text) -> list[int]`, `decode(ids) -> str`, operating on raw UTF-8 bytes with base vocabulary 0–255.
- Get correctness first: train vocab 512 on tiny Shakespeare; verify `decode(encode(s)) == s` for: the whole corpus, an emoji string, Korean text, and a string with a lone surrogate-adjacent edge case (use `errors="replace"` on decode and know why).

**1500–1800 — Implementation + measurement.**
- Property-test round-trips with 1,000 random UTF-8 strings (use `hypothesis` or hand-rolled random Unicode).
- Now open minbpe. Diff your merge sequence against `BasicTokenizer` from minbpe trained on the identical corpus with identical vocab size. Merge sequences must be **identical** (fix tie-breaking to match: minbpe takes the most frequent pair, ties broken by first-encountered via `max(counts, key=counts.get)` semantics — understand exactly what Python does there).
- Measure: compression ratio (bytes per token) on a held-out 1 MB of WikiText as a function of vocab size ∈ {512, 1k, 2k, 4k, 8k}. Plot it. Note the diminishing returns and connect to why production vocabs sit at 32k–256k.
- Profile your `train()` with `cProfile`. Identify the O(vocab_size × corpus) rescan bottleneck. Write down (don't implement yet) the incremental-pair-count + heap design that fixes it.

**1800–1900 — Drills.**
- On paper, from memory: pseudocode the BPE training loop and the encode loop (encode is the one people flub — repeatedly apply the *lowest-rank* applicable merge, not left-to-right greedy; be able to explain the difference and construct a string where they disagree).
- Flashcards: byte-level vs char-level tradeoffs; why vocab size is a model hyperparameter (embedding + unembedding matrix cost); what merge rank is.

**1900–2000 — Review + log.**

---

### Day 3 — BPE part 2: regex splitting, special tokens, tiktoken parity, pathologies

**0800–1100 — Theory.**
- Watch the second half of "Let's build the GPT Tokenizer" (regex splitting, special tokens, sentencepiece comparison, pathologies section).
- Read the GPT-2 and cl100k split patterns (published in tiktoken's `tiktoken_ext/openai_public.py`). Decompose the cl100k regex piece by piece — write one line of explanation per alternative branch: contractions, letter-runs with optional leading non-letter, 1–3 digit runs, punctuation blocks, newline handling, trailing whitespace lookahead. Why are digit runs capped at 3? What does that do to arithmetic?
- Read the SolidGoldMagikarp LessWrong post. Write a 3-sentence explanation of how a token can exist in vocab but be essentially untrained.

**1100–1400 — Implementation: `RegexTokenizer` + special tokens.**
- Extend your tokenizer: pre-split text with the GPT-4 (cl100k) pattern using the `regex` module; train merges within chunks only; never merge across chunk boundaries. Add `register_special_tokens({"<|endoftext|>": ...})` and an `encode(text, allowed_special=...)` path that never lets user text collide with special tokens (explain the injection risk aloud).
- Train an 8k vocab on ≥10 MB of WikiText. Requirement: training completes in **< 10 minutes single-core** — this forces you to implement the incremental pair-count design from yesterday instead of the naive rescan. Verify identical output to the naive version on a small corpus first.

**1500–1800 — Experiments: tiktoken parity + pathology lab.**
- **Parity test 1 (splitting):** your regex chunking must produce byte-identical chunk sequences to tiktoken's cl100k pattern on 1,000 diverse strings (code, prose, multilingual, whitespace-heavy Python).
- **Parity test 2 (full encode):** load the published `cl100k_base` merge ranks through the tiktoken library, drive **your** encode loop with those ranks, and match `tiktoken.get_encoding("cl100k_base").encode()` token-for-token on 100 random Wikipedia paragraphs. This is the module's flagship acceptance test.
- **Pathology lab** — produce a short written report with measurements:
  1. Tokens-per-100-bytes for English, German, Thai, and Python code under cl100k. Quantify the multilingual "tax" and state its consequence for context-window economics.
  2. How `" hello"`, `"hello"`, `"Hello"`, `" Hello"` tokenize — why leading-space variants matter for prompting and for eval harness bugs (foreshadowing day 5).
  3. Arithmetic: how `12345 + 67890` chunks into digit tokens; connect to why LLMs are bad at long addition.
  4. Python indentation: count tokens for the same function indented with 4 spaces vs tab; relate to why code models care about whitespace handling in the tokenizer.
  5. Spelling/reversal: explain, using your own tokenizer's output for `"strawberry"`, why counting r's is hard for LLMs.

**1800–1900 — Drills.**
- Re-derive from memory the full encode algorithm including special-token handling; explain aloud why BPE training is greedy and non-optimal, and what SentencePiece/Unigram-LM does differently (one paragraph — you don't implement it).
- Flashcards: cl100k regex branches; glitch tokens; tokens-per-byte numbers you measured.

**1900–2000 — Review + log.** Commit the tokenizer with its test suite.

---

### Day 4 — Sampling from scratch; context windows and the KV cache (conceptual)

**0800–1100 — Theory.**
- Read Holtzman et al. (arXiv:1904.09751) in full. Reproduce Figure 1's argument from memory: why beam search/greedy produces degenerate repetition on open-ended text, and why the unreliable tail (the summed mass of thousands of individually-tiny bad tokens) makes pure sampling incoherent.
- Skim Fan et al. (arXiv:1805.04833) §1 + sampling discussion (top-k's origin).
- Read min-p (arXiv:2407.01082) §1–4. Write the one-line definitions side by side: top-k (fixed count), top-p (smallest prefix with cumulative mass ≥ p), min-p (threshold = p_base × p_max, scales with confidence). Construct on paper a peaked distribution and a flat distribution and show which tokens each method keeps.

**1100–1400 — Implementation: sampler suite from scratch.**
- Spec: `exercises/03_samplers.md`. Implement in NumPy, operating on raw logit vectors: `temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty` (CTRL-style: divide positive logits / multiply negative logits of seen tokens), and composition in the standard order (penalties → temperature → truncation → renormalize → sample).
- Unit tests (write them first): T→0 recovers argmax; T=1, k=∞, p=1 is a no-op; top-p includes the token that crosses the threshold (the classic off-by-one); min-p on a peaked distribution keeps fewer tokens than on a flat one at the same setting; all outputs renormalize to 1; fixed seed ⇒ reproducible sequence.
- Statistical test: for a known 10-token distribution, 100k draws per sampler config; empirical frequencies within 1% absolute of analytic truncated-softmax probabilities.

**1500–1800 — Experiments + KV-cache arithmetic.**
- Wire your samplers to GPT-2 logits (hand-rolled decode loop calling the HF model for logits only — you own the sampling). Generate 20 continuations of the same prompt across a grid: T ∈ {0.2, 0.7, 1.0, 1.5} × {greedy, top-k 50, top-p 0.9, min-p 0.1}. Save and annotate: identify degenerate repetition, incoherence, and the settings that balance them. Reproduce Holtzman-style degeneration concretely with greedy decoding on an open-ended prompt.
- **KV-cache arithmetic on paper** (this is job-interview material — do it until it's reflexive):
  1. Derive: KV bytes/token = 2 (K and V) × n_layers × n_kv_heads × head_dim × bytes_per_element.
  2. Compute for Llama-3-70B (80 layers, 8 KV heads via GQA, head_dim 128) in fp16: ~320 KB/token; then a full 128k context ≈ 40 GB — larger than one H100-80GB's spare capacity after weights. Now recompute without GQA (64 KV heads) and see why GQA exists.
  3. Decode-step arithmetic intensity: each generated token reads all weights + all KV cache once for ~2 FLOPs/byte-ish intensity — far below the ~300 FLOPs/byte ridge point of an H100 — hence decode is **memory-bandwidth-bound** and batching is the whole game. Prefill, in contrast, is one big matmul-rich pass — compute-bound. You now know why disaggregated serving exists; skim the DistServe (arXiv:2401.09670) and Splitwise (arXiv:2311.18677) abstracts to confirm.
- Read kipply's "Transformer Inference Arithmetic" end to end, redoing every calculation with your own pencil. Skim Lilian Weng's inference-optimization post for the taxonomy.
- Empirical check: time HF `generate` with `use_cache=True` vs `use_cache=False` for 200 generated tokens on GPT-2; plot time-per-token vs position for both; explain the linear-vs-quadratic shapes you observe.
- Read Leviathan et al. (arXiv:2211.17192) §1–2 and PagedAttention (arXiv:2309.06180) §1–3 conceptually. One paragraph each in your notes: what problem, what trick, what it costs.

**1800–1900 — Drills.**
- Hand-execute all four samplers on the distribution [0.5, 0.2, 0.15, 0.1, 0.05] with T=1: which tokens survive top-k=3, top-p=0.8, min-p=0.2? Verify with your code.
- Recite the KV-bytes formula and the Llama-3-70B numbers from memory. Explain aloud: "why is decode memory-bound and prefill compute-bound?" in under 90 seconds.
- Flashcards: sampler definitions, KV formula, prefill/decode asymmetry, speculative decoding one-liner.

**1900–2000 — Review + log.**

---

### Day 5 — Evals: MMLU, HumanEval, pass@k, and why benchmarks lie

**0800–1100 — Theory.**
- Read MMLU (arXiv:2009.03300) in full. Note the exact protocol: 5-shot, compare logprobs of answer letters (and the variants: letter-only vs full-answer scoring — this changes scores by points).
- Read HumanEval (arXiv:2107.03374) §2 including the unbiased pass@k estimator: pass@k = E[1 − C(n−c, k)/C(n, k)]. Derive on paper why the naive estimator (fraction of problems solved in k tries) is biased, and why the combinatorial form must be computed in a numerically stable way (product form, not factorials).
- Skim GSM8K (arXiv:2110.14168) §1–2, GPQA (arXiv:2311.12022) abstract, SWE-bench (arXiv:2310.06770) §1–2, HELM (arXiv:2211.09110) §1.
- Read both abstracts + key figures of "Emergent Abilities" (arXiv:2206.07682) and "…a Mirage?" (arXiv:2304.15004). Write 5 sentences: how a nonlinear metric (exact match) manufactures apparent emergence from smooth loss improvements.

**1100–1400 — Implementation: mini eval harness, part 1 (MMLU).**
- Spec: `exercises/04_eval_harness.md`. Build `mmlu_eval.py`: loads MMLU via `datasets`, formats 5-shot prompts, scores by comparing model logprobs of ` A`/` B`/` C`/` D` continuations (mind the leading space — yesterday's pathology lab was the setup for this bug).
- Run on GPT-2 124M over 5 subjects: expect ~25–27% (chance). This null result is the point — you verify your harness doesn't hallucinate signal. Then run a small modern open model (e.g. Qwen2.5-0.5B-Instruct on CPU, or any ~0.5–1B model you can run) and see real signal emerge.

**1500–1800 — Implementation part 2 (pass@k + validation) and critique.**
- Implement the unbiased pass@k estimator, numerically stable. Validate: on synthetic (n, c) data, Monte-Carlo simulate the "draw k of n" process and match your estimator within 0.5% absolute.
- Set up openai/human-eval's execution harness (sandboxed; read their warning about executing untrusted model code and run inside a container or with their recommended guards). Run the full pipeline end-to-end on at least 20 HumanEval problems with whatever small code-capable model you can run; even if scores are near zero, the harness plumbing (generation → extraction → execution → pass@k) must work.
- **Validation gate:** run EleutherAI's lm-evaluation-harness on the same model + same 5 MMLU subjects. Your accuracy must match within ±2 points per subject. If it doesn't, diff prompts token-by-token until you find the discrepancy (it is almost always whitespace, few-shot formatting, or answer-scoring variant).
- Write the one-page critique: contamination (benchmark answers in pretraining data), saturation (MMLU at the frontier), prompt-format sensitivity, letter-position bias, Arena/Elo style bias, and Goodhart's law. Include one concrete example of each from your reading.

**1800–1900 — Drills.**
- Derive the unbiased pass@k estimator from scratch on paper, including the stable product form.
- Mock-interview aloud: "How would you know if a benchmark score is contaminated?" and "Why did the field move from MMLU to GPQA and SWE-bench?"
- Flashcards: pass@k formula, MMLU protocol details, three benchmark failure modes.

**1900–2000 — Review + log.** Commit the harness.

---

### Day 6 — The scaling-laws story arc and the 2020→2026 landscape

**0800–1100 — Theory: the arc in three acts.**
- Read Sutton's "The Bitter Lesson" (10 min).
- Read Kaplan et al. (arXiv:2001.08361) §1–4 + all figure captions. Extract: L(N), L(D), L(C) power laws; the claim that model size should grow much faster than data.
- Read Chinchilla (arXiv:2203.15556) §1–3 + Table 3. Extract: the corrected result — N and D scale equally with compute; ~20 tokens/param at the optimum; why Kaplan got it wrong (fixed-length LR schedules not tuned to token budget among other issues). Then read the Epoch replication (arXiv:2404.10102) in full.
- Read Sardana & Frankle (arXiv:2401.00448) §1–2 and "Chinchilla's Wild Implications" (nostalgebraist). Extract the third act: when you serve trillions of tokens, training-compute-optimal is not cost-optimal — hence Llama-3-8B trained on 15T tokens (~1,875 tokens/param) and the small-overtrained-model era.

**1100–1400 — Implementation: scaling & compute calculator.**
- Spec: `exercises/05_scaling_calcs.md`. Build `scaling_calc.py`:
  1. `flops(N, D)` using C ≈ 6ND — first **derive** the 6 (2 FLOPs/MAC forward ≈ 2N per token; backward ≈ 2× forward; total 6N per token) and write the derivation as the module docstring.
  2. `chinchilla_optimal(C)` returning (N_opt, D_opt) using equal-scaling exponents (a = b = 0.5) anchored at Chinchilla's own point (70B params, 1.4T tokens); check your function reproduces roughly that pair for Chinchilla's stated budget (~5.8e23 FLOPs).
  3. A table generator for C ∈ {1e21 … 1e26}: N_opt, D_opt, GPU-hours at a given per-GPU sustained FLOP/s and MFU, and dollar cost at a given $/GPU-hour.
  4. `tokens_per_param(model)` for real models: GPT-3 (175B/300B tok ≈ 1.7), Chinchilla (70B/1.4T = 20), Llama-3-8B (15T ≈ 1,875), Llama-3-405B (15T ≈ 37), and a note on which regime each sits in and why.
- Sanity-gate every output against published numbers where they exist (Llama 3 paper reports ~3.8e25 FLOPs for 405B — your 6ND estimate should land within ~2×; understand why it isn't exact).

**1500–1800 — Landscape reading sprint (2023–2026).**
Timeboxed, notes required, one summary paragraph each:
- GPT-4 report (arXiv:2303.08774) §1–4: capabilities era begins; note the predictable-scaling figure and the disclosure regime change.
- Llama 3 herd (arXiv:2407.21783) §1–3: open weights at 405B; infra sections skimmed for flavor.
- Mixtral (arXiv:2401.04088) §1–2 and DeepSeek-V3 (arXiv:2412.19437) §1–2 + infra skim: the MoE frontier — total vs active params, why sparsity buys FLOPs but costs memory and communication (your future networking modules live here), MLA's KV compression, FP8 training.
- DeepSeek-R1 (arXiv:2501.12948) §1–2 + the reasoning-model shift: RL on verifiable rewards, emergent chain-of-thought, test-time compute as a new scaling axis (and its inference-cost consequence: reasoning models multiply decode tokens — kernel engineers again).
- Gemini 1.5 (arXiv:2403.05530) §1 + needle results: million-token context.
- Tool use / agents: ReAct (arXiv:2210.03629) abstract + Toolformer (arXiv:2302.04761) abstract; connect to 2025–2026 agentic products and SWE-bench.
- **Deliverable:** a one-page timeline table 2020→2026: for each year, the emblematic model(s), the axis being scaled (params → data → context → modality → sparsity → test-time compute), and the systems/hardware consequence.

**1800–1900 — Drills.**
- Re-derive C ≈ 6ND from memory, including where each factor of 2 comes from.
- Explain aloud in 2 minutes: "Kaplan vs Chinchilla — what changed and why?" and "Why do labs deliberately overtrain small models in 2026?"
- Flashcards: the three-act arc, tokens/param for the four reference models, MoE total-vs-active, test-time compute scaling.

**1900–2000 — Review + log.**

---

### Day 7 — The economics of compute, the target employer, and the capstone briefing

**0800–1100 — Theory: Anthropic's published research direction.**
- Read Constitutional AI (arXiv:2212.08073) §1–3: the constitution, SL-CAI critique/revision, RLAIF replacing human harmlessness labels. Note how this plugs into the day-1 pipeline diagram (it replaces/augments the RM+RLHF stage).
- Read "Core Views on AI Safety" and the current Responsible Scaling Policy on anthropic.com. In your notes: what an ASL level is, what triggers evaluation, and what commitments attach to scaling decisions.
- Transformer Circuits (https://transformer-circuits.pub): read intro + summary of "Toy Models of Superposition" and "Scaling Monosemanticity"; skim "Towards Monosemanticity" and "On the Biology of a Large Language Model." You're mapping the research program (features, superposition, dictionary learning/SAEs, circuits), not mastering it — interpretability at scale is itself a large-scale GPU workload, which is the connection to your job.

**1100–1400 — Implementation: the compute-economics workbook.**
- Extend `scaling_calc.py` into `economics.py` (spec in `exercises/05_scaling_calcs.md`, part B):
  1. **Training cost:** for a 405B-dense model on 15T tokens: total FLOPs via 6ND; wall-clock on 16,384 H100s at 40% MFU (use ~989 TFLOP/s dense BF16 peak per H100); dollar cost at $2–4/GPU-hour. Then recompute at 45% MFU. **The delta is your job description — write the dollar figure down.**
  2. **Inference cost:** bandwidth-bound decode estimate: tokens/s/GPU ≈ HBM bandwidth ÷ bytes touched per token (weights/TP-shard + KV); model a 70B-class dense model in fp8 on 8×H100; derive cost per million output tokens at your GPU-hour price; compare against public API pricing and account for the gap (batching, margins, MFU).
  3. **Sensitivity table:** cost/Mtok as a function of {batch size, context length, GQA on/off, fp16 vs fp8 KV}. The point: kernel- and memory-level decisions show up directly as dollars.
  4. **Fleet framing:** one paragraph — Anthropic publicly runs across NVIDIA GPUs, Google TPUs, and AWS Trainium; explain in your own words why heterogeneous fleets make performance engineering harder (three ISAs/toolchains, different memory systems and interconnects, kernels must be re-tuned or re-written) and therefore more valuable. Skim one recent SemiAnalysis article and one Epoch AI dashboard to ground your prices and trends in 2026 reality.

**1500–1800 — Capstone: "State of the Field, August 2026" briefing.**
- Write, **first from memory, then fact-checked against your week's notes**, a 3–4 page briefing (`capstone/state_of_the_field_2026.md`) covering: (1) what an LLM is and the full training pipeline including reasoning-model RL; (2) tokenization and its economic consequences; (3) the inference problem: prefill/decode, KV cache, batching, disaggregation; (4) the scaling arc in three acts with numbers; (5) the 2023–2026 landscape table; (6) evals and their failure modes; (7) why compute efficiency is the decisive lever and where a kernel engineer's leverage lives, with your own dollar calculations cited. Every quantitative claim must carry a number you computed or a citation you actually read this week.

**1800–1900 — Oral exam drills.**
Answer aloud, timed at ≤2 minutes each, without notes:
1. Walk me through everything that happens between typing a prompt and seeing the first token, then the second token. (Tokenize → prefill → sample → decode with KV cache; name the compute-vs-bandwidth character of each phase.)
2. Why sqrt-of-nothing — you don't know transformer internals yet; instead: why is the KV cache per-token size what it is, and what are three ways 2024–2026 models shrank it? (GQA, MLA, fp8/quantized KV.)
3. Kaplan vs Chinchilla vs overtraining — the whole arc with numbers.
4. Why can a benchmark score go up while the model gets no better?
5. Why does a lab like Anthropic hire kernel engineers instead of just buying more GPUs? (Compute is supply-constrained and capex-dominated; efficiency compounds across training and serving; heterogeneous fleet.)
6. What is Constitutional AI in three sentences?

**1900–2000 — Module review.** Go through the self-assessment checklist below honestly. Anything unchecked gets a remediation slot before Module 02. Final log entry; commit everything.

---

## 5. Exercises & projects

Detailed specs live in `exercises/`. Summary with acceptance criteria:

### P1 — Character n-gram LM (day 1)
Pure Python/NumPy n-gram model with smoothing, sampling, and bits/char evaluation on tiny Shakespeare.
**Accept when:** bits/char strictly decreases from n=1 through n=4 on the val split; `sample()` at n=4 produces visibly Shakespeare-shaped gibberish; you can state your smoothing scheme and why unsmoothed 4-grams assign −∞ to val text.

### P2 — BPE tokenizer from scratch (days 2–3) — flagship
`BasicTokenizer` + `RegexTokenizer` with special tokens, clean-room first, then verified.
**Accept when all of:**
- `decode(encode(s)) == s` for 1,000 randomized UTF-8 strings including emoji, CJK, RTL text.
- Merge sequence identical to minbpe's `BasicTokenizer` on the same corpus at vocab 512.
- Chunking byte-identical to tiktoken's cl100k pattern on a 1,000-string adversarial set.
- Driving your encode loop with the real `cl100k_base` ranks matches `tiktoken.encode()` token-for-token on 100 random Wikipedia paragraphs.
- Training an 8k vocab on ≥10 MB completes in <10 min single-core (forces the incremental-count implementation).
- Pathology report written, with measured tokens-per-100-bytes for ≥4 languages/domains.

### P3 — Sampler suite (day 4)
Temperature, top-k, top-p, min-p, repetition penalty, composed correctly, from raw logits.
**Accept when:** all unit tests pass including the top-p boundary-token case; 100k-draw empirical frequencies within 1% absolute of analytic truncated distributions; hooked to GPT-2 you can produce and *diagnose* degenerate, incoherent, and balanced generations on demand; fixed seed reproduces sequences exactly.

### P4 — Mini eval harness (day 5)
MMLU logprob scoring + HumanEval pass@k with sandboxed execution.
**Accept when:** GPT-2 scores ~chance on MMLU (no phantom signal); your MMLU accuracy matches lm-evaluation-harness within ±2 points/subject on the same model and subjects; pass@k estimator matches Monte-Carlo within 0.5% absolute on synthetic data; HumanEval pipeline runs end-to-end in a sandbox on ≥20 problems.

### P5 — Scaling & economics calculator (days 6–7)
6ND calculator, Chinchilla-optimal allocator, training/inference cost models, sensitivity tables.
**Accept when:** the 6ND derivation is written in your own words in the docstring; `chinchilla_optimal(5.8e23)` returns ≈(70B, 1.4T) within 20%; Llama-3-405B FLOPs estimate within 2× of the paper's reported figure and you can explain the residual; the MFU-delta dollar figure and cost/Mtok sensitivity table exist and you can defend every line orally.

### P6 — Capstone briefing (day 7)
3–4 pages, written from memory then fact-checked, every quantitative claim backed by your own computation or a source you read this week.
**Accept when:** a skeptical senior engineer could read it and find no hand-waving; you can present it aloud in 10 minutes.

## 6. Self-assessment: you may move on when…

- [ ] You can draw the full modern training pipeline from memory — pretraining → SFT → RM → RLHF, the RLAIF/Constitutional-AI variant, and the RL-on-verifiable-rewards reasoning branch — and state roughly what data and compute each stage consumes.
- [ ] You can define perplexity, convert between nats/token, bits/token, and bits/byte for a given tokenizer, and explain the LM-as-compression view without notes.
- [ ] You can write BPE `train` and `encode` (rank-ordered merges, not greedy left-to-right) on a whiteboard, and explain byte-level vs char-level, regex pre-splitting, special-token safety, and glitch tokens.
- [ ] Your tokenizer passes the tiktoken cl100k parity test, and you can quote your measured tokens-per-byte numbers for two non-English languages.
- [ ] Given any logit vector on paper, you can hand-execute temperature, top-k, top-p, and min-p and state which survives, and explain when you'd choose each.
- [ ] You can derive KV-cache bytes/token from memory, compute it for a named 70B-class model at 128k context, and explain prefill-compute-bound vs decode-bandwidth-bound and why that leads to batching and disaggregated serving.
- [ ] You can state MMLU's exact protocol, derive the unbiased pass@k estimator, and name five distinct ways benchmark numbers mislead (contamination, saturation, format sensitivity, nonlinear-metric "emergence", preference-eval style bias).
- [ ] You can tell the three-act scaling story with numbers — Kaplan's conclusion, Chinchilla's correction (~20 tok/param and why Kaplan erred), and the inference-cost logic behind 2024–2026 overtraining — and derive C ≈ 6ND with each factor justified.
- [ ] You can give a 2-minute landscape briefing for 2023–2026: GPT-4-class → MoE frontier (total vs active params, MLA, FP8) → reasoning models / test-time compute → long context → agents, naming one emblematic model per trend.
- [ ] You can compute, on a whiteboard, the approximate dollar value of +5% MFU on a named training run and the cost/Mtok of decode for a named model, and use it to answer "why do frontier labs hire kernel engineers?"
- [ ] You can describe Anthropic's published research posture in your own words: Constitutional AI's mechanism, the interpretability program's goal (features → dictionary learning → circuits), what the RSP commits to, and why the fleet's NVIDIA + TPU + Trainium heterogeneity matters to a performance engineer.

## 7. Common pitfalls

1. **Skipping the videos because they look introductory.** Karpathy's talks encode the field's shared mental model — the exact diagrams interviewers draw. Watching at 2× while coding is not watching. Take notes; you're tested on reproduction from memory.
2. **Implementing BPE over Unicode code points instead of bytes.** You'll pass English tests and explode on emoji/CJK. Base alphabet is 256 byte values, period. Related: `decode` must handle invalid UTF-8 mid-sequence (`errors="replace"`) because token boundaries don't respect character boundaries.
3. **Greedy left-to-right encoding instead of rank-ordered merge application.** The two disagree on real strings; parity tests catch it, ad-hoc testing doesn't. This is *the* classic BPE implementation bug.
4. **The top-p boundary off-by-one.** The token whose cumulative mass first reaches/crosses p is *included*. Excluding it silently changes generation quality and matches no reference implementation.
5. **Leading-space blindness.** ` A` and `A` are different tokens; this single fact causes most DIY eval-harness discrepancies and many prompting bugs. If your MMLU numbers don't match the reference harness, look here first.
6. **Treating the KV cache as an implementation detail.** It is the central object of inference economics — it sets batch size, therefore throughput, therefore cost. If your mental model of generation doesn't include cache growth per token, day 4 isn't done.
7. **Comparing perplexities across different tokenizers.** Per-token perplexity is only comparable at fixed tokenization; convert to bits/byte for cross-model claims.
8. **Reciting "20 tokens per param" as a law of nature.** It's the *training-compute-optimal* point under Chinchilla's fit, assumptions and all (see the Epoch replication) — and modern deployment economics deliberately violate it. Saying "Chinchilla says Llama-3-8B is undertrained on 15T tokens" in an interview marks you as confused; it's the opposite regime.
9. **Benchmark worship.** Quoting MMLU deltas without asking about contamination, prompt format, or saturation. Your day-5 critique exists so you never do this.
10. **Letting the from-scratch philosophy metastasize.** This week you *use* GPT-2 via HuggingFace as a logit server — that's allowed; the from-scratch targets are the tokenizer, samplers, harness, and calculators. Building a transformer this week is scope creep; it has its own module.
11. **Reading papers passively.** If a paper produced no note with a claim you could defend and a number you could quote, it wasn't read. The capstone-from-memory exercise will expose this mercilessly.
12. **Skipping the dollar arithmetic because it feels like MBA material.** The economics is the answer to "why does this job exist," and interviewers at frontier labs genuinely probe whether you understand why efficiency work is valued. Do the multiplication.
