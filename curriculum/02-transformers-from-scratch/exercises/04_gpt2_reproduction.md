# Exercise 04 — GPT-2 124M: weight port + full reproduction (days 11–12, 19)

## Part A: Exact architecture + weight port (day 11)

Make your GPT exactly GPT-2 124M (12L/12H/768d, ctx 1024, vocab 50257, learned PE, GELU-tanh,
weight tying, c_proj std scaled by 1/sqrt(2L)) and load OpenAI's released weights from the HF checkpoint.

**Acceptance criteria**
1. max |logit diff| vs `GPT2LMHeadModel` < 1e-4 (fp32) on 10 random prompts.
2. Greedy generation identical token-for-token for 100 tokens.
3. Journal note on every porting trap you hit (Conv1D transpose at minimum).
4. Hand-derived param count within 1% of 124M, with the formula.

## Part B: The training run (day 12; results day 19)

Recipe (llm.c / build-nanogpt reference): FineWeb-Edu sample-10BT, 524,288 tokens/step,
max_lr 6e-4 with 715-step warmup, cosine to 6e-5, ~19,073 steps, AdamW(0.9, 0.95, wd 0.1 on matrices only),
grad clip 1.0, bf16 autocast, torch.compile, SDPA flash attention, vocab padded to 50304, DDP via torchrun.

**Pre-launch gate (mandatory)**
- Written predictions: final val loss, HellaSwag, wall-clock, cost, MFU — with reasoning.
- Init loss ~= ln(50257) ~= 10.82; kill and debug if not.
- Checkpoint + resume tested BEFORE the long run.

**Acceptance criteria**
1. HellaSwag >= 29% (OpenAI GPT-2 124M scores ~29.4%; llm.c's 10B-token run beats it).
   Single-GPU fallback: 2.5B tokens with a documented compute-matched target instead.
2. MFU computed by hand (6N * tok/s / peak FLOPs) and reported; three written hypotheses for the gap
   between your MFU and the llm.c reference throughput.
3. Day-19 postmortem README pushed public: config, curves, table (yours vs OpenAI 124M vs llm.c reference),
   cost accounting, prediction-vs-reality scoring, 20-miss HellaSwag error analysis.
4. Evaluated through YOUR Module-01 harness, not only the training script's eval.
