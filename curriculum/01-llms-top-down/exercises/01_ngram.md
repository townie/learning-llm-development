# Exercise P1 — Character n-gram language model (Day 1)

Pure Python + NumPy. No torch. Purpose: internalize "language model = distribution over next symbol" before you ever touch a transformer.

## Spec

Implement a module `ngram.py` with:

- `train(text: str, n: int, alpha: float) -> NGramModel` — count-based model over characters, contexts of length `n-1`, add-alpha smoothing over the character vocabulary observed in training. Store counts, not probabilities (you'll want counts for debugging).
- `NGramModel.logprob(context: str, ch: str) -> float` — log P(ch | last n-1 chars). If the context is unseen, back off to the (n-1)-gram model (implement simple stupid backoff with a fixed discount; document your choice).
- `NGramModel.bits_per_char(text: str) -> float` — average negative log2-likelihood over a held-out string.
- `NGramModel.sample(prompt: str, length: int, temperature: float, seed: int) -> str` — autoregressive sampling. Temperature applies to the categorical distribution the same way it will for LLM logits: `p_i ∝ p_i^(1/T)` (equivalently divide log-probs by T and renormalize).

## Data

Tiny Shakespeare (~1.1 MB). Split: first 90% train, last 10% validation. No shuffling — it's a text stream.

## Required measurements

1. Table of bits/char on validation for n = 1, 2, 3, 4 (fixed alpha; then vary alpha ∈ {1.0, 0.1, 0.01} for n=4 and report the effect).
2. Three 500-char samples at n=4 with T ∈ {0.5, 1.0, 1.5}. Annotate what changes.
3. One paragraph: why does n=6 or 7 stop helping on 1 MB of text? Estimate the number of distinct 6-char contexts vs corpus size.

## Acceptance criteria

- bits/char strictly decreases from n=1 to n=4 on validation.
- Removing smoothing (alpha=0) makes validation bits/char infinite for n=4, and you can point to the exact context that caused it.
- Sampling with a fixed seed is exactly reproducible.
- You can state from memory: perplexity = 2^(bits/char per char) at character level, and how per-character and per-token perplexity relate.

## Time box

3 hours. If you're gold-plating the backoff scheme at hour 2, stop — the point is the mental model, not Kneser-Ney.
