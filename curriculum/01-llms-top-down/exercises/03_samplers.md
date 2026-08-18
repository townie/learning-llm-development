# Exercise P3 — Sampler suite from scratch (Day 4)

NumPy only, operating on raw logit vectors `logits: np.ndarray[vocab]`. You will reuse this mental model when you later fuse sampling into inference kernels.

## Spec

```python
def apply_temperature(logits, T): ...            # T > 0; T -> 0 must recover argmax (handle numerically)
def apply_top_k(logits, k): ...                  # keep k highest, others -> -inf
def apply_top_p(logits, p): ...                  # nucleus: smallest prefix of sorted probs with cumsum >= p
def apply_min_p(logits, p): ...                  # keep tokens with prob >= p * max_prob (probs from CURRENT logits)
def apply_repetition_penalty(logits, seen_ids, penalty): ...  # CTRL-style: logit>0 -> /penalty, logit<0 -> *penalty
def sample(logits, rng): ...                     # categorical draw from softmax(logits)
def pipeline(logits, seen_ids, cfg, rng): ...    # penalty -> temperature -> top_k -> top_p -> min_p -> sample
```

Implementation notes:
- Truncation = set excluded logits to `-inf`, then softmax renormalizes for free. Never renormalize probability arrays by hand in more than one place.
- Top-p boundary: the token whose inclusion first makes the cumulative sum reach/exceed p IS included. Write the test before the code.
- Ties in top-k at the boundary: document your policy (keep all ties or stable-sort cut) and test it.
- Everything vectorized; no Python loops over vocab.

## Required tests (write first)

1. `T -> 0` (e.g. T=1e-6) equals argmax; `T=1, k=vocab, p=1.0, min_p=0` is a no-op (same distribution).
2. Top-p on probs `[0.5, 0.2, 0.15, 0.1, 0.05]` with p=0.8 keeps exactly {0.5, 0.2, 0.15}; with p=0.7 keeps {0.5, 0.2}; with p=0.71 keeps {0.5, 0.2, 0.15}.
3. Min-p with p=0.2 on the same distribution keeps tokens with prob >= 0.1 (threshold 0.2*0.5), i.e. the first four. On the flat distribution `[0.2]*5` it keeps all five. Assert the peaked-vs-flat adaptivity explicitly.
4. Statistical: for a fixed 10-token logit vector and each config, 100k draws; empirical frequencies within 1% absolute of the analytic truncated softmax. Seeded `np.random.default_rng`; exact reproducibility across runs.
5. Repetition penalty: verify sign-dependent behavior on positive and negative logits and that penalty=1.0 is a no-op.

## GPT-2 integration

Write `generate.py`: your own decode loop that calls HF GPT-2 forward for logits only (`model(input_ids).logits[:, -1, :]`), applies your pipeline, appends, repeats. Do not call `model.generate()`.

Grid: T ∈ {0.2, 0.7, 1.0, 1.5} × {greedy, top-k=50, top-p=0.9, min-p=0.1} on a fixed open-ended prompt, 150 tokens each, fixed seed. Save all 20 outputs in `samples.md` with one-line diagnoses (degenerate loop / incoherent / balanced). You must exhibit at least one clear greedy repetition loop (Holtzman Figure 1 style) and one high-T incoherence example.

## Acceptance criteria

- All unit + statistical tests pass.
- You can hand-compute, on paper, which tokens survive each method on a 5-token distribution and match your code.
- `samples.md` exists with the annotated grid.
- You can explain aloud: why top-p adapts to distribution shape and top-k doesn't; what min-p fixes about top-p at high temperature; why the order penalty→temperature→truncate matters.
