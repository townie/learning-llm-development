# Exercise 04 — Speculative Decoding Suite (Days 8–9)

## Part A — The proof (paper, then typeset into `analysis/spec_proof.md`)
Write out, closed-book, and only then check against Leviathan (arXiv:2211.17192) appendix / Chen (arXiv:2302.01318) Theorem 1:
1. Acceptance rule and residual distribution norm(max(0, p−q)).
2. Full losslessness proof: show P[output = x] = p(x) by summing the accept and reject-resample paths.
3. E[tokens/round] = (1−α^{γ+1})/(1−α); speedup(γ, α, c) = (1−α^{γ+1})/((1−α)(γc+1)); the optimal-γ table for α ∈ {0.6, 0.8, 0.9}, c = 0.05.
4. One paragraph: why verification of γ tokens costs ≈ one decode step at low batch (bytes dominated by weights), and why the win decays with batch.

## Part B — Draft-model speculative decoding `spec/draft_spec.py` (standalone)
- Target Llama-3.1-8B + draft Llama-3.2-1B, both KV-cached; γ configurable; greedy and temperature sampling; vectorized accept/reject; KV rollback on both models (position rewind, no realloc).
- Tests: (a) T=0 → token-for-token identical to target-only decoding over 200 prompts × 100 tokens; (b) T=1 statistical check: per-position sampled-token distribution over 10k runs of a 1-step case matches target softmax (chi-square, p > 0.01) — this catches subtly-lossy implementations.
- Measurements: α and end-to-end speedup on HumanEval / ShareGPT-chat / WikiText, γ ∈ {2,4,6,8}; measured speedup within **20%** of formula-predicted using measured (α, c). Speedup-vs-batch plot for B ∈ {1,4,16}.

## Part C — Tree verification core `spec/tree_verify.py`
- Input: node list with parent pointers + candidate tokens; builds packed position ids and the ancestor-mask attention bias; one target forward; returns longest accepted root-path + bonus token per day 8 rules.
- Unit test: a chain tree of depth γ reproduces Part B's accept/reject decisions exactly (same RNG stream).

## Part D — In-engine n-gram drafting (nanovLLM)
- Prompt-lookup drafting (match trailing n-gram in prompt+output, propose continuation, γ ≤ 8); verification rides the chunked-prefill path; per-request adaptive off-switch when rolling acceptance < threshold.
- Measurement: contrast table — document-grounded summarization prompts vs freeform chat: report α, tokens/step, end-to-end tok/s delta. Expected: large win on grounded, ≈ neutral-to-negative on chat; explain both.

## Acceptance
- [ ] Proof reproduced closed-book (self-graded against the papers, errors logged).
- [ ] Greedy bit-exactness and the statistical losslessness test pass.
- [ ] Formula-vs-measured speedup within 20%; batch-decay plot committed.
- [ ] Chain-tree equivalence test green; contrast table committed with mechanism explanations.
