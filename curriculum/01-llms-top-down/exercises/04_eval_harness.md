# Exercise P4 — Mini eval harness: MMLU + HumanEval pass@k (Day 5)

Purpose: never trust a benchmark number you couldn't have produced yourself, and learn how easily harness bugs manufacture or destroy signal.

## Part A — MMLU via logprob scoring

`mmlu_eval.py`:
- Load MMLU (`cais/mmlu` on the HF Hub via `datasets`). Subjects: `abstract_algebra`, `college_computer_science`, `high_school_physics`, `us_foreign_policy`, `professional_law` (a spread of easy/hard).
- 5-shot prompt built from the dev split, formatted exactly like the reference protocol: question, lettered choices `A. ... D.`, then `Answer:` and the gold letter for the shots, `Answer:` alone for the test item.
- Score by comparing the model's logprob of the continuations ` A`, ` B`, ` C`, ` D` (note the leading space; also implement the no-space variant behind a flag and measure the difference — expect it to matter).
- Report per-subject accuracy, aggregate accuracy, and a 95% binomial CI.

Models: GPT-2 124M (control — must score ~chance), then a ~0.5–1B modern instruct model runnable on your hardware (e.g. Qwen2.5-0.5B-Instruct).

### Part A acceptance
1. GPT-2 aggregate within [22%, 30%] (i.e., statistically chance for your sample sizes) — if it's 40%, your harness leaks the answer somehow; find it.
2. The modern small model scores clearly above chance on at least the easier subjects.
3. **Reference parity:** run EleutherAI lm-evaluation-harness (`mmlu` task, same model, same subjects) and match within ±2 points per subject. Any larger gap must be root-caused by diffing rendered prompts token-by-token, and the cause written up (whitespace, shot formatting, scoring variant are the usual suspects).

## Part B — pass@k and HumanEval

1. Implement the unbiased estimator from Chen et al. (arXiv:2107.03374) §2:
   `pass@k = E_problems[1 - C(n-c, k)/C(n, k)]`, computed in the numerically stable product form `1 - prod_{i=n-c+1}^{n} (1 - k/i)` — no factorials, no overflow at n=200.
   Validate against Monte-Carlo: for synthetic (n=200, c ∈ {0,1,5,50,199}, k ∈ {1,10,100}), simulate 100k random k-subsets; agreement within 0.5% absolute.
   Also demonstrate the bias of the naive estimator (mean of "any pass in first k samples" over ordered generations vs the unbiased form) on a case where they diverge.
2. Wire up openai/human-eval's execution harness. **Sandbox seriously**: run inside a container or firejail-equivalent; model-generated code executes arbitrary Python. Read their README warning and follow it.
3. End-to-end on ≥20 problems: generate n=10 samples/problem (temperature 0.8, your own sampler from P3), extract code, execute, compute pass@1 and pass@10. With a tiny model the scores may be ~0 — the acceptance target is the pipeline, not the score. If you can run a small code model (e.g. a 1B-class code model), report its real pass@1.

### Part B acceptance
- Estimator matches Monte-Carlo within 0.5%; stable at n=1000, c=999.
- Full pipeline (generate → extract → sandboxed execute → aggregate pass@k) runs unattended and produces a results JSON.

## Part C — the critique (1 page, written)

Cover with one concrete, cited-or-measured example each: contamination; saturation (MMLU at the frontier, hence GPQA); prompt-format and leading-space sensitivity (cite your own Part A flag experiment); answer-position bias; nonlinear-metric "emergence" (Schaeffer et al. arXiv:2304.15004); preference-leaderboard style bias (Chatbot Arena); Goodhart. Finish with two sentences on what evals a *performance* engineer cares about instead (loss-vs-step parity after a kernel change, bitwise/tolerance regression tests — foreshadowing later modules).
