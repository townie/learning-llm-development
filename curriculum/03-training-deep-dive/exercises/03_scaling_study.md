# Exercise 03 — Fit your own scaling law

**Days:** 7–9. **Deliverable:** `experiments/scaling/` — configs, raw CSVs, fit notebook, 1-page summary.

## Design constraints (pre-register before launching anything)

- ≥ 5 model sizes, ~2M → ~64M **non-embedding** params (record both counts), coherent width/depth scaling.
- ≥ 4 token budgets per size via WSD: one long stable-phase run per size, cooldown branches at each budget (Hägele et al. methodology) — not four separate cosine runs.
- LR per size set by muP transfer from Exercise 02 (this is your defense against the untuned-LR trap).
- Fixed held-out FineWeb val shard; identical eval protocol everywhere.
- Total budget ≤ 30 A100-hours, logged.

## Part A — Published-data warmup

Reproduce the Chinchilla Approach-3 parametric fit `L(N,D) = E + A/N^α + B/D^β` (Huber loss δ=1e-3 in log space, multi-init L-BFGS) on the Epoch-replication extracted dataset (arXiv:2404.10102). **Accept:** you recover the replication's corrected parameters within their reported uncertainty and can state in two sentences how they differ from the original paper's and why.

## Part B — Your law

Fit the same form to your ladder. Derive and report the implied compute-optimal `N*(C)`, `D*(C)` exponents.

**Accept:**
- Leave-one-out: refit without the largest size predicts its loss within 2% relative.
- Prospective: pre-registered prediction for a ~128M model at one budget; train it; within 3% (a miss with an evidenced diagnosis — schedule mismatch? embedding accounting? LR off? — is acceptable and must name the trap).
- All three Kaplan/Chinchilla methodology traps explicitly addressed in the writeup.

## Part C — Data-constrained slice

Smallest size, matched total tokens: 1 epoch × 4B distinct vs 4 × 1B vs 16 × 250M. Plot final loss vs repetition factor against the qualitative Muennighoff prediction (4 epochs ≈ cheap, 16 ≈ badly degraded).
