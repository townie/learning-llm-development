# Exercise 07.3 — Cycle-accurate systolic-array matmul simulator

**Day:** 6. **Deliverable:** `xplatform/jaxland/systolic.py` + `SYSTOLIC.md`

## Task

1. Before coding: derive on paper, for your chosen dataflow (weight-stationary recommended), the exact cycle count for one tile-pass of C = A·B on a P×P PE array (pipeline fill + streaming + drain). Scan/photograph the derivation into `SYSTOLIC.md`.
2. Implement a P×P grid of PE objects with an explicit global clock. Each PE per cycle: consume input from left neighbor, apply stationary weight, pass input right, pass partial sum down (or accumulate locally — state your dataflow). Inputs fed with the correct skew ("staircase"); outputs collected at the correct cycles.
3. Correctness: exact match vs numpy on random int8 matrices, P ∈ {4, 8}, at least 20 random trials.
4. Cycle model: simulator's measured cycles == your closed-form formula on ≥5 (M, K, N, P) configs, including cases where M, K, N are not multiples of P (pad; count padded cycles honestly).
5. Multi-tile: K > P via accumulation across tile-passes into a persistent accumulator (this is PSUM semantics — say so in a comment); M, N > P via tile loops.
6. Utilization study: plot MAC-utilization (useful MACs / (P²·cycles)) vs matrix size for square sizes 4..512 on P=8 and P=128 (formula-only for 128 if simulation is slow). In ≤10 lines, connect the plot to "TPUs love big static tile-aligned shapes."

## Acceptance criteria

- [ ] Paper derivation committed; formula matches simulator on all 5+ configs.
- [ ] Exact numerical match with numpy in all trials.
- [ ] Multi-pass K-accumulation implemented and tested.
- [ ] Utilization plot + explanation committed.
- [ ] Bonus (optional): implement output-stationary as a second dataflow and compare operand-bandwidth requirements in a short table.
