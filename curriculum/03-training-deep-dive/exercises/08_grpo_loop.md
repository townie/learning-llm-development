# Exercise 08 — Minimal GRPO: RL post-training as a systems problem

**Day:** 16. **Deliverable:** `rl_scratch/` + `experiments/grpo/` + the one-page systems note.

## Spec

All components yours (reading TRL is allowed after it works; importing it is not):

- **Task:** verifiable — 3-digit addition ("Q: 417+286= A:") or digit-list sorting. Reward: exact match (+0.1 format bonus for parseable output).
- **Policy:** your GPT (`tiny`/`small` pretrained briefly on task-format text, or GPT-2 124M).
- **Rollout:** batched temperature sampling, G = 8 completions per prompt, per-token logprobs stored at sample time.
- **Advantage:** group-relative — (r − mean_group) / (std_group + ε), broadcast over the completion's tokens.
- **Loss:** PPO-style clipped ratio (ε=0.2) using stored vs current logprobs + KL penalty to a frozen reference copy.
- Curriculum (1-digit → 3-digit) permitted.

**Accept (learning):** held-out reward ≥ 0.9; reward curve + KL curve plotted; one deliberately broken ablation (no group normalization, i.e. raw reward as advantage) showing degraded/unstable learning.

## The systems half (the actual point)

Instrument wall-clock per phase: generation / reward scoring / logprob recompute / backward+step.

**Accept:**
- Phase-breakdown pie/bar at reference settings showing generation ≥ 70%.
- Scaling probe: max_new_tokens ∈ {16, 64, 256} vs G ∈ {4, 8, 16} at fixed total samples — show which knob moves the generation share and explain why (decode is sequential in length, parallel in batch).
- One-page note "RLHF infra is inference infra": shared-prefix KV reuse across a group, why labs disaggregate generation fleets for RL, and what this implies for the kernels you'll build in later modules.
- After reading TRL's GRPO trainer: three engineering choices it makes that your toy skipped, one line each.
