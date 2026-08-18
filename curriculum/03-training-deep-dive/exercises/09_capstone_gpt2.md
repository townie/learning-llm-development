# Exercise 09 — Capstone: GPT-2 124M to 3.28, the speedrun way

**Days:** 17–21. **Deliverable:** `capstone/` — trainer, configs, all run artifacts, `REPORT.md`.

## Contract (write this down on day 17 before spending a dollar)

- **Model:** GPT-2 124M-class (12 layers, d=768, 12 heads, ctx 1024, GPT-2 BPE), vanilla baseline (learned pos-emb, GELU, tied embeddings, wd 0.1, clip 1.0) per llm.c's reproduction config.
- **Data:** your Exercise-05 FineWeb shards; ~10B token budget for the baseline.
- **Target:** val loss ≤ 3.28 on the FineWeb validation split, fixed eval protocol (shard, batch count, precision) frozen in the contract.
- **References:** karpathy/llm.c discussion #481 (baseline anchor: ~45 min on 8×H100); KellerJordan/modded-nanogpt record table (optimization lineage).
- **Budget:** pre-registered $ cap and GPU-hour ledger; every launch logged with a predicted outcome first.

## Required results

1. **Baseline:** ≤ 3.28; loss curve within noise of the llm.c reference curve for the first 2k steps; single-GPU MFU ≥ 40% (H100, bf16, torch.compile) with the MFU numerator defended from first principles; memcalc prediction vs measured within 10%; profiler trace archived.
2. **Speedrun replication #1 — Muon (mandatory):** integrated per the speedrun (2-D hidden matrices only); LR re-swept at `small` scale first. Full-scale run to 3.28. **Accept:** ≥ 15% fewer steps to target at equal-or-better wall clock (report steps and wall clock separately). Small-scale ablation grid, 2 seeds: {AdamW, Muon, Muon-all-params, momentum-without-NS}.
3. **Speedrun replication #2 (choose one, implement per its record PR):** rotary+qk-norm+ReLU² bundle, untied+zero-init head, trapezoid/WSD schedule, or FlexAttention sliding window. Factored small-scale ablation (each component toggled, 2 seeds) before the full run.
4. **Combined run:** baseline + both replications. **Accept:** ≥ 25% steps-to-target or ≥ 20% wall-clock-to-target improvement over your own baseline; sub-additivity of gains quantified.
5. **`REPORT.md` (6–10 pages):** objective/protocol; setup; baseline vs llm.c; per-optimization mechanism + ablation tables + full-scale result + caveats; composition analysis; the day-18 speedrun lineage table (every record: change, delta, mechanism class, later fate); "with 10× budget I would..."; exact reproduction commands, env, seeds; spend ledger vs cap.

## Grading yourself honestly

A run that misses 3.28 does not count, ever ("3.31 is basically there" is how bad perf claims get made). An optimization that fails to replicate *does* count **if** the writeup bisects the cause with evidence. Claims without a logged run number are deleted from the report.
