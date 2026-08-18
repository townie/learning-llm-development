# Exercise 05 — A data pipeline that never starves the GPU

**Day:** 12. **Deliverable:** `data/` pipeline code + `experiments/datapipe/` with profiler traces.

## Part A — Tokenizer throughput

Benchmark on 1 GB of raw FineWeb text: your Module-01 Python BPE, `tiktoken`, HF `tokenizers` — single-process and multi-process. Table: MB/s, tokens/s, tokens/s/core. Compute: cores needed to feed 2M tokens/s live, and conclude why pre-tokenization is standard.

## Part B — Offline shards + loader

- Tokenize FineWeb sample-10BT into uint16 mmap `.bin` shards + index; document the format in a README.
- Loader yielding random contiguous windows; seeded; multi-worker-safe (no duplicate windows across workers within an epoch).

## Part C — The shootout (profiler-proven)

Train `small` with (1) naive HF-datasets streaming + on-the-fly tokenization, (2) your mmap loader. Capture `torch.profiler` traces of both.

**Accept:**
- Before-trace shows measurable GPU idle attributable to data (point at the rows).
- After: ≥ 2M tokens/s sustained delivery, < 2% dataloader-attributable GPU idle.
- Knob log: effect of num_workers ∈ {0,2,4,8}, pin_memory, prefetch_factor — one line + number each.

## Part D — Mixing and dedup

- Two-corpus mixing by seeded sampling ratio; verify realized ratio over 10k batches within 0.5% of target; one paragraph on epoching/temperature subtleties when corpora differ 100× in size.
- MinHash near-dedup over 100k FineWeb docs: choose (num_perm, bands, rows) for a ~0.8 Jaccard threshold, plot the S-curve from your parameters, run it. Plant 500 near-duplicates (random 5–15% token edits). **Accept:** recall ≥ 0.9 at Jaccard ≥ 0.8, precision reported, results cross-checked against datatrove's MinHash on the same set.
