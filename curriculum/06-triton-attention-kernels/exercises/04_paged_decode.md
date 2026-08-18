# Exercise 04 — Paged KV + Split-KV Decode Kernel

**Day:** 14. **Prior art (after your design sketch):** vLLM paged attention kernels; FlashInfer paper arXiv:2501.01005 and decode kernels; Tri Dao's Flash-Decoding post; PagedAttention paper arXiv:2309.06180 sections 3–4.

This is the bridge kernel to the inference module: decode-phase attention (one new token per sequence) over a paged KV cache, parallelized across the KV length.

## Inputs
- `q`: [num_seqs, H_q, d] (single decode token per sequence)
- paged `k_cache`, `v_cache`: [num_pages, page_size, H_kv, d]
- `block_table`: [num_seqs, max_pages_per_seq] (int32 page ids, ragged via `seq_lens`)
- `seq_lens`: [num_seqs]; GQA: H_q = G · H_kv.

## Kernel 1 — partial attention per split
- Grid: (num_seqs, H_kv or H_q — justify your choice, GQA favors iterating the G query heads per KV head to reuse KV loads), num_kv_splits.
- Each program walks its slice of the page range: `tl.load` page ids from the block table, then gather K/V tiles through the indirection; run the (m, l, o) recurrence; write partial (o_split fp32, L_split) to workspace.
- Handle the ragged tail page (seq_len % page_size) with masks; zero-length and 1-token sequences must work.

## Kernel 2 — combine
- Merge splits with the logsumexp rule you PROVED associative on day 7: `L = logsumexp(L_k)`, `o = sum_k exp(L_k − L) · o_k`. Write the derivation in the docstring.

## Experiments
- batch in {1, 8, 64, 256} × KV len in {1K, 4K, 16K}; H_q=32, H_kv=8, d=128, page_size in {16, 32}, bf16.
- Sweep num_kv_splits in {1, 2, 4, 8, 16, 32}; plot; derive the crossover from occupancy arithmetic (CTAs vs SM count) and check the plot agrees.
- Compare vLLM's kernel (and FlashInfer decode, if installed) on IDENTICAL block tables and length distributions.

## Acceptance
- Correct vs a padded dense fp32 reference on ragged batches (uniform mix of lengths 512–16K), <= 1e-2 rel bf16, including GQA.
- **>= 60% of vLLM's paged decode kernel** at batch 8, KV 16K, page 16.
- The split-count crossover explained with your own occupancy numbers in the write-up.
- Roofline note: computed arithmetic intensity of decode attention and the implied bandwidth-bound ceiling; your kernel's % of that ceiling reported alongside % of vLLM.
