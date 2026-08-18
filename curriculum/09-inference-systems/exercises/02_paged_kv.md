# Exercise 02 — Paged KV Cache: Block Manager + Triton Paged Decode Kernel (Days 4–5)

## Part A — `engine/block_manager.py`

API (all O(1) or amortized O(1)):
- `BlockManager(num_blocks, block_size)`
- `allocate(seq_id, n_tokens) -> list[int]` — physical block ids; raises `NoSpace` past the watermark.
- `append_slot(seq_id) -> SlotMapping` — slot index for the next token; allocates a new block on boundary.
- `fork(parent_id, child_id)` — share all blocks, bump refcounts (parallel sampling / beam).
- `promote_cow(seq_id, logical_block)` — copy-on-write when a shared, non-full block is appended to; returns (src, dst) for the copy kernel.
- `free(seq_id)`; `can_allocate(n_tokens) -> bool` with a configurable watermark.
- Prefix-cache hooks (used in Exercise 03): `block_hash(parent_hash, tokens)`, `lookup(hash)`, LRU eviction over refcount-0 blocks.

Property tests (hypothesis, ≥ 10k random op sequences): no physical block owned twice; refcount == number of owning sequences at all times; after freeing everything, free list has `num_blocks` entries; CoW never mutates a block visible to another sequence (check via shadow model).

## Part B — Triton paged decode attention `kernels/paged_decode.py`

Signature: `paged_decode_attn(q [B, Hq, D], kv_cache [num_blocks, 2, Hkv, block_size, D], block_tables [B, max_blocks], ctx_lens [B], scale, kv_splits) -> [B, Hq, D]`.

Requirements:
- Grid: (B·Hkv, kv_splits) + a combine step; online softmax with (m, ℓ) partials; GQA by mapping Hq/Hkv query groups into the kv-head program (load q group as a block — this is your tensor-core-friendly axis).
- int8/fp8 KV variant: per-block scale tensors, dequant in-register (added in day 11; leave the hook).
- Optional batch-invariant mode: `kv_splits` fixed regardless of B and ctx (day 15).

Correctness gate (pytest, must pass before any benchmark): vs `torch.nn.functional.scaled_dot_product_attention` on deliberately fragmented random block tables; fuzz B ∈ {1,3,16,64}, ctx ∈ {1, 17, 511, 4096, 8192}, Hq/Hkv ∈ {32/32, 32/8, 28/4}, dtypes fp16/bf16; tolerances per Module 05 ktest policy (compare against fp32 reference, bound by ULP-scaled epsilon).

## Benchmarks (tables committed to `analysis/day05/`)
1. Paged vs contiguous (your Module 06 decode kernel), same shapes: overhead ≤ **15%** at B=16/ctx=4k. Report `ncu`: L2 hit rate, DRAM bytes, achieved occupancy for both.
2. Split-KV sweep at B=1/ctx=16k: ≥ **5×** best-split vs kv_splits=1.
3. vs FlashInfer decode at B ∈ {1,8,64} × ctx ∈ {512, 4k, 16k}: record gap; one paragraph per cell > 25% explaining mechanism (their scheduler, their specialization, etc.).

## Acceptance
- [ ] All property tests and fuzz gates green.
- [ ] Overhead and split-KV targets hit.
- [ ] End-to-end: engine with kernel-consumed block tables beats the day 4 gather-based version by ≥ 2× decode throughput at B=32, and generation is exact-match with the contiguous engine.
