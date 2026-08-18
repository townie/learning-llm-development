# Exercise 05 — Transpose: Coalescing, Bank Conflicts, Swizzling (Day 10)

Out-of-place fp32 transpose at 4096×4096 (also 1024×1024 and a non-square 8192×2048).

## Ladder
1. `copy` — tiled copy kernel; its bandwidth is the ceiling all others are judged against.
2. `transpose_naive` — coalesced reads, strided writes. Also measure the flipped variant; explain the asymmetry you observe (write-allocate/L2 behavior).
3. `transpose_smem` — 32×32 tile via smem, both global sides coalesced; expect bank-conflict pain.
4. `transpose_smem_pad` — `__shared__ float tile[32][33]`.
5. `transpose_smem_swizzle` — no padding; `tile[y][x ^ y]` style XOR swizzle (32-lane granularity). Must match #4's performance.
6. (Stretch) 32×8 thread block, 4 rows/thread (Harris variant); `float4` variant with reworked conflict analysis.

## Required paper work (committed as `notes/banks.md`)
- Bank index table proving 32-way conflict for naive smem column reads.
- Proof padding fixes it (bank(row,col) = (row·33+col) mod 32 hits all banks for a column walk).
- Proof the XOR swizzle is a per-row permutation (involution, bijective) and conflict-free for both row and column access.

## Acceptance
- #4 and #5: **≥ 85% of the copy kernel's bandwidth** at 4096².
- `ncu` metric `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld`/`_st` = **0** for #4 and #5; nonzero recorded for #3 (keep the report as evidence).
- Correct on non-square and non-multiple-of-32 shapes (guard both loads and stores; test 4097×33).
- Whiteboard: padded tiled transpose from memory in ≤ 10 minutes.
