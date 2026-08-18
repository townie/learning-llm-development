# Exercise 04 — Histogram Under Contention (Day 9)

256-bin histogram of N = 2³⁰ uint8 values (then generalize to 4096 bins / uint16 as a stretch).

## Ladder
1. `hist1_global` — one global `atomicAdd` per element.
2. `hist2_priv` — per-block privatized bins in smem, zero-init, `__syncthreads()`, atomic merge to global at end.
3. `hist3_coarse_vec` — hist2 + grid-stride coarsening + `uint4` loads (16 bytes/thread/iter).
4. (Stretch) `hist4_warp_priv` — per-warp sub-histograms (32×256 counters in smem — check the smem budget and occupancy cost; is it worth it on your GPU?).

## Input distributions (generate once, reuse)
- Uniform random bytes.
- Zipf(s=1.2) over 256 symbols.
- All-identical (worst case).
- Real text (bytes of enwik-style corpus) — the honest middle ground.

## Required analysis
- Throughput (GB/s of input consumed) × {4 variants} × {4 distributions} table + plot.
- Model first: for hist2 on all-identical input, 256 threads/block × same smem bin — predict the serialization factor from smem-atomic throughput; compare.
- `ncu`: locate shared-atomic and L2-atomic metrics; correlate with the skew plot.
- Half page in `notes/`: map to MoE token routing (histogram over experts + scan for offsets + scatter) — which variant corresponds to what production dispatch kernels do?

## Acceptance
- Exact integer counts vs CPU for all inputs/variants.
- `hist3_coarse_vec` on uniform input: **≥ 80% of memcpy read bandwidth**.
- All-identical input: hist3 within **10×** of its uniform-input throughput, while hist1 degrades ≥ 50× (demonstrate; if your L2 atomics are better than expected, report the real ratio with evidence).
- Oral: three-level privatization strategy (registers→smem→global) recited with when-each-applies.
