# Exercise 01 — The Triton Training-Kernel Suite

**Days:** 1–3, 5. **Repo location:** `triton-kernels/kernels/`, tests in `triton-kernels/tests/`.

Implement each kernel from an empty file BEFORE reading the corresponding Triton tutorial, Liger, or Unsloth source. After your version passes tests and is benchmarked, read the reference as a code review and record the diffs in `notes/`.

## Kernels and specs

### 1. Fused softmax (`softmax.py`)
- Row softmax over the last dim; fp16/bf16 in, fp32 accumulate; numerically stable (row max subtraction); optional temperature.
- Two paths: single-tile (`BLOCK_SIZE >= n_cols`) and tiled online-softmax fallback for `n_cols` up to 128K.
- Autotune over `BLOCK_SIZE × num_warps`; `key=["n_cols"]`.
- **Accept:** >= 90% of your measured bandwidth ceiling (traffic = 2·N·bytes) at 4096 rows × {1024, 4096, 16384} cols fp16; exact-shape tests at n_cols in {1, 31, 1000, 131072}; max rel err <= 1e-3 vs fp32 torch.softmax.

### 2. RMSNorm forward + backward (`rms_norm.py`)
- `y = x / sqrt(mean(x^2) + eps) * w`; fp32 accumulation of the sum of squares.
- Backward: derive on paper first (see README day 3). Two dw strategies: (a) `tl.atomic_add` into fp32 buffer; (b) partial-sums buffer + second reduction kernel (deterministic).
- Wrap in `torch.autograd.Function`; `gradcheck` in fp64 at small shapes.
- **Accept:** fwd >= 90% of ceiling, bwd >= 70% (compute the bwd traffic roofline yourself and cite it in the table); two-stage dw bitwise-identical across 5 runs; matches PyTorch reference <= 1e-2 rel in bf16 at (16384, 8192).

### 3. Seeded dropout (`dropout.py`)
- Philox-based `tl.rand(seed, offsets)`; no mask tensor stored; bwd recomputes the mask from (seed, offsets).
- **Accept:** fwd/bwd masks agree exactly; empirical keep-rate within 3 sigma at p in {0.1, 0.5}; bandwidth >= 90% of a plain copy at 10^8 elements.

### 4. Rotary embeddings (`rope.py`)
- Fused Q-and-K rotation in one kernel, in-place option; precomputed cos/sin cache input.
- BOTH conventions: interleaved pairs (GPT-NeoX) and rotate-half (Llama), selected by `tl.constexpr` flag.
- Backward = rotation by −θ (justify via orthogonality in the docstring).
- **Accept:** exact agreement (<= 1e-3 rel bf16) with HF transformers' Llama RoPE on random inputs at (B=8, H=32, S=4096, d=128); >= 85% of ceiling; both conventions tested against independent references.

### 5. Autotuned GEMM (`matmul.py`)
- bf16 in / fp32 accumulate / bf16 out; `GROUP_SIZE_M` L2 grouping; fused epilogue options (bias, GELU); handles non-multiple M/N/K via masking.
- ~12 curated autotune configs spanning (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_SIZE_M, num_warps, num_stages).
- **Accept:** >= 80% of cuBLAS at 4096^3; benchmarked additionally at (16384,4096,4096), (16,4096,4096) decode shape, (4096,4096,16384); `TRITON_PRINT_AUTOTUNING` winners recorded per shape; GROUP_SIZE_M=1 ablation with ncu L2 hit-rate before/after in the table.

## Standing test rules
- pytest, >= 3 shapes × 2 dtypes × 2 seeds per kernel, non-multiple sizes mandatory.
- References: fp32 or fp64 PyTorch; ULP histograms via the Module 05 ktest harness for softmax and RMSNorm.
- Every benchmark row: shape, dtype, num_warps, num_stages, config, Triton version, driver, clocks, git SHA.
