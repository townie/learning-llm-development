# Exercise 02 — Fused Cross-Entropy, Two Ways

**Day:** 4. **Prior art (read AFTER building):** Liger-Kernel `cross_entropy.py` + `fused_linear_cross_entropy.py`; Liger paper arXiv:2410.10989; CCE paper arXiv:2411.09009 (skim).

The problem: at N = batch·seq = 16384, V = 128256, logits are ~4 GB bf16 and a separately materialized fp32 gradient is ~8 GB more. Kill that gradient tensor; then kill the logits tensor too.

## Part A — Fused CE with in-place gradient (`cross_entropy.py`)

- Forward: per-row online logsumexp over vocab tiles (running max + running sumexp); `loss_i = logsumexp(x_i) − x_i[t_i]`.
- Backward fused into the same launch pattern: write `(softmax(x_i) − onehot(t_i)) · grad_scale` IN PLACE into the logits buffer. The full N×V gradient never exists as a separate tensor.
- Features: `ignore_index` (rows contribute zero loss and exactly-zero grads), label smoothing epsilon, optional z-loss (`+ lse_coeff · logsumexp^2` — derive its gradient term on paper).
- Document the autograd contract for the in-place trick (logits must not be retained elsewhere) and add a guard + a test for the failure mode.
- **Accept:** loss <= 1e-4 rel and grad <= 1e-3 rel vs fp32 `F.cross_entropy` (bf16 in, fp32 accum); label smoothing cross-checked at eps=0.1; gradcheck clean on fp64 small shapes; single-kernel-pair runtime >= 2x faster than unfused `F.cross_entropy` on materialized bf16 logits at (16384, 128256).

## Part B — Fused *linear* cross-entropy (`fused_linear_cross_entropy.py`)

Never materialize N×V at all. Chunk over rows (chunk size C):
1. `logits_c = X_c @ W^T` (torch.matmul — cuBLAS is fine here),
2. Part A kernel on the chunk → loss contributions + in-place `dlogits_c`,
3. immediately `dX_c = dlogits_c @ W` and `dW += dlogits_c^T @ X_c`,
4. discard the chunk buffer; reuse allocation across chunks.

Implement as an `autograd.Function`; sweep C in {512, 1024, 2048, 4096, 8192} and record the memory/throughput tradeoff curve.

- **Accept, at (N=16384, hidden=4096, V=128256, bf16):**
  - peak `torch.cuda.max_memory_allocated` delta >= 4x smaller than naive matmul + cross_entropy;
  - >= 70% of naive throughput (fwd+bwd wall clock);
  - within 10% of Liger FLCE on the same shape;
  - dX, dW <= 1e-2 rel vs an fp32 unfused reference; gradcheck on tiny fp64 shapes.

## Write-up (30 min)
One page: the memory arithmetic; why chunked GEMMs cost throughput (smaller M per GEMM, dW accumulation traffic); what CCE (arXiv:2411.09009) does beyond FLCE and at what cost.
