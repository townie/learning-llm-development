# Exercise 07.1 — nanoGPT compile audit + composable custom op

**Days:** 1–3. **Deliverable dir:** `xplatform/pt2/`

## Part A — the audit

1. Baseline: measure eager tokens/sec on your nanoGPT (Module 03 config: ≥12 layers or your largest local config), 50 steps steady-state, fixed seed. Record GPU, dtype, batch, seq len.
2. Compile the training step. Run with `TORCH_TRACE=/tmp/trace_run` and produce the `tlparse` HTML report. Commit the report (or its summary) to the repo.
3. Produce `AUDIT.md` with a ledger: one row per graph break and per recompile — location (file:line), cause (the exact guard or break reason from the logs), fix applied or justification for keeping it.
4. Eliminate all graph breaks inside the model forward + loss; `torch.compile(model, fullgraph=True)` must succeed.
5. Dynamic shapes: run seq lens {128, 256, 512, 1024} in one process. Use `torch._dynamo.mark_dynamic` (or `dynamic=True` with analysis of what got specialized) so total recompiles ≤ 2. Document the 0/1-specialization behavior you observed.

## Part B — the custom op

1. Wrap your Module 05 CUDA RMSNorm (fwd + bwd) via `@torch.library.custom_op("yourlib::rmsnorm", mutates_args=())`.
2. Register: `register_fake` (meta/fake tensors, correct shape/dtype propagation for all supported shapes), autograd via `torch.library.register_autograd` + `setup_context`.
3. `torch.library.opcheck` passes **all** checks (test at ≥3 shapes, fp16/bf16/fp32, contiguous and non-contiguous input — or explicitly reject non-contiguous with a clear error).
4. Swap into nanoGPT; `tlparse` shows no new graph break; the op appears as a single node in `TORCH_LOGS=output_code` output.
5. Benchmark table: eager | compiled+Inductor-RMSNorm | compiled+custom-op, tokens/sec and peak memory. One paragraph explaining the winner.

## Acceptance criteria

- [ ] 0 graph breaks in the training-step region; ≤2 recompiles across the four seq lens, each explained by a named guard.
- [ ] `fullgraph=True` succeeds on forward+loss.
- [ ] opcheck fully green; no break introduced by the custom op.
- [ ] AUDIT.md ledger complete; benchmark table with hardware/config recorded.
