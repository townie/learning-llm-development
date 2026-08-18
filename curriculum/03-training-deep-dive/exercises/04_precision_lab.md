# Exercise 04 — Precision lab: mixed precision by hand + fp8 simulator

**Days:** 10–11. **Deliverable:** hand-rolled AMP in your trainer + `fp8sim/` + `experiments/precision/`.

## Part A — Mixed precision by hand (no autocast, no GradScaler)

1. **bf16 mode:** bf16 weights/activations for matmuls; fp32 master weights in the optimizer; explicit boundary casts; fp32 softmax/norms/loss.
2. **fp16 mode:** your own dynamic loss scaler — init 2¹⁶; inf/nan in grads ⇒ skip step, halve; 2000 clean steps ⇒ double. Log scale + skips.

**Accept:**
- fp16-no-scaling run documented to failure, with hooks identifying the first layer producing inf/nan.
- fp16+scaling, bf16, fp32 all within 0.5% final val loss on `small`; loss-scale trace plotted with halving events visible.
- bf16-without-master-weights stall demonstrated: report the fraction of parameters where `w + Δw == w` per step late in training, and the paper-math threshold (|Δw|/|w| < 2⁻⁹) it confirms.
- Step-time bench fp32 vs bf16 with a sentence attributing the speedup.

## Part B — fp8 simulator

Pure-PyTorch fake-quant, no Transformer Engine:

1. `quantize_e4m3(x, scale)`: correct E4M3 (no inf, max ±448, saturating), plus E5M2 variant.
2. Fake-quant GEMM with (a) per-tensor scaling, (b) per-block scaling: 1×128 activation tiles × 128×128 weight blocks (DeepSeek-V3 §3.3), fp32 accumulation.
3. Stochastic rounding mode for the quantizer.

**Accept:**
- Round-trip E4M3 relative error matches theory for normal-range inputs.
- Planted-outlier test (one element ×1000 in a 4096×4096 activation matrix): per-block GEMM Frobenius error at least 5× lower than per-tensor; both plotted vs the outlier magnitude.
- Training `small` with fake-fp8 on all linear GEMMs: per-block within 0.5% of bf16 final loss; per-tensor measurably worse or unstable at matched settings.
- SR microbenchmark: accumulate 10⁵ tiny deltas into a low-precision accumulator with RTN vs SR; show RTN's bias and SR's unbiased mean (plot running mean vs ground truth). Note in one paragraph where hardware SR exists (e.g. AWS Trainium) and why that matters for cross-platform training.

## Oral component

Explain DeepSeek-V3's fp8 recipe from memory: formats, tile/block granularity, why E4M3 everywhere, the every-128-MACs fp32 promotion, and what MXFP8 on Blackwell changes.
