# Exercise 07 — LoRA and QLoRA from scratch

**Day:** 15. **Deliverable:** `peft_scratch/` + `experiments/lora/`.

## Part A — LoRA

Wrapper module over frozen `nn.Linear`: forward adds `(α/r) · B(Ax)`; A ~ Gaussian init, B zero-init; `merge()`/`unmerge()`; apply-to selectors (q,v only vs all-linear). Optimizer must receive only A, B (assert it).

**Tests:**
- Freshly wrapped model output bitwise-equal to base (ΔW = 0 at init).
- merge → unmerge → output matches unmerged path ≤ 1e-5.
- Base-weight grads are None/zero, verified.
- Trainable-param fraction < 1% at r=8 on GPT-2 124M.

**Experiment:** finetune GPT-2 124M on a small instruction set — full FT vs r ∈ {1, 4, 8, 64} (q,v) vs r=8 all-linear, LR swept per method. **Accept:** r=8 within 0.05 val loss of full FT; peak-memory table (measured) matches your Exercise-06 predictions within 10% for all three regimes; step-time table with one paragraph on why LoRA saves memory/optimizer time but few forward/backward FLOPs.

## Part B — QLoRA lite

- Derive the 16 NF4 levels yourself (quantiles of N(0,1)); compare to the QLoRA paper's constants.
- Blockwise NF4 quantize/dequantize (block 64, absmax scales) in pure PyTorch; double-quantize the scales (fp8/int8) and compute memory saved per param.
- Frozen base in NF4 (dequantize per forward), LoRA adapters in bf16.

**Accept:** NF4 quantization MSE < uniform-int4 MSE on real GPT-2 weight matrices (report per-layer); QLoRA-lite finetune converges within 0.1 val loss of bf16-base LoRA; total base-weight memory ≈ 0.5 byte/param overheads included, computed and measured.

## Oral component

"When is LoRA the wrong tool?" — cover large-shift finetuning, pretraining, and the many-adapters serving story (bridge to the inference module).
