# Exercise 05 — Quantization: GPTQ From Scratch + Quantized GEMM Kernels (Days 10–12)

## Part A — GPTQ `quant/gptq.py` (Day 10)
Implemented from your own OBS derivation; the IST-DASLab repo stays closed until the diff step.
- Sequential per-layer calibration (128 × 2048-token WikiText-2 samples), H = ΣXXᵀ accumulated in fp32; dampening λ = 0.01·mean(diag H); layer i+1 calibrated on layer i's *quantized* outputs.
- Column loop via Cholesky of H⁻¹; group size 128, asymmetric int4 (scales fp16, zeros int4); `--act-order` flag (permute by diag(H) descending).
- Packed output format: int32-packed 4-bit weights + per-group scales/zeros, documented in `quant/FORMAT.md` (Part C consumes this).

Results table (Llama-3.2-1B and Llama-3.1-8B, WikiText-2 ppl, seqlen 2048): fp16 / RTN g128 / GPTQ g128 / GPTQ+act-order.
Gate: 8B GPTQ ppl within **8% relative** of fp16; strictly better than RTN. Then diff vs IST-DASLab/gptq + llm-compressor and list every technique delta in `analysis/gptq_diff.md`.

## Part B — Activation quant experiments (Day 11)
- Outlier reproduction: per-channel max-|X| plots at ≥ 3 layers; identify the worst projections.
- SmoothQuant (α = 0.5, calibrated maxes) + simulated per-channel-W/per-token-A int8: ppl table fp16 / naive W8A8 / SmoothQuant W8A8; SmoothQuant within ~1% of fp16, naive visibly worse.
- KV quant in-engine: K per-channel (static, calibrated), V per-token, int8 (+ fp8-E4M3 on sm89+); scales per block; dequant fused into the Exercise 02 kernel. Gates: ppl delta < 0.1; decode tok/s +≥ 20% at ctx 8k, B=16; a needle-in-haystack retrieval check at 8k does not regress.

## Part C — Kernels (Day 12)
1. **W8A8 int8 Triton GEMM** `kernels/w8a8_gemm.py`: int8 in, int32 `tl.dot` accumulate, epilogue applying per-row (token) × per-col (channel) scales, optional fused SiLU·mul; correctness vs fp32-dequant reference with rounding-derived tolerance. Benchmark M ∈ {1,16,128,2048} over the 8B model's (K,N) pairs vs cuBLAS bf16 and `torch._int_mm`. Gate: ≥ **1.4×** bf16 at M=2048.
2. **fp8 path** (H100/4090): Triton fp8 `tl.dot` and `torch._scaled_mm`, per-tensor scales; same sweep. If no fp8 hardware: **W4A16 kernel** consuming Part A's packed format, dequant in-register; gate ≥ **1.6×** bf16 at M=1 on the K/N of `gate_proj`/`down_proj`.
3. Wire the chosen path into nanovLLM (`--quant {int8,fp8,w4a16}`); end-to-end throughput at fixed TTFT SLO vs bf16 + 50-prompt side-by-side quality read.

Required figure: **quant win vs batch** — speedup over bf16 as a function of M for each scheme, annotated with the B* line from Exercise 01. This is the figure you will draw in interviews; get it right and memorize its shape.

## Acceptance
- [ ] All gates above; every ppl number in one committed table.
- [ ] You can hand-execute GPTQ on a 3×3 example and re-derive the OBS update from the Lagrangian, closed-book.
- [ ] The quant-vs-batch figure exists and you can explain every crossing on it mechanistically.
