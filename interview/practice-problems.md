# Practice Problems: Performance-Engineering Interview Bank

30 questions with worked answers, then four 4-hour mock screens with rubrics.

**How to use:** answer out loud, on paper, timed (5 minutes; 4 in your final week), *before*
reading the answer. The worked answers show the reasoning an interviewer wants to hear — always
structured as: classify the regime (compute/memory/overhead/latency-bound) → write the
arithmetic → state the number → sanity-check it → name what you'd verify with a profiler.
Numbers use the §3 hardware table from [`anthropic-interview-prep.md`](anthropic-interview-prep.md)
(H100 SXM: 989 TF/s bf16 dense, 1979 TF/s fp8 dense, 80 GB, 3.35 TB/s, NVLink 900 GB/s
bidirectional).

---

## Part A — Model arithmetic and accounting

### Q1. Count the parameters of Llama-3.1-8B from its config.

Config: 32 layers, d=4096, 32 Q heads / 8 KV heads × head_dim 128, d_ff=14336 (SwiGLU),
vocab 128,256, untied embeddings.

**Answer.** Per layer — attention: W_Q = 4096² = 16.78M; W_K = W_V = 4096×(8·128) = 4096×1024
= 4.19M each (GQA!); W_O = 16.78M → 41.9M. MLP: 3 × 4096 × 14336 = 176.2M. Norms negligible.
Per layer ≈ 218.1M → ×32 = 6.98B. Embedding + head: 2 × 128,256 × 4096 = 1.05B.
**Total ≈ 8.03B.** ✓ Notes to speak: GQA cuts K/V from 16.78M to 4.19M each; embeddings are
13% of this model but <3% of a 70B — embedding share shrinks with scale.

### Q2. KV cache: batch 32, 128k context, Llama-3.1-70B, fp8 KV. Does it fit on a TP8 H100 node?

**Answer.** KV/token = 2(K,V) × 80 layers × 8 KV heads × 128 dim × 1 B = 160 KiB.
Total = 32 × 131,072 tokens × 160 KiB = 4.19M tokens × 160 KiB = **640 GiB**.
TP8 shards KV heads (1 per GPU): 80 GiB of KV *per GPU* — plus 70.6/8 ≈ 8.8 GB of fp8 weights
plus activations. On 80 GB H100s: **no.** Options, in the order a production engineer tries
them: cut batch (throughput loss), KV to fp8 already done → int4/MLA-style compression, prefix
sharing if prompts overlap, offload cold KV to host and prefetch, H200/B200 (141/192 GB), or
context parallelism so each GPU holds a slice of the *sequence*. The interviewer wants the
sizing arithmetic first, the menu second.

### Q3. Derive per-token decode latency for a 70B fp8 model on H100, batch 1 — then TP8, then B200.

**Answer.** Batch-1 decode is weight-bandwidth-bound: each token streams all weights + this
sequence's KV. Bytes ≈ 70.6 GB (fp8) + KV (8k ctx, fp8: 8192 × 160 KiB ≈ 1.3 GB) ≈ 72 GB.
- 1× H100: 72 / 3350 GB/s ≈ **21.5 ms/token (~46 tok/s ceiling)** — and it barely fits in 80 GB.
- TP8: 9 GB/GPU → 2.7 ms HBM time. Add all-reduce latency: 2 per layer × 80 = 160 collectives
  of a tiny (d=8192) vector — latency-dominated, ~5–10 µs each on NVLink → +0.8–1.6 ms.
  ≈ **3.5–4.5 ms/token, 220–290 tok/s ceiling**; real systems reach 60–80% of this.
- B200 (192 GB, 8 TB/s): a single GPU now fits the whole model: 72/8000 ≈ **9 ms/token** —
  one Blackwell beats an H100 pair with zero communication. This is why per-GPU HBM bandwidth
  and capacity, not FLOPs, headline decode economics.
Sanity check: public 70B-class serving numbers at low batch are tens of tok/s/replica — matches.

### Q4. What happens when you double the batch size in decode?

**Answer.** Decompose per-step bytes: weights (shared across batch) + KV (per-sequence).
Compute grows linearly with B; weight traffic is constant.
1. **Small B (weight-dominated):** latency ≈ unchanged (still streaming the same 70 GB),
   throughput ≈ ×2. Nearly free — this is why continuous batching exists.
2. **Growing B:** GEMV becomes GEMM; arithmetic intensity of the weight-streaming part ≈ 2B
   FLOPs per weight-byte(fp8) → hits the H100 fp8 ridge (1979/3.35 ≈ 590 FLOP/B) around
   B ≈ 300 *for the dense layers alone*.
3. **In practice KV bites first:** KV bytes scale with B (each sequence reads its own cache),
   so at long contexts total bytes ≈ weights + B × ctx × KV/token, and beyond a crossover
   batch (weights ÷ per-seq-KV; for 70B at 8k fp8: 70.6 GB ÷ 1.3 GB ≈ B≈54) attention reads
   dominate → latency starts growing ~linearly with B, throughput saturates. Also HBM capacity
   caps B outright. So: throughput scales ~linearly then saturates; latency flat then linear;
   the knees are set by the weights-vs-KV ratio and the ridge point. Bonus points: attention
   during decode stays memory-bound at *any* batch (each sequence's KV is read once, no reuse
   across the batch) — which is why MQA/GQA/MLA, not tensor cores, are the decode-attention lever.

### Q5. Estimate TTFT for an 8192-token prompt, 70B fp8, TP8 H100 node.

**Answer.** Prefill is compute-bound. FLOPs ≈ 2N × tokens = 2 × 70.6e9 × 8192 ≈ 1.16 PFLOP.
Attention scores add 4·L·d·t FLOPs at position t (QKᵀ and A·V, 2 FLOPs/MAC each); summed
causally over the prompt ≈ 2·L·d·ctx² = 2 × 80 × 8192 × 8192² ≈ 8.8e13, ~8% here → total
≈ 1.25 PFLOP. Node fp8 peak = 8 × 1979 = 15.8 PF/s; assume 50% achieved: 7.9 PF/s →
**~160 ms**. Plus scheduling/queueing in a real server. Check: vendors
quote sub-second TTFT for 70B at 8k on one node — consistent. Moral to state: prefill wants
FLOPs (chunk it, overlap it), decode wants bytes; hence disaggregation (Q28).

### Q6. Training log: 70B dense, 1024 H100s, 340k tokens/s global, bf16. Healthy?

**Answer.** FLOPs/token = 6 × 70.6e9 = 4.24e11. Achieved = 3.4e5 × 4.24e11 = 1.44e17 FLOP/s.
Peak = 1024 × 989e12 = 1.013e18. **MFU ≈ 14.2% — unhealthy.** A dense 70B on H100s should hit
35–45%. Diagnosis order: (1) is this MFU or HFU / is activation recompute on (recompute lowers
MFU by up to ~25% relative — still wouldn't explain 14%); (2) overhead-bound? — check step-time
breakdown: dataloader waits, logging/checkpoint stalls; (3) communication-bound? — DP gradient
all-reduce not overlapped, or TP across nodes instead of within; (4) stragglers — one slow
GPU/node gates 1024 (check per-rank step times); (5) tiny per-GPU batch → GEMMs too small.
State the expected number *before* diagnosing; that's the skill being tested.

### Q7. How many H100-days to train a 13B model on 260B tokens at 42% MFU?

**Answer.** FLOPs = 6 × 13e9 × 260e9 = 2.03e22. Per GPU-day: 989e12 × 0.42 × 86,400 =
3.59e19. → 2.03e22 / 3.59e19 ≈ **565 H100-days** (≈ 2.2 days on 256 GPUs). At ~$2/GPU-hr:
~$27k. Follow-up they'll ask: Chinchilla-optimal tokens for 13B ≈ 20 × 13B = 260B — this
question *is* a Chinchilla run; modern practice heavily overtrains past this for inference
economics (Llama-3-class: 100–2000 tokens/param).

### Q8. Can you full-fine-tune a 7B model on a single 80 GB H100 with vanilla mixed-precision Adam?

**Answer.** States: 16 B/param (bf16 weights 2 + bf16 grads 2 + fp32 master 4 + Adam m,v 8)
× 7e9 = **112 GB. No.** Options with arithmetic: 8-bit Adam (m,v → 2 B: total 10 B/param =
70 GB — fits, barely, before activations); no master weights + stochastic rounding (risky);
activation checkpointing (helps activations, not states); LoRA (states only for adapters:
~0.5% of params → weights 14 GB bf16 + tiny states — fits easily); ZeRO/FSDP needs >1 GPU;
CPU-offloaded optimizer (fits, slow). Then activations: batch 8 × 4096 tokens, d=4096, 32
layers, checkpointed ≈ 2·d bytes/token/layer ≈ 32k tokens × 32 × 8 KB ≈ 8.4 GB. Fine.

---

## Part B — GPUs and kernels

### Q9. "My kernel is at 40% of peak DRAM bandwidth. Why, and how do I find out?"

**Answer.** First: *should* it be at peak? Only if it's genuinely memory-bound with enough
parallelism. The checklist, in Nsight Compute order:
1. **Uncoalesced access** — check sectors/request (want ~4 for fp32 unit-stride; 32 means
   fully strided). Fix: layout (SoA), vectorized `float4` loads, transpose via shared memory.
2. **Not enough memory-level parallelism** — bandwidth needs outstanding loads (Little's law:
   ~GB/s × latency worth of bytes in flight). Low achieved occupancy (register pressure, block
   size, shared-mem limits) or low ILP → latency-bound masquerading as bandwidth-bound. Check
   "achieved occupancy" and the warp-stall reasons (long scoreboard = memory latency).
3. **Grid too small / wave quantization** — 132-SM H100 running 64 blocks uses half the chip
   (Q10). Check "waves per SM".
4. **Read-modify-write or atomics** serializing traffic.
5. **You're counting wrong** — L2 hits inflate perceived work; compare L2→DRAM bytes vs your
   analytical byte count; maybe the kernel moves 2× the bytes you think (e.g., write-allocate
   traffic on streamed stores — use `st.global.wt`/non-temporal hints).
6. **Small kernel** — <100 µs kernels never reach steady-state bandwidth; check duration.
The interview win is naming the *measurement* for each hypothesis, not listing fixes blindly.

### Q10. The GPU has 132 SMs. How do you size your grid?

**Answer.** Rules: (1) grid ≥ several *waves* — a wave = SMs × blocks-per-SM (from the
occupancy calculation). With 2 blocks/SM resident, a wave = 264 blocks; launching 264 gives one
wave; launching 265–528 gives two, where the second may be nearly empty → **tail/quantization
effect**: 300 blocks = 264 + 36 → second wave runs at 36/264 = 14% utilization, and if all
blocks take equal time you get 300/528 = 57% average utilization. Prefer grids that are large
multiples of the wave size (≥10 waves) so the tail amortizes, or **persistent kernels** (grid =
exactly one wave; blocks loop over work via atomic counter) which also enable programmatic
work-stealing for skewed tiles. (2) For GEMM-like kernels the tile size fixes blocks =
⌈M/tm⌉·⌈N/tn⌉ — if that's < 1 wave, you're launch-limited: use split-K or smaller tiles to
create parallelism (Q16). (3) Never hardcode 132: query `multiProcessorCount` (H100 SXM 132,
A100 108, B200 148-class — varies by SKU).

### Q11. Roofline: place these two ops on an H100 bf16 roofline: (a) GEMM M=N=K=8192; (b) GEMV 8192×8192.

**Answer.** Ridge = 989e12 / 3.35e12 ≈ **295 FLOP/B**.
(a) GEMM: FLOPs = 2·8192³ = 1.1e15; bytes (bf16, ideal) = 2(MK+KN+MN) = 6·8192²·2 ≈ 0.8 GB →
intensity ≈ 1365 FLOP/B ≫ 295 → **compute-bound**; time ≥ 1.1e15/989e12 ≈ 1.11 ms; expect
~80–90% of that with a good kernel.
(b) GEMV: FLOPs = 2·8192² = 134 MF; bytes ≈ 8192²·2 = 134 MB → intensity ≈ 1 FLOP/B ≪ 295 →
**memory-bound**; time ≥ 134e6/3.35e12 ≈ 40 µs at 0.03% of peak FLOPs. Speak the general law:
square GEMMs intensity ≈ K/3 elements ≈ d/6 per byte in bf16; batch-1 decode is case (b) —
this pair *is* the prefill/decode dichotomy.

### Q12. Your kernel uses 128 registers/thread with 256-thread blocks on H100. What's the occupancy, and does it matter?

**Answer.** H100: 64K 32-bit registers/SM. Per block: 128 × 256 = 32K → 2 blocks/SM = 512
threads = 512/2048 = **25% occupancy**. Does it matter? Only if you can't hide latency:
required concurrency ≈ bandwidth × latency (Little's law); high-ILP kernels (GEMM mainloops
with big register tiles — this is exactly the CUTLASS profile) run near peak at 25% because
each thread has many independent in-flight operations. Memory-latency-bound kernels with
serial dependent loads need more warps. Check: Nsight warp-stall reasons; if "long scoreboard"
dominates and issue slots are idle, raise occupancy (fewer registers via `__launch_bounds__`,
smaller tiles) — but cutting registers to raise occupancy while adding spills (check
`local` memory traffic) is the classic own-goal.

### Q13. Why does a naive shared-memory transpose run slow, and what's the fix?

**Answer.** Shared memory has 32 banks, 4 B wide. `tile[ty][tx]` written row-wise then read
column-wise: the column read hits the same bank for all 32 lanes → **32-way bank conflict**,
serializing to 32 transactions. Fixes: pad (`tile[32][33]` — the +1 shifts each row's bank
mapping by one) or **swizzle** (index XOR: `tile[ty][tx ^ ty]` variants; what CUTLASS/CuTe
layouts do, no wasted smem, required when tensor-core `ldmatrix` fragments impose the access
pattern). Verify in Nsight: shared-memory "bank conflicts per request" → ~0. Same disease in
GEMM epilogues and attention P·V staging; padding costs smem capacity → fewer resident blocks,
another reason swizzling wins in production kernels.

### Q14. Derive online softmax, and explain how FlashAttention uses it.

**Answer.** Safe softmax needs max then sum — two passes. Online: keep running (m, ℓ, o) =
(max so far, exp-sum so far, output accumulator). On a new block with local max m̃, scores s:
new m' = max(m, m̃); correction α = e^{m−m'}; ℓ' = αℓ + Σe^{s−m'}; o' = αo + e^{s−m'}·V_block;
final output o/ℓ. Each past contribution is rescaled by α because every stored exponent was
relative to the old max — multiplying by e^{m−m'} rebases it. FlashAttention tiles Q against
K/V blocks in SRAM, maintains (m, ℓ, o) per query row, never materializes the N×N matrix:
HBM traffic drops from O(N²) to O(N²d²/M_sram) — for typical sizes ~10× less, and since
attention is memory-bound at these intensities, the speedup ≈ the traffic ratio. Backward
recomputes the tiles (FLOPs are cheap; bytes are expensive) storing only the per-row
logsumexp. If asked FA-2 vs FA-3: FA-2 = better work partitioning (parallelize over seq len,
fewer non-matmul ops); FA-3 = Hopper-specific — TMA, warp specialization
(producer/consumer), pingpong scheduling to overlap softmax with GEMMs, FP8 support.

### Q15. "My bf16 GEMM in PyTorch isn't hitting tensor-core rates." What do you check?

**Answer.** (1) Is it actually eligible: dtypes both bf16, on-GPU, and dims — tensor cores
want K and leading dims aligned (multiples of 8/16 elements); a stray K=1000 layer can fall
off the fast path. (2) Is it big enough: M or N in the tens (decode!) can't fill tensor
cores — check the achieved-TF math before blaming the library. (3) Nsight: is the kernel name
a `*_tn` cuBLAS tensor-op kernel or a fallback? "Tensor pipe active" %? (4) Transposes/
non-contiguous inputs forcing a copy or a slow layout. (5) TF32 vs FP32 confusion (for fp32:
`torch.set_float32_matmul_precision("high")`). (6) Wave quantization on the specific shape —
odd M,N producing a bad tile fit; benchmark M±small deltas, or let cuBLAS heuristics/autotune
pick (`torch.backends.cuda.matmul` flags, or Triton autotune). Cite the rule: report shapes
with the claim — "GEMM is at X%" is meaningless without (M,N,K).

### Q16. GEMM with M=N=128 but K=1M is slow. Why, and what's the fix?

**Answer.** Output tiles = (128/tm)·(128/tn) — with 128×128 tiles that's **one block** on a
132-SM GPU: 0.8% utilization; the K loop is long but serial within the block. Fix: **split-K**
— partition K into S chunks, S blocks compute partial C's, reduce (second kernel, atomics, or
stream-K which assigns work units of the K-loop to blocks to balance perfectly). Choose S ≈
enough blocks for ≥1–2 waves (here S ≈ 264–512). Cost: extra read/write of C partials
(S·M·N·4 B fp32 workspace) + reduction — negligible vs the win. This shape family is real:
LoRA (small r), gradient accumulations (dW = xᵀdy with small d_out), MoE per-expert GEMMs.

### Q17. A training step launches 2,000 kernels averaging 8 µs. Where does the time go?

**Answer.** Launch/dispatch overhead ~3–8 µs per kernel (CPU-side driver + Python framework
overhead often more) → the GPU is idle-gapped: 2000 × 8 µs = 16 ms of GPU work potentially
swamped by 2000 × (5–20 µs) of gaps = 10–40 ms → **overhead-bound** (Horace He's third
regime). Confirm: Nsight Systems timeline — gaps between kernels, CPU thread pegged. Fixes in
order of leverage: (1) `torch.compile` — fuses elementwise chains, shrinking kernel count 5–20×;
(2) **CUDA Graphs** — capture the whole step, replay with ~single-launch overhead (this is why
inference decode steps are graphed in vLLM/TensorRT-LLM); (3) bigger batch (amortize);
(4) fewer syncs — every `.item()`/`.cpu()` forces a stall; hunt them. Trap to name: CUDA
graphs require static shapes/addresses → padded batches or bucketed graphs in serving.

---

## Part C — Distributed training

### Q18. Cost of the gradient all-reduce for a 70B bf16 model over 8 GPUs on NVLink. Does it hide?

**Answer.** V = 141 GB of grads. Ring all-reduce moves 2·(p−1)/p·V per GPU = 2·(7/8)·141 ≈
247 GB through each GPU's links; at ~450 GB/s effective unidirectional NVLink ≈ **0.55 s**.
Backward time for comparison: FLOPs/step... at, say, 2M tokens global batch on 8 GPUs it
doesn't fit — realistic framing: per-GPU microbatch 16k tokens: backward ≈ 4N FLOPs × 16k =
4.5e18… (say the method, not fake precision): backward ≈ 4·70.6e9·16384/(989e12·0.45) ≈ 10.4 s
→ 0.55 s hides easily *if overlapped* (bucketed all-reduce during backward — DDP default).
The follow-up: across nodes at 8×400 Gb/s IB (400 GB/s/node), DP=64: same formula per ring
but slower links; this is why gradient all-reduce goes over IB while TP stays inside NVLink.

### Q19. TP vs PP vs FSDP: communication per layer, and when do you use which?

**Answer.** Per layer, per token, TP(degree t): 2 all-reduces fwd (attn out + MLP out), 2 bwd —
each 2·(t−1)/t·d·bytes per token; it's *in the critical path*, latency-sensitive → keep TP
inside the NVLink domain (≤8, or ≤72 on NVL72). PP: point-to-point activations only at stage
boundaries (d bytes/token per cut) — cheapest bytes, but bubbles: fraction ≈ (p−1)/(m+p−1)
(p stages, m microbatches) → needs large m (or interleaved/zero-bubble schedules). FSDP/ZeRO-3:
all-gather params fwd + all-gather bwd + reduce-scatter grads = 3·V/p-ish per step regardless
of tokens → amortizes with big batches, overlaps with compute, no code surgery. Standard
recipe to recite for a 70B on 1024 GPUs: TP=8 in-node, PP or FSDP across nodes, DP on top;
sequence/context parallel for long context; the decision inputs are memory-per-GPU, batch
size (bubble math), and interconnect topology.

### Q20. You have PP=8 and 16 microbatches. What's the bubble overhead, and how do you shrink it?

**Answer.** 1F1B/GPipe bubble fraction = (p−1)/(m+p−1) = 7/23 ≈ **30%** — bad. Shrink: more
microbatches (m=64 → 7/71 ≈ 10%) if global batch and memory allow; **interleaved stages**
(virtual pipeline, v chunks/GPU divides bubble by ~v, at more comm); zero-bubble schedules
(split backward into B-grad-input and W-grad-weight, schedule W into bubbles); or drop PP for
FSDP if memory permits. Mention: bubble also hides at the *end* only if the optimizer step
isn't a sync barrier straggling on one stage.

### Q21. Why does FP8 training need scaling factors, and what are the current recipes?

**Answer.** E4M3 max ≈ 448, ~2 decimal digits; E5M2 trades mantissa for range. Tensors'
dynamic ranges (especially grads and activation outliers) exceed this → per-tensor (or finer)
scales map the used range into representable range. Recipes: **delayed scaling** (scale from
amax history — fast, but a sudden amax jump overflows the step; needs amax-history plumbing)
vs **current/just-in-time scaling** (compute amax this step — an extra pass, safer);
**per-tensor** vs **block-scaled** (MX formats: shared scale per 32-element block —
Blackwell-native, handles outliers far better and is the 2025–26 direction, incl. MXFP4/NVFP4
for weights). What stays higher precision: master weights fp32, optimizer states, norms,
softmax/attention internals usually bf16; grads often bf16 or fp8-with-care (E5M2). Failure
signatures: slow divergence from underflowed grads; spikes from overflow on outlier
activations (fix: finer-grained scales or keep the offending layer in bf16 — first/last
layers are the usual suspects). Point at DeepSeek-V3's report (arXiv:2412.19437) as the public
existence proof of fp8 pretraining at scale with block-wise scaling.

### Q22. Debug: loss spikes at step 10k of a large pretraining run. Walk me through it.

**Answer.** Triage: transient (recovers) vs divergence. Correlate the step with everything
logged: (1) **Data** — most common: a pathological shard/document hits at that step; check
which files/batches step 10k consumed (deterministic dataloader = replayable; this is *the*
argument for determinism), inspect them, try skip-batch-and-continue from checkpoint: if the
spike moves with the data, it's data. (2) **Optimizer/schedule** — did warmup end / LR peak
near 10k? Adam ε and β₂ interactions at scale (β₂=0.95 is standard for spiky-grad regimes).
(3) **Numerics** — grad-norm trace *before* the spike (was it climbing?); bf16 vs fp8
paths; overflow in attention logits (fix: QK-layernorm; z-loss for logits; cap logit growth);
check for inf/nan by module hooks on a replay. (4) **Hardware** — rare, real: a flaky GPU
producing bad math on one rank (replay the same step on different nodes; ECC/Xid logs).
Mitigations to name: skip/reshuffle bad batch, grad-clip (is it already 1.0? what fraction of
steps clip?), lower LR, tighter fp8 scaling, checkpoint-rollback policy, and *automatic* spike
detection (grad-norm z-score) that pauses before the weights are poisoned.

### Q23. Your training run isn't bitwise reproducible run-to-run on identical hardware. Sources?

**Answer.** In likelihood order: (1) **atomics** — floating-point atomicAdd order varies
(scatter/index_add/embedding-bag backward, some attention backwards); `torch.use_deterministic_algorithms(True)`
flushes them out (errors or slow-paths). (2) **cuDNN/cuBLAS autotuning** picking different
algorithms per run (`cudnn.benchmark=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`). (3) Unseeded
or rank-divergent RNG (dropout seeds, data augmentation, Python `hash` randomization). (4)
**Dataloader nondeterminism** — worker scheduling changing sample order (fix: deterministic
sharding + seeds per worker+epoch). (5) Reduction-order differences: NCCL algorithm/protocol
selection varying with topology or env (pin `NCCL_ALGO`, same world size/placement); dynamic
loss-scale hysteresis. (6) `torch.compile`/JIT autotune caches. Order-of-operations
sensitivity is fp non-associativity every time — say that phrase. Also say *why we care*: replay
debugging (Q22) and A/B-ing kernels at parity; and the honest trade: full determinism can cost
5–15% and labs often settle for "deterministic modulo NCCL" with logged seeds.

### Q24. Throughput drops 30% two hours into a run and stays down. Go.

**Answer.** Per-rank step-time histogram first — is it *one* rank (straggler) or all?
**One/few ranks:** thermal throttle (check clocks/temps — `nvidia-smi dmon`, locked clocks?),
ECC row-remap or contained memory errors degrading a GPU (Xid logs), a flapping NIC lane
(IB counters), noisy neighbor on shared storage. Swap the node; cluster fleets do this daily.
**All ranks uniformly:** dataloader falling behind as it reaches a shard mix with longer
documents/heavier tokenization (check loader queue depth over time); checkpoint/log flush
serializing (did the first checkpoint at t≈2h coincide?); host page-cache pressure; sequence-
length curriculum kicking in (attention cost grows — is it *supposed* to?); a background
compaction/eval job. The meta-answer: this is why you log per-rank step time, loader wait
time, and comm time *separately* from step 0 — you diagnose from the split, not from vibes.

---

## Part D — Inference systems

### Q25. Design attention/serving for 1M-token context.

**Answer.** First the constraints, with numbers (70B-class GQA, fp8 KV, 160 KiB/token):
1M tokens ⇒ **160 GB of KV per sequence** — exceeds a GPU before batch 1; prefill FLOPs:
2N·1e6 ≈ 1.4e17 for the dense part *plus* attention 2·L·d·ctx² = 2·80·8192·(1e12) ≈ 1.3e18 —
attention dominates ~9×; on an 8×H100 fp8 node at 50%: ~3 minutes of prefill. So the
design must attack memory, attention FLOPs, and TTFT:
- **Sharding:** context parallelism — shard the *sequence*; Ring Attention (arXiv:2310.01889)
  passes KV blocks around the ring overlapping compute with transfer; online-softmax makes the
  blockwise math exact.
- **KV reduction:** GQA already; MLA-style latent compression (~5× further); KV quantization
  (fp8→int4 for older tokens); token-level eviction/sparsification (H2O/streaming-style) —
  flag honestly as *lossy* and requiring evals.
- **Sparse/hybrid attention** to cut the ctx² term: block-sparse, sliding-window+global hybrid
  layers, or trained sparse retrieval-style attention (NSA/MoBA-class work in 2025) —
  architecture co-design, not a pure serving trick.
- **Serving mechanics:** chunked prefill (interleave prefill chunks with decode to protect
  TPOT), prefix caching (1M-token contexts are usually shared corpora — cache hit = skip
  prefill entirely), hierarchical KV (HBM hot / host warm / NVMe cold with prefetch on
  access pattern), disaggregated prefill pools sized for the ctx² burst.
Close with evaluation: long-context quality (needle tests are necessary-not-sufficient),
TTFT/TPOT targets, and cost per 1M-token request — a design answer without an eval plan is
half an answer.

### Q26. Why did PagedAttention/continuous batching win? Quantify the problem they solved.

**Answer.** Pre-vLLM servers allocated max-length contiguous KV per request: batch of
requests with max 2048 but mean 300 generated tokens wastes ~85% of KV memory to internal
fragmentation + reservation; and static batching held completed sequences hostage until the
batch drained (head-of-line blocking), collapsing effective batch → decode runs
weight-bound at tiny batch (Q4). **Continuous batching:** admit/retire sequences every step —
keeps batch (and thus tok/s/GPU) at capacity. **PagedAttention** (vLLM, arXiv:2309.06180):
KV in fixed-size blocks (e.g., 16 tokens) with a page table per sequence — fragmentation ~0
(<4% reported vs 60–80% waste before), enables prefix sharing (copy-on-write pages) and cheap
preemption (page-out). Cost: gather-indirection in the attention kernel (~few % overhead) and
block-table plumbing. Since ~2024 this is table stakes; the 2025–26 frontier moved to prefix-
cache hit-rate engineering (SGLang's radix tree) and cross-node KV movement for disaggregation.

### Q27. Speculative decoding: expected speedup math, and when it loses.

**Answer.** Draft model proposes k tokens; target verifies all k+1 positions in *one* forward
pass (parallel like prefill — that's the trick: verification is compute-shaped, generation is
memory-shaped). With per-token acceptance rate α (draft matches target's sampling via the
rejection-sampling correction — distribution is *exactly* preserved, say so), expected accepted
tokens per cycle = (1−α^{k+1})/(1−α). E.g., α=0.8, k=4: (1−0.328)/0.2 ≈ 3.4 tokens per target
pass vs 1 → up to ~3.4× fewer target passes; net speedup after draft cost c (draft FLOPs/target
FLOPs ≈ 1–5%… but draft *latency* isn't free at small batch): roughly 3.4/(1+k·c_lat). Loses
when: (1) α low (hard/unfamiliar domains, high temperature); (2) batch already large — the
system is compute-bound, verification's extra FLOPs (k+1×) cost real throughput, spec-decode
is a *latency* tool for the memory-bound regime; (3) draft-target KV/memory overhead evicts
batch capacity. Variants to name: self-drafting (Medusa/EAGLE-class heads — EAGLE is the
2024–25 default), n-gram/prompt-lookup for grounded tasks (free drafts).

### Q28. Why disaggregate prefill and decode? What does the KV transfer cost?

**Answer.** The two phases want opposite hardware states: prefill = compute-bound bursts
(wants full tensor-core utilization, tolerates batching delay), decode = memory-bound steady
state (wants max batch residency, latency-sensitive per step). Colocated, a long prefill
stalls every decoding user's TPOT (or chunked prefill taxes both). Disaggregation: prefill
pool → ship KV → decode pool; each pool sized/parallelized for its regime (even different TP
degrees or different hardware — prefill on compute-heavy, decode on bandwidth/capacity-heavy
SKUs). Transfer cost: 8k-token 70B fp8 KV = 8192 × 160 KiB ≈ 1.3 GB; over 400 Gb/s (50 GB/s)
RDMA ≈ 26 ms — comparable to one decode step, and it overlaps layer-by-layer with prefill
(stream KV as each layer finishes), so effective added TTFT ≈ small. Public systems to cite:
DistServe/Mooncake-class architectures (Mooncake: KV-centric disaggregation behind Kimi,
2024) and NVIDIA Dynamo-class routers in 2025. When *not* to: small models (KV transfer ≈
recompute cost), low traffic (pool bin-packing waste), short prompts.

### Q29. DeepSeek-V3 is 671B total / 37B active. What does MoE change for serving economics?

**Answer.** Per-token compute ≈ dense-37B (decode FLOPs cheap), but *memory* ≈ 671B — fp8
weights ≈ 671 GB: you can't serve it small; you need ~8×H200-class or multi-node just to hold
weights, and at batch 1 you'd stream 671 GB… except you don't: each token touches only its
routed experts (37B ≈ 37 GB/token of weight reads) — but *different tokens hit different
experts*, so at large batch nearly all experts are touched every step: weight traffic
amortizes worse than dense until batch ≫ experts-per-layer. Consequences: (1) MoE serving
*wants very large batches* + **expert parallelism** — experts sharded across GPUs, tokens
routed via **all-to-all** (two per MoE layer, fwd) — latency-critical, topology-sensitive;
(2) load balancing is a throughput problem (hot experts = stragglers; aux-loss-free balancing,
expert replication of hot experts, capacity factors/token dropping trade quality); (3) wide-EP
deployments (DeepSeek's own inference: prefill EP≈32, decode EP≈144-class, public in their
2025 inference writeups) with comm kernels like DeepEP; (4) KV is *small* relative to weights
here (MLA: ~70 KiB/token) — the bottleneck moved from KV to expert weights and all-to-all.
MFU/cost intuition: MoE trades HBM capacity (cheap-ish) for FLOPs (expensive) — the right
trade at scale, the wrong one for single-GPU serving.

### Q30. Weight-only int4 quantization: what speedup should you expect for decode, prefill, and why?

**Answer.** Decode (memory-bound on weights): bytes drop 4× vs fp16 → up to ~4× faster
per-token *at small batch*, minus dequant overhead and the non-weight bytes (KV unchanged —
at long contexts KV dominates and the win shrinks; recompute Q4's crossover). Prefill
(compute-bound): weight-only int4 does **~nothing** — the math still runs in fp16/bf16 after
dequant; you'd need low-precision *compute* (fp8/int8/fp4 tensor cores with quantized
activations — W8A8/W4A4/NVFP4-class) to speed prefill, which is where activation outliers make
quality hard (smoothing/rotations: SmoothQuant/QuaRot-class). Quality: int4 weight-only with
group-wise scales (GPTQ/AWQ-class) costs little on large models; always present eval deltas
next to speedups. This asymmetry — "quantization speeds up whichever resource it shrinks,
in the regime bound by that resource" — is the roofline lesson wearing a different hat, and
saying it that way is the interview win.

---

# Mock screens (4 hours each, with rubrics)

Rules: real timer, no pausing. Do each twice — once solo, once with Claude as pair (log
prompts; you're training the directing-and-verifying skill). Grade yourself a week later
against the rubric, or better, have a peer grade. "Hire" = ≥70% of rubric points including
all items marked ★.

## Mock 1 — Make this attention 10× faster

**Setup (30 min budget to build the harness):** naive PyTorch attention —
`softmax(Q@K.T/sqrt(d) + causal_mask)@V` materializing the full matrix, batch 8, 16 heads,
seq 4096, head_dim 128, bf16, on your GPU. Write a correctness checker vs
`torch.nn.functional.scaled_dot_product_attention` (max abs err < 2e-2 bf16) and a CUDA-event
benchmark (median of 100, 20 warmup).

**Task:** ≥10× latency improvement over the naive version, measured honestly, without calling
any prebuilt attention (no SDPA/FA in your submission path).

**Expected route:** fuse with a Triton kernel: tile over KV blocks with online softmax (your
Module 06 kernel, rewritten from memory — that's the point), then tune block sizes, num_warps,
num_stages. 10× vs materializing naive is achievable since naive is bandwidth-crippled by the
N² tensor.

**Rubric (100 pts):**
- ★ Correctness gate passes at every checkpoint; never benchmarks a wrong kernel (25)
- ★ Baseline measured properly first (CUDA events, warmup, median; states GB and GB/s of the
  naive N² traffic as the *reason* it's slow) (15)
- ≥10× achieved (20); partial credit 5×→10
- Profiler used to guide ≥1 optimization decision, with the before/after numbers written
  down (Nsight or `torch.profiler`) (15)
- Explains, in a 10-line writeup, where the remaining gap to SDPA/FA-2 is (10)
- Clean incremental commits or a log showing hypothesis→measurement loop (10)
- Stretch: beats SDPA at any config, or supports GQA (+5 bonus)

## Mock 2 — The dataloader is the bottleneck

**Setup:** take your Module 03 GPT-2 training loop. Sabotage it (write the sabotage as a
patch, then take a 1-week break before attempting, or have a peer sabotage): e.g., tokenize
on the fly per batch, `num_workers=0`, no pinned memory, sync `.item()` logging every step,
random-access reads of many small files.

**Task:** starting from "training is slow", produce a diagnosis with evidence, then fix until
**GPU compute utilization >90% of steady-state** (loader wait <10% of step time), and write
the number for tokens/s before/after.

**Rubric (100 pts):**
- ★ Diagnoses *before* fixing: shows a profile (torch.profiler / Nsight Systems / even
  step-phase timers) proving loader wait, names each sabotage found with evidence (30)
- Fixes: pre-tokenized memory-mapped shards, workers+prefetch, pinned memory +
  non_blocking H2D, async logging — each fix measured individually, not shotgunned (30)
- ★ Final: loader wait <10%, ≥3× tokens/s vs sabotaged baseline (20)
- Explains the general model out loud: producer-consumer, GPU-step time vs per-batch
  loader time, why prefetch depth hides variance not mean (10)
- Writes the "how I'd catch this in prod" answer: dashboards for loader queue depth /
  step-phase breakdown (10)

## Mock 3 — Training is nondeterministic; find the bug

**Setup:** plant 3 nondeterminism bugs in your GPT-2 trainer (peer-planted or patch-file
approach as above). Suggested set: (a) an `index_add_`/embedding-bag style atomic-based op
in a custom layer, (b) dataloader workers with unseeded per-worker RNG affecting augmentation
or shuffle, (c) `cudnn.benchmark=True` + a shape that varies. Two runs from identical seeds
diverge by step N.

**Task:** make two runs bitwise-identical for 500 steps, identifying each root cause.

**Rubric (100 pts):**
- ★ Methodical isolation: bisection over steps (find first divergent step), then over
  tensors (hash activations/grads per module to localize) — not flag-flipping at random (30)
- Finds all 3 causes with the mechanism named (atomics/fp non-associativity; RNG; algo
  autotune) (30; 10 each)
- ★ Achieves bitwise-identical 500 steps, and states the perf cost of the deterministic
  config (15)
- Explains when bitwise determinism is worth it (replay debugging, kernel A/B) vs not (10)
- Bonus insight: demonstrates that summing the same fp32 list in two orders differs, as the
  5-line proof of the root phenomenon (5)
- Tooling hygiene: `torch.use_deterministic_algorithms(True)` and env vars cited correctly (10)

## Mock 4 — Design review: serve a 70B on 8×H100

**Setup:** no code — a 90-minute written design + 30 min of arithmetic appendix, then (with a
peer or Claude-as-interviewer) a 60-minute defense, 60 min revision. Requirements: Llama-70B
class, 8×H100 node(s), targets: p50 TTFT <500 ms at 4k-token prompts, ≥15 tok/s per user
sustained, maximize concurrent users; state achievable users/node and cost/1M tokens.

**Rubric (100 pts):**
- ★ All headline numbers derived, not asserted: weight memory per TP config, KV/token,
  max resident batch from HBM budget, decode tok/s ceiling from bandwidth, prefill TTFT from
  FLOPs (Q3/Q5-style arithmetic shown) (35)
- Design choices justified against the targets: TP degree, fp8 W+KV, continuous batching,
  chunked prefill vs disaggregation at this scale, prefix caching, CUDA graphs (20)
- ★ Identifies the binding constraint correctly for their design (likely KV capacity vs
  TPOT under load) and shows the trade-off curve (batch vs TPOT) qualitatively right (15)
- Failure/ops story: preemption policy, admission control, what's monitored (TTFT/TPOT
  percentiles, preemption rate, cache hit rate) (10)
- Honest validation plan: what they'd benchmark first because the arithmetic is least
  trustworthy there (10)
- Defense: updates correctly when the interviewer changes a constraint ("prompts are now
  100k tokens" / "now it's B200s") — re-derives, doesn't hand-wave (10)

---

*Grading yourself honestly is part of the training. If you would not show the session
recording to an interviewer, it didn't pass.*
