# Exercise 09 — Streams, Overlap, CUDA Graphs, Unified Memory (Day 19)

## Part A — the overlap pipeline
Workload: H2D copy → elementwise kernel → D2H copy over 4 GB, chunked.
1. Serial baseline (one stream, pageable memory).
2. Pinned memory, still serial — measure the H2D bandwidth jump (record pageable vs pinned GB/s).
3. 4 streams, chunked, depth-first issue (`copyH2D_i → kernel_i → copyD2H_i` per stream).
4. Sweep chunk count {4, 8, 16, 64, 256}; find the launch-overhead-vs-pipeline-fill optimum; compare to your paper model.

**Acceptance:** ≥ 1.7× over the pinned serial baseline (2-copy-engine GPUs; if 3 engines, justify your ceiling); an `nsys` timeline screenshot showing both copy engines overlapping compute committed to `ncu-reports/`.

## Part B — CUDA graphs
Loop of 100 launches of a tiny kernel (N = 4096 fused elementwise):
1. Time per iteration with normal launches — derive µs/launch overhead.
2. Capture with `cudaStreamBeginCapture` → `cudaGraphInstantiate` → time `cudaGraphLaunch`.
3. Sweep N upward; report the crossover size where graphs stop mattering (<5% gain).
**Acceptance:** measured launch overhead stated in µs; graph speedup ≥ 2× at N = 4096; crossover documented. One paragraph: why inference decode steps are graph-captured in production engines, and what invalidates a captured graph (shape change, allocation, sync).

## Part C — unified memory caveats
saxpy over 8 GB (oversubscribe if your GPU has less):
1. `cudaMallocManaged`, cold touch — count page faults in `nsys` (gpu-page-faults row), record effective bandwidth.
2. Same + `cudaMemPrefetchAsync` to device before launch.
3. Explicit `cudaMalloc` + `cudaMemcpy`.
**Acceptance:** three-row table (GB/s, faults); write the rule you'll carry: when UM is acceptable (prototyping, oversubscription, sparse access) and why it's banned from training/inference hot paths.

## Part D — profile a real training step
`nsys profile -t cuda,nvtx python train.py` on your Module 02/03 GPT (few hundred steps, NVTX ranges around forward/backward/optimizer):
- Top-10 kernels by total time, each classified (GEMM / elementwise / reduction / normalization / other) with evidence.
- Total GPU idle % within a step; attribute the top two gaps (dataloader, CPU launch bottleneck, sync).
- Half-page "optimize this first" memo with predicted step-time saving for your #1 item.
