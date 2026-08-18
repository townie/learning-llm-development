# Exercise 07 — Write the All-to-All: an Intra-Node MoE Dispatch Kernel (stretch; day 14 + buffer, ~1.5–2 days)

Day 14 has you *read* DeepEP and *call* `all_to_all_single`. This exercise closes the gap the rest of the module leaves open: you never actually wrote a communication kernel. Here you do — a minimal MoE token-dispatch all-to-all over NVLink, in CUDA, on a single node with 2–8 GPUs. The point is not to beat NCCL (you won't, at first); the point is that after this, a DeepEP kernel listing or an Nsight timeline full of copy engines and P2P traffic reads like code you could have written, because you wrote its little sibling.

Budget 1.5–2 days. This does not fit inside day 14's 12 hours — use the module's buffer time, or fold the benchmarking half into a rented-node session you're already paying for (the day 13 or capstone node works; the correctness half needs only your local box if it has 2 GPUs, else the cheapest 2× P2P-capable instance you can find).

## The mechanism you're implementing

Intra-node, peer GPU memory is directly addressable: after `cudaDeviceEnablePeerAccess` (check `cudaDeviceCanAccessPeer` first — it fails on PCIe-only pairs and you must detect, not assume), a kernel running on GPU 0 can read and write GPU 1's buffers through a plain pointer, and the traffic rides NVLink. That single fact is the entire foundation of device-initiated communication: no NCCL, no host round-trip — a thread block moves bytes to a remote GPU the same way it moves them to its own HBM. Your copies from device code should be `cuda::memcpy_async` / `cp.async`-style bulk copies (vectorized 16-byte accesses at minimum; naive byte loops will cost you half your bandwidth and you should demonstrate that once, on purpose). If your environment has NVSHMEM installed, you may use `nvshmem_putmem_nbi` + signal operations instead of raw P2P pointers — that's the production-shaped variant DeepEP builds on — but raw P2P with your own flags is fully acceptable and arguably more instructive.

## Part 1 — Dispatch/combine over P2P

`moe/dispatch_kernel/` (CUDA + a thin PyTorch extension binding):

- **Inputs per GPU (rank r of ep ranks):** a token buffer `[n_r, h]` (bf16), and top-k routing output: expert indices `[n_r, k]` with experts sharded contiguously across GPUs (expert e lives on GPU e // (E/ep)).
- **Metadata exchange:** counts of tokens each rank sends to each other rank — do this exchange yourself too (a tiny P2P write of a counts table + flag per pair; or an NVSHMEM collective). From counts, compute send/recv offsets on device or host — your choice, document it.
- **Dispatch:** scatter each token's hidden vector (k copies, one per selected expert) into the owning GPU's receive buffer at the right offset, directly from device code over P2P. Completion signaling is on you: a per-pair flag written after the payload, with the fence semantics done correctly (`__threadfence_system` / release-acquire via `cuda::atomic` on the flag — get this wrong and you'll read torn tokens *intermittently*, the worst kind of bug; write down your ordering argument before coding).
- **Combine:** after a placeholder "expert compute" (identity or a trivial per-expert scale, so correctness is checkable), gather results back to each token's home GPU and reduce the k copies with their routing weights.

Keep it synchronous and simple first (dispatch kernel → device-wide sync → combine kernel). Overlap and fancy scheduling are DeepEP's problem, not this exercise's.

## Part 2 — Verify, then measure

- **Correctness harness:** same routing fed to (a) your kernels and (b) a `torch.distributed.all_to_all_single` reference implementation (your day-14 `ep_layer.py` dispatch path). Received token sets must be **bit-exact** — dispatch and combine are pure data movement plus a weighted sum whose order you control, so demand bitwise equality on the moved bytes and fix your combine's reduction order so the weighted sum is bit-reproducible too. Randomized routing, uneven loads, k ∈ {1, 2}, ep ∈ {2, 4, 8}, including the degenerate cases (a rank that sends nothing to some peer; all tokens to one expert).
- **Benchmark:** uniform-routing sweeps so per-pair message size is controlled, 1 KB → 256 MB per pair, powers of 2, day-2 discipline (warmup, CUDA events, medians, locked clocks). Same sweep through NCCL's all_to_all (`comm_bench` from day 3 already does this). Report achieved bandwidth as a fraction of (a) NCCL's and (b) the NVLink per-GPU peak from your day-4 cheatsheet.
- **α–β fit:** fit T = α + β·n to your measured times across message sizes (per-pair n, fixed ep), report α, β, and **R²**, and put the fitted curve on the same plot as the measurements and the NCCL curve. Where does your α sit relative to NCCL's from day 2, and why (kernel launch + your flag-poll loop vs their persistent fused kernels)?

## Acceptance criteria

1. **Bit-exact** dispatch+combine vs the `torch.distributed` reference across the randomized-routing matrix above.
2. **≥ 50% of NCCL all_to_all bandwidth at message sizes ≥ 1 MB.** Fallback clause: if you can't get there, a documented gap analysis with profiler evidence (Nsight Systems/Compute: where do the bytes stall — uncoalesced copies? flag-poll serialization? one hot NVLink?) is acceptable — the analysis must name the bottleneck specifically enough that you could brief someone on what to fix next.
3. The α–β fit reported with R², plotted against NCCL and against NVLink peak.

## Inter-node is read-only

Do **not** attempt the cross-node version. Inter-node dispatch is RDMA territory — GPU-initiated network sends (NVSHMEM's IBGDA transport), queue-pair management, and the NVLink-then-RDMA hierarchical forwarding that DeepEP implements. Read as prior art, on paper only: the DeepEP repo (deepseek-ai/DeepEP on GitHub — README, the normal vs low-latency mode distinction, and skim one dispatch kernel until the structure is recognizable as your Part 1 plus an RDMA stage) and the NVSHMEM documentation on docs.nvidia.com (the programming model: symmetric heap, put/get, signals). One page of notes: what the inter-node problem adds that your intra-node kernel didn't have to solve.

## Traps

- **Missing fences.** P2P writes from a kernel are not ordered with respect to your completion flag unless you make them so. The bug reproduces once per thousand runs on one GPU pair. System-scope fence before the flag write, acquire on the read — no exceptions.
- **Peer access is not symmetric or universal.** Enable it in both directions, check the return codes, and verify with `nvidia-smi topo -m` that your pairs are actually NVLink — a silent PCIe fallback will "work" at 5× lower bandwidth and poison your β fit.
- **Benchmarking the metadata exchange into the payload number.** Time dispatch payload movement separately from the counts exchange; report both, but don't let a fixed-cost handshake masquerade as bandwidth at small sizes — that's an α term, and your fit should show it as one.
- **Comparing against NCCL at a size where it changed strategy.** Full sweep, always — the day-3 lesson applies to all_to_all too.
