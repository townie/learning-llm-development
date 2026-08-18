# Setup: Hardware, Software, Money

You cannot learn kernel engineering without hardware to profile. This file gets you a working
environment and a realistic budget before Day 1.

---

## 1. GPU access strategy

You need three tiers of access over the 180 days. Prices move; treat numbers as 2026 ballparks
and re-check.

### Tier A — daily driver (modules 02–06): one modern consumer or single datacenter GPU

Options, best-first for learning:

1. **Own a used RTX 3090 / 4090 (24 GB)** if at all feasible. Owning the card means unlimited
   profiling time, root access, locked clocks, and no meter anxiety — psychologically, this is
   worth more than the specs. A used 3090 is the classic budget choice; 24 GB fits GPT-2 scale
   training and 7–8B inference in quantized/bf16 form. Caveat: consumer Ampere/Ada has no
   fp8/TMA/WGMMA — fine through module 04; modules 05 and 06 each need roughly 15–25 rented
   H100 hours for the Hopper-specific work (the module budgets count this).
2. **Rented single GPU by the hour**: RunPod, Lambda, Vast.ai, Prime Intellect, Hyperbolic.
   Rent RTX 4090s for cheap iteration; rent an **H100 PCIe/SXM by the hour** in modules 05–06
   when you need Hopper features (TMA, WGMMA, fp8). Typical 2026 spot pricing: 4090 ≈ $0.3–0.5/h,
   H100 ≈ $2–3/h. **Habit: develop and debug on the cheap card; do timed runs on the real one.**
3. **Free tiers for warm-up only**: Colab/Kaggle (T4/L4) work for modules 02–03, not for serious
   profiling (no clock control, old architectures, session limits). **LeetGPU** and the
   **GPU MODE kernel leaderboard** give free kernel-execution environments for practice problems.

### Tier B — multi-GPU (module 08): 4–8 GPU node, rented

Rent a 4×/8× A100 or H100 node for the distributed-training module's hands-on weeks
(NVLink topology matters — prefer SXM nodes). Budget ~16–40 hours of an 8×H100 node
(~$16–25/h spot — matching Module 08's own $400–800 budget) or substitute 8×4090 (~$3–4/h)
for everything except NVLink/NVSwitch-specific exercises. Also acceptable: 2× used 3090s + NVLink bridge at home for a permanent tiny testbed.

### Tier C — exotic silicon (module 07): TPU and Trainium, mostly free/cheap

- **TPU**: Google's **TRC (TPU Research Cloud)** grants free TPU time to learners/researchers who
  ask nicely with a concrete project — apply in module 05 so it's approved by module 07. Fallback:
  Colab TPU runtimes for Pallas experiments.
- **Trainium**: AWS `trn1.2xlarge` on-demand/spot for NKI experiments (single Trainium chip,
  a few $/h), plus the Neuron SDK's simulator for kernel iteration without hardware.

### Total hardware budget

Plan **$1,500–3,000** across the 180 days (less if you buy a used 3090 and sell it after;
more if you go all-cloud with heavy H100 use). This is a real cost of the program. If the budget
is tight: everything through module 05 works on a $700 used 3090, and modules 06+ can compress
H100 time into focused, pre-planned benchmark sessions (~30–40 GPU-hours).

## 2. Software environment

On every machine (a `setup.sh` you'll re-run constantly on ephemeral cloud boxes is a Day-1
exercise in module 00):

- **OS/driver**: Ubuntu 22.04/24.04 LTS, recent NVIDIA driver, **CUDA Toolkit 12.x** (nvcc,
  cuda-gdb, compute-sanitizer). Know `nvidia-smi -q -d CLOCK` and how to lock clocks
  (`nvidia-smi -lgc`) before you ever publish a benchmark.
- **Profilers — install day one, learn incrementally**: Nsight Compute (`ncu`), Nsight Systems
  (`nsys`). On rented boxes check `ncu` needs `--target-processes all` and that the provider
  allows performance counters (some containers block them — ask support or pick another provider;
  this is a known rental gotcha).
- **Python**: `uv` for env management; PyTorch nightly-or-latest stable with CUDA 12.x wheels;
  `triton` (ships with torch); `jax[tpu]`/`jax[cuda]` for module 07; `numpy`, `pytest`,
  `matplotlib`, `pandas` for benchmark analysis.
- **C++ toolchain**: gcc-12+/clang-17+, CMake ≥3.24, ninja. You will build CUTLASS examples and
  llm.c from source.
- **Editor**: anything with clangd + Python LSP. Get comfortable with `compile_commands.json`
  for CUDA projects early — IntelliSense that works on `.cu` files saves hours.
- **Repos to clone into `~/refs/` now** (you'll read them long before you run them): `pytorch`,
  `triton`, `cutlass`, `flash-attention`, `vllm`, `sglang`, `llm.c`, `nanoGPT`,
  `modded-nanogpt`, `Liger-Kernel`, `torchtitan`, `nanotron`, `ThunderKittens`, `lectures`
  (the GPU MODE lecture repo).

## 3. Accounts & memberships (free unless noted)

- GitHub (your portfolio lives here — one org or naming scheme for all curriculum repos).
- Hugging Face (datasets/models; request Llama-family gated access early, approval takes days).
- Weights & Biases or a self-hosted equivalent for training runs (free tier fine).
- GPU MODE Discord + EleutherAI Discord (see METHOD.md §5).
- arXiv + Semantic Scholar accounts for alerts; an RSS reader wired to the blogs in
  `resources/reading-list.md`.
- Cloud accounts set up and *billing-alarmed* (a forgotten H100 node is a $60/night bug):
  RunPod/Lambda/Vast + AWS (for Trainium) + GCP (for TRC/TPU).
- Anki (desktop, free) with sync.

## 4. The rented-GPU workflow (learn it once, in module 00)

Ephemeral boxes punish sloppy habits. The loop that works:

1. Everything in git; the box is disposable. `setup.sh` bootstraps a fresh box in <5 minutes
   (drivers assumed; installs uv env, clones repos, pulls your dotfiles).
2. Data/checkpoints on the provider's persistent volume or object storage, never on the root disk.
3. `tmux` for anything long-running; `rsync`/`scp` results (profiles, CSVs) back to your laptop
   *immediately* — Nsight files especially, since you'll analyze them locally in the GUI.
4. Benchmark discipline on shared clouds: lock clocks if permitted, record `nvidia-smi -q` output
   alongside every result, and re-run baselines on the same box in the same session — never
   compare numbers across different rentals.
5. Kill the box. Check the dashboard. Then check it again in the morning.
