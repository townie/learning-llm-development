# The Method

This curriculum only works if you run it on a system. Motivation decays; systems don't.
This file is the system: the daily structure, the hard-way rules, and the retention machinery.
It is short on purpose. Read it fully, then re-read it every Sunday.

---

## 1. The Hard-Way Contract

You are choosing the slow, durable path. These rules are not decoration; every one of them
exists because the fast path produces people who can talk about kernels but not write them.

1. **Implement before you import.** You may not use a library's implementation of anything
   until you have built a working version yourself. You earn `torch.nn.MultiheadAttention` by
   writing attention from raw matmuls; you earn `flash_attn` by writing your own Triton version.
2. **Derive before you memorize.** Every equation you use, you derive once on paper from first
   principles. If you can't re-derive it two weeks later, it goes back into the drill deck.
3. **Measure before you claim.** No performance statement without a number, and no number
   without methodology: warmup, repetitions, fixed clocks, and the strongest available baseline.
   "It feels faster" is banned vocabulary.
4. **Read the primary source.** The paper before the blog post about the paper. The CUDA docs
   before the Stack Overflow answer. Secondary sources are for orientation, not understanding.
5. **Predict, then verify.** Before you run any benchmark or profiler, write down what you
   expect and why (roofline math, memory traffic estimate). Being wrong in writing is the
   fastest way to find the holes in your model of the machine.
6. **Debug it yourself first.** One hour of genuine struggle before you look up a solution.
   When you do look it up, close the tab and re-produce the fix from understanding.
7. **AI assistants are for review, not generation.** Using Claude/etc. to *explain* something
   you wrote or *critique* your approach: encouraged — that's how you'll work on the job, and
   labs increasingly test for it. Using it to write the exercise for you: you've spent a day
   to learn nothing. The exercises only work if the struggle is yours.
8. **Ship in public.** Every module's major deliverable gets pushed to a public repo with a
   README containing your benchmark tables. Writing for an audience forces honesty and becomes
   your portfolio.

## 2. The 12-Hour Day

The default template (each module's lesson plan specializes it):

| Block | Time | What | Why this order |
|-------|------|------|----------------|
| Deep work 1 | 08:00–11:00 | Theory: papers, book chapters, lectures — with pen and paper | Hardest cognitive work first |
| Deep work 2 | 11:00–14:00 | Implementation: the day's build task | Apply while theory is fresh |
| Break | 14:00–15:00 | Meal, walk, no screens | Consolidation is not optional |
| Deep work 3 | 15:00–18:00 | Implementation continued / experiments / profiling | The long grind block |
| Drills | 18:00–19:00 | Spaced repetition, re-derivations from memory, explain-aloud | Retention machinery |
| Review | 19:00–20:00 | Journal entry, tomorrow's plan, flashcard authoring | Close the loop |

Rules of engagement:

- **Six days on, one day off.** The off day is real: no curriculum. Burnout is a performance bug.
- **Deep-work blocks are phone-in-another-room blocks.** Three genuinely focused hours beat six
  fragmented ones; this schedule only totals 12 hours because the blocks are protected.
- **If a day's plan finishes early**, extend the exercise (there is always a stretch goal),
  don't start tomorrow's material. If it runs over, cut scope, note it in the journal, and move
  on — the schedule has real slack built in: one buffer day at every module boundary and a
  24-day consolidation block at the end (see SYLLABUS.md).
- **Falling behind is normal.** The rule is: never silently slip. Each Sunday, reconcile the plan
  vs. reality in the journal and re-plan. A curriculum you're honestly 2 weeks behind on beats
  one you abandoned.

## 3. Retention machinery

You will cover an enormous amount of material. Without machinery you will retain a fraction of it.

- **Spaced repetition (daily, 30–45 min inside the Drills block).** Use Anki (or any SRS).
  Card-writing rules: cards are *your own words*, atomic, and mostly of three kinds:
  (a) derivation prompts — "Derive the backward pass of softmax"; (b) magnitude prompts —
  "H100 SXM HBM bandwidth?" (~3.35 TB/s), "bytes/param for Adam mixed-precision training?" (~16);
  (c) mechanism prompts — "Why does a warp divergence hurt? What's the hardware mechanism?"
  Target: 10–20 new cards/day. Numbers you'll be expected to know cold in interviews live here.
- **The engineering journal (daily, in `journal/`).** One markdown file per day:
  what you built, what surprised you, the numbers you measured, what you'd ask a senior engineer
  if you had one. This is also where "predict, then verify" predictions go. Format:

  ```markdown
  # Day 037 — 2026-XX-XX — Module 04, Day 6
  ## Plan vs. actual
  ## What I built (links, commits)
  ## Numbers (benchmark tables, profiler screenshots)
  ## Predictions made / resolved
  ## Surprises & open questions
  ## Tomorrow
  ```
- **Explain-aloud (weekly).** Once a week, record yourself explaining the week's hardest topic
  to an imaginary colleague, whiteboard-style, no notes. Listen back. Where you hand-wave is
  where you don't understand. This is direct interview training.
- **The three-pass paper method.** Pass 1 (5 min): title, abstract, figures, conclusions — decide
  if/where it fits. Pass 2 (~1 h): full read, margin notes, ignore proofs. Pass 3 (only for canon
  papers, several hours): re-derive the key results, implement the core algorithm. The reading
  list marks which papers deserve pass 3.

## 4. Weekly cadence

- **Mon–Sat:** curriculum days.
- **Sunday:** off — except a 30-minute planning session: reconcile the journal against the
  syllabus, schedule the next week, do the week's Anki backlog if any.
- **Every module boundary:** one buffer day (day-numbered in SYLLABUS.md) for finishing
  straggler exercises and writing the module retrospective — a public-facing README for that
  module's deliverable repo.

## 5. Community — do not study alone

The hard way does not mean the lonely way. From week 1:

- Join the **GPU MODE** Discord (the de-facto home of the kernel-writing community; lectures,
  working groups, kernel leaderboards). Lurk daily, ask weekly, answer when you can.
- Join the **EleutherAI** Discord for training/research-adjacent discussion.
- Post your module writeups (blog, X/Twitter, or just the repo README) — the people who will
  someday refer you are found by publishing, not by applying cold.
- From module 06 onward, read one PR a week in a serious repo (vLLM, SGLang, flash-attention,
  Liger-Kernel, torchtitan) and write a two-paragraph summary in your journal of what it did
  and how it was reviewed. This is how you learn a codebase's taste before contributing.

**External calibration checkpoints (non-negotiable).** Solo self-grading drifts, and for a
months-long solo program that drift is the single biggest failure mode. Three points in the
schedule require outside eyes before you proceed (day numbers in SYLLABUS.md):

1. **End of Module 05:** post your GEMM optimization worklog to GPU MODE and ask for critique
   before starting Module 06.
2. **End of Module 06:** publish your FlashAttention worklog (blog or long-form post) and
   request review.
3. **Before applying anywhere:** at least two live mock interviews with a human — a peer from
   GPU MODE or a paid service — recorded and reviewed.

If external feedback disagrees with your self-assessment, the feedback wins: schedule the gap
into the consolidation block and adjust your application timeline.

## 6. When you're stuck

In order: (1) re-read the primary source slowly; (2) write the problem down as if filing a bug
report — half the time this solves it; (3) build the smallest possible reproducer; (4) one hour
cap, then look it up / ask in GPU MODE / ask an AI assistant *to explain, not to solve*;
(5) whatever the resolution, write the postmortem card for Anki. Being stuck is the product
working — the plan allocates time for it. Being stuck silently for a day is a process failure.
