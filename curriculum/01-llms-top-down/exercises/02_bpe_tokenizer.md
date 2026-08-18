# Exercise P2 — BPE tokenizer from scratch (Days 2–3, flagship)

Clean-room first: implement from Sennrich et al. (arXiv:1508.07909) and your notes from Karpathy's tokenizer video. Only after your version works do you diff against karpathy/minbpe and tiktoken.

## Part A — `BasicTokenizer` (Day 2)

API (mirror minbpe's so diffing is easy):

```python
class BasicTokenizer:
    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None: ...
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...
    def save(self, path: str) -> None: ...   # merges + vocab, human-readable
    def load(self, path: str) -> None: ...
```

Rules:
- Base alphabet is the 256 byte values. Work on `text.encode("utf-8")`. Never on code points.
- Training: repeatedly find the most frequent adjacent pair and merge it into a new token id (256, 257, ...). Tie-breaking must match minbpe (`max(counts, key=counts.get)` — first-inserted key wins among ties; know why dict order makes that deterministic).
- Encoding: repeatedly apply the applicable merge with the **lowest rank** (earliest learned) anywhere in the sequence — NOT greedy left-to-right. Construct and record a string where greedy left-to-right gives a different (wrong) result.
- Decoding: concatenate token bytes, then `.decode("utf-8", errors="replace")`. Write a test where a token sequence splits a multi-byte character and confirm behavior.

### Part A acceptance
1. Round trip `decode(encode(s)) == s` on: full tiny Shakespeare; `"héllo 👋 안녕하세요 مرحبا"`; 1,000 random UTF-8 strings (mix of ASCII, Latin-1 supplement, CJK, emoji, whitespace runs).
2. Trained on tiny Shakespeare at vocab 512, your merge list is **identical** to minbpe's `BasicTokenizer` (same corpus, same vocab size), element for element.
3. Compression plot: bytes/token on 1 MB held-out WikiText for vocab ∈ {512, 1024, 2048, 4096, 8192}; one paragraph on the diminishing returns and the embedding-matrix cost of larger vocabs.
4. `cProfile` output saved for naive `train()`; written note identifying the rescan bottleneck and sketching the incremental fix.

## Part B — `RegexTokenizer` + special tokens + performance (Day 3)

- Pre-split with the GPT-4 `cl100k_base` pattern (copy the pattern string from tiktoken's `openai_public.py`; use the `regex` PyPI module). Merges never cross chunk boundaries; encode maps chunks independently and concatenates.
- `register_special_tokens(dict[str, int])`; `encode(text, allowed_special="none"|"all"|set)` — user text containing the literal string `<|endoftext|>` must NOT produce the special id unless explicitly allowed. Write the test.
- Performance: rewrite training with incremental pair-count updates (only pairs adjacent to a merge site change) + a lazy max-heap or re-sorted candidates. Requirement: **8k vocab on ≥10 MB WikiText in <10 minutes, single core.** Verify the fast path produces byte-identical merges to the naive path on a 1 MB corpus before trusting it.

### Part B acceptance
1. **Split parity:** your chunker output equals tiktoken's cl100k pattern output on a 1,000-string adversarial suite you build: Python source with tabs and 4-space indents, contractions ("don't", "I'll"), 1–6 digit numbers, mixed-script sentences, strings of 50 spaces, Windows newlines, URLs.
2. **Full encode parity:** load `cl100k_base` mergeable ranks (via `tiktoken.get_encoding("cl100k_base")._mergeable_ranks` or the published file), drive YOUR encode loop with them, and match `tiktoken.encode()` exactly on 100 random Wikipedia paragraphs. Zero mismatched tokens.
3. Training-time requirement met; report the wall-clock and the speedup over naive.
4. Pathology report (`pathology_report.md`) with measured numbers: tokens/100 bytes for English, German, Thai, Python; leading-space token variants; digit chunking of `12345+67890`; indentation cost; the `"strawberry"` spelling argument; 3 sentences on glitch tokens citing the SolidGoldMagikarp post.

## What NOT to do

- Do not implement Unigram-LM/SentencePiece — one written paragraph contrasting it is enough.
- Do not chase tokenization of the byte-fallback/UTF-8-boundary corner cases beyond `errors="replace"` — production libs do exactly this.
- Do not look at minbpe source before your Part A works. The diff is a verification step, not a lifeline.
