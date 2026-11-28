# RepoSage retrieval eval harness

Measures two retrieval-only metrics against a fixed set of hand-written
questions about `psf/requests`:

- `recall@k` — at least one of the top-k retrieved chunks comes from an
  expected source file. File-level: "did the right file reach the prompt?"
- `term_hit@k` — at least one of the top-k chunks contains an expected
  identifier for that question (case-insensitive substring, e.g.
  `HTTPBasicAuth`, `class Response`). Chunk-level: catches "right file,
  wrong chunk." The expected identifiers are file-specific, so a hit is a
  strong signal that the right file's content was retrieved.

Implementation note: `term_hit@k` scans the same top-k candidate chunks for
the identifier; it does not separately re-assert that the chunk's `source`
matches `expected_sources`. This is a content-level check, not a formal
source-AND-term conjunction. The saved numbers below use this definition.
For a stricter version, require `doc.metadata["source"] in expected_sources`
before checking the term, then re-run the configs.

No LLM call and no API cost. Embeddings run locally via ONNX
(`Xenova/all-MiniLM-L6-v2`), so runs are deterministic and offline after the
first download. This measures retrieval design, not the live app's Gemini
embedding model.

## Read the numbers correctly

The gold set has **14 questions for one repository**. `14/14` means zero
misses on those fourteen questions, not universal 100% recall; one question
moves the result by 7.1 percentage points. Treat the eval as a regression
test for retrieval changes, not a benchmark. A larger, multi-repo set is
future work.

## Setup (run once)

```bash
# 1. Clone the eval fixture repo (outside your main repo, anywhere is fine)
git clone --depth 1 https://github.com/psf/requests /path/to/eval-fixtures/requests

# 2. Install eval deps (on top of your existing requirements.txt)
pip install -r eval/requirements-eval.txt
```

The fixture commit used for the saved results is
`3c7baaa05ab4aa49cc819ce3a819d260de19c157`.

## Run it

```bash
# Default: hybrid BM25 + vector, fused with RRF
python eval/run_eval.py --repo-path /path/to/eval-fixtures/requests

# Vector-only comparison
python eval/run_eval.py --repo-path /path/to/eval-fixtures/requests --retriever vector

# Optional reranker experiments (downloads a local ONNX cross-encoder)
python eval/run_eval.py --repo-path /path/to/eval-fixtures/requests \
  --retriever hybrid --rerank --rerank-candidates 20 \
  --rerank-model Xenova/ms-marco-MiniLM-L-6-v2

python eval/run_eval.py --repo-path /path/to/eval-fixtures/requests \
  --retriever hybrid --rerank --rerank-candidates 20 \
  --rerank-model jinaai/jina-reranker-v1-turbo-en
```

Useful flags:

| Flag | Meaning |
|---|---|
| `--retriever {vector,hybrid}` | Cosine-only vs. cosine + BM25 fused with RRF |
| `--candidate-k` | Chunks fetched from each retriever before fusion (default 20) |
| `--rrf-k` | RRF rank constant (default 60) |
| `--rerank` | Rerank fused candidates with a local ONNX cross-encoder |
| `--rerank-candidates` | How many fused candidates go to the reranker (default 20) |
| `--rerank-model` | fastembed cross-encoder model name |
| `--mock` | Fake hash embeddings; plumbing check only, numbers are meaningless |

First run downloads the embedding model (~90MB) and caches it under
`~/.cache/huggingface`. Every run after that is fully offline. The optional
reranker adds another 80–150MB download.

## Plumbing-only dry run (no network/model needed)

```bash
python eval/run_eval.py --repo-path /path/to/eval-fixtures/requests --mock
```

Uses a fake hash-based embedding just to prove the harness itself (loader →
chunker → embed → retrieve → score) runs correctly. **The numbers from
`--mock` are meaningless and are clearly labeled as such in the output** — do
not quote them anywhere.

## What's in this folder

- `dataset.py` — 14 question → expected source file(s) + expected identifier
  pairs for `psf/requests`. The harness sanity-checks at startup that every
  expected source actually exists in the loaded corpus, so the set cannot
  silently drift from the loader.
- `onnx_embeddings.py` — local ONNX embedding backend (LangChain
  `Embeddings`-compatible), no API key, deterministic, offline after first
  download.
- `run_eval.py` — the harness: loads the repo with `max_files=50`,
  `max_chars_per_file=60_000`, `max_total_chars=1_500_000`, and
  `prioritize=False` (50 is needed because `psf/requests`'s `adapters.py` is
  file #45 in walk order). Those are **eval-only** settings; the live app
  defaults to 8 files / 10k chars per file and code-first selection. The
  harness chunks with the shared token-aware splitter in `src/chunking.py`
  (240 tokens / 30 overlap), embeds, retrieves (vector or hybrid), and
  reports recall@{1,2,4,6,8} plus term_hit@{1,2,4,6,8}. 240 tokens stays under
  MiniLM's 256-token limit, so the model sees the whole chunk instead of
  silently truncating it.
- `results/` — saved JSON runs. Each file records the config and metrics so
  the ablation can be checked without re-running.

## Results (`psf/requests` @ `3c7baaa`)

Corpus: 50 files, 638 chunks (eval-only caps). Embeddings: local ONNX MiniLM.
Retrieval: exact cosine + BM25 over the same chunks. `—` means the metric was
not recorded for that run (the term metrics were added after the first two
experiments).

**Production vs. eval:** the live app uses 8 files, 10k chars/file, and
code-first file selection (`prioritize=True`; equal scores are broken by file
size, then path) so its small cap does not fill with README/config files. The
eval uses 50 files, 60k chars/file, and plain walk order (`prioritize=False`)
so the locked corpus stays reproducible and includes every expected source.
Both modes are env-overridable via `REPOSAGE_MAX_FILES`,
`REPOSAGE_MAX_CHARS_PER_FILE`, and `REPOSAGE_MAX_TOTAL_CHARS`; the harness
passes its values explicitly.

| Configuration | recall@4 | term_hit@4 | term_hit@6 |
|---|---:|---:|---:|
| Char chunks 1500/100, 10k chars/file cap, vector | 12/14 (85.7%) | — | — |
| Token chunks 240/30, 10k chars/file cap, vector | 12/14 (85.7%) | — | — |
| Token chunks 240/30, 10k chars/file cap, hybrid | 13/14 (92.9%) | — | — |
| Token chunks 240/30, 60k chars/file cap, vector | 13/14 (92.9%) | 9/14 (64.3%) | 11/14 (78.6%) |
| **Token chunks 240/30, 60k chars/file cap, hybrid** | **14/14** | **10/14 (71.4%)** | 10/14 (71.4%) |
| + MS MARCO reranker, 20 candidates | 12/14 (85.7%) | 10/14 (71.4%) | 11/14 (78.6%) |
| + Jina reranker, 20 candidates | 11/14 (78.6%) | 9/14 (64.3%) | 12/14 (85.7%) |
| + Jina reranker, 10 candidates | 12/14 (85.7%) | 10/14 (71.4%) | 11/14 (78.6%) |

Saved runs: `baseline.json`, `token-chunking.json`, `hybrid-rrf.json`,
`vector-60k.json`, `hybrid-rrf-60k.json`.

The baseline row was captured before token-aware chunking landed; current
code always uses the shared token-aware splitter. The saved JSON preserves
the original 1500/100 character-chunk config.

## What changed, step by step

1. **Token-aware chunking (240/30) fixed truncation, not ranking.**
   MiniLM reads 256 tokens, while 1500-character code chunks are often
   350–500 tokens. The model was silently ignoring the tail of every chunk.
   Recall@4 stayed at 12/14; recall@1 dropped from 9/14 to 7/14 because
   smaller chunks dilute the top result. Correctness fix, flat aggregate.
2. **Raising the per-file cap fixed a corpus bug in the eval.** `src/requests/models.py`
   is 41k characters and `class Response` starts at character 24,693, so the
   old 10k cap never ingested the class the question asked about. With the
   eval's 60k per-file cap, the file-level recall@4 for vector retrieval
   moved from 12/14 to 13/14. Production keeps 10k by default for Gemini
   quota; `REPOSAGE_MAX_CHARS_PER_FILE=60000` opts into the larger cap.
3. **Hybrid BM25 + RRF was the real ranking win.** Exact identifiers such as
   `HTTPBasicAuth`, `LookupDict`, and `basestring` are BM25's strength;
   paraphrase is the vector model's. Fusing the two ranked lists with RRF
   (k=60) moved file-level recall@4 to 14/14 and `term_hit@4` from 9/14 to
   10/14. `term_hit@6` dipped from 11/14 to 10/14, so hybrid is not
   uniformly better at every cutoff.
4. **Reranking was measured, then dropped.** MS MARCO and Jina are general
   web-passage cross-encoders, not code models. At 20 candidates they
   reordered correct code chunks out of the top 4: recall@4 fell to 12/14
   and 11/14 respectively. Jina did improve `term_hit@6` to 12/14, so the
   result is a size-of-k tradeoff rather than "reranking doesn't work":
   it surfaces more answer-bearing text at k=6 while losing top-4 file
   precision. At 10 candidates Jina recovered recall@4 to 12/14 but gave up
   the `term_hit@6` gain. For a 512MB deployment, an extra 80–150MB ONNX
   model plus CPU reranking latency was not justified. On a 1GB+ target with
   latency headroom, it is worth re-testing.

## Caveats

- 14 questions, one repository. Not a benchmark; a regression test.
- The eval uses local MiniLM, not the app's Gemini embedding models. It
  isolates retrieval design (chunking, BM25, RRF, filtering), not the hosted
  embedding model's quality.
- It measures whether the right source material reaches the prompt. It does
  not measure answer faithfulness, hallucination rate, or end-to-end user
  satisfaction.
- The filename filter is unit-tested but not part of the 14-question set;
  those questions do not name files. It is a separate, deterministic feature.
