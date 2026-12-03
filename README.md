# RepoSage

Chat with any public GitHub repository, and see simple stats about it.

RepoSage downloads a repo, splits the code into small pieces, and finds the pieces most relevant to your question. It sends those pieces to an LLM, which answers using only that code and shows its sources.

**Stack:** Python, Flask, LangChain, ChromaDB, Gemini embeddings, OpenRouter (free chat models), rank-bm25, tiktoken, Bootstrap 5, Chart.js

## Features

- **Chat with a repo:** ask questions and get answers with cited source files. There are 3 chat modes: Q&A, beginner-friendly code explanation, and doc generation.
- **Separate storage per session:** each session gets its own Chroma store, so repos don't mix between users.
- **Insights dashboard:** language pie chart, lines of code, file table (function and class counts), and top keywords (TF-IDF).
- **README summary:** a 3-bullet summary of the repo's README.
- **Shareable links:** `/?repo=https://github.com/user/repo`, plus 3 demo repos and chat export.

## How it works

**1. Ingest** (`POST /ingest`)
1. `src/repo_loader.py` downloads the repo as a zip, skips junk folders, and picks code files first.
2. `src/chunking.py` splits files into chunks of 240 tokens (30 overlap), preferring to cut at `class`, `def` or blank lines.
3. `src/vectorstore.py` turns each chunk into an embedding with Gemini and stores it in Chroma.

**2. Ask** (`POST /ask`)
1. `src/retrieval.py` searches two ways:
   - **Vector search** (Chroma) finds chunks with similar meaning.
   - **Keyword search** (BM25) finds exact words such as `HTTPBasicAuth`.
2. The two ranked lists are merged with Reciprocal Rank Fusion (RRF).
3. If the question names a file (e.g. `auth.py`), only that file is searched. If the match is unclear, it searches everything.
4. The top 6 chunks go into a prompt, and the LLM answers. If a model fails, it falls back to the next one.

**3. Stats** (`GET /stats`): `src/stats.py` computes the dashboard numbers.

## Run locally

```
git clone https://github.com/saurabh-mca25/repoSage
cd repoSage
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python app.py
```

Then open http://localhost:5000. Put these keys in `.env`:
- `GOOGLE_API_KEY` for embeddings
- `OPENROUTER_API_KEY` for the chat model

## Limits (on purpose)

The free tiers have quotas, so the live app only reads **8 files, 10k characters per file**. Large repos are only partly covered. You can raise this with `REPOSAGE_MAX_FILES`, `REPOSAGE_MAX_CHARS_PER_FILE` and `REPOSAGE_MAX_TOTAL_CHARS`, at the cost of more embedding usage.

## Testing the retrieval

Before changing the search, I wrote a small test to check whether each change helped. The test code is in `eval/`.

- **Setup:** the `psf/requests` repo, 14 hand-written questions, and a local embedding model (MiniLM) so it runs offline.
- **Metric:** `recall@4` asks whether the right file is in the top 4 chunks.

| Change | recall@4 |
| --- | --- |
| Vector search only (60k chars/file) | 13/14 |
| Vector + BM25 (hybrid) | **14/14** (this is what I ship) |
| Hybrid + a reranker model | 11–12/14 (not shipped) |

What I learned:
- **Big files were being cut off.** The 10k cap meant `class Response` in `models.py` was never read. Raising the cap in the test fixed that miss.
- **Hybrid search helped most.** Vectors handle meaning, BM25 handles exact names.
- **Token-based chunks fixed a bug but didn't change recall.** Long chunks were being silently cut off by the embedding model.
- **Rerankers didn't help here.** They also need 80–150MB more memory, which doesn't fit a 512MB host.

**This is a small regression test, not a benchmark.** It uses 14 questions on one repo, so one question is about 7 points. The test also uses different settings than the live app, and it does not check answer quality.

## Future work

- Split code by functions and classes using a parser (tree-sitter)
- Handle questions that need several steps
- Private repos and saved indexes for many users
- A bigger test across more repos and languages

## Resume Bullets

- Built an end-to-end RAG system over public GitHub repos (Flask, LangChain, ChromaDB, Gemini embeddings) with token-aware chunking, file-name-aware filtering and cited answers.
- Implemented hybrid retrieval (vector search + BM25 fused with Reciprocal Rank Fusion). In a 14-question eval harness I wrote, recall@4 rose from 12/14 to 14/14 after adding it and fixing a per-file cap that was cutting off key code.
- Added a repo analytics dashboard (LOC, language breakdown, TF-IDF keywords) and three LLM chat modes (Q&A, beginner-friendly code explanation, doc generation) with OpenRouter model fallbacks.
