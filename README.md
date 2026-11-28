# RepoSage — GitHub Repo Intelligence

Chat with any public GitHub repo + Insights Dashboard. A compact RAG app whose retrieval pipeline was measured, not assumed.

**Deploy:** Render / HF Spaces — config in `render.yaml`; set `GOOGLE_API_KEY` (embeddings) and `OPENROUTER_API_KEY` (LLM).
**Stack:** Python, Flask, LangChain, ChromaDB, Gemini Embeddings (`gemini-embedding-2-preview` with fallback), OpenRouter (free chat models), rank-bm25, tiktoken, Bootstrap 5, Chart.js

### Features
- **Multi-language repo ingest:** Python, JS/TS, Java, Go, Rust, C/C++, Ruby, PHP, shell, HTML/CSS/SQL, and docs/config. Live defaults: 8 files, 10k chars/file, code-first selection, to stay inside free-tier Gemini embedding quota.
- **Token-aware chunking:** 240 tokens / 30 overlap, split on code boundaries (`class`, `def`, blank line) with `tiktoken`. Chunks stay under the embedding model's context limit instead of being silently truncated.
- **Hybrid retrieval:** Chroma vector search + in-memory BM25, fused with Reciprocal Rank Fusion (RRF, k=60). Handles both semantic questions and exact identifiers like `HTTPBasicAuth`.
- **Filename-aware filtering:** if a question names a file (`auth.py`, `src/requests/auth.py`), retrieval filters Chroma and BM25 to that source. Ambiguous or missing matches fall back to unfiltered hybrid search instead of guessing.
- **Grounded answers:** top-6 chunks, cited sources, 3 chat modes, and an LLM fallback chain. Retrieval runs once per request and the same context is reused across model fallbacks.
- **Insights Dashboard:** language pie chart, LOC, file table (func/class counts), TF-IDF top keywords.
- **README Auto-Summary:** 3-bullet LLM summary.
- **Shareable:** `/?repo=https://github.com/user/repo` + 3 demo repos + export chat.
- **Deployment-ready:** Flask + Gunicorn, free tier, session-isolated Chroma.

### Local Run
```bash
git clone https://github.com/your/repoSage
cd repoSage
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # add GOOGLE_API_KEY (embeddings) and OPENROUTER_API_KEY (LLM)
python app.py  # http://localhost:5000
```

### How It Works
1. `POST /ingest` → `src/repo_loader.py` downloads the repo zip, filters extensions/ignored dirs, selects code files first, and caps files/chars → `src/chunking.py` splits on code boundaries by token count → `src/vectorstore.py` embeds via Gemini (`gemini-embedding-2-preview`, fallback `gemini-embedding-001`) → Chroma + `chunks.jsonl`.
2. `POST /ask?mode` → `src/retrieval.py` builds BM25 over the persisted chunks, queries Chroma, fuses both ranked lists with RRF, and applies the filename filter when applicable → top-6 chunks → mode-specific `PromptTemplate` → `ChatOpenAI` (primary + fallbacks) → answer + sources.
3. `GET /stats` → `src/stats.py` language/LOC/function/class counts + TF-IDF keywords.

### Retrieval Quality (measured)

I built a small eval harness before changing retrieval, so each step below is a measured delta rather than a guess. Setup: `psf/requests` at commit `3c7baaa`, 50 files, 638 chunks, 14 hand-written questions. Embeddings: local ONNX `Xenova/all-MiniLM-L6-v2` (offline, deterministic, no API quota); retrieval: exact cosine over all chunks + BM25 over the same chunks. Production uses Gemini embeddings, so this isolates retrieval design rather than the hosted model.

**Production vs. eval caps (intentionally different):** the live app uses 8 files, 10k chars/file, and code-first file selection (`prioritize=True` in `src/repo_loader.py`; equal scores are broken by file size, then path) so the small cap does not fill with README/config files. The eval uses 50 files, 60k chars/file, and plain `os.walk` order (`prioritize=False`) so its locked corpus stays reproducible and broad enough to include every expected source. Both per-file and total caps are env-overridable (`REPOSAGE_MAX_FILES`, `REPOSAGE_MAX_CHARS_PER_FILE`, `REPOSAGE_MAX_TOTAL_CHARS`); the eval passes its values explicitly.

**Metrics**
- `recall@k` — at least one of the top-k retrieved chunks comes from an expected source file. File-level: "did the right file reach the prompt?"
- `term_hit@k` — at least one of the top-k chunks contains an expected identifier from that question (case-insensitive substring, e.g. `HTTPBasicAuth`, `class Response`). Chunk-level: catches "right file, wrong chunk." The identifiers are file-specific, so a hit is a strong signal that the right file's content was retrieved. Implementation note: it checks whether the identifier appears in any top-k chunk; it does not require that chunk to come from the expected source file, so it is a content-level signal rather than a formal source-AND-term conjunction.

| Configuration | recall@4 | term_hit@4 | term_hit@6 | |
|---|---:|---:|---:|---|
| Char chunks 1500/100, 10k chars/file cap, vector | 12/14 (85.7%) | — | — | baseline |
| Token chunks 240/30, 10k chars/file cap, vector | 12/14 (85.7%) | — | — | fixed truncation; recall flat |
| Token chunks 240/30, 10k chars/file cap, hybrid | 13/14 (92.9%) | — | — | BM25 + RRF helps |
| Token chunks 240/30, 60k chars/file cap, vector | 13/14 (92.9%) | 9/14 (64.3%) | 11/14 (78.6%) | fixed corpus truncation |
| **Token chunks 240/30, 60k chars/file cap, hybrid** | **14/14** | **10/14 (71.4%)** | 10/14 (71.4%) | **shipped** |
| + MS MARCO reranker, 20 candidates | 12/14 (85.7%) | 10/14 (71.4%) | 11/14 (78.6%) | not shipped |
| + Jina reranker, 20 candidates | 11/14 (78.6%) | 9/14 (64.3%) | 12/14 (85.7%) | not shipped |
| + Jina reranker, 10 candidates | 12/14 (85.7%) | 10/14 (71.4%) | 11/14 (78.6%) | not shipped |

**Read this as a 14-question regression test, not a benchmark.** `14/14` means zero misses on fourteen hand-curated questions for one repository — not universal 100% recall. One question moves the number by 7.1 percentage points. The harness and saved runs are in `eval/`.

**What the ablation showed**
- Token-aware chunking fixed a real bug (MiniLM reads 256 tokens; 1500-character code chunks overflowed), but recall@4 stayed flat. It was a correctness fix, not a ranking win.
- The bigger retrieval bug was corpus truncation: `src/requests/models.py` is 41k characters and `class Response` starts at character 24,693, so the old 10k-per-file cap never ingested it. The eval raises the cap to 60k and fixed that miss. Production keeps the 10k default for Gemini quota; set `REPOSAGE_MAX_CHARS_PER_FILE=60000` to opt into the larger cap at a higher embedding cost.
- Hybrid BM25 + RRF was the only change that moved file-level recall@4 to 14/14. BM25 handles exact identifiers; vectors handle paraphrase. It also improved `term_hit@4` (9/14 → 10/14), while `term_hit@6` dipped from 11/14 to 10/14 — another reminder that different cutoffs measure different things.
- The rerankers are general web-passage models, not code models. At 20 candidates they pushed correct code chunks out of the top 4 (MS MARCO 12/14, Jina 11/14). Jina improved `term_hit@6` to 12/14, so this is a size-of-k tradeoff, not "reranking doesn't work": it finds more answer-bearing text at k=6 while losing top-4 file precision. For a 512MB deployment, adding an 80–150MB ONNX model plus CPU reranking latency wasn't justified; the hybrid retriever already puts the right file in the top 4 in 14/14 cases. On a 1GB+ target with latency headroom, it is worth re-testing.
- The eval does **not** measure answer faithfulness or the production Gemini embedding model. It measures whether the right source material reaches the prompt — the precondition for a grounded answer.

### Resume Bullets
> - Built RepoSage, a Flask/LangChain RAG app over public GitHub repos with repo analytics (LOC/language/TF-IDF), 3 chat modes, cited answers, and session-isolated Chroma; deployed with Gunicorn.
> - Added token-aware chunking, hybrid BM25 + vector retrieval (RRF), and filename metadata filtering; built a recall@k / term_hit@k eval harness and used it to reject a cross-encoder reranker that hurt top-4 recall on a 512MB target.

### Future Work
- AST-aware chunking (tree-sitter) to keep function/class boundaries intact
- Query rewriting for multi-hop questions
- Private-repo OAuth and persistent multi-user storage (Qdrant/Postgres)
- A larger eval set across languages and repositories
