# RepoSage — GitHub Repo Intelligence

Chat with any public GitHub repo + Insights Dashboard. Beginner-friendly RAG for Data Science portfolio.

**Live Demo:** `https://your-render-url.onrender.com` (deploy via Render / HF Spaces)
**Stack:** Python, Flask, LangChain, Gemini Embeddings (`gemini-embedding-2-preview` with fallback), ChromaDB, OpenRouter (free models `nvidia/nemotron-3-nano-omni:free` + fallbacks), Bootstrap 5, Chart.js

### Features (Unique & Standalone)
- **Multi-file RAG:** Ingest any public repo (`.py`, `.md`, `.ipynb`, `.txt`) via zip download, max 8 files, chunk `1500/100`, cited answers `k=4`
- **Insights Dashboard:** Language pie chart, LOC, file table (func/class counts), TF-IDF top keywords
- **README Auto-Summary:** 3-bullet LLM summary
- **3 Chat Modes:** Ask Anything / Explain Code (beginner) / Generate Docs
- **Shareable:** `/?repo=https://github.com/user/repo` + 3 demo repos + Export chat
- **Deployed:** Flask + Gunicorn, free tier, session-isolated Chroma

### Local Run
```bash
git clone https://github.com/your/repoSage
cd repoSage
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # add GOOGLE_API_KEY and OPENROUTER_API_KEY
python app.py  # http://localhost:5000
```

### How It Works
1. `POST /ingest` → `src/repo_loader.py` download zip → filter → `TextLoader` per file → `src/vectorstore.py` chunk → embed → Chroma
2. `POST /ask?mode` → retriever → `PromptTemplate` (3 modes) → `ChatOpenAI` → answer + sources
3. `GET /stats` → `src/stats.py` counts + TF-IDF

### Resume Bullet
> Built end-to-end multi-document RAG over GitHub repos with metadata-aware retrieval, repo analytics (LOC/language/TF-IDF), and 3 LLM chat modes. Deployed Flask/Bootstrap app on Render with session-isolated vector stores.

### Future Work
- AST splitting for code, reranking, private repo OAuth, Qdrant cloud
