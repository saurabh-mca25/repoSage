import json
import os
import shutil
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import ChatOpenAI

# Production embeddings: Gemini (free tier). OpenRouter is used only for the
# answer-generation LLM in get_llm(); it is not the embedding provider.
EMBED_MODEL = "gemini-embedding-2-preview"
EMBED_FALLBACK = "gemini-embedding-001"

PROMPTS = {
    "ask": """You are a GitHub repository expert. Use the following context (mix of code and markdown) to answer.
- Markdown files: parse tables, headers, lists correctly.
- Code files: pay attention to function/class definitions, not just README.
- If answer is not present, say "I don't know based on the repository."
- Always cite sources like [filename] for every fact.
- IMPORTANT: The "Source:" labels in the context are repository file names (e.g. "src/main.py"), NOT filesystem paths on this machine. Never try to open/verify/locate these files on a local disk, and never claim a file "does not exist" or report "No such file or directory" — they are relative paths inside the analyzed repository.
- When asked "how many files", "how many total files", or similar counts, use the provided "Repository statistics" below if available; otherwise count the distinct Source: filenames in the context and say it's an upper bound.

Repository statistics (authoritative for counts):
{stats}

Context:
{context}

Question:
{question}

Answer (with citations):""",
    "explain": """You are a code explainer. Use the repository context (code + markdown) to explain.
- Explain code line-by-line if asked about a file, keep markdown structure.
- Preserve code formatting by matching the source language's code fence (e.g. ```python for .py, ```cpp for .cpp/.h, ```java, ```go, ```js, ```ts, etc.).
- If context is insufficient, say what's missing and which file would contain it.
- IMPORTANT: "Source:" labels are repository file names, not machine filesystem paths. Do not attempt to open or verify them on disk.

Context:
{context}

Request:
{question}

Explanation:""",
    "docs": """You are a documentation generator. Given repository context, generate clean documentation / docstring / README section.
Include purpose, parameters, usage example. Use markdown formatting. Preserve code fences using the source language (```python, ```cpp, ```java, ```go, ```js, etc.).
- "Source:" labels are repository file names, not machine filesystem paths.

Context:
{context}

Request:
{question}

Documentation:"""
}

def get_embeddings(model=None):
    """Gemini embeddings, with the older model as a quota fallback."""
    model = model or EMBED_MODEL
    try:
        return GoogleGenerativeAIEmbeddings(model=model)
    except Exception:
        return GoogleGenerativeAIEmbeddings(model=EMBED_FALLBACK)

def build_vectorstore(documents, persist_dir):
    """Chunk + embed documents into Chroma at persist_dir. Returns vectorstore."""
    from src.chunking import split_documents

    # Token-aware, code-aware splitter (shared with eval/run_eval.py).
    chunks = split_documents(documents)
    # clean old
    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)
    os.makedirs(persist_dir, exist_ok=True)
    # Persist the exact chunks next to Chroma so BM25 can be rebuilt on load
    # without re-splitting or guessing at Chroma's internal ordering.
    with open(os.path.join(persist_dir, "chunks.jsonl"), "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(
                json.dumps(
                    {
                        "page_content": chunk.page_content,
                        "metadata": chunk.metadata,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    embeddings = get_embeddings()
    vector_db = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
    # batch add to respect quota (free tier 100 req/min)
    batch_size = 80
    import time, re
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        # retry with backoff on 429
        for attempt in range(3):
            try:
                vector_db.add_documents(batch)
                break
            except Exception as e:
                msg = str(e)
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    # parse retry delay
                    m = re.search(r"retry in (\d+\.?\d*)s", msg)
                    delay = int(float(m.group(1)) + 2) if m else 60
                    print(f"Quota hit, sleeping {delay}s (attempt {attempt+1})")
                    time.sleep(delay)
                    if attempt == 2:
                        raise
                else:
                    raise
        if i + batch_size < len(chunks):
            time.sleep(5)  # small gap
    return vector_db, len(documents), len(chunks)

def load_vectorstore(persist_dir):
    embeddings = get_embeddings()
    return Chroma(persist_directory=persist_dir, embedding_function=embeddings)


def load_chunks(persist_dir):
    """Load the persisted chunk list written by build_vectorstore."""
    path = os.path.join(persist_dir, "chunks.jsonl")
    if not os.path.exists(path):
        return []
    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            chunks.append(
                Document(
                    page_content=payload["page_content"],
                    metadata=payload.get("metadata", {}),
                )
            )
    return chunks


def build_hybrid_retriever(vectorstore, persist_dir, candidate_k=20, rrf_k=60):
    """Build the production retriever: vector + BM25, fused with RRF."""
    from src.retrieval import HybridRetriever

    return HybridRetriever(
        vectorstore,
        load_chunks(persist_dir),
        candidate_k=candidate_k,
        rrf_k=rrf_k,
    )


def format_docs(docs):
    out = []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        out.append(f"Source: {src}\nContent:\n{d.page_content}")
    return "\n\n---\n\n".join(out)


def format_stats(stats):
    if not stats:
        return "Not provided."
    lines = [f"- Total files: {stats.get('total_files', 'unknown')}"]
    lang = stats.get("lang_counter") or {}
    if lang:
        lang_str = ", ".join(f"{k}: {v}" for k, v in lang.items())
        lines.append(f"- Files by language: {lang_str}")
    rows = stats.get("file_rows") or []
    if rows:
        lines.append("- All files in repository:")
        for r in rows:
            lines.append(f"    - {r.get('source')} ({r.get('loc', '?')} LOC)")
    return "\n".join(lines)


def get_llm(model_id=None):
    return ChatOpenAI(
        model=model_id or "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
        api_key=os.getenv("OPENROUTER_API_KEY", "").strip().strip('"').strip("'"),
        base_url="https://openrouter.ai/api/v1",
        temperature=0.2,
        timeout=60,
    )


def answer_question(question, docs, mode="ask", model_id=None, stats=None):
    """Answer from already-retrieved docs.

    Retrieval happens once in the caller; this function only formats the
    prompt and calls the LLM. That avoids the old double-retrieval path.
    """
    template = PROMPTS.get(mode, PROMPTS["ask"])
    prompt = PromptTemplate.from_template(template)
    values = {"context": format_docs(docs), "question": question}
    if "stats" in prompt.input_variables:
        values["stats"] = format_stats(stats)
    return get_llm(model_id).invoke(prompt.format(**values))
