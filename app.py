import os
import uuid
import shutil
import tempfile
import traceback
from flask import Flask, request, jsonify, render_template, session
from dotenv import load_dotenv

load_dotenv()

from src.repo_loader import download_repo, load_repo_documents, parse_github_url
from src.vectorstore import (
    answer_question,
    build_hybrid_retriever,
    build_vectorstore,
    load_vectorstore,
)
from src.stats import compute_stats, summarize_readme

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET", "repoSage-secret-key-change-me")
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# in-memory session -> persist_dir mapping
SESSION_DB = {}  # sid -> {persist_dir, repo, docs, stats, summary, chunks}

def get_sid():
    if "sid" not in session:
        session["sid"] = str(uuid.uuid4())[:8]
    return session["sid"]

@app.route("/")
def index():
    repo = request.args.get("repo", "")
    return render_template("index.html", repo=repo)

@app.route("/ingest", methods=["POST"])
def ingest():
    sid = get_sid()
    data = request.get_json() if request.is_json else request.form
    url = (data.get("url") or data.get("repo") or "").strip()
    if not url:
        return jsonify({"error": "GitHub URL required. Eg. https://github.com/user/repo"}), 400
    if not parse_github_url(url):
        return jsonify({"error": "Invalid GitHub URL. Use https://github.com/user/repo"}), 400

    # temp dir for download
    tmp_base = tempfile.mkdtemp(prefix=f"repoSage_{sid}_")
    try:
        root, repo_name = download_repo(url, tmp_base)
        docs = load_repo_documents(root)
        persist_dir = os.path.join(tempfile.gettempdir(), f"chroma_repoSage_{sid}")
        vector_db, n_docs, n_chunks = build_vectorstore(docs, persist_dir)
        stats = compute_stats(docs)
        # try summary
        try:
            summary = summarize_readme(docs)
        except Exception as e:
            summary = None

        SESSION_DB[sid] = {
            "persist_dir": persist_dir,
            "repo": repo_name,
            "url": url,
            "docs": docs,
            "stats": stats,
            "summary": summary,
            "n_docs": n_docs,
            "n_chunks": n_chunks
        }
        # cleanup tmp download (keep persist)
        shutil.rmtree(tmp_base, ignore_errors=True)
        return jsonify({
            "repo": repo_name,
            "url": url,
            "files": n_docs,
            "chunks": n_chunks,
            "stats": stats,
            "summary": summary,
            "persist_dir": persist_dir
        })
    except Exception as e:
        shutil.rmtree(tmp_base, ignore_errors=True)
        traceback.print_exc()
        msg = str(e)
        if any(k in msg.lower() for k in ("429", "resource_exhausted", "rate limit", "quota")):
            return jsonify({"error": "Too many requests right now (embedding quota reached). Please wait a minute and try reopening the repo."}), 429
        return jsonify({"error": "Could not open this repository. Please try again."}), 500

@app.route("/ask", methods=["POST"])
def ask():
    sid = get_sid()
    if sid not in SESSION_DB:
        return jsonify({"error": "No repo ingested yet. Please ingest a repo first."}), 400
    data = request.get_json()
    question = (data.get("question") or "").strip()
    mode = data.get("mode", "ask")
    if not question:
        return jsonify({"error": "Question required"}), 400
    if mode not in ["ask", "explain", "docs"]:
        mode = "ask"
    try:
        persist_dir = SESSION_DB[sid]["persist_dir"]
        stats = SESSION_DB[sid].get("stats")
        vectorstore = load_vectorstore(persist_dir)
        # Retrieve once, then reuse the same context across model fallbacks.
        # The old path ran retrieval twice (once for sources, once inside the
        # chain), doubling embedding calls and risking source/answer drift.
        retriever = build_hybrid_retriever(vectorstore, persist_dir)
        source_docs = retriever.invoke(question)
        # fallback LLM models
        fallback_models = [
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            "nvidia/nemotron-3.5-lightning:free",
            "cohere/north-mini-code:free",
            "minimax/minimax-m2.7:free"
        ]
        last_err = None
        response = None
        for model_id in fallback_models:
            try:
                response = answer_question(
                    question,
                    source_docs,
                    mode=mode,
                    model_id=model_id,
                    stats=stats,
                )
                break
            except Exception as e:
                last_err = e
                if "429" in str(e) or "502" in str(e) or "ResourceExhausted" in str(e) or "rate" in str(e).lower():
                    continue
                else:
                    raise
        if response is None:
            raise last_err if last_err else Exception("All LLM models overloaded, try again in 30s")
        if isinstance(response.content, list):
            answer = "".join(block["text"] for block in response.content if block.get("type")=="text")
        else:
            answer = response.content
        sources = [{"source": d.metadata.get("source","unknown"), "content": d.page_content[:600]} for d in source_docs]
        return jsonify({"answer": answer, "sources": sources, "mode": mode})
    except Exception as e:
        traceback.print_exc()
        msg = str(e)
        # Map common rate-limit / exhaustion errors to a clean 429 with a helpful message
        if any(k in msg.lower() for k in ("429", "resource_exhausted", "rate limit", "quota")):
            return jsonify({"error": "Too many requests right now. Please wait a minute and try again."}), 429
        if any(k in msg.lower() for k in ("timeout", "timed out", "apterror", "504", "502")):
            return jsonify({"error": "The service is temporarily unavailable. Please try again in a moment."}), 503
        return jsonify({"error": "Something went wrong while looking that up. Please try again."}), 500

@app.route("/stats", methods=["GET"])
def stats():
    sid = get_sid()
    if sid not in SESSION_DB:
        return jsonify({"error": "No repo ingested"}), 400
    return jsonify(SESSION_DB[sid]["stats"])

@app.route("/health")
def health():
    return jsonify({"status": "ok", "sessions": len(SESSION_DB)})

@app.route("/reset", methods=["POST"])
def reset():
    sid = get_sid()
    if sid in SESSION_DB:
        persist_dir = SESSION_DB[sid].get("persist_dir")
        if persist_dir and os.path.exists(persist_dir):
            shutil.rmtree(persist_dir, ignore_errors=True)
        del SESSION_DB[sid]
    session.clear()
    return jsonify({"status": "reset"})

if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    # debug False to avoid reloader loop in prod/test
    app.run(host="0.0.0.0", port=port, debug=False)
