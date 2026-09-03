import re
import os
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer

def compute_stats(documents):
    """Compute repo analytics from Document list."""
    total_files = len(documents)
    # extension distribution
    exts = [d.metadata.get("ext", "unknown") for d in documents]
    ext_counter = Counter(exts)
    # LOC
    total_loc = 0
    total_chars = 0
    file_rows = []
    for d in documents:
        content = d.page_content
        loc = content.count("\n") + 1
        chars = len(content)
        total_loc += loc
        total_chars += chars
        # count classes/funcs via regex
        funcs = len(re.findall(r"\bdef\s+\w+", content))
        classes = len(re.findall(r"\bclass\s+\w+", content))
        file_rows.append({
            "source": d.metadata.get("source", "unknown"),
            "ext": d.metadata.get("ext", ""),
            "loc": loc,
            "chars": chars,
            "funcs": funcs,
            "classes": classes
        })
    # language mapping
    lang_map = {".py": "Python", ".md": "Markdown", ".ipynb": "Notebook", ".txt": "Text", ".json": "JSON", ".yaml": "YAML", ".yml": "YAML"}
    lang_counter = Counter()
    for ext, cnt in ext_counter.items():
        lang = lang_map.get(ext, ext)
        lang_counter[lang] += cnt

    # TF-IDF top keywords overall (top 10)
    try:
        texts = [d.page_content[:5000] for d in documents]
        vec = TfidfVectorizer(max_features=1000, stop_words="english", max_df=0.85)
        X = vec.fit_transform(texts)
        # average tfidf across docs
        import numpy as np
        mean_scores = np.asarray(X.mean(axis=0)).ravel()
        terms = vec.get_feature_names_out()
        top_idx = mean_scores.argsort()[::-1][:10]
        top_keywords = [terms[i] for i in top_idx]
    except Exception:
        top_keywords = []

    return {
        "total_files": total_files,
        "total_loc": total_loc,
        "total_chars": total_chars,
        "ext_counter": dict(ext_counter),
        "lang_counter": dict(lang_counter),
        "file_rows": sorted(file_rows, key=lambda x: x["loc"], reverse=True)[:20],
        "top_keywords": top_keywords
    }

def summarize_readme(documents, llm=None):
    """Generate 3-bullet README summary if README exists."""
    readme_docs = [d for d in documents if "readme" in d.metadata.get("source","").lower()]
    if not readme_docs:
        return None
    content = readme_docs[0].page_content[:6000]
    if llm is None:
        # lazy import with fallback
        import os
        from langchain_openai import ChatOpenAI
        for mid in ["nvidia/nemotron-3.5-lightning:free","cohere/north-mini-code:free","minimax/minimax-m2.7:free"]:
            try:
                llm = ChatOpenAI(
                    model=mid,
                    api_key=os.getenv("OPENROUTER_API_KEY", "").strip().strip('"').strip("'"),
                    base_url="https://openrouter.ai/api/v1",
                    temperature=0.2,
                )
                # test
                llm.invoke("hi")
                break
            except:
                continue
        if llm is None:
            llm = ChatOpenAI(
                model="nvidia/nemotron-3.5-lightning:free",
                api_key=os.getenv("OPENROUTER_API_KEY", "").strip().strip('"').strip("'"),
                base_url="https://openrouter.ai/api/v1",
                temperature=0.2,
            )
    prompt = f"Summarize this README in 3 concise bullet points for a developer. Keep each bullet <25 words:\n\n{content}\n\nSummary:"
    try:
        resp = llm.invoke(prompt)
        text = resp.content if isinstance(resp.content, str) else "".join([b["text"] for b in resp.content if b.get("type")=="text"])
        return text.strip()
    except Exception as e:
        return f"README found: {readable_err(e)}"

def readable_err(e):
    return str(e)[:200]
