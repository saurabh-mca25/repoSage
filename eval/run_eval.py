#!/usr/bin/env python3
"""
RepoSage retrieval eval harness — recall@k and term_hit@k on a fixed set.

Usage (real run, needs internet once to fetch the ONNX model/tokenizer from
Hugging Face — this is a normal, standard download, not an API key):

    python eval/run_eval.py --repo-path /path/to/cloned/psf-requests

Usage (plumbing-only dry run, no network/model needed — proves the harness
itself works, does NOT produce a meaningful retrieval-quality number):

    python eval/run_eval.py --repo-path /path/to/cloned/psf-requests --mock

What it measures: for each hand-written question in eval/dataset.py, does the
expected source file appear among the top-k retrieved chunks (recall@k), and
does an expected identifier appear in the retrieved text (term_hit@k)? Both
are retrieval-only metrics: no LLM call, no API cost. They say nothing about
whether the final LLM answer is good; they measure whether the right source
material reached the prompt, which is the precondition for a good answer.

Retrieval can be vector-only (exact cosine) or hybrid (cosine + BM25 fused
with RRF). The optional --rerank flag adds a local ONNX cross-encoder for
ablation runs.

Design note: uses exact brute-force cosine similarity (numpy), not Chroma's
approximate HNSW index. At this corpus size (several hundred chunks) exact
search is instant and removes "did ANN approximation miss it" as a confound —
the eval measures the embedding model's retrieval quality, not the index's.
The live app still uses Chroma for the real multi-session deployment, where
an ANN index earns its keep at larger scale.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from repo_loader import load_repo_documents  # noqa: E402
from chunking import CHUNK_OVERLAP_TOKENS, CHUNK_TOKENS, split_documents  # noqa: E402
from retrieval import BM25Index, rrf_fuse  # noqa: E402
from dataset import EVAL_SET  # noqa: E402

K_VALUES = [1, 2, 4, 6, 8]


class MockEmbeddings:
    """Deterministic hash-based fake embeddings — NOT semantic.

    Only exists so the harness (loader -> chunker -> embed -> retrieve ->
    score) can be verified to run end-to-end without network access or a
    real model. Recall numbers from this backend are not a quality signal:
    do not report them as retrieval-quality results.
    """

    DIM = 384

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.DIM, dtype=np.float64)
        for tok in text.lower().split():
            # hashlib, not built-in hash(): Python randomizes hash() per
            # process, which would make the "deterministic" mock non-deterministic.
            digest = hashlib.md5(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.DIM
            v[idx] += 1.0
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    def embed_documents(self, texts):
        return [self._vec(t).tolist() for t in texts]

    def embed_query(self, text):
        return self._vec(text).tolist()


def build_embedder(use_mock: bool):
    if use_mock:
        print("[eval] Using MOCK embeddings — plumbing check only, NOT a real quality number.\n")
        return MockEmbeddings()
    from onnx_embeddings import ONNXEmbeddings  # local import: only needed for real runs
    print("[eval] Loading local ONNX embedding model (first run downloads ~90MB, then cached)...")
    print(
        f"[eval] Chunks are token-aware ({CHUNK_TOKENS} tokens / "
        f"{CHUNK_OVERLAP_TOKENS} overlap), below MiniLM's 256-token limit.\n"
    )
    return ONNXEmbeddings()


def sanity_check_dataset(loaded_sources: set[str]):
    missing = []
    for item in EVAL_SET:
        for src in item["expected_sources"]:
            if src not in loaded_sources:
                missing.append((item["question"], src))
    if missing:
        print("DATASET/LOADER MISMATCH — these expected_sources were not found among loaded docs:")
        for q, src in missing:
            print(f"  - {src!r} (question: {q!r})")
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-path", required=True, help="Path to a local checkout of psf/requests")
    ap.add_argument("--mock", action="store_true", help="Use fake embeddings, no network/model needed")
    ap.add_argument(
        "--retriever",
        choices=["vector", "hybrid"],
        default="hybrid",
        help="vector = cosine only; hybrid = cosine + BM25 fused with RRF",
    )
    ap.add_argument(
        "--candidate-k",
        type=int,
        default=20,
        help="chunks retrieved from each retriever before fusion",
    )
    ap.add_argument(
        "--rrf-k",
        type=int,
        default=60,
        help="RRF rank constant (60 is the standard default)",
    )
    ap.add_argument(
        "--rerank",
        action="store_true",
        help="Rerank the fused candidates with a local ONNX cross-encoder",
    )
    ap.add_argument(
        "--rerank-candidates",
        type=int,
        default=20,
        help="how many fused candidates to send to the reranker",
    )
    ap.add_argument(
        "--rerank-model",
        default="Xenova/ms-marco-MiniLM-L-6-v2",
        help="fastembed cross-encoder model name",
    )
    args = ap.parse_args()

    # 50, not 40: on psf/requests, src/requests/adapters.py is file #45 in
    # walk order, so a 40-file cap silently drops it and the dataset sanity
    # check below aborts. 50 keeps every expected source in the corpus.
    docs = load_repo_documents(
        args.repo_path,
        max_files=50,
        max_chars_per_file=60_000,
        max_total_chars=1_500_000,
        # Eval-only: keep plain walk order so the locked corpus is
        # reproducible. The live app uses prioritize=True (code first).
        prioritize=False,
    )
    print(f"[eval] Loaded {len(docs)} files from {args.repo_path}")

    loaded_sources = {d.metadata["source"] for d in docs}
    sanity_check_dataset(loaded_sources)
    print("[eval] Dataset sanity check passed: all expected_sources exist among loaded files.\n")

    chunks = split_documents(docs)
    print(
        f"[eval] Split into {len(chunks)} chunks "
        f"(size={CHUNK_TOKENS} tokens, overlap={CHUNK_OVERLAP_TOKENS})\n"
    )

    embedder = build_embedder(args.mock)

    chunk_texts = [c.page_content for c in chunks]
    chunk_vecs = np.array(embedder.embed_documents(chunk_texts))

    bm25 = BM25Index(chunks) if args.retriever == "hybrid" else None
    reranker = None
    if args.rerank:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        print(f"[eval] Loading ONNX cross-encoder reranker ({args.rerank_model})...")
        reranker = TextCrossEncoder(model_name=args.rerank_model)
    print(
        f"[eval] Retriever={args.retriever}  candidate_k={args.candidate_k}  "
        f"rrf_k={args.rrf_k}  rerank={args.rerank}\n"
    )

    hits_at_k = {k: 0 for k in K_VALUES}
    term_hits_at_k = {k: 0 for k in K_VALUES}
    max_k = max(K_VALUES)

    print(f"{'Question':<70} {'Top-1 source':<30} {'Source@k':<18} {'Term@k'}")
    print("-" * 150)

    for item in EVAL_SET:
        q_vec = np.array(embedder.embed_query(item["question"]))
        sims = chunk_vecs @ q_vec  # cosine similarity (vectors are normalized)
        ranked_idx = np.argsort(-sims)
        vector_ranked = [chunks[i] for i in ranked_idx[: args.candidate_k]]

        if bm25 is not None:
            bm25_ranked = bm25.search(item["question"], k=args.candidate_k)
            candidates = rrf_fuse(
                [vector_ranked, bm25_ranked],
                k=args.rrf_k,
                top_n=max_k * 3,
            )
        else:
            candidates = vector_ranked

        if reranker is not None:
            pool = candidates[: args.rerank_candidates]
            scores = list(
                reranker.rerank(
                    item["question"],
                    [doc.page_content for doc in pool],
                )
            )
            candidates = [
                doc
                for _, doc in sorted(
                    zip(scores, pool), key=lambda pair: pair[0], reverse=True
                )
            ]

        seen_sources = []
        for doc in candidates:
            src = doc.metadata["source"]
            if src not in seen_sources:
                seen_sources.append(src)
            if len(seen_sources) >= max_k:
                break

        expected = set(item["expected_sources"])
        found_at = None
        for rank, src in enumerate(seen_sources, start=1):
            if src in expected:
                found_at = rank
                break

        terms = [t.lower() for t in item.get("expected_terms", [])]
        term_found_at = None
        if terms:
            for rank, doc in enumerate(candidates, start=1):
                text = doc.page_content.lower()
                if any(term in text for term in terms):
                    term_found_at = rank
                    break

        for k in K_VALUES:
            if found_at is not None and found_at <= k:
                hits_at_k[k] += 1
            if term_found_at is not None and term_found_at <= k:
                term_hits_at_k[k] += 1

        top1 = seen_sources[0] if seen_sources else "(none)"
        found_str = f"rank {found_at}" if found_at else "NOT in top-%d" % max_k
        term_str = f"rank {term_found_at}" if term_found_at else "NOT in top-%d" % max_k
        print(f"{item['question'][:68]:<70} {top1:<30} {found_str:<18} {term_str}")

    n = len(EVAL_SET)
    print("\n=== Recall@k summary ===")
    for k in K_VALUES:
        pct = 100.0 * hits_at_k[k] / n
        print(f"  recall@{k}: {hits_at_k[k]}/{n}  ({pct:.1f}%)")

    print("\n=== Term-hit@k summary ===")
    for k in K_VALUES:
        pct = 100.0 * term_hits_at_k[k] / n
        print(f"  term_hit@{k}: {term_hits_at_k[k]}/{n}  ({pct:.1f}%)")

    if args.mock:
        print("\n[!] These numbers used MOCK embeddings. Re-run without --mock for a real baseline.")


if __name__ == "__main__":
    main()
