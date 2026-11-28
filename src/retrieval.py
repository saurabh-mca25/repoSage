"""Retrieval building blocks shared by the app and the eval harness.

The vector store is good at semantic matches ("where is auth handled?") but
weak on exact identifiers ("BM25Okapi", "HTTPBasicAuth", "adapters.py").
BM25 is the opposite. Running both and fusing their ranked lists with
Reciprocal Rank Fusion (RRF) is cheap, deterministic, and needs no extra
model or API call.
"""
from __future__ import annotations

import hashlib
import os
import re
from typing import Iterable, Sequence

from rank_bm25 import BM25Okapi

# Identifiers, numbers, and dotted path segments. Punctuation is ignored.
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_ACRONYM_BOUNDARY = re.compile(r"(?<=[A-Z])(?=[A-Z][a-z])")
_SNAKE_BOUNDARY = re.compile(r"[_\-]+")
_FILENAME_RE = re.compile(
    r"[\w./-]+\.(?:py|pyw|c|h|cpp|hpp|cc|cxx|hh|java|kt|go|rs|cs|swift|scala|"
    r"js|jsx|ts|tsx|rb|php|sh|html|css|sql|md|mdx|txt|rst|json|yaml|yml|"
    r"toml|cfg|ini|ipynb)\b",
    re.IGNORECASE,
)


def tokenize_code(text: str) -> list[str]:
    """Tokenize source text for BM25, preserving identifier sub-words.

    ``get_user_id`` becomes ``get_user_id``, ``get``, ``user``, ``id`` and
    ``HTTPBasicAuth`` becomes ``httpbasicauth``, ``http``, ``basic``,
    ``auth``. The full token keeps exact-match signal; the sub-words help
    natural-language questions line up with code identifiers.
    """
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        lowered = raw.lower()
        tokens.append(lowered)
        for part in _SNAKE_BOUNDARY.split(raw):
            if not part:
                continue
            spaced = _ACRONYM_BOUNDARY.sub(" ", part)
            for piece in spaced.split():
                for sub in _CAMEL_BOUNDARY.split(piece):
                    sub = sub.lower()
                    if sub and sub != lowered:
                        tokens.append(sub)
    return tokens


def chunk_key(document) -> str:
    """Stable identity for a chunk across vector and BM25 result lists."""
    source = str(document.metadata.get("source", ""))
    digest = hashlib.sha1(
        f"{source}\0{document.page_content}".encode("utf-8")
    ).hexdigest()
    return digest


class BM25Index:
    """In-memory BM25 index over the same chunks stored in Chroma."""

    def __init__(self, documents: Sequence):
        self.documents = list(documents)
        self._corpus = [tokenize_code(d.page_content) for d in self.documents]
        self._bm25 = BM25Okapi(self._corpus) if self._corpus else None

    def search(
        self,
        query: str,
        k: int = 10,
        source_filter: str | None = None,
    ) -> list:
        """Return the top-k documents by BM25 score, best first.

        ``source_filter`` keeps only chunks from one repository file. The
        caller is responsible for falling back to unfiltered results if the
        filter yields too few chunks.
        """
        if self._bm25 is None:
            return []
        query_tokens = tokenize_code(query)
        if not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        positive = []
        fallback = []
        for idx in ranked:
            if source_filter is not None:
                source = self.documents[idx].metadata.get("source")
                if source != source_filter:
                    continue
            if scores[idx] > 0:
                positive.append(self.documents[idx])
            elif len(fallback) < k:
                # BM25Okapi's IDF can be zero/negative on tiny corpora. Keep
                # a fallback so a small repo still returns candidates instead
                # of an empty context.
                fallback.append(self.documents[idx])
            if len(positive) >= k:
                break
        return positive[:k] if positive else fallback[:k]


def rrf_fuse(
    ranked_lists: Iterable[Sequence],
    *,
    k: int = 60,
    top_n: int | None = None,
) -> list:
    """Fuse ranked document lists with Reciprocal Rank Fusion.

    ``score(doc) = sum(1 / (k + rank))`` across lists, with 1-based ranks.
    ``k=60`` is the standard RRF constant from the original paper; it keeps
    one retriever from dominating just because it returned a result first.
    """
    scores: dict[str, float] = {}
    documents: dict[str, object] = {}
    for ranked in ranked_lists:
        for rank, document in enumerate(ranked, start=1):
            key = chunk_key(document)
            documents[key] = document
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if top_n is not None:
        ordered = ordered[:top_n]
    return [documents[key] for key, _ in ordered]


def resolve_source_filter(question: str, sources: Iterable[str]) -> str | None:
    """Resolve an explicit filename in the question to one repository path.

    Returns ``None`` when no filename is mentioned or when the mention is
    ambiguous (e.g. two files both named ``auth.py``). The caller then falls
    back to unfiltered retrieval rather than guessing.
    """
    source_list = list(sources)
    resolved: set[str] = set()
    for raw in _FILENAME_RE.findall(question):
        cleaned = raw.lstrip("./")
        exact = [s for s in source_list if s == cleaned]
        if len(exact) == 1:
            resolved.add(exact[0])
            continue
        suffix = [s for s in source_list if s.endswith("/" + cleaned)]
        if len(suffix) == 1:
            resolved.add(suffix[0])
            continue
        basename = os.path.basename(cleaned)
        by_basename = [s for s in source_list if os.path.basename(s) == basename]
        if len(by_basename) == 1:
            resolved.add(by_basename[0])
    if len(resolved) == 1:
        return next(iter(resolved))
    return None


class HybridRetriever:
    """Vector search + BM25, fused with RRF, with filename filtering.

    The retriever is deliberately small and dependency-light: it holds the
    already-built Chroma store and an in-memory BM25 index over the same
    chunks. No extra model, API call, or vector database is needed.
    """

    def __init__(
        self,
        vectorstore,
        chunks: Sequence,
        *,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ):
        self.vectorstore = vectorstore
        self.chunks = list(chunks)
        self.bm25 = BM25Index(self.chunks)
        self.sources = sorted(
            {str(d.metadata.get("source", "")) for d in self.chunks if d.metadata.get("source")}
        )
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    def _vector_search(self, question: str, source_filter: str | None = None) -> list:
        kwargs = {"k": self.candidate_k}
        if source_filter is not None:
            kwargs["filter"] = {"source": {"$eq": source_filter}}
        return self.vectorstore.similarity_search(question, **kwargs)

    def _bm25_search(self, question: str, source_filter: str | None = None) -> list:
        return self.bm25.search(
            question,
            k=self.candidate_k,
            source_filter=source_filter,
        )

    def retrieve(self, question: str, k: int = 6) -> list:
        source_filter = resolve_source_filter(question, self.sources)
        vector_docs = self._vector_search(question, source_filter)
        bm25_docs = self._bm25_search(question, source_filter)
        fused = rrf_fuse(
            [vector_docs, bm25_docs],
            k=self.rrf_k,
            top_n=k * 3,
        )

        # A filename mention should narrow the search, not empty it. If the
        # filtered path does not produce enough chunks, top up with the
        # unfiltered hybrid result.
        if source_filter is not None and len(fused) < k:
            unfiltered = rrf_fuse(
                [self._vector_search(question), self._bm25_search(question)],
                k=self.rrf_k,
                top_n=k * 3,
            )
            seen = {chunk_key(doc) for doc in fused}
            for doc in unfiltered:
                key = chunk_key(doc)
                if key not in seen:
                    fused.append(doc)
                    seen.add(key)
                if len(fused) >= k:
                    break

        return fused[:k]

    def invoke(self, question: str, **kwargs) -> list:
        return self.retrieve(question, k=kwargs.get("k", 6))
