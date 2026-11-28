"""Unit tests for the retrieval primitives — no model downloads required."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.retrieval import (  # noqa: E402
    BM25Index,
    HybridRetriever,
    resolve_source_filter,
    rrf_fuse,
    tokenize_code,
)


class Doc:
    def __init__(self, text: str, source: str):
        self.page_content = text
        self.metadata = {"source": source}


class TokenizeTests(unittest.TestCase):
    def test_snake_case_keeps_full_token_and_parts(self):
        tokens = tokenize_code("get_user_id")
        self.assertIn("get_user_id", tokens)
        self.assertIn("user", tokens)
        self.assertIn("id", tokens)

    def test_camel_case_keeps_full_token_and_parts(self):
        tokens = tokenize_code("HTTPBasicAuth")
        self.assertIn("httpbasicauth", tokens)
        self.assertIn("http", tokens)
        self.assertIn("basic", tokens)
        self.assertIn("auth", tokens)


class SourceFilterTests(unittest.TestCase):
    sources = ["src/requests/auth.py", "src/requests/sessions.py"]

    def test_exact_path(self):
        self.assertEqual(
            resolve_source_filter("explain src/requests/auth.py", self.sources),
            "src/requests/auth.py",
        )

    def test_basename(self):
        self.assertEqual(
            resolve_source_filter("explain auth.py", self.sources),
            "src/requests/auth.py",
        )

    def test_no_filename(self):
        self.assertIsNone(resolve_source_filter("how does auth work?", self.sources))

    def test_ambiguous_basename_falls_back(self):
        sources = ["a/auth.py", "b/auth.py"]
        self.assertIsNone(resolve_source_filter("explain auth.py", sources))


class FusionTests(unittest.TestCase):
    def test_document_in_both_lists_wins(self):
        a = Doc("a", "a.py")
        b = Doc("b", "b.py")
        c = Doc("c", "c.py")
        fused = rrf_fuse([[a, b], [b, c]])
        self.assertEqual(fused[0].metadata["source"], "b.py")


class FakeVectorStore:
    """Minimal stand-in for Chroma; records the filter it receives."""

    def __init__(self, docs):
        self.docs = docs
        self.filters = []

    def similarity_search(self, query, k=4, filter=None):
        self.filters.append(filter)
        docs = self.docs
        if filter is not None:
            source = filter["source"]["$eq"]
            docs = [d for d in docs if d.metadata.get("source") == source]
        return docs[:k]


class HybridRetrieverTests(unittest.TestCase):
    def test_filename_filter_applies_to_both_retrievers(self):
        docs = [
            Doc("class HTTPBasicAuth(AuthBase): pass", "src/requests/auth.py"),
            Doc("class Session: pass", "src/requests/sessions.py"),
        ]
        store = FakeVectorStore(docs)
        retriever = HybridRetriever(store, docs)
        results = retriever.retrieve("explain src/requests/auth.py", k=1)
        self.assertEqual(
            store.filters[0],
            {"source": {"$eq": "src/requests/auth.py"}},
        )
        self.assertEqual(results[0].metadata["source"], "src/requests/auth.py")

    def test_falls_back_to_unfiltered_when_filter_is_too_narrow(self):
        docs = [
            Doc("unrelated text", "src/requests/auth.py"),
            Doc("class Session: pass", "src/requests/sessions.py"),
            Doc("class Response: pass", "src/requests/models.py"),
        ]
        store = FakeVectorStore(docs)
        retriever = HybridRetriever(store, docs)
        results = retriever.retrieve("explain auth.py", k=3)
        sources = [d.metadata["source"] for d in results]
        self.assertIn("src/requests/auth.py", sources)
        self.assertIn("src/requests/sessions.py", sources)
        self.assertEqual(len(results), 3)


class BM25Tests(unittest.TestCase):
    def test_exact_identifier_match(self):
        docs = [
            Doc("class HTTPBasicAuth(AuthBase): pass", "auth.py"),
            Doc("class Session: pass", "sessions.py"),
        ]
        index = BM25Index(docs)
        results = index.search("HTTPBasicAuth", k=1)
        self.assertEqual(results[0].metadata["source"], "auth.py")

    def test_source_filter(self):
        docs = [
            Doc("class HTTPBasicAuth(AuthBase): pass", "auth.py"),
            Doc("class Session: pass", "sessions.py"),
        ]
        index = BM25Index(docs)
        results = index.search("class", k=5, source_filter="sessions.py")
        self.assertEqual([d.metadata["source"] for d in results], ["sessions.py"])


if __name__ == "__main__":
    unittest.main()
