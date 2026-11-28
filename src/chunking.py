"""Shared token-aware chunking for ingest and the eval harness.

Character-count chunking silently overflows the embedding model's context
window: a 1500-character code chunk is often 350-500 tokens, while
all-MiniLM-L6-v2 only reads 256. Counting tokens fixes that, and keeping the
splitter here means production ingest and eval measure the same thing.
"""
from __future__ import annotations

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

# all-MiniLM-L6-v2 truncates at 256 tokens including [CLS]/[SEP]. 240 leaves
# headroom and keeps chunks small enough that one file spans several focused
# chunks instead of one diluted blob.
CHUNK_TOKENS = 240
CHUNK_OVERLAP_TOKENS = 30

_ENCODING = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count tokens with the same encoding used by the splitter."""
    return len(_ENCODING.encode(text, disallowed_special=()))


def split_documents(documents):
    """Split documents on code-aware boundaries, measured in tokens."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_TOKENS,
        chunk_overlap=CHUNK_OVERLAP_TOKENS,
        length_function=count_tokens,
        separators=["\nclass ", "\ndef ", "\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(documents)
