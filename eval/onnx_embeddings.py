"""
Local, API-key-free embedding backend for RepoSage's eval harness (and
optionally the live app), using a small pre-exported ONNX sentence-embedding
model instead of calling Gemini over the network.

Why this exists: the eval harness needs to run repeatedly, for free, with
deterministic output, and without burning a hosted embedding API's free-tier
quota. A local ONNX model gives all four.

Model: Xenova/all-MiniLM-L6-v2 (a standard, widely-used, pre-exported ONNX
build of sentence-transformers/all-MiniLM-L6-v2 — 384-dim embeddings, ~90MB
quantized). Downloaded once via huggingface_hub and cached locally
(~/.cache/huggingface by default) on first use; fully offline after that.

Implements LangChain's Embeddings interface (embed_documents / embed_query)
so it's a drop-in replacement anywhere the codebase expects one — including
src/vectorstore.py's get_embeddings(), if you want to use it in the live app
too, not just eval.

NOTE ON SANDBOX LIMITATION: this file was written and reviewed in a cloud
sandbox whose network policy blocks huggingface.co (only pip/npm registries
and GitHub are reachable there), so the actual model download could not be
exercised end-to-end in that environment. The tokenization + ONNX inference +
mean-pooling + normalization recipe below is the standard, well-documented
approach for this exact model family — but run it locally once yourself
(see eval/run_eval.py) to confirm it in your own environment before trusting
the numbers.
"""
from __future__ import annotations

import numpy as np
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

try:
    import onnxruntime as ort
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "onnxruntime is required: pip install onnxruntime"
    ) from e

DEFAULT_MODEL_ID = "Xenova/all-MiniLM-L6-v2"
DEFAULT_ONNX_FILE = "onnx/model_quantized.onnx"
MAX_SEQ_LEN = 256


class ONNXEmbeddings:
    """LangChain-Embeddings-compatible local embedding backend."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, onnx_filename: str = DEFAULT_ONNX_FILE):
        self.model_id = model_id

        # Tokenizer: downloads tokenizer.json from the HF hub on first use,
        # then caches it locally — same cache dir huggingface_hub uses.
        self.tokenizer = Tokenizer.from_pretrained(model_id)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.tokenizer.enable_truncation(max_length=MAX_SEQ_LEN)

        # ONNX weights: downloaded once, cached locally by huggingface_hub.
        onnx_path = hf_hub_download(repo_id=model_id, filename=onnx_filename)
        self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self._input_names = {i.name for i in self.session.get_inputs()}

    def _run(self, texts: list[str]) -> np.ndarray:
        encodings = self.tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

        feed = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.zeros_like(input_ids)

        outputs = self.session.run(None, feed)
        token_embeddings = outputs[0]  # (batch, seq_len, hidden_dim)

        # Mean pooling over real (non-padding) tokens — the standard
        # sentence-transformers recipe for this model family.
        mask = attention_mask[..., None].astype(np.float32)
        summed = (token_embeddings * mask).sum(axis=1)
        counts = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
        pooled = summed / counts

        # L2-normalize so cosine similarity == dot product.
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        norms = np.clip(norms, a_min=1e-9, a_max=None)
        return pooled / norms

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._run(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._run([text])[0].tolist()
