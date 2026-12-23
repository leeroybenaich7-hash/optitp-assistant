"""Sentence embeddings with pre-trained multilingual sentence-transformers.

Two models are compared:

* ``minilm`` — paraphrase-multilingual-MiniLM-L12-v2 (384 dims, symmetric);
* ``e5`` — intfloat/multilingual-e5-small (384 dims). E5 was trained with the
  prefixes ``"query: "`` and ``"passage: "``; forgetting them degrades results,
  so this class adds them automatically.

Vectors are L2-normalised, so the inner product equals the cosine similarity.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config


@lru_cache(maxsize=4)
def _load_model(name: str):
    # Imported lazily: loading torch/transformers takes a few seconds.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device="cpu")


class Embedder:
    """Encode queries and passages with one of ``config.EMBEDDING_MODELS``."""

    def __init__(self, key: str = config.DEFAULT_EMBEDDING) -> None:
        if key not in config.EMBEDDING_MODELS:
            raise KeyError(f"unknown embedding model {key!r}")
        self.key = key
        self.model_name = config.EMBEDDING_MODELS[key]
        self.uses_prefix = key == "e5"

    @property
    def model(self):
        return _load_model(self.model_name)

    @property
    def dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def _encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        vecs = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)
        return vecs.astype("float32")

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        """Embed user questions."""
        return self._encode([f"query: {t}" if self.uses_prefix else t for t in texts])

    def encode_passages(self, texts: list[str], cache_dir: Path | None = config.PROCESSED_DIR) -> np.ndarray:
        """Embed corpus chunks (cached on disk, keyed by model + content hash)."""
        texts = [f"passage: {t}" if self.uses_prefix else t for t in texts]
        digest = hashlib.md5(("\n\x00".join(texts) + self.model_name).encode("utf-8")).hexdigest()[:12]
        path = cache_dir / f"emb_{self.key}_{digest}.npy" if cache_dir else None
        if path is not None and path.exists():
            return np.load(path)
        vecs = self._encode(texts)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, vecs)
        return vecs
