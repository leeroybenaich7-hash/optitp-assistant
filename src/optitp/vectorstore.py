"""FAISS vector store: exact inner-product search on L2-normalised vectors
(= cosine similarity), saved to and loaded from disk."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

# torch MUST be imported before faiss: both bundle an OpenMP runtime and, on
# macOS, loading faiss's first makes later torch calls crash (segfault).
import torch  # noqa: F401  isort: skip
import faiss
import numpy as np
import pandas as pd

from . import config
from .embeddings import Embedder

# Exact search over a few hundred vectors is instantaneous on one thread, and a
# multi-threaded faiss search crashes after torch has used its own OpenMP pool.
faiss.omp_set_num_threads(1)


@dataclass
class SearchHit:
    """One retrieved chunk."""

    rank: int
    score: float
    chunk_id: str
    slug: str
    title: str
    url: str
    headings: str
    text: str


class FaissStore:
    """A ``faiss.IndexFlatIP`` plus the chunk metadata (a pandas DataFrame)."""

    def __init__(self, index: faiss.Index, meta: pd.DataFrame, embedder: Embedder, strategy: str) -> None:
        if index.ntotal != len(meta):
            raise ValueError("index and metadata sizes differ")
        self.index = index
        self.meta = meta.reset_index(drop=True)
        self.embedder = embedder
        self.strategy = strategy

    # ------------------------------------------------------------------ #
    @classmethod
    def build(cls, chunks_df: pd.DataFrame, embedder: Embedder, strategy: str) -> "FaissStore":
        """Embed every chunk and add it to a flat inner-product index."""
        vecs = embedder.encode_passages(chunks_df["text"].tolist())
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        return cls(index, chunks_df, embedder, strategy)

    @staticmethod
    def default_dir(embedding_key: str, strategy: str) -> Path:
        return config.INDEX_DIR / f"{embedding_key}_{strategy}"

    def save(self, directory: Path | None = None) -> Path:
        directory = directory or self.default_dir(self.embedder.key, self.strategy)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        self.meta.to_json(directory / "chunks.jsonl", orient="records", lines=True, force_ascii=False)
        (directory / "info.json").write_text(json.dumps({
            "embedding": self.embedder.key, "model": self.embedder.model_name,
            "strategy": self.strategy, "n_chunks": int(self.index.ntotal), "dim": int(self.index.d),
        }, indent=2))
        return directory

    @classmethod
    def load(cls, directory: Path) -> "FaissStore":
        info = json.loads((directory / "info.json").read_text())
        index = faiss.read_index(str(directory / "index.faiss"))
        meta = pd.read_json(directory / "chunks.jsonl", lines=True)
        return cls(index, meta, Embedder(info["embedding"]), info["strategy"])

    # ------------------------------------------------------------------ #
    def search_vectors(self, query_vecs: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Raw FAISS search: (scores, indices), each of shape (n_queries, k)."""
        return self.index.search(np.ascontiguousarray(query_vecs, dtype="float32"), k)

    def search(self, question: str, k: int = config.TOP_K) -> list[SearchHit]:
        """Return the ``k`` chunks most similar to ``question``."""
        scores, idx = self.search_vectors(self.embedder.encode_queries([question]), k)
        hits = []
        for rank, (s, i) in enumerate(zip(scores[0], idx[0]), start=1):
            if i < 0:
                continue
            row = self.meta.iloc[int(i)]
            hits.append(SearchHit(rank, float(s), row["chunk_id"], row["slug"], row["title"],
                                  row["url"], row["headings"], row["text"]))
        return hits
