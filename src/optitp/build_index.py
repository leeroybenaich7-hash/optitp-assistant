"""Command line: scrape the guides, clean, chunk, embed and build the FAISS indexes.

    python -m optitp.build_index            # default index used by the app
    python -m optitp.build_index --all      # the 4 (embedding x chunking) indexes of notebook 03
"""
from __future__ import annotations

import argparse

from . import config
from .dataset import Corpus
from .embeddings import Embedder
from .vectorstore import FaissStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="build every embedding x chunking combination")
    args = parser.parse_args()

    corpus = Corpus.from_web(verbose=True)
    corpus.save()
    combos = ([(e, s) for e in config.EMBEDDING_MODELS for s in config.CHUNK_CONFIGS] if args.all
              else [(config.DEFAULT_EMBEDDING, config.DEFAULT_CHUNKING)])
    for emb, strategy in combos:
        store = FaissStore.build(corpus.chunks_df(strategy), Embedder(emb), strategy)
        path = store.save()
        print(f"index {emb}/{strategy}: {store.index.ntotal} chunks -> {path}")


if __name__ == "__main__":
    main()
