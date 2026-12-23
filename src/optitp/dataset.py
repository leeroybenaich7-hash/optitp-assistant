"""Build the pandas DataFrames used everywhere: guides, sections and chunks."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from . import config
from .chunking import Chunk, Chunker
from .cleaning import CleanGuide, parse_guide
from .nlp import tokenize, word_count
from .scraper import GuideScraper


def _norm_hash(text: str) -> str:
    """Hash of the lower-cased token sequence: two texts that differ only by
    case, punctuation or spacing get the same hash (used for de-duplication)."""
    return hashlib.md5(" ".join(tokenize(text)).encode("utf-8")).hexdigest()


class Corpus:
    """The cleaned guide corpus and its tabular views.

    Example
    -------
    >>> corpus = Corpus.load_or_build()
    >>> corpus.guides_df.shape, corpus.sections_df.shape
    """

    def __init__(self, guides: list[CleanGuide]) -> None:
        self.guides = guides
        self.guides_df = self._guides_frame()
        self.sections_df, self.n_duplicate_sections = self._sections_frame()

    # ------------------------------------------------------------------ #
    @classmethod
    def from_web(cls, scraper: GuideScraper | None = None, verbose: bool = True) -> "Corpus":
        """Scrape (or read the cache of) all guides and clean them."""
        scraper = scraper or GuideScraper()
        pages = scraper.fetch_all(verbose=verbose)
        return cls([parse_guide(p.html, p.slug, p.url) for p in pages])

    @classmethod
    def load_or_build(cls, verbose: bool = False) -> "Corpus":
        """Alias used by the app and notebooks (the HTML cache makes it cheap)."""
        return cls.from_web(verbose=verbose)

    # ------------------------------------------------------------------ #
    def _guides_frame(self) -> pd.DataFrame:
        rows = []
        for g in self.guides:
            clean_words = word_count(g.text)
            rows.append({
                "slug": g.slug,
                "title": g.title,
                "url": g.url,
                "category": g.category,
                "topic": config.TOPIC_OF_GUIDE.get(g.slug, "unknown"),
                "published": pd.to_datetime(g.published),
                "updated": pd.to_datetime(g.updated),
                "n_sections": len(g.sections),
                "n_faq": sum(s.kind == "faq" for s in g.sections),
                "n_official_sources": g.n_official_sources,
                "raw_words": g.raw_words,
                "clean_words": clean_words,
            })
        df = pd.DataFrame(rows)
        df["boilerplate_share"] = 1 - df["clean_words"] / df["raw_words"]
        return df.sort_values("slug").reset_index(drop=True)

    def _sections_frame(self) -> tuple[pd.DataFrame, int]:
        rows = []
        for g in self.guides:
            for i, s in enumerate(g.sections):
                rows.append({
                    "slug": g.slug, "topic": config.TOPIC_OF_GUIDE.get(g.slug, "unknown"),
                    "section_idx": i, "kind": s.kind, "heading": s.heading,
                    "text": s.text, "n_words": word_count(s.text), "hash": _norm_hash(s.text),
                })
        df = pd.DataFrame(rows)
        before = len(df)
        df = df.drop_duplicates(subset="hash", keep="first").reset_index(drop=True)
        return df, before - len(df)

    # ------------------------------------------------------------------ #
    def chunks(self, strategy: str = config.DEFAULT_CHUNKING) -> list[Chunk]:
        """Chunk the corpus with one of the strategies of ``config.CHUNK_CONFIGS``."""
        return Chunker(**config.CHUNK_CONFIGS[strategy]).split_many(self.guides)

    def chunks_df(self, strategy: str = config.DEFAULT_CHUNKING, dedupe: bool = True) -> pd.DataFrame:
        """Chunks as a DataFrame (one row per chunk), near-exact duplicates removed."""
        df = pd.DataFrame([{
            "chunk_id": c.chunk_id, "slug": c.slug, "title": c.title, "url": c.url,
            "headings": " / ".join(c.headings), "body": c.body, "text": c.text,
            "n_words": c.n_words, "position": c.position,
            "topic": config.TOPIC_OF_GUIDE.get(c.slug, "unknown"),
        } for c in self.chunks(strategy)])
        if dedupe:
            df["hash"] = df["body"].map(_norm_hash)
            df = df.drop_duplicates(subset="hash").drop(columns="hash").reset_index(drop=True)
        return df

    def save(self, out_dir: Path = config.PROCESSED_DIR) -> None:
        """Write the DataFrames as JSON-lines files (gitignored)."""
        out_dir.mkdir(parents=True, exist_ok=True)
        self.guides_df.to_json(out_dir / "guides.jsonl", orient="records", lines=True,
                               force_ascii=False, date_format="iso")
        self.sections_df.to_json(out_dir / "sections.jsonl", orient="records", lines=True,
                                 force_ascii=False)
        for name in config.CHUNK_CONFIGS:
            self.chunks_df(name).to_json(out_dir / f"chunks_{name}.jsonl", orient="records",
                                         lines=True, force_ascii=False)
