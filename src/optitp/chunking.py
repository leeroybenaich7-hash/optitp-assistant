"""Section-aware chunking with overlap.

Strategy
--------
1. Each section is split into *units*: lines (list items, table rows) and,
   inside long lines, sentences.
2. Units are packed greedily, in reading order, until ``max_words`` is reached.
   A chunk may span several short sections of the same guide, never two guides.
3. The next chunk starts with the last units of the previous one (about
   ``overlap`` words) so that an idea cut at a boundary is not lost.
4. Each chunk is prefixed with its guide title and section heading(s): this
   context header helps both the retriever and the LLM.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .cleaning import CleanGuide
from .nlp import word_count

_SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+(?=[A-ZÀÂÉÈÊÎÔÛÇ«\"(])")


@dataclass
class Chunk:
    """A piece of a guide, the unit that is embedded and retrieved."""

    chunk_id: str
    slug: str
    title: str
    url: str
    headings: list[str]
    body: str
    n_words: int = 0
    position: int = 0  # index of the chunk inside its guide

    @property
    def text(self) -> str:
        """Text that is embedded: context header + body."""
        return f"{self.title} — {' / '.join(self.headings)}\n{self.body}"


@dataclass
class _Unit:
    heading: str
    text: str
    words: int = field(init=False)

    def __post_init__(self) -> None:
        self.words = word_count(self.text)


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences (simple French-aware regex)."""
    return [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]


class Chunker:
    """Split :class:`CleanGuide` objects into overlapping :class:`Chunk` objects."""

    def __init__(self, max_words: int = 120, overlap: int = 30) -> None:
        if overlap >= max_words:
            raise ValueError("overlap must be smaller than max_words")
        self.max_words = max_words
        self.overlap = overlap

    def _units(self, guide: CleanGuide) -> list[_Unit]:
        units: list[_Unit] = []
        for sec in guide.sections:
            for line in sec.text.split("\n"):
                pieces = split_sentences(line) if word_count(line) > self.max_words // 2 else [line]
                for piece in pieces:
                    # A single sentence longer than the window is cut by words.
                    words = piece.split()
                    for start in range(0, len(words), self.max_words):
                        units.append(_Unit(sec.heading, " ".join(words[start:start + self.max_words])))
        return units

    def split(self, guide: CleanGuide) -> list[Chunk]:
        """Return the chunks of one guide."""
        units = self._units(guide)
        chunks: list[Chunk] = []
        i = 0
        while i < len(units):
            window: list[_Unit] = []
            total = 0
            j = i
            while j < len(units) and (total + units[j].words <= self.max_words or not window):
                window.append(units[j])
                total += units[j].words
                j += 1
            chunks.append(self._make_chunk(guide, window, len(chunks)))
            if j >= len(units):
                break
            # Step back to create the overlap, but always move forward.
            back, k = 0, j
            while k - 1 > i and back + units[k - 1].words <= self.overlap:
                k -= 1
                back += units[k].words
            i = max(k, i + 1)
        return chunks

    def _make_chunk(self, guide: CleanGuide, window: list[_Unit], position: int) -> Chunk:
        headings: list[str] = []
        lines: list[str] = []
        current = None
        for u in window:
            if u.heading != current:
                headings.append(u.heading)
                if lines:  # mark the section change inside the chunk
                    lines.append(f"{u.heading} :")
                current = u.heading
            lines.append(u.text)
        body = "\n".join(lines)
        return Chunk(
            chunk_id=f"{guide.slug}#{position:02d}",
            slug=guide.slug, title=guide.title, url=guide.url,
            headings=headings, body=body, n_words=word_count(body), position=position,
        )

    def split_many(self, guides: list[CleanGuide]) -> list[Chunk]:
        """Chunk a list of guides."""
        return [c for g in guides for c in self.split(g)]
