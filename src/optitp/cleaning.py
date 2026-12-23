"""HTML -> clean text, split into titled sections.

The guide pages share one template. We keep the editorial content (lede,
summary, ``h2`` sections, FAQ) and drop everything else: header, breadcrumb,
footer, the floating WhatsApp bubble, the "read also" links, the "official
sources" list and the commercial call-to-action (price, free trial...).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, NavigableString, Tag

# Paragraphs matching one of these patterns are marketing boilerplate (CTA).
CTA_PATTERNS: tuple[str, ...] = (
    r"mois offert",
    r"€\s*HT\s*par\s*mois",
    r"sans carte bancaire",
    r"essai gratuit",
    r"commencer\s*[—-]",
)
_CTA_RE = re.compile("|".join(CTA_PATTERNS), flags=re.IGNORECASE)

# Blocks removed before extracting the text.
BOILERPLATE_SELECTORS: tuple[str, ...] = (
    "script", "style", "noscript", "svg", "header", "footer", "nav",
    "aside", "a.skip", "a.wa-bulle", "section.lire-aussi", "section.sources",
    "p.dateline",
)


@dataclass
class Section:
    """One titled block of a guide."""

    heading: str
    text: str
    kind: str = "body"  # "intro" | "summary" | "body" | "faq"


@dataclass
class CleanGuide:
    """A guide after cleaning, with its metadata and its sections."""

    slug: str
    url: str
    title: str
    description: str
    category: str
    published: str | None
    updated: str | None
    n_official_sources: int
    raw_words: int
    sections: list[Section] = field(default_factory=list)

    @property
    def text(self) -> str:
        """The whole clean text (headings included)."""
        return "\n\n".join(f"{s.heading}\n{s.text}" for s in self.sections)


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
def normalize_whitespace(text: str) -> str:
    """Unicode NFC, non-breaking spaces -> spaces, collapse runs of blanks.

    Newlines are kept (one per line) because lists and tables rely on them.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00a0", " ").replace("\u202f", " ").replace("\u200b", "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(line for line in lines if line)
    return text.strip()


def is_cta(text: str) -> bool:
    """True if a paragraph is a commercial call-to-action."""
    return bool(_CTA_RE.search(text))


def element_to_text(el: Tag | NavigableString) -> str:
    """Convert an HTML block to readable plain text.

    * lists become ``- item`` lines;
    * tables become one line per row: ``Header: cell — Header: cell``;
    * everything else is flattened with spaces.
    """
    if isinstance(el, NavigableString):
        return str(el)
    if el.name in ("ul", "ol"):
        items = [li.get_text(" ", strip=True) for li in el.find_all("li", recursive=False)]
        return "\n".join(f"- {it}" for it in items if it)
    if el.name == "table" or el.find("table") is not None:
        table = el if el.name == "table" else el.find("table")
        headers = [th.get_text(" ", strip=True) for th in table.select("thead th")]
        lines = []
        caption = table.find("caption")
        if caption:
            lines.append(caption.get_text(" ", strip=True) + " :")
        for row in table.select("tbody tr"):
            cells = [c.get_text(" ", strip=True) for c in row.find_all(["th", "td"])]
            if headers and len(headers) == len(cells):
                lines.append(" — ".join(f"{h} : {c}" for h, c in zip(headers, cells)))
            else:
                lines.append(" — ".join(cells))
        return "\n".join(lines)
    return el.get_text(" ", strip=True)


# --------------------------------------------------------------------------- #
# Main parser
# --------------------------------------------------------------------------- #
def parse_guide(html: str, slug: str, url: str) -> CleanGuide:
    """Parse one guide page into a :class:`CleanGuide`."""
    soup = BeautifulSoup(html, "lxml")
    raw_words = len(soup.get_text(" ", strip=True).split())

    # --- metadata (read before removing the boilerplate) ---------------- #
    title = soup.h1.get_text(" ", strip=True) if soup.h1 else slug
    meta = soup.find("meta", attrs={"name": "description"})
    description = meta["content"].strip() if meta and meta.get("content") else ""
    crumbs = [li.get_text(" ", strip=True) for li in soup.select("nav.crumbs li")]
    category = crumbs[2] if len(crumbs) > 3 else "Guides"
    times = [t.get("datetime") for t in soup.select("p.dateline time")]
    published = times[0] if times else None
    updated = times[1] if len(times) > 1 else published
    n_sources = len(soup.select("section.sources li"))

    article = soup.find("article") or soup.body
    for sel in BOILERPLATE_SELECTORS:
        for node in article.select(sel):
            node.decompose()

    sections: list[Section] = []

    # --- lede + "En résumé" ---------------------------------------------- #
    lede = article.find("p", class_="lede")
    if lede:
        sections.append(Section("Introduction", lede.get_text(" ", strip=True), "intro"))
        lede.decompose()
    resume = article.find("section", class_="resume")
    if resume:
        if resume.h2:
            resume.h2.decompose()
        sections.append(Section("En résumé", element_to_text(resume.find("ul") or resume), "summary"))
        resume.decompose()

    # --- FAQ: one section per question ---------------------------------- #
    faq = article.find("section", class_="faq")
    if faq:
        for h3 in faq.find_all("h3"):
            answer = []
            for sib in h3.find_next_siblings():
                if sib.name == "h3":
                    break
                answer.append(element_to_text(sib))
            sections.append(Section(h3.get_text(" ", strip=True), " ".join(answer), "faq"))
        faq.decompose()

    # --- body: split on h2 ----------------------------------------------- #
    if article.h1:
        article.h1.decompose()
    current_heading, buffer = None, []

    def flush() -> None:
        if current_heading and buffer:
            sections.append(Section(current_heading, "\n".join(buffer), "body"))

    for el in article.find_all(recursive=False):
        if el.name == "h2":
            flush()
            current_heading, buffer = el.get_text(" ", strip=True), []
            continue
        txt = element_to_text(el)
        if not txt.strip() or is_cta(txt):
            continue  # skip empty blocks and marketing paragraphs
        if el.name == "h3":
            txt = f"{txt} :"
        buffer.append(txt)
    flush()

    # Put the FAQ after the body, keeping the reading order intro/summary/body/faq.
    order = {"intro": 0, "summary": 1, "body": 2, "faq": 3}
    sections.sort(key=lambda s: order[s.kind])
    for s in sections:
        s.heading = normalize_whitespace(s.heading)
        s.text = normalize_whitespace(s.text)
    sections = [s for s in sections if s.text]

    return CleanGuide(
        slug=slug, url=url, title=normalize_whitespace(title), description=description,
        category=category, published=published, updated=updated,
        n_official_sources=n_sources, raw_words=raw_words, sections=sections,
    )
