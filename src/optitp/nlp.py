"""Small French NLP toolkit: tokenisation, stopwords, keyword counts.

We deliberately avoid downloading NLTK/spaCy resources: a regex tokenizer and
a hand-curated stopword list are enough for a 16-document corpus and keep the
project reproducible offline.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable

# A compact French stopword list (articles, pronouns, auxiliaries, prepositions,
# frequent adverbs). Built from the usual NLTK/Snowball lists, trimmed by hand.
FRENCH_STOPWORDS: frozenset[str] = frozenset(
    """
    a à ai aie aient aies ait alors as au aucun aucune aura aurai auraient aurais
    aurait auras aurez auriez aurions aurons auront aussi autre autres aux avaient
    avais avait avant avec avez aviez avions avoir avons ayant ayez ayons bien
    c ça car ce ceci cela celle celles celui cependant ces cet cette ceux chaque
    chez ci comme comment d dans de des deux doit donc dont du elle elles en encore
    est et étaient étais était étant été êtes étiez étions être eu eue eues eûmes
    eurent eus eut eux fait faire fois font ici il ils j je jusqu l la le les leur
    leurs lui m ma mais me même mes moi moins mon n ne ni non nos notre nous on ont
    or ou où par parce pas peu peut peuvent plus pour pourquoi qu quand que quel
    quelle quelles quels qui s sa sans se sera seront ses si sinon soit son sont
    sous suis sur t ta te tes toi ton tous tout toute toutes très tu un une vos
    votre vous y été selon entre après dès afin ainsi déjà puis lorsque lors
    cas faut fois là le-même via etc vers depuis tant
    """.split()
)

# French elisions: l'avis -> l' + avis
_ELISION_RE = re.compile(r"\b([cdjlmnst]|qu|jusqu|lorsqu|puisqu)['’]", flags=re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-zàâäçéèêëîïôöùûüÿœæ0-9]+(?:-[a-zàâäçéèêëîïôöùûüÿœæ0-9]+)*", re.IGNORECASE)


def strip_accents(text: str) -> str:
    """``'Sécurité'`` -> ``'Securite'`` (used only for matching, never for display)."""
    return "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )


def tokenize(text: str, lowercase: bool = True) -> list[str]:
    """Split French text into word tokens, handling elisions (l', d', qu'...)."""
    text = _ELISION_RE.sub(r"\1' ", text)
    tokens = _TOKEN_RE.findall(text)
    return [t.lower() for t in tokens] if lowercase else tokens


def remove_stopwords(tokens: Iterable[str], extra: Iterable[str] = ()) -> list[str]:
    """Drop French stopwords, 1-character tokens and pure numbers."""
    stop = FRENCH_STOPWORDS | set(extra)
    return [t for t in tokens if t not in stop and len(t) > 1 and not t.isdigit()]


def content_tokens(text: str) -> list[str]:
    """Tokenise + remove stopwords (the analyser used for word clouds and TF-IDF)."""
    return remove_stopwords(tokenize(text))


def top_terms(texts: Iterable[str], n: int = 20) -> list[tuple[str, int]]:
    """Most frequent content words across a collection of texts."""
    counter: Counter[str] = Counter()
    for t in texts:
        counter.update(content_tokens(t))
    return counter.most_common(n)


def word_count(text: str) -> int:
    """Number of word tokens (with stopwords)."""
    return len(tokenize(text))
