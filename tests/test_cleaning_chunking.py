"""Unit tests for cleaning, NLP helpers and chunking (no network, no model)."""
from optitp.chunking import Chunker, split_sentences
from optitp.cleaning import is_cta, normalize_whitespace, parse_guide
from optitp.nlp import remove_stopwords, tokenize

HTML = """
<html><head><title>T</title><meta name="description" content="desc"></head><body>
<header>MENU Essai gratuit</header>
<main><article>
<nav class="crumbs"><ol><li>Vizor</li><li>Guides</li><li>Cat</li><li>Titre</li></ol></nav>
<h1>Rejet mutuelle : que faire</h1>
<p class="dateline">Publié le <time datetime="2026-11-08">8 nov</time></p>
<p class="lede">Un rejet coûte   de l'argent.</p>
<h2>Les motifs</h2>
<div class="tableau"><table><thead><tr><th>Motif</th><th>Que faire</th></tr></thead>
<tbody><tr><th>Droits fermés</th><td>Demander l'attestation.</td></tr></tbody></table></div>
<p>Vizor coûte 39,99 € HT par mois, avec 1 mois offert.</p>
<h2>Étapes</h2><ul><li>Noter le rejet</li><li>Refacturer</li></ul>
<section class="sources"><h2>Sources</h2><ul><li>Légifrance</li></ul></section>
<section class="faq"><h2>FAQ</h2><h3>Le client paie-t-il ?</h3><p>Parfois.</p></section>
<aside class="vizor">Commencer — 1 mois offert</aside>
</article></main><footer>Mentions légales</footer></body></html>
"""


def test_parse_guide_removes_boilerplate_and_keeps_content():
    g = parse_guide(HTML, "rejet", "https://example.org/rejet.html")
    text = g.text
    assert g.title == "Rejet mutuelle : que faire"
    assert g.category == "Cat"
    assert g.n_official_sources == 1
    for junk in ("MENU", "Mentions légales", "mois offert", "HT par mois", "Légifrance"):
        assert junk not in text
    assert "Motif : Droits fermés — Que faire : Demander l'attestation." in text
    assert "- Noter le rejet" in text
    assert [s.kind for s in g.sections] == ["intro", "body", "body", "faq"]
    assert g.sections[-1].heading == "Le client paie-t-il ?"


def test_normalize_whitespace_and_cta():
    assert normalize_whitespace("a\u00a0 b\n\n  c ") == "a b\nc"
    assert is_cta("1 mois offert sans carte bancaire")
    assert not is_cta("La mutuelle rembourse la part complémentaire.")


def test_tokenize_handles_french_elisions_and_stopwords():
    toks = tokenize("L'organisme n'a pas payé l'avis")
    assert toks == ["l", "organisme", "n", "a", "pas", "payé", "l", "avis"]
    assert remove_stopwords(toks) == ["organisme", "payé", "avis"]


def test_split_sentences():
    assert split_sentences("Première phrase. Deuxième phrase ! Et une autre ?") == [
        "Première phrase.", "Deuxième phrase !", "Et une autre ?"]


def test_chunker_respects_size_and_overlap():
    words = " ".join(f"Phrase {i} ici." for i in range(400))
    g = parse_guide(f"<html><body><article><h1>T</h1><h2>S</h2><p>{words}</p></article></body></html>",
                    "s", "u")
    chunks = Chunker(max_words=100, overlap=20).split(g)
    assert len(chunks) > 10
    assert all(c.n_words <= 100 for c in chunks)
    # consecutive chunks share some text (overlap)
    first_words, second_words = set(chunks[0].body.split()), set(chunks[1].body.split())
    assert first_words & second_words
    assert chunks[0].text.startswith("T — S")


def test_chunker_rejects_bad_config():
    import pytest
    with pytest.raises(ValueError):
        Chunker(max_words=50, overlap=50)
