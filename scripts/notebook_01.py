"""Source of notebooks/01_scraping_eda.ipynb (run: python scripts/notebook_01.py)."""
from nbtools import SETUP, build

CELLS = [
    ("md", """
# 01 — Scraping, cleaning and exploratory data analysis

**OptiTP Assistant** answers French opticians' questions about *tiers payant* (third-party payment by
the national health insurance — "la Sécu" — and by complementary insurers — "les mutuelles").

This notebook builds the corpus the assistant relies on:

1. **Scraping** the 16 public guides listed in the sitemap of `vizor.onlee.fr` (one request per page,
   1 s apart, local cache, descriptive User-Agent; `robots.txt` allows `/guides/` for generic agents).
2. **Cleaning**: HTML → text, removal of navigation / footer / call-to-action boilerplate,
   whitespace normalisation, de-duplication.
3. **Data wrangling** with pandas: one DataFrame of guides, one of sections, one of chunks.
4. **NLP**: tokenisation with French elisions, French stopwords, word frequencies, two chunking strategies.
5. **Visualisation**: six charts saved in `reports/figures/`.

> The scraped text is cached in `data/raw/` and `data/processed/`, which are **git-ignored**: the guides are
> the website's SEO content, so the repository only ships the code that rebuilds the corpus.
"""),
    ("code", SETUP),
    ("md", "## 1. Scraping (with cache)"),
    ("code", """
from optitp.scraper import GuideScraper
from optitp.dataset import Corpus
from optitp import config

scraper = GuideScraper()
urls = scraper.list_guide_urls()
print(len(urls), "guide URLs in the sitemap")
corpus = Corpus.from_web(scraper)          # downloads only the pages missing from data/raw/
"""),
    ("md", """
## 2. Cleaning

`optitp.cleaning.parse_guide` keeps the editorial content of each page and drops the boilerplate:
header, breadcrumb, footer, WhatsApp bubble, *read also* links, the list of official sources, and the
commercial call-to-action (price, free trial). HTML tables are flattened into one line per row
(`Header : cell — Header : cell`), lists into `- item` lines, and each FAQ question becomes its own section.
"""),
    ("code", """
from bs4 import BeautifulSoup
raw_html = (config.RAW_DIR / "rejet-mutuelle-optique.html").read_text(encoding="utf-8")
raw_text = BeautifulSoup(raw_html, "lxml").get_text(" ", strip=True)
print("RAW (first 400 chars):\\n", raw_text[:400], "\\n")
guide = next(g for g in corpus.guides if g.slug == "rejet-mutuelle-optique")
print("CLEAN (first 400 chars):\\n", guide.text[:400])
"""),
    ("code", """
# A table row after flattening (tables are frequent in the guides and must stay readable)
motifs = next(s for s in guide.sections if s.heading.startswith("Les motifs"))
print(motifs.text.split("\\n")[1][:400])
"""),
    ("md", "## 3. The guides DataFrame"),
    ("code", """
guides_df = corpus.guides_df
guides_df[["slug", "topic", "category", "updated", "n_sections", "n_faq",
           "n_official_sources", "raw_words", "clean_words", "boilerplate_share"]]
"""),
    ("code", """
print("Missing values per column:")
print(guides_df.isna().sum()[guides_df.isna().sum() > 0].to_string() or "none")
print("\\nDuplicate sections removed:", corpus.n_duplicate_sections)
guides_df[["raw_words", "clean_words", "boilerplate_share", "n_sections", "n_official_sources"]].describe().round(2)
"""),
    ("md", """
**Reading.** Every guide is between ~1,000 and ~1,700 clean words. Cleaning removes on average about
19 % of the visible text of each page (navigation, footer, CTA, source list). There are no exact duplicate
sections across guides — each guide is original — but the guides share vocabulary heavily, which matters
for the classifier (notebook 02).

### Topic mapping (labels used in notebook 02)

The 16 guides are grouped by hand into 5 topics. The website's own breadcrumb category is too coarse
(11 of 16 guides are under *Tiers payant et mutuelles*, the 5 others are 3 top-level pages and 2 under *Encaisser ce que le client doit*), so it is not used as a label.
"""),
    ("code", """
topic_table = (guides_df.assign(topic_en=guides_df["topic"].map(config.TOPIC_LABELS_EN))
               .groupby(["topic", "topic_en"])["slug"].apply(list).reset_index())
topic_table
"""),
    ("code", """
pd.crosstab(guides_df["topic"], guides_df["category"])
"""),
    ("md", "## 4. Sections DataFrame"),
    ("code", """
sections_df = corpus.sections_df
print(sections_df.shape)
sections_df.groupby("kind")["n_words"].agg(["count", "mean", "median", "max"]).round(1)
"""),
    ("md", """
## 5. NLP: tokenisation and French stopwords

French elisions (`l'avis`, `d'optique`, `qu'il`) are split before tokenising, then a curated French
stopword list removes function words. No NLTK/spaCy download is needed.
"""),
    ("code", """
from optitp.nlp import tokenize, remove_stopwords, top_terms, FRENCH_STOPWORDS
sentence = "L'organisme n'a pas payé : c'est qu'il manque l'accord de prise en charge."
toks = tokenize(sentence)
print("tokens      :", toks)
print("no stopwords:", remove_stopwords(toks))
print(len(FRENCH_STOPWORDS), "stopwords in the list")
"""),
    ("code", """
# Sub-word tokenisation of the two pre-trained models used later (they do not see "words")
from transformers import AutoTokenizer
for name in ["intfloat/multilingual-e5-small", config.LLM_MODEL]:
    tok = AutoTokenizer.from_pretrained(name)
    pieces = tok.tokenize("Le reste à charge du client après la part Sécu et la part mutuelle")
    print(f"{name:40s} {len(pieces):3d} tokens  {pieces[:12]}")
"""),
    ("code", """
terms = top_terms(sections_df["text"], n=20)
pd.DataFrame(terms, columns=["word", "count"]).T
"""),
    ("md", """
## 6. Chunking: two strategies

Chunks are what the retriever indexes. We compare:

* **small**: at most 120 words, 30 words of overlap — precise, more chunks;
* **large**: at most 300 words, 60 words of overlap — more context per chunk, fewer chunks.

Chunks never cross two guides; each one is prefixed with its guide title and section heading(s).
Notebook 03 measures which strategy retrieves better.
"""),
    ("code", """
chunk_frames = {name: corpus.chunks_df(name) for name in config.CHUNK_CONFIGS}
pd.DataFrame({name: df["n_words"].describe().round(1) for name, df in chunk_frames.items()}).T
"""),
    ("code", """
print(chunk_frames["small"].iloc[12]["text"])
"""),
    ("md", "## 7. Visualisations"),
    ("code", """
from optitp import viz
viz.plot_words_raw_vs_clean(guides_df);
"""),
    ("code", """
viz.plot_topic_distribution(guides_df, chunk_frames["small"]);
"""),
    ("code", """
viz.plot_chunk_lengths(chunk_frames);
"""),
    ("code", """
viz.plot_top_terms(terms);
"""),
    ("code", """
viz.plot_section_kinds(sections_df);
"""),
    ("code", """
# Most characteristic words per topic: mean TF-IDF weight over the chunks of each topic
from sklearn.feature_extraction.text import TfidfVectorizer
from optitp.nlp import content_tokens
small = chunk_frames["small"]
vec = TfidfVectorizer(analyzer=content_tokens, min_df=2, sublinear_tf=True)
X = vec.fit_transform(small["body"])
tfidf = pd.DataFrame(X.toarray(), columns=vec.get_feature_names_out())
mean_by_topic = tfidf.groupby(small["topic"].values).mean()
top_words = sorted({w for t in mean_by_topic.index for w in mean_by_topic.loc[t].nlargest(5).index})
heat = mean_by_topic[top_words].rename(index=config.TOPIC_LABELS_EN)
viz.plot_topic_terms_heatmap(heat);
"""),
    ("md", """
**Reading the charts.**

* Cleaning removes 10–27 % of each page; the share is highest on short guides where the fixed template
  (header, CTA, sources) weighs more.
* Classes are **imbalanced but not severely**: 2 to 4 guides per topic, 23 to 59 small chunks per topic (the *pointage & month-end* topic is the smallest).
* The vocabulary is dominated by the domain (*mutuelle, client, dossier, paiement, sécu*), so topics are
  close to each other: a useful warning for the classifier.
* Topic heatmap: each topic has a few clear marker words — *motif / organisme / délai* (rejections),
  *client / reste / chèque* (out-of-pocket), *mois / avis / relevés* (payment matching),
  *excel / fichier / suivi* (tools), *c2s / classe / charge* (coverage schemes).

## 8. Save the processed corpus (git-ignored)
"""),
    ("code", """
corpus.save()
sorted(p.name for p in config.PROCESSED_DIR.iterdir())
"""),
]

if __name__ == "__main__":
    build("01_scraping_eda", CELLS)
