# OptiTP Assistant

**A RAG assistant answering French opticians' third-party payment (*tiers payant*) questions — in French, from public guides only, always with its sources.**

Capstone project — Developers Institute, Full-Stack & AI Bootcamp 2027 — Leeroy Benaich.

![The assistant answering a question, with its sources and the detected topic](docs/screenshots/app_assistant.png)

**Demo video (3 min, silent with captions):** [`demo/optitp_demo.mp4`](demo/optitp_demo.mp4)

---

## Table of contents

1. [The problem](#the-problem)
2. [What it does](#what-it-does)
3. [Architecture](#architecture)
4. [Install and run](#install-and-run)
5. [Results](#results)
6. [Project structure](#project-structure)
7. [Tools and technologies](#tools-and-technologies)
8. [Ethics](#ethics)
9. [Limitations](#limitations)
10. [Future steps](#future-steps)
11. [Credits](#credits)

## The problem

In France, an optician who practises *tiers payant* hands over the glasses and **advances the money**: the
national health insurance (*la Sécu*, AMO) and the client's complementary insurer (*la mutuelle*, AMC) pay
the shop later, often through a third-party payment platform. Rejected claims, partial payments, prior
approvals, matching payment advice lines, the *100 % Santé* offer, the *C2S* scheme… the rules are
scattered, and small teams keep asking the same questions at the counter or at month-end.

**Target users:** independent opticians and their staff.

**Goal:** answer those questions quickly, in French, **only** from trusted public content, show where each
answer comes from — and say *« Je ne trouve pas cette information dans les guides. »* when the answer is
not there, instead of guessing.

## What it does

- Scrapes politely (1 request/second, local cache, `robots.txt` respected) the **16 public guides** listed
  in the sitemap of [vizor.onlee.fr/guides](https://vizor.onlee.fr/guides/), cleans them and splits them into
  221 chunks of about 120 words.
- Retrieves the 4 most similar chunks with **multilingual sentence embeddings** stored in a **FAISS** index.
- **Refuses** when the best similarity is below a threshold, otherwise asks a **local open-source LLM**
  (`Qwen2.5-1.5B-Instruct`) to write a short French answer citing the chunks `[n]`.
- Shows the sources (guide title, link, section, similarity score), the **detected topic** (a TF-IDF +
  Logistic Regression classifier) and a "not legal advice" disclaimer.
- An **Evaluation** tab shows every metric of the project.

No API key, no account, no paid service: all models run on the laptop (PyTorch, Apple GPU via MPS).

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline — python -m optitp.build_index"]
        A[16 public guides<br/>sitemap + polite scraper] --> B[Cleaning<br/>HTML → text, boilerplate/CTA removed]
        B --> C[Section-aware chunking<br/>120 words, 30 overlap]
        C --> D[multilingual-e5-small<br/>embeddings, normalised]
        D --> E[(FAISS IndexFlatIP)]
    end
    subgraph Online["Online — python app.py (Gradio)"]
        Q[Question in French] --> R[Embed + search top-4]
        E --> R
        R --> T{best score<br/>below 0.855?}
        T -- yes --> X[Refusal sentence]
        T -- no --> P[Prompt v2: rules + few-shot<br/>+ numbered excerpts]
        P --> L[Qwen2.5-1.5B-Instruct<br/>local, MPS]
        L --> O[Answer + cited sources]
        Q --> K[TF-IDF + LogReg<br/>detected topic]
    end
```

## Install and run

Requirements: Python 3.12, ~4 GB of disk for the models (downloaded once from the Hugging Face Hub, no
account needed). Tested on an Apple-silicon Mac; it also runs on CPU (slower generation).

```bash
git clone https://github.com/leeroybenaich7-hash/optitp-assistant.git
cd optitp-assistant
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

# 1. Scrape the public guides, clean, chunk, embed and build the FAISS index (≈ 1 min)
python -m optitp.build_index          # add --all to build the 4 indexes compared in notebook 03

# 2. Launch the app, then open http://127.0.0.1:7860
python app.py

# Tests (offline, no model needed: a fake embedder and a fake LLM are used)
pytest -q
```

The scraped text is **not** in the repository (`data/raw/`, `data/processed/` and `data/index/` are
git-ignored): the guides are the website's content, so the repo ships the code that rebuilds the corpus.
The app also builds the index automatically on first launch if it is missing.

Reproduce the analysis: the notebooks in `notebooks/` run top to bottom
(`01_scraping_eda` → `02_classifier` → `03_rag_eval`). Their sources live in `scripts/notebook_0*.py`
(`python scripts/notebook_03.py` rewrites and executes the notebook). Generating the 80 evaluation answers
takes about 6 minutes: `python scripts/run_answer_eval.py`.

## Results

All numbers below were **measured** in the notebooks on a hand-written French test set
([`data/eval/questions.csv`](data/eval/questions.csv)): **35 in-scope questions** with their expected guide,
and **5 deliberately out-of-scope** questions (VAT on contact lenses, hearing aids, pharmacy generics,
progressive-lens fitting, restaurant till software).

### Retrieval (notebook 03)

hit@k = share of the 35 in-scope questions whose expected guide is among the *k* first retrieved chunks
(9 questions accept an alternative guide that also answers them).

| Embedding model | Chunks | hit@1 | hit@3 | hit@5 | MRR@5 |
|---|---|---|---|---|---|
| paraphrase-multilingual-MiniLM-L12-v2 | small (120 w) | 0.77 | 0.83 | 0.83 | 0.79 |
| paraphrase-multilingual-MiniLM-L12-v2 | large (300 w) | 0.69 | 0.86 | 0.89 | 0.77 |
| **multilingual-e5-small** | **small (120 w)** | **0.89** | **0.94** | **1.00** | **0.93** |
| multilingual-e5-small | large (300 w) | 0.89 | 0.94 | 1.00 | 0.93 |

E5 + small chunks is used: same hit rate as large chunks, but a 2.5× shorter prompt for the LLM.

![Retrieval hit@k](reports/figures/11_retrieval_hit_at_k.png)

### Answers: prompt engineering and refusal (notebook 03)

| Configuration | in-scope answered | answer cites a source | cites the expected guide | out-of-scope refused | answer/refuse decision correct | avg. time |
|---|---|---|---|---|---|---|
| v1 naive prompt | 35/35 | 0 % | 0 % | 0/5 | 0.88 | 6.3 s |
| v2 engineered prompt | 35/35 | 86 % | 83 % | 4/5 | 0.98 | 2.8 s |
| **v2 + similarity threshold 0.855 (final)** | **35/35** | **86 %** | **83 %** | **5/5** | **1.00** | 2.9 s |

- With v1, the model never cites and **invents** answers to out-of-scope questions (e.g. a VAT rate).
- The biggest gain came from **repeating the key rules right after the question**: an earlier v2 with the
  rules only in the system prompt cited in 14 % of answers and refused nothing.
- LLM: `Qwen/Qwen2.5-1.5B-Instruct`, greedy decoding, Apple GPU (MPS) — about 3 s per answer, far under the
  40 s budget, so the 0.5B fallback was not needed.

![Prompt v1 vs v2](reports/figures/13_prompt_v1_vs_v2.png)

### Topic classifier: classical ML vs deep learning (notebook 02)

Five topics defined by grouping the 16 guides by hand (mapping below). Accuracy / macro-F1:

| Evaluation setting | TF-IDF + Logistic Regression | PyTorch MLP on E5 embeddings |
|---|---|---|
| 5-fold stratified CV on chunks | **0.92** / 0.93 | 0.80 / 0.80 |
| Leave-one-guide-out (unseen guide) | 0.30 / 0.25 | 0.33 / 0.32 |
| 35 real user questions | **0.83** / 0.83 | 0.77 / 0.79 |

The random-split score is optimistic: chunks of the same guide end up in train and test. On a guide never
seen in training both models fall to ~0.3 (chance = 0.2): the topics share most of their vocabulary and there
are only 2–4 guides per topic. The app uses TF-IDF (better on questions, trains in a second, explainable);
the topic is only a hint and never changes the answer.

| Topic (label) | Guides |
|---|---|
| Rejections & unpaid claims (`rejets_impayes`) | rejet-mutuelle-optique, dossier-mutuelle-impaye-opticien, remboursements-mutuelle-optique |
| Out-of-pocket & Sécu/insurer split (`reste_a_charge`) | reste-a-charge-opticien, part-secu-part-mutuelle-reste-a-charge-lunettes, relance-reste-a-charge-client-opticien, hors-tiers-payant-cheque-opticien |
| Payment matching & month-end (`pointage_comptabilite`) | pointage-avis-de-paiement-mutuelle, cloture-mois-comptable-opticien |
| Tools & follow-up (`outils_suivi`) | suivi-tiers-payant-opticien, excel-ou-logiciel-tiers-payant, tableau-excel-suivi-tiers-payant-opticien, plateformes-tiers-payant-optique |
| Prior approval, 100 % Santé & C2S (`prise_en_charge_100sante_c2s`) | demande-prise-en-charge-optique, 100-sante-optique-suivi-reglements, c2s-optique-suivi-dossiers |

![Classifier comparison](reports/figures/09_model_comparison.png)

### Data (notebook 01)

16 guides, 1,000–1,700 clean words each; cleaning removes 10–27 % of each page (navigation, footer,
call-to-action, source list). 199 sections, 221 small chunks / 89 large chunks. Thirteen charts are in
[`reports/figures/`](reports/figures/), metrics in [`reports/metrics/`](reports/metrics/).

## Project structure

```
optitp-assistant/
├── app.py                     # Gradio interface (Assistant / Evaluation / About tabs)
├── src/optitp/                # the Python package
│   ├── config.py              # paths, models, topic mapping, threshold
│   ├── scraper.py             # polite sitemap scraper with local cache
│   ├── cleaning.py            # HTML → clean titled sections (boilerplate/CTA removal)
│   ├── nlp.py                 # French tokenisation, stopwords, word counts
│   ├── chunking.py            # section-aware chunker with overlap
│   ├── dataset.py             # Corpus: guides / sections / chunks DataFrames
│   ├── embeddings.py          # sentence-transformers wrapper (E5 prefixes, cache)
│   ├── vectorstore.py         # FAISS IndexFlatIP, save / load / search
│   ├── classifier.py          # TF-IDF + LogReg and PyTorch MLP topic classifiers
│   ├── llm.py                 # local Qwen2.5 chat model (MPS / CPU)
│   ├── prompts.py             # prompt v1 (naive) and v2 (engineered, few-shot)
│   ├── rag.py                 # the RAG pipeline and its two guardrails
│   ├── evaluation.py          # hit@k, MRR, threshold sweep, answer checks
│   ├── viz.py                 # Matplotlib / Seaborn charts
│   └── build_index.py         # CLI: python -m optitp.build_index
├── notebooks/                 # 01_scraping_eda, 02_classifier, 03_rag_eval (executed)
├── scripts/                   # notebook sources, answer evaluation, demo-video builder
├── data/eval/questions.csv    # hand-written test set (40 questions)
├── reports/figures/           # 13 charts      reports/metrics/  # CSV results
├── tests/                     # pytest: cleaning, chunking, retrieval, refusal
├── presentation/              # slides (.pptx + .pdf) built from the DI template
├── demo/optitp_demo.mp4       # demo video
└── docs/screenshots/
```

## Tools and technologies

| Area | Tools |
|---|---|
| Python & data | Python 3.12 (OOP, type hints, dataclasses), pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Scraping | requests, BeautifulSoup + lxml |
| NLP / ML | regex tokeniser + French stopwords, scikit-learn (TF-IDF, LogisticRegression, CV) |
| Deep learning | PyTorch (MLP classifier), Hugging Face Transformers |
| Pre-trained models | `intfloat/multilingual-e5-small`, `paraphrase-multilingual-MiniLM-L12-v2`, `Qwen/Qwen2.5-1.5B-Instruct` |
| Vector database | FAISS (`IndexFlatIP`) |
| Interface | Gradio |
| Quality | pytest, Jupyter / nbconvert, Git feature branches + pull requests |
| Deliverables | python-pptx, Playwright (headless recording), ffmpeg |

## Ethics

- **Only public content.** The corpus is 16 publicly published guides, scraped politely. The assistant never
  receives, stores or processes customer or patient data: in optics, *tiers payant* files contain **health
  data** (prescriptions, insurer membership), which is special-category data under the **GDPR**. Questions
  are processed locally and are not logged.
- **Not legal advice.** Every answer carries a disclaimer: the official text in force prevails and each
  insurer's contract sets its own conditions. The prompt forbids legal or medical advice.
- **Hallucination risk and mitigation.** A 1.5B model can invent things. Mitigations: answers grounded in
  retrieved excerpts, mandatory `[n]` citations, an exact refusal sentence, and a similarity threshold that
  refuses before the LLM is even called. These reduce the risk; they do not remove it (see limitations).
- **Bias.** The guides are written by a single software vendor (Vizor, the student's own product). The
  corpus may therefore favour software solutions and one way of organising the work; the prompt tells the
  model not to promote any software, but the bias of the source remains.
- **Explainability.** Every answer shows its sources (title, link, section, similarity score), which ones were
  cited, the detected topic and the classifier's confidence. The TF-IDF classifier's top words per topic are
  readable in notebook 02.

## Limitations

- **Small, self-written test set** (40 questions, only 5 out of scope): every percentage has a wide
  uncertainty, and the questions were written by someone who knows the guides.
- **The refusal threshold was tuned on the same questions** it is evaluated on; E5 scores sit in a narrow
  band (0.84–0.93), so the margin between in-scope and out-of-scope is only a few thousandths.
- **Lazy citations:** 26 % of answered questions cite all four excerpts, which makes "cites the expected
  guide" easy to pass. Some answers have no citation at all (14 %).
- **No automatic fact-checking:** the checks cover citations and refusals, not each sentence. Reading the
  answers shows mostly faithful paraphrases, but also some invented advice (e.g. q02 suggests contacting a
  "Sécu customer service" that the guides do not mention).
- **Topic classifier does not generalise to new guides** (~0.3 accuracy leave-one-guide-out).
- The corpus is a snapshot (December 2026) of one website; rules change.

## Future steps

- More sources (official pages from Ameli / Service-Public) and more guides per topic.
- A larger test set written by opticians who did not write the guides, with a separate validation set for
  the threshold, and an LLM-as-judge or human scoring of factual correctness.
- Hybrid retrieval (BM25 + embeddings) and a re-ranker; citation checking (each sentence must be supported
  by the excerpt it cites).
- A larger local model (Qwen2.5-3B/7B, quantised) when hardware allows; streaming answers in the UI.
- Deploy as a small internal web service for a shop, still without any customer data.

## Credits

- Guides: [vizor.onlee.fr/guides](https://vizor.onlee.fr/guides/) (public pages, cached locally, not
  redistributed).
- Models: Qwen team (Alibaba Cloud), intfloat (E5), sentence-transformers.
- Built with the help of an AI coding assistant (Claude Code).
