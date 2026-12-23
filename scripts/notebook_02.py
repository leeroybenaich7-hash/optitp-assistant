"""Source of notebooks/02_classifier.ipynb (run: python scripts/notebook_02.py)."""
from nbtools import SETUP, build

CELLS = [
    ("md", """
# 02 — Topic classifier: TF-IDF + Logistic Regression vs a PyTorch MLP on embeddings

**Task.** Predict which of the 5 topics a text is about. The app uses it to show the *detected topic* of
each user question, which helps the optician understand how the question was interpreted.

**Labels.** Each chunk inherits the topic of its guide (hand-made mapping, see notebook 01 / README).

**Models.**

| | Model | Learned in |
|---|---|---|
| Classical ML | TF-IDF (French tokeniser, stopwords, 1–2-grams) → Logistic Regression (class-balanced) | scikit-learn |
| Deep learning | frozen `multilingual-e5-small` embeddings (384 d) → MLP 384→128→5 (ReLU, dropout 0.3, Adam, early stopping) | PyTorch |

**Three evaluation settings — from optimistic to realistic.**

1. **Stratified random split / 5-fold CV on chunks.** Optimistic: neighbouring chunks of the *same guide*
   (which even overlap by 30 words) end up in train and test.
2. **Leave-one-guide-out (16 folds).** Every chunk of the test guide is unseen *and* the whole guide is
   unseen. This measures whether the model learned the *topic* or just memorised guides.
3. **The 35 in-scope user questions** of `data/eval/questions.csv` (model trained on all chunks).
   This is the real use in the app: short questions, not guide paragraphs.
"""),
    ("code", SETUP),
    ("code", """
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, LeaveOneGroupOut
from sklearn.metrics import classification_report
from optitp import config, viz
from optitp.dataset import Corpus
from optitp.embeddings import Embedder
from optitp.classifier import TfidfTopicClassifier, MLPTopicClassifier, score, confusion

corpus = Corpus.load_or_build()
chunks = corpus.chunks_df("small")
X, y, groups = chunks["body"].tolist(), chunks["topic"].tolist(), chunks["slug"].tolist()
LABELS = list(config.TOPIC_LABELS_EN)

questions = pd.read_csv(config.EVAL_DIR / "questions.csv")
inscope = questions[questions["in_scope"] == 1]
qX = inscope["question"].tolist()
qy = inscope["expected_slug"].map(config.TOPIC_OF_GUIDE).tolist()
print(len(X), "chunks |", len(qX), "test questions")
chunks["topic"].value_counts()
"""),
    ("md", "## 1. TF-IDF + Logistic Regression — stratified 75/25 split"),
    ("code", """
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=config.RANDOM_SEED)
tfidf = TfidfTopicClassifier().fit(X_tr, y_tr)
pred_tfidf = tfidf.predict(X_te)
print(classification_report(y_te, pred_tfidf, digits=3))
"""),
    ("code", """
viz.plot_confusion(confusion(y_te, pred_tfidf, LABELS), LABELS,
                   "TF-IDF + LogReg — confusion matrix (25 % test split)", "07_confusion_tfidf");
"""),
    ("md", "**Explainability:** the words with the largest weight for each topic are easy to read and make sense."),
    ("code", """
tfidf.top_features(8).rename(columns=config.TOPIC_LABELS_EN)
"""),
    ("md", "## 2. PyTorch MLP on sentence embeddings — same split"),
    ("code", """
embedder = Embedder("e5")
mlp = MLPTopicClassifier(embedder).fit(X_tr, y_tr)
pred_mlp = mlp.predict(X_te)
print(mlp.model)
print(f"stopped after {len(mlp.history)} epochs")
print(classification_report(y_te, pred_mlp, digits=3))
"""),
    ("code", """
viz.plot_training_curve(mlp.history);
"""),
    ("code", """
viz.plot_confusion(confusion(y_te, pred_mlp, LABELS), LABELS,
                   "Embeddings + PyTorch MLP — confusion matrix (25 % test split)", "08_confusion_mlp");
"""),
    ("md", "## 3. The three evaluation settings, both models"),
    ("code", """
def make_tfidf(): return TfidfTopicClassifier()
def make_mlp(): return MLPTopicClassifier(embedder)
MODELS = {"TF-IDF + LogReg": make_tfidf, "Embeddings + MLP": make_mlp}

def cross_val(make, splitter, groups=None):
    preds = np.empty(len(X), dtype=object)
    fold_scores = []
    for tr, te in splitter.split(X, y, groups):
        m = make().fit([X[i] for i in tr], [y[i] for i in tr])
        p = m.predict([X[i] for i in te])
        preds[te] = p
        fold_scores.append(score([y[i] for i in te], p))
    return preds, pd.DataFrame(fold_scores)

rows, logo_preds = [], {}
for name, make in MODELS.items():
    _, folds = cross_val(make, StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_SEED))
    for metric in ["accuracy", "macro_f1"]:
        rows.append({"model": name, "setting": "1. 5-fold CV (chunks)", "metric": metric,
                     "value": folds[metric].mean(), "std": folds[metric].std()})
    preds, _ = cross_val(make, LeaveOneGroupOut(), groups)
    logo_preds[name] = preds
    for metric, v in score(y, preds).items():
        rows.append({"model": name, "setting": "2. leave-one-guide-out", "metric": metric, "value": v, "std": np.nan})
    full = make().fit(X, y)
    for metric, v in score(qy, full.predict(qX)).items():
        rows.append({"model": name, "setting": "3. 35 user questions", "metric": metric, "value": v, "std": np.nan})

results = pd.DataFrame(rows)
config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
results.to_csv(config.METRICS_DIR / "classifier_comparison.csv", index=False)
results.pivot_table(index=["setting"], columns=["model", "metric"], values="value").round(3)
"""),
    ("code", """
viz.plot_model_comparison(results);
"""),
    ("md", "### Where does leave-one-guide-out fail?"),
    ("code", """
logo = chunks.assign(pred=logo_preds["TF-IDF + LogReg"])
per_guide = (logo.assign(correct=logo["pred"] == logo["topic"])
             .groupby(["topic", "slug"])
             .agg(chunks=("correct", "size"), accuracy=("correct", "mean"),
                  most_predicted=("pred", lambda s: s.value_counts().index[0]))
             .round(2))
per_guide
"""),
    ("md", """
## 4. Conclusions (honest reading)

* **On random splits both models look good**: 5-fold CV accuracy 0.92 ± 0.04 for TF-IDF vs 0.80 ± 0.06 for
  the MLP (0.84 vs 0.75 on the single 25 % split above). TF-IDF wins: with ~220 short chunks, sparse word
  features plus a linear model are hard to beat, while the MLP only sees 384 frozen dimensions.
* **Explainability caveat:** a few top TF-IDF words are artefacts of the flattened tables
  (*veut dire* comes from the column header *Ce que ça veut dire*).
* **Leave-one-guide-out collapses to ~0.3 accuracy for both** (0.30 TF-IDF, 0.33 MLP; chance level is 0.2;
  the embeddings generalise very slightly better). Each guide has its own
  vocabulary, and the five topics overlap a lot (almost every guide talks about *mutuelle, client, dossier,
  part Sécu*). So a large part of the "random split" score comes from recognising the *guide*, not the topic.
  With only 2–4 guides per topic, this is a data-size limit rather than a model bug.
* **On real user questions** — the use case in the app — the classifier trained on all chunks reaches
  about 0.83 (TF-IDF) and 0.77 (MLP) accuracy. This works because every question is about a guide that
  *is* in the training set.
* **Decision:** the app uses the TF-IDF model (better on questions, trains in a second, explainable by its
  top words). The topic is shown as a hint only; the answer itself never depends on it.
* **Next step to really fix generalisation:** more guides per topic, or labels at section level.
"""),
]

if __name__ == "__main__":
    build("02_classifier", CELLS)
