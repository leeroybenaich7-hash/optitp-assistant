"""Topic classifiers: which of the 5 topics is a text (chunk or question) about?

Two models with the same interface (``fit`` / ``predict`` / ``predict_proba``):

* :class:`TfidfTopicClassifier` — classical ML: TF-IDF (French tokeniser,
  stopwords, uni+bi-grams) followed by a multinomial Logistic Regression.
* :class:`MLPTopicClassifier` — deep learning: a small PyTorch multi-layer
  perceptron trained on the multilingual sentence embeddings.

The detected topic is displayed in the Gradio app next to each answer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from torch import nn

from . import config
from .embeddings import Embedder
from .nlp import content_tokens


def _identity_tokens(text: str) -> list[str]:
    """Tokeniser given to TF-IDF (a named function so the pipeline can be pickled)."""
    return content_tokens(text)


# --------------------------------------------------------------------------- #
# Classical ML
# --------------------------------------------------------------------------- #
class TfidfTopicClassifier:
    """TF-IDF + Logistic Regression."""

    name = "TF-IDF + LogReg"

    def __init__(self, alpha: float = 0.1) -> None:
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(tokenizer=_identity_tokens, lowercase=False, token_pattern=None,
                                      ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
            # alpha = 1/C (scikit-learn >= 1.10 naming): weak L2 regularisation.
            ("logreg", LogisticRegression(alpha=alpha, max_iter=5000, class_weight="balanced",
                                          random_state=config.RANDOM_SEED)),
        ])

    def fit(self, texts: list[str], labels: list[str]) -> "TfidfTopicClassifier":
        self.pipeline.fit(texts, labels)
        return self

    @property
    def classes_(self) -> np.ndarray:
        return self.pipeline.classes_

    def predict(self, texts: list[str]) -> np.ndarray:
        return self.pipeline.predict(texts)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.pipeline.predict_proba(texts)

    def top_features(self, n: int = 8) -> pd.DataFrame:
        """Words with the largest positive weight for each topic (explainability)."""
        vocab = np.array(self.pipeline["tfidf"].get_feature_names_out())
        coefs = self.pipeline["logreg"].coef_
        return pd.DataFrame({c: vocab[np.argsort(coefs[i])[::-1][:n]] for i, c in enumerate(self.classes_)})


# --------------------------------------------------------------------------- #
# Deep learning
# --------------------------------------------------------------------------- #
class _MLP(nn.Module):
    """embedding (384) -> 128 -> ReLU -> Dropout -> n_classes."""

    def __init__(self, in_dim: int, n_classes: int, hidden: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # returns logits
        return self.net(x)


@dataclass
class TrainConfig:
    epochs: int = 300
    lr: float = 1e-3
    weight_decay: float = 1e-4
    hidden: int = 128
    dropout: float = 0.3
    patience: int = 30        # early stopping on the validation loss
    val_size: float = 0.15


class MLPTopicClassifier:
    """PyTorch MLP on top of frozen sentence embeddings."""

    name = "Embeddings + PyTorch MLP"

    def __init__(self, embedder: Embedder | None = None, cfg: TrainConfig | None = None) -> None:
        self.embedder = embedder or Embedder(config.DEFAULT_EMBEDDING)
        self.cfg = cfg or TrainConfig()
        self.model: _MLP | None = None
        self.classes_: np.ndarray = np.array([])
        self.history: pd.DataFrame = pd.DataFrame()

    # Shared between instances so that cross-validation folds do not re-embed.
    _cache: dict[tuple[str, str], np.ndarray] = {}

    # The texts are embedded with the "query:" prefix (E5 recommends it for
    # symmetric tasks such as classification), so chunks and user questions
    # live in the same space.
    def embed(self, texts: list[str]) -> np.ndarray:
        key = self.embedder.key
        missing = [t for t in dict.fromkeys(texts) if (key, t) not in self._cache]
        if missing:
            for t, v in zip(missing, self.embedder.encode_queries(missing)):
                self._cache[(key, t)] = v
        return np.stack([self._cache[(key, t)] for t in texts])

    def fit(self, texts: list[str], labels: list[str]) -> "MLPTopicClassifier":
        torch.manual_seed(config.RANDOM_SEED)
        X = self.embed(texts)
        self.classes_ = np.array(sorted(set(labels)))
        y = np.searchsorted(self.classes_, labels)
        # Validation split for early stopping (stratified when every class has >= 2 samples)
        strat = y if np.bincount(y).min() >= 2 else None
        X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=self.cfg.val_size,
                                                    random_state=config.RANDOM_SEED, stratify=strat)
        X_tr, X_val = torch.tensor(X_tr), torch.tensor(X_val)
        y_tr, y_val = torch.tensor(y_tr), torch.tensor(y_val)

        # Class weights compensate the topic imbalance (like class_weight="balanced").
        counts = np.bincount(y, minlength=len(self.classes_))
        weights = torch.tensor(len(y) / (len(self.classes_) * np.maximum(counts, 1)), dtype=torch.float32)
        loss_fn = nn.CrossEntropyLoss(weight=weights)

        self.model = _MLP(X.shape[1], len(self.classes_), self.cfg.hidden, self.cfg.dropout)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)

        best_loss, best_state, wait, rows = float("inf"), None, 0, []
        for epoch in range(1, self.cfg.epochs + 1):
            self.model.train()
            opt.zero_grad()
            loss = loss_fn(self.model(X_tr), y_tr)  # full-batch: the dataset is tiny
            loss.backward()
            opt.step()
            self.model.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.model(X_val), y_val).item()
            rows.append({"epoch": epoch, "train_loss": loss.item(), "val_loss": val_loss})
            if val_loss < best_loss - 1e-4:
                best_loss, wait = val_loss, 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                wait += 1
                if wait >= self.cfg.patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.history = pd.DataFrame(rows)
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        assert self.model is not None, "call fit() first"
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.tensor(self.embed(texts)))
        return torch.softmax(logits, dim=1).numpy()

    def predict(self, texts: list[str]) -> np.ndarray:
        return self.classes_[self.predict_proba(texts).argmax(axis=1)]


# --------------------------------------------------------------------------- #
# Evaluation helpers
# --------------------------------------------------------------------------- #
def score(y_true, y_pred) -> dict[str, float]:
    """Accuracy and macro-F1 (macro: every topic counts the same despite imbalance)."""
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0)}


def confusion(y_true, y_pred, labels: list[str]) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=labels)
