"""Plotting helpers (Matplotlib + Seaborn). Every function saves a PNG in
``reports/figures/`` and returns the Matplotlib figure."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: never opens a window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from . import config  # noqa: E402

# One sober palette for the whole project.
PALETTE = ["#1F4E79", "#4F81BD", "#9BBB59", "#F79646", "#8064A2", "#4BACC6"]
sns.set_theme(style="whitegrid", context="notebook", palette=PALETTE)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.titleweight": "bold",
                     "axes.titlesize": 12})


def _save(fig: plt.Figure, name: str, out_dir: Path = config.FIGURES_DIR) -> plt.Figure:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}.png", bbox_inches="tight")
    return fig


def short_slug(slug: str, width: int = 34) -> str:
    """Shorten a slug for axis labels."""
    return slug if len(slug) <= width else slug[: width - 1] + "…"


# --------------------------------------------------------------------------- #
# EDA
# --------------------------------------------------------------------------- #
def plot_words_raw_vs_clean(guides_df: pd.DataFrame) -> plt.Figure:
    """Bar chart: words on the raw page vs words kept after cleaning."""
    df = guides_df.sort_values("clean_words")
    fig, ax = plt.subplots(figsize=(9, 6))
    y = np.arange(len(df))
    ax.barh(y + 0.2, df["raw_words"], height=0.4, label="raw page", color="#BFBFBF")
    ax.barh(y - 0.2, df["clean_words"], height=0.4, label="after cleaning", color=PALETTE[0])
    ax.set_yticks(y, [short_slug(s) for s in df["slug"]], fontsize=8)
    ax.set_xlabel("words")
    ax.set_title("Words per guide: raw HTML text vs clean text")
    ax.legend(loc="lower right")
    return _save(fig, "01_words_raw_vs_clean")


def plot_topic_distribution(guides_df: pd.DataFrame, chunks_df: pd.DataFrame) -> plt.Figure:
    """Guides and chunks per topic (class balance of the classifier)."""
    labels = config.TOPIC_LABELS_EN
    g = guides_df["topic"].value_counts().rename("guides")
    c = chunks_df["topic"].value_counts().rename("chunks")
    df = pd.concat([g, c], axis=1).loc[list(labels)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, color in zip(axes, ["guides", "chunks"], [PALETTE[1], PALETTE[0]]):
        ax.barh([labels[t] for t in df.index], df[col], color=color)
        ax.invert_yaxis()
        ax.set_title(f"{col.capitalize()} per topic")
        for i, v in enumerate(df[col]):
            ax.text(v, i, f" {v}", va="center", fontsize=9)
    axes[1].set_yticklabels([])
    return _save(fig, "02_topic_distribution")


def plot_chunk_lengths(chunk_frames: dict[str, pd.DataFrame]) -> plt.Figure:
    """Histogram of chunk lengths for each chunking strategy."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for (name, df), color in zip(chunk_frames.items(), PALETTE):
        cfg = config.CHUNK_CONFIGS[name]
        ax.hist(df["n_words"], bins=25, alpha=0.75, color=color,
                label=f"{name} (max {cfg['max_words']} w, overlap {cfg['overlap']}) — n={len(df)}")
    ax.set_xlabel("words per chunk")
    ax.set_ylabel("number of chunks")
    ax.set_title("Chunk length distribution for the two chunking strategies")
    ax.legend()
    return _save(fig, "03_chunk_lengths")


def plot_top_terms(terms: list[tuple[str, int]], name: str = "04_top_terms",
                   title: str = "Most frequent content words (stopwords removed)") -> plt.Figure:
    """Horizontal bar chart of the most frequent words."""
    words, counts = zip(*terms)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(words[::-1], counts[::-1], color=PALETTE[0])
    ax.set_xlabel("occurrences in the clean corpus")
    ax.set_title(title)
    return _save(fig, name)


def plot_section_kinds(sections_df: pd.DataFrame) -> plt.Figure:
    """Stacked bars: words per section kind (intro / summary / body / FAQ) per guide."""
    pivot = (sections_df.pivot_table(index="slug", columns="kind", values="n_words",
                                     aggfunc="sum", fill_value=0)
             .reindex(columns=["intro", "summary", "body", "faq"], fill_value=0))
    pivot = pivot.loc[pivot.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(9, 6))
    pivot.index = [short_slug(s) for s in pivot.index]
    pivot.plot.barh(stacked=True, ax=ax, color=PALETTE[:4], width=0.8)
    ax.set_xlabel("words")
    ax.set_title("Structure of each guide: words per section type")
    ax.tick_params(axis="y", labelsize=8)
    return _save(fig, "05_section_kinds")


def plot_topic_terms_heatmap(matrix: pd.DataFrame) -> plt.Figure:
    """Heatmap of the mean TF-IDF weight of discriminative words per topic."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.heatmap(matrix, cmap="Blues", ax=ax, cbar_kws={"label": "mean TF-IDF"})
    ax.set_ylabel("")
    ax.set_title("Most characteristic words of each topic (mean TF-IDF per chunk)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    return _save(fig, "06_topic_terms_heatmap")


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def plot_confusion(cm: np.ndarray, labels: list[str], title: str, name: str) -> plt.Figure:
    """Confusion matrix heatmap (rows = true topic, columns = predicted)."""
    short = [config.TOPIC_LABELS_EN[label].split(" (")[0] for label in labels]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=short, yticklabels=short, ax=ax)
    ax.set_xlabel("predicted topic")
    ax.set_ylabel("true topic")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    return _save(fig, name)


def plot_model_comparison(df: pd.DataFrame, name: str = "09_model_comparison") -> plt.Figure:
    """Grouped bars: metric value per model and evaluation setting.

    ``df`` columns: model, setting, metric, value.
    """
    g = sns.catplot(data=df, kind="bar", x="setting", y="value", hue="model", col="metric",
                    palette=PALETTE[:3], height=4, aspect=1.1, sharey=True)
    g.set_axis_labels("", "score")
    g.set_titles("{col_name}")
    sns.move_legend(g, "lower center", bbox_to_anchor=(0.45, -0.1), ncol=2, title=None, frameon=False)
    for ax in g.axes.flat:
        ax.set_ylim(0, 1.05)
        for p in ax.patches:
            if p.get_height() > 0:
                ax.annotate(f"{p.get_height():.2f}", (p.get_x() + p.get_width() / 2, p.get_height()),
                            ha="center", va="bottom", fontsize=8)
        plt.setp(ax.get_xticklabels(), fontsize=8)
    g.figure.suptitle("Topic classifier: TF-IDF + Logistic Regression vs PyTorch MLP on embeddings",
                      y=1.04, fontweight="bold")
    return _save(g.figure, name)


def plot_training_curve(history: pd.DataFrame, name: str = "10_mlp_training_curve") -> plt.Figure:
    """Loss curves of the PyTorch MLP."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["epoch"], history["train_loss"], label="train loss")
    if "val_loss" in history:
        ax.plot(history["epoch"], history["val_loss"], label="validation loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy")
    ax.set_title("PyTorch MLP training curve")
    ax.legend()
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# RAG evaluation
# --------------------------------------------------------------------------- #
def plot_hit_at_k(df: pd.DataFrame, name: str = "11_retrieval_hit_at_k") -> plt.Figure:
    """Grouped bars of hit@k for each (embedding model, chunking) configuration.

    ``df`` columns: config, k, hit_rate.
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=df, x="k", y="hit_rate", hue="config", palette=PALETTE[:4], ax=ax)
    for p in ax.patches:
        if p.get_height() > 0:
            ax.annotate(f"{p.get_height():.2f}", (p.get_x() + p.get_width() / 2, p.get_height()),
                        ha="center", va="bottom", fontsize=7)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("k (number of retrieved chunks)")
    ax.set_ylabel("hit@k (expected guide in top-k)")
    ax.set_title("Retrieval quality on the 35 in-scope test questions")
    sns.move_legend(ax, "upper left", bbox_to_anchor=(1.01, 1), title="embedding / chunking", fontsize=8)
    return _save(fig, name)


def plot_threshold(scores: pd.DataFrame, threshold: float, name: str = "12_refusal_threshold") -> plt.Figure:
    """Distribution of the best similarity score for in-scope vs out-of-scope questions."""
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.stripplot(data=scores, x="top_score", y="scope", hue="scope", palette=PALETTE[:2],
                  size=7, jitter=0.15, ax=ax, legend=False)
    ax.axvline(threshold, color="#C0504D", ls="--", label=f"refusal threshold = {threshold:.3f}")
    ax.set_xlabel("cosine similarity of the best chunk")
    ax.set_ylabel("")
    ax.set_title("Best retrieval score: in-scope vs out-of-scope questions")
    ax.legend(loc="lower left")
    return _save(fig, name)


def plot_prompt_comparison(df: pd.DataFrame, name: str = "13_prompt_v1_vs_v2") -> plt.Figure:
    """Grouped bars comparing prompt v1 and v2 on the answer checks.

    ``df`` columns: prompt, check, value.
    """
    fig, ax = plt.subplots(figsize=(10, 4.5))
    n = df["prompt"].nunique()
    sns.barplot(data=df, x="check", y="value", hue="prompt", palette=[PALETTE[3], PALETTE[1], PALETTE[0]][-n:],
                ax=ax)
    for p in ax.patches:
        if p.get_width() > 0 and not np.isnan(p.get_height()):
            ax.annotate(f"{p.get_height():.2f}", (p.get_x() + p.get_width() / 2, p.get_height()),
                        ha="center", va="bottom", fontsize=7)
    ax.set_ylim(0, 1.1)
    sns.move_legend(ax, "lower center", bbox_to_anchor=(0.5, -0.32), ncol=n, title=None, frameon=False)
    ax.set_xlabel("")
    ax.set_ylabel("share of questions")
    ax.set_title("Answer checks on the 40 test questions: naive prompt v1 vs engineered prompt v2")
    plt.setp(ax.get_xticklabels(), fontsize=8)
    return _save(fig, name)
