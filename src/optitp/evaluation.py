"""Evaluation of retrieval (hit@k, MRR), of the refusal threshold and of the
generated answers (citations, refusals)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .rag import RAGAnswer, extract_citations, is_refusal
from .vectorstore import FaissStore


def load_questions() -> pd.DataFrame:
    """The hand-written test set (``data/eval/questions.csv``)."""
    q = pd.read_csv(config.EVAL_DIR / "questions.csv", dtype={"alt_slugs": str, "expected_slug": str})
    q["alt_slugs"] = q["alt_slugs"].fillna("")
    q["expected_slug"] = q["expected_slug"].fillna("")
    q["relevant"] = q.apply(
        lambda r: {r["expected_slug"], *[s for s in r["alt_slugs"].split(";") if s]} - {""}, axis=1)
    q["scope"] = np.where(q["in_scope"] == 1, "in scope", "out of scope")
    return q


def retrieval_table(store: FaissStore, questions: pd.DataFrame, k_max: int = 5) -> pd.DataFrame:
    """One row per question: top score and the slugs of the ``k_max`` retrieved chunks."""
    vecs = store.embedder.encode_queries(questions["question"].tolist())
    scores, idx = store.search_vectors(vecs, k_max)
    slugs = store.meta["slug"].to_numpy()
    out = questions.copy()
    out["top_score"] = scores[:, 0]
    out["retrieved"] = [list(slugs[row]) for row in idx]

    def first_rank(row, strict: bool) -> float:
        target = {row["expected_slug"]} if strict else row["relevant"]
        for r, s in enumerate(row["retrieved"], start=1):
            if s in target:
                return r
        return np.inf

    out["rank_strict"] = out.apply(first_rank, axis=1, strict=True)
    out["rank"] = out.apply(first_rank, axis=1, strict=False)
    return out


def hit_at_k(table: pd.DataFrame, ks: tuple[int, ...] = (1, 3, 5), strict: bool = False) -> dict[str, float]:
    """hit@k and MRR over the in-scope questions.

    hit@k = share of questions whose expected guide appears among the k first
    retrieved chunks. Lenient mode also accepts the alternative guides listed in
    the test set (some questions are answered by two guides).
    """
    t = table[table["in_scope"] == 1]
    col = "rank_strict" if strict else "rank"
    res = {f"hit@{k}": float((t[col] <= k).mean()) for k in ks}
    res["MRR@5"] = float((1 / t[col]).replace(0, 0).mean())
    return res


def threshold_sweep(table: pd.DataFrame, thresholds: np.ndarray | None = None) -> pd.DataFrame:
    """For each threshold: share of in-scope questions kept and of out-of-scope refused."""
    thresholds = thresholds if thresholds is not None else np.round(np.arange(0.70, 0.95, 0.005), 3)
    rows = []
    ins, oos = table[table["in_scope"] == 1], table[table["in_scope"] == 0]
    for th in thresholds:
        kept = float((ins["top_score"] >= th).mean())
        refused = float((oos["top_score"] < th).mean())
        rows.append({"threshold": th, "in_scope_answered": kept, "out_of_scope_refused": refused,
                     "balanced_accuracy": (kept + refused) / 2})
    return pd.DataFrame(rows)


def answer_row(q: pd.Series, res: RAGAnswer) -> dict:
    """Automatic checks on one generated answer."""
    cited_slugs = {h.slug for h in res.sources if h.rank in res.cited}
    return {
        "id": q["id"], "question": q["question"], "scope": q["scope"], "in_scope": q["in_scope"],
        "top_score": res.top_score, "answer": res.answer, "refused": res.refused,
        "refusal_reason": res.refusal_reason, "n_citations": len(res.cited),
        "cites_source": len(res.cited) > 0,
        "cites_expected_guide": bool(cited_slugs & q["relevant"]) if q["in_scope"] == 1 else False,
        "seconds": res.generation_s, "topic": res.topic,
    }


def answer_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Aggregate answer checks.

    * answered_in_scope: in-scope questions that got an answer (not refused);
    * cites_source / cites_expected_guide / cites_all_sources: among answered in-scope questions;
    * refused_out_of_scope: out-of-scope questions correctly refused;
    * decision_accuracy: answer-vs-refuse decision correct, over all questions.
    """
    ins, oos = df[df["in_scope"] == 1], df[df["in_scope"] == 0]
    answered = ins[~ins["refused"]]
    correct = (ins["refused"] == False).sum() + oos["refused"].sum()  # noqa: E712
    return {
        "answered_in_scope": float((~ins["refused"]).mean()),
        "cites_source": float(answered["cites_source"].mean()) if len(answered) else 0.0,
        "cites_expected_guide": float(answered["cites_expected_guide"].mean()) if len(answered) else 0.0,
        # Lazy citing: the answer cites every excerpt it was given (makes the check above too easy).
        "cites_all_sources": float((answered["n_citations"] >= config.TOP_K).mean()) if len(answered) else 0.0,
        "refused_out_of_scope": float(oos["refused"].mean()),
        "decision_accuracy": float(correct / len(df)),
        "avg_seconds": float(df.loc[df["seconds"] > 0, "seconds"].mean()),
    }


def apply_threshold(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Simulate the similarity-threshold guardrail on answers generated without it."""
    out = df.copy()
    low = out["top_score"] < threshold
    out.loc[low, ["refused", "cites_source", "cites_expected_guide"]] = [True, False, False]
    out.loc[low, "refusal_reason"] = "threshold"
    out.loc[low, "answer"] = config.REFUSAL_MESSAGE
    out.loc[low, "n_citations"] = 0
    out.loc[low, "seconds"] = 0.0
    return out


__all__ = ["load_questions", "retrieval_table", "hit_at_k", "threshold_sweep", "answer_row",
           "answer_metrics", "apply_threshold", "extract_citations", "is_refusal"]
