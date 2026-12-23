"""Tests for the vector store and the RAG guardrails.

A tiny deterministic bag-of-words embedder replaces the transformer model so
the tests run in a second, offline, without downloading anything.
"""
import numpy as np
import pandas as pd
import pytest

from optitp import config
from optitp.nlp import content_tokens
from optitp.rag import RAGPipeline, extract_citations, is_refusal
from optitp.vectorstore import FaissStore

VOCAB = ["rejet", "mutuelle", "chèque", "client", "excel", "colonnes", "c2s", "lunettes", "pointer", "avis"]


class FakeEmbedder:
    key = "fake"
    model_name = "fake-bow"

    def _vec(self, texts):
        m = np.zeros((len(texts), len(VOCAB)), dtype="float32")
        for i, t in enumerate(texts):
            for tok in content_tokens(t):
                if tok in VOCAB:
                    m[i, VOCAB.index(tok)] += 1
        m += 1e-3  # avoid zero vectors
        return m / np.linalg.norm(m, axis=1, keepdims=True)

    encode_queries = _vec

    def encode_passages(self, texts, cache_dir=None):
        return self._vec(texts)


class FakeLLM:
    def __init__(self, reply="Réponse [1]."):
        self.reply, self.calls = reply, 0

    def generate(self, messages):
        self.calls += 1
        from optitp.llm import Generation
        return Generation(self.reply, 0.01, 10, 5)


@pytest.fixture()
def store():
    df = pd.DataFrame({
        "chunk_id": [f"g{i}#00" for i in range(6)],
        "slug": ["rejet", "cheque", "excel", "c2s", "pointage", "rejet2"],
        "title": ["Rejet", "Chèque", "Excel", "C2S", "Pointage", "Rejet 2"],
        "url": ["u"] * 6, "headings": ["h"] * 6, "topic": ["t"] * 6,
        "text": ["rejet mutuelle rejet", "chèque client chèque", "excel colonnes excel",
                 "c2s lunettes c2s", "pointer avis pointer", "rejet mutuelle client"],
    })
    df["body"] = df["text"]
    return FaissStore.build(df, FakeEmbedder(), "small")


def test_search_returns_k_sorted_results(store):
    hits = store.search("un rejet de la mutuelle", k=3)
    assert len(hits) == 3
    assert [h.rank for h in hits] == [1, 2, 3]
    assert hits[0].slug in {"rejet", "rejet2"}
    assert hits[0].score >= hits[1].score >= hits[2].score


def test_faiss_matches_numpy_bruteforce(store):
    q = FakeEmbedder().encode_queries(["excel colonnes", "chèque client"])
    X = store.index.reconstruct_n(0, store.index.ntotal)
    expected = np.argsort(-(q @ X.T), axis=1)[:, :2]
    _, got = store.search_vectors(q, 2)
    assert (got == expected).all()


def test_save_and_load_roundtrip(store, tmp_path, monkeypatch):
    store.save(tmp_path)
    import optitp.vectorstore as vs
    monkeypatch.setattr(vs, "Embedder", lambda key: FakeEmbedder())
    loaded = FaissStore.load(tmp_path)
    assert loaded.index.ntotal == store.index.ntotal
    assert loaded.search("excel", k=1)[0].slug == "excel"


def test_threshold_refuses_without_calling_llm(store):
    llm = FakeLLM()
    rag = RAGPipeline(store=store, llm=llm, threshold=0.99, top_k=2)
    res = rag.answer("question sans aucun mot connu")
    assert res.refused and res.refusal_reason == "threshold"
    assert res.answer == config.REFUSAL_MESSAGE
    assert llm.calls == 0


def test_answer_above_threshold_calls_llm_and_parses_citations(store):
    llm = FakeLLM("Le chèque se garde avec l'accord du client [1] [7].")
    rag = RAGPipeline(store=store, llm=llm, threshold=0.1, top_k=2)
    res = rag.answer("chèque du client")
    assert llm.calls == 1 and not res.refused
    assert res.cited == [1]          # [7] is ignored: only 2 sources were given
    assert res.cited_sources[0].slug == "cheque"


def test_llm_refusal_is_detected(store):
    rag = RAGPipeline(store=store, llm=FakeLLM("« Je ne trouve pas cette information dans les guides. »"),
                      threshold=None, top_k=2)
    res = rag.answer("chèque")
    assert res.refused and res.refusal_reason == "llm"


def test_citation_helpers():
    assert extract_citations("A [2], B [1] et encore [2].", 3) == [2, 1]
    assert is_refusal("Je ne trouve pas cette information dans les guides.")
    assert not is_refusal("Voici la réponse [1].")
