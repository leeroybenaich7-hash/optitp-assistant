"""The RAG pipeline: retrieve -> (refuse if too far) -> prompt -> generate -> cite.

    question ──► embed (E5) ──► FAISS top-k ──► best score < threshold ? ──► refusal
                                                      │ no
                                                      ▼
                                   prompt v2 (rules + few-shot + numbered excerpts)
                                                      ▼
                                    Qwen2.5-1.5B-Instruct (local) ──► answer + [n] sources
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from . import config
from .classifier import TfidfTopicClassifier
from .dataset import Corpus
from .embeddings import Embedder
from .llm import LocalLLM
from .prompts import PROMPTS
from .vectorstore import FaissStore, SearchHit

_CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass
class RAGAnswer:
    """Everything the interface needs to display an answer."""

    question: str
    answer: str
    sources: list[SearchHit]
    cited: list[int] = field(default_factory=list)  # citation numbers used in the answer
    refused: bool = False
    refusal_reason: str = ""                         # "threshold" | "llm" | ""
    top_score: float = 0.0
    topic: str = ""
    topic_confidence: float = 0.0
    retrieval_s: float = 0.0
    generation_s: float = 0.0

    @property
    def cited_sources(self) -> list[SearchHit]:
        return [h for h in self.sources if h.rank in self.cited]


def extract_citations(text: str, n_sources: int) -> list[int]:
    """Valid citation numbers found in an answer (``[2]`` -> 2), in order of appearance."""
    seen: list[int] = []
    for m in _CITATION_RE.finditer(text):
        n = int(m.group(1))
        if 1 <= n <= n_sources and n not in seen:
            seen.append(n)
    return seen


def strip_question_echo(answer: str, question: str) -> str:
    """Small models sometimes start by repeating the question: remove that echo."""
    if answer.lower().startswith(question.lower().rstrip(" ?")):
        answer = answer[len(question):].lstrip(" ?:\n")
    return answer


def is_refusal(text: str) -> bool:
    """True if the model used the refusal sentence (tolerant to quotes/punctuation)."""
    return "je ne trouve pas cette information" in text.lower()


def load_store(embedding: str = config.DEFAULT_EMBEDDING, strategy: str = config.DEFAULT_CHUNKING,
               corpus: Corpus | None = None) -> FaissStore:
    """Load the FAISS index from disk, or build it (scraping on first run)."""
    directory = FaissStore.default_dir(embedding, strategy)
    if (directory / "index.faiss").exists():
        return FaissStore.load(directory)
    corpus = corpus or Corpus.load_or_build(verbose=True)
    store = FaissStore.build(corpus.chunks_df(strategy), Embedder(embedding), strategy)
    store.save(directory)
    return store


class RAGPipeline:
    """Retrieval-augmented generation over the guides."""

    def __init__(
        self,
        store: FaissStore | None = None,
        llm: LocalLLM | None = None,
        prompt_version: str = "v2",
        top_k: int = config.TOP_K,
        threshold: float | None = config.SIMILARITY_THRESHOLD,
        topic_classifier: TfidfTopicClassifier | None = None,
    ) -> None:
        self.store = store or load_store()
        self.llm = llm or LocalLLM()
        self.prompt_version = prompt_version
        self.top_k = top_k
        self.threshold = threshold
        self.topic_classifier = topic_classifier

    @classmethod
    def default(cls, **kwargs) -> "RAGPipeline":
        """Pipeline used by the app: E5 + small chunks + prompt v2 + TF-IDF topic detector."""
        store = load_store()
        clf = TfidfTopicClassifier().fit(store.meta["body"].tolist(), store.meta["topic"].tolist())
        return cls(store=store, topic_classifier=clf, **kwargs)

    def retrieve(self, question: str) -> list[SearchHit]:
        return self.store.search(question, self.top_k)

    def detect_topic(self, question: str) -> tuple[str, float]:
        if self.topic_classifier is None:
            return "", 0.0
        proba = self.topic_classifier.predict_proba([question])[0]
        i = int(proba.argmax())
        return str(self.topic_classifier.classes_[i]), float(proba[i])

    def answer(self, question: str, generate: bool = True) -> RAGAnswer:
        """Answer one question. With ``generate=False`` only retrieval runs (fast tests)."""
        question = question.strip()
        t0 = time.perf_counter()
        hits = self.retrieve(question)
        top = hits[0].score if hits else 0.0
        topic, conf = self.detect_topic(question)
        res = RAGAnswer(question, "", hits, top_score=top, topic=topic, topic_confidence=conf,
                        retrieval_s=time.perf_counter() - t0)

        # Guardrail 1: nothing close enough in the guides -> refuse without calling the LLM.
        if self.threshold is not None and top < self.threshold:
            res.answer, res.refused, res.refusal_reason = config.REFUSAL_MESSAGE, True, "threshold"
            return res
        if not generate:
            return res

        gen = self.llm.generate(PROMPTS[self.prompt_version](question, hits))
        res.generation_s = gen.seconds
        res.answer = strip_question_echo(gen.text, question)
        res.cited = extract_citations(gen.text, len(hits))
        # Guardrail 2: the model itself says the excerpts do not contain the answer.
        if is_refusal(gen.text):
            res.refused, res.refusal_reason = True, "llm"
            res.answer = config.REFUSAL_MESSAGE
        return res
