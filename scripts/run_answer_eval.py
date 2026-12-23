"""Generate answers for the 40 test questions with prompt v1 and prompt v2.

The LLM is called for every question (threshold disabled) so that the two
prompts are compared on their own; the similarity threshold is applied
afterwards in notebook 03 (``evaluation.apply_threshold``).

    python scripts/run_answer_eval.py          # both prompts, ~8 min on an Apple-silicon laptop
    python scripts/run_answer_eval.py v2       # only one prompt
"""
from __future__ import annotations

import sys
import time

import pandas as pd

from optitp import config
from optitp.evaluation import answer_metrics, answer_row, load_questions
from optitp.llm import LocalLLM
from optitp.rag import RAGPipeline, load_store


def main() -> None:
    questions = load_questions()
    store = load_store(config.DEFAULT_EMBEDDING, config.DEFAULT_CHUNKING)
    llm = LocalLLM(config.LLM_MODEL)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    for version in sys.argv[1:] or ["v1", "v2"]:
        rag = RAGPipeline(store=store, llm=llm, prompt_version=version, threshold=None)
        rows, t0 = [], time.time()
        for _, q in questions.iterrows():
            rows.append(answer_row(q, rag.answer(q["question"])))
            print(f"{version} {q['id']} {rows[-1]['seconds']:.1f}s refused={rows[-1]['refused']} "
                  f"citations={rows[-1]['n_citations']}", file=sys.stderr, flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(config.METRICS_DIR / f"answers_{version}.csv", index=False)
        print(version, answer_metrics(df), f"{(time.time() - t0) / 60:.1f} min", file=sys.stderr)


if __name__ == "__main__":
    main()
