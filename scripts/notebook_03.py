"""Source of notebooks/03_rag_eval.ipynb (run: python scripts/notebook_03.py)."""
from nbtools import SETUP, build

CELLS = [
    ("md", """
# 03 — RAG pipeline and its evaluation

```
question ─► embed (multilingual E5) ─► FAISS top-k chunks ─► best score < threshold ? ─► refusal
                                                                  │ no
                                                                  ▼
                       prompt v2 (rules + 2 few-shot examples + numbered excerpts [1]..[k])
                                                                  ▼
                        Qwen2.5-1.5B-Instruct, local (Apple GPU via PyTorch MPS) ─► answer citing [n]
```

What this notebook measures, on the hand-written test set `data/eval/questions.csv`
(35 in-scope questions with their expected guide + 5 deliberately out-of-scope questions):

1. **Retrieval**: hit@1 / hit@3 / hit@5 and MRR for 2 embedding models × 2 chunk sizes.
2. **Refusal threshold** on the best similarity score.
3. **Prompt engineering**: naive prompt v1 vs engineered few-shot prompt v2 (automatic answer checks).
4. **Latency** of the local LLM.

> Limits of this evaluation: 40 questions written by the project author, automatic checks only
> (citation present, right guide cited, refusal). Factual correctness of each sentence was **not**
> scored automatically; a few answers are read by hand at the end.
"""),
    ("code", SETUP),
    ("code", """
import numpy as np
from optitp import config, viz
from optitp.evaluation import (load_questions, retrieval_table, hit_at_k, threshold_sweep,
                               answer_metrics, apply_threshold)
from optitp.vectorstore import FaissStore
from optitp.rag import load_store

questions = load_questions()
print(questions["scope"].value_counts().to_string())
questions.head(3)[["id", "question", "expected_slug", "alt_slugs", "scope"]]
"""),
    ("md", """
## 1. Retrieval: 2 embedding models × 2 chunking strategies

*hit@k* = share of the 35 in-scope questions for which the expected guide appears among the *k* first
retrieved chunks. *Lenient* also accepts the alternative guide listed for 9 questions that two guides
answer; *strict* only accepts the main expected guide.
"""),
    ("code", """
rows, tables = [], {}
for emb in config.EMBEDDING_MODELS:
    for strategy in config.CHUNK_CONFIGS:
        store = load_store(emb, strategy)          # loads data/index/<emb>_<strategy> (built if missing)
        t = retrieval_table(store, questions)
        tables[(emb, strategy)] = t
        for mode, strict in [("lenient", False), ("strict", True)]:
            rows.append({"embedding": emb, "chunking": strategy, "n_chunks": store.index.ntotal,
                         "mode": mode, **hit_at_k(t, strict=strict)})
retrieval = pd.DataFrame(rows)
config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
retrieval.to_csv(config.METRICS_DIR / "retrieval_hit_at_k.csv", index=False)
retrieval.round(3)
"""),
    ("code", """
plot_df = (retrieval[retrieval["mode"] == "lenient"]
           .assign(config=lambda d: d["embedding"] + " / " + d["chunking"])
           .melt(id_vars="config", value_vars=["hit@1", "hit@3", "hit@5"], var_name="k", value_name="hit_rate"))
plot_df["k"] = plot_df["k"].str.replace("hit@", "")
viz.plot_hit_at_k(plot_df);
"""),
    ("md", """
**Reading.** `multilingual-e5-small` is clearly better than `paraphrase-multilingual-MiniLM-L12-v2`
on this French domain vocabulary (hit@1 0.89 vs 0.69–0.77). With E5, small and large chunks give the
same guide-level hit rates; we keep **small chunks** (120 words) because they put less irrelevant text in
the LLM prompt (4 small chunks ≈ 450 words vs 4 large ≈ 1,100 words), which is faster and gives the
1.5B model less to get confused by.

### Retrieval failures of the chosen configuration (E5 / small)
"""),
    ("code", """
best = tables[("e5", "small")]
fails = best[(best["in_scope"] == 1) & (best["rank"] > 1)]
fails[["id", "question", "expected_slug", "rank", "retrieved"]]
"""),
    ("md", """
The misses are understandable: e.g. *"the insurer paid for a class A pair but not the Sécu"* first
retrieves the guide that explains the Sécu/insurer split, and *"the client chose another frame after
the approval"* first retrieves the guides about partial payments. In every case the expected guide is
still within the top 5.

## 2. Refusal threshold

If the best chunk is not similar enough, the assistant refuses **before** calling the LLM.
"""),
    ("code", """
compare = pd.concat([tables[(e, "small")][["id", "scope", "top_score"]].assign(embedding=e)
                     for e in config.EMBEDDING_MODELS])
compare.groupby(["embedding", "scope"])["top_score"].describe()[["min", "50%", "max"]].round(3)
"""),
    ("md", """
E5 similarities are squeezed into a narrow band (≈ 0.84–0.93, a known property of E5 models), and the
out-of-scope questions are **not** far from the in-scope ones: they share vocabulary (*remboursement,
classe, tiers payant, logiciel*). With MiniLM the two groups overlap completely.

Rule used: **threshold = lowest in-scope score − 0.01**, so that no in-scope question of the test set is
refused by the threshold. Questions above the threshold still have a second guardrail: prompt v2 asks
the LLM to answer with the refusal sentence when the excerpts do not contain the answer.
"""),
    ("code", """
ins_min = best.loc[best["in_scope"] == 1, "top_score"].min()
threshold = round(float(ins_min) - 0.01, 3)
sweep = threshold_sweep(best)
print(f"lowest in-scope score = {ins_min:.3f}  ->  threshold = {threshold}  (config.SIMILARITY_THRESHOLD = {config.SIMILARITY_THRESHOLD})")
sweep.iloc[::5].round(3)
"""),
    ("code", """
viz.plot_threshold(best, threshold);
best.loc[best["in_scope"] == 0, ["id", "question", "top_score"]].assign(refused_by_threshold=lambda d: d["top_score"] < threshold)
"""),
    ("md", """
**Honest caveat.** The threshold is tuned on the same 40 questions it is evaluated on (there is no
separate validation set) and the margin between the groups is a few thousandths of cosine similarity.
It must be read as an indication, not a guarantee; it is one guardrail among two.

## 3. Prompt engineering: v1 (naive) vs v2 (engineered, few-shot)
"""),
    ("code", """
from optitp.prompts import SYSTEM_V1, SYSTEM_V2, build_messages_v2
print("=== v1 system prompt ===\\n" + SYSTEM_V1 + "\\n")
print("=== v2 system prompt ===\\n" + SYSTEM_V2)
print("\\nv2 = system + 3 few-shot exchanges (two cited answers, one refusal) + the question:",
      len(build_messages_v2("?", [])), "messages")
"""),
    ("md", """
Answers were generated for the 40 questions with **each prompt**, with the threshold disabled so that
the prompts are compared on their own (`python scripts/run_answer_eval.py`, about 6 minutes; the cell
below re-runs it only if the CSV files are missing). Decoding is greedy, so results are reproducible.
"""),
    ("code", """
import subprocess, sys
paths = {v: config.METRICS_DIR / f"answers_{v}.csv" for v in ["v1", "v2"]}
if not all(p.exists() for p in paths.values()):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "run_answer_eval.py")], check=True)

def load_answers(v):
    df = pd.read_csv(paths[v])
    df["relevant"] = questions.set_index("id").loc[df["id"], "relevant"].values
    return df

answers = {v: load_answers(v) for v in paths}
final = apply_threshold(answers["v2"], config.SIMILARITY_THRESHOLD)
summary = pd.DataFrame({
    "v1 naive (no threshold)": answer_metrics(answers["v1"]),
    "v2 engineered (no threshold)": answer_metrics(answers["v2"]),
    f"v2 + threshold {config.SIMILARITY_THRESHOLD} (final)": answer_metrics(final),
}).T
summary.to_csv(config.METRICS_DIR / "answer_metrics.csv")
summary.round(3)
"""),
    ("code", """
labels = {"answered_in_scope": "in-scope\\nanswered", "cites_source": "answer cites\\na source [n]",
          "cites_expected_guide": "cites the\\nexpected guide", "refused_out_of_scope": "out-of-scope\\nrefused",
          "decision_accuracy": "answer/refuse\\ndecision correct"}
plot = (summary.drop(columns=["avg_seconds", "cites_all_sources"]).rename(columns=labels).reset_index(names="prompt")
        .melt(id_vars="prompt", var_name="check", value_name="value"))
plot["prompt"] = plot["prompt"].str.replace(" (final)", " = final")
viz.plot_prompt_comparison(plot);
"""),
    ("md", "### What the checks hide: reading some answers"),
    ("code", """
pd.set_option("display.max_colwidth", 400)
ids = ["q17", "q26", "q37", "q39"]
side = pd.DataFrame({
    "question": answers["v1"].set_index("id").loc[ids, "question"],
    "v1": answers["v1"].set_index("id").loc[ids, "answer"],
    "v2 + threshold": final.set_index("id").loc[ids, "answer"],
})
side
"""),
    ("code", """
# Out-of-scope questions: what happened with each configuration
oos_ids = questions.loc[questions["in_scope"] == 0, "id"]
pd.DataFrame({
    "question": final.set_index("id").loc[oos_ids, "question"],
    "top_score": final.set_index("id").loc[oos_ids, "top_score"].round(3),
    "v1 refused": answers["v1"].set_index("id").loc[oos_ids, "refused"],
    "v2 refused": answers["v2"].set_index("id").loc[oos_ids, "refused"],
    "final refused (how)": final.set_index("id").loc[oos_ids].apply(
        lambda r: r["refusal_reason"] if r["refused"] else "NOT refused", axis=1),
})
"""),
    ("code", """
# In-scope questions wrongly refused or answered without citation by the final configuration
bad = final[(final["in_scope"] == 1) & (final["refused"] | ~final["cites_source"])]
bad[["id", "question", "refused", "refusal_reason", "n_citations", "answer"]]
"""),
    ("md", "## 4. Latency of the local LLM and an end-to-end run"),
    ("code", """
from optitp.llm import best_device
lat = pd.DataFrame({v: df.loc[df["seconds"] > 0, "seconds"].describe() for v, df in answers.items()}).T
print("LLM:", config.LLM_MODEL, "| device:", best_device())
lat[["count", "mean", "50%", "max"]].round(1)
"""),
    ("code", """
from optitp.rag import RAGPipeline
rag = RAGPipeline.default()
res = rag.answer("Combien de temps un accord de prise en charge reste-t-il valable ?")
print(res.answer, "\\n")
print(f"topic: {config.TOPIC_LABELS_EN.get(res.topic)} ({res.topic_confidence:.0%}) | "
      f"retrieval {res.retrieval_s:.2f}s | generation {res.generation_s:.1f}s")
for h in res.sources:
    print(f"[{h.rank}] {h.score:.3f}  {h.title}  ({h.url})")
"""),
    ("md", """
## 5. Conclusions

**Retrieval works well.** With `multilingual-e5-small` and 120-word chunks, the expected guide is the
first result for 31 of 35 in-scope questions (hit@1 = 0.89), in the top 3 for 33 (0.94) and in the top 5
for all 35 (1.00, lenient). The MiniLM model is clearly weaker (hit@1 0.69–0.77). Chunk size barely
changes guide-level hit rates with E5.

**Prompt engineering made the biggest difference.** With the naive prompt v1 the 1.5B model *never*
cites a source and answers all 5 out-of-scope questions with invented content (e.g. a VAT rate, which is
not in the guides). The engineered prompt v2 — rules, three few-shot examples, and above all the rules
repeated right after the question — brings citations to 86 % of answers, the expected guide among the
cited ones to 83 %, and refuses 4 of 5 out-of-scope questions by itself, while still answering every
in-scope question. An earlier version of v2 without the repeated reminder refused nothing and cited in
only 14 % of answers: small models follow the instructions closest to the question.

**Two guardrails together.** Adding the similarity threshold (0.855) refuses the last out-of-scope
question (pharmacy generics) before the LLM is called: 5/5 out-of-scope refused, 35/35 in-scope answered.
This perfect score must be read with care: the threshold was chosen on these same 40 questions.

**What is not solved (honest list).**
* *Lazy citations*: about a quarter of answered questions cite all four excerpts (`Sources : [1] [2] [3] [4]`),
  which makes the "cites the expected guide" check easy to pass.
* *No automatic fact-checking*: the checks verify citations and refusals, not each sentence. Reading the
  answers shows mostly faithful copies of the guides, but also some invented advice (e.g. "contact the
  Sécu customer service" for q02) and some uncited answers.
* *Small, self-written test set* (40 questions, 5 out of scope): numbers have wide uncertainty.

**Latency.** `Qwen2.5-1.5B-Instruct` runs locally on the Apple GPU (MPS) in about 3 s per answer on
average with prompt v2 (6 s with v1, whose answers are longer): far below the 40 s budget, so the 1.5B
model is used rather than the 0.5B fallback.
"""),
]

if __name__ == "__main__":
    import sys
    build("03_rag_eval", CELLS, execute="--no-exec" not in sys.argv)
