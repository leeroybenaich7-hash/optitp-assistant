"""OptiTP Assistant — Gradio interface.

    python app.py            # then open http://127.0.0.1:7860

Tab 1 "Assistant": ask a question in French, get a cited answer, the sources
(title, link, similarity score) and the detected topic.
Tab 2 "Evaluation": the measured metrics and charts.
Tab 3 "About": data, models, ethics and limitations.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

from optitp import config  # noqa: E402
from optitp.rag import RAGAnswer, RAGPipeline  # noqa: E402

EXAMPLES = [
    "Combien de temps un accord de prise en charge reste-t-il valable ?",
    "La mutuelle a rejeté le dossier pour droits fermés, le client doit-il payer ?",
    "Comment calculer le reste à charge du client sur une paire de lunettes ?",
    "Un client C2S doit-il avancer de l'argent pour ses lunettes ?",
    "Quel est le taux de TVA applicable aux lentilles de contact ?",
]

DISCLAIMER = ("*Generated from the public Vizor guides only. This is not legal advice: the official text "
              "in force prevails, and each insurer's contract sets its own conditions.*")

print("Loading the RAG pipeline (FAISS index, embeddings, topic classifier)...", flush=True)
RAG = RAGPipeline.default()


def _sources_markdown(res: RAGAnswer) -> str:
    """Numbered list of retrieved chunks, the cited ones marked."""
    lines = ["| # | Source: guide (link) — section | Score | Cited |", "|:-:|---|:-:|:-:|"]
    for h in res.sources:
        cited = "yes" if h.rank in res.cited else "–"
        section = h.headings.split(" / ")[0]
        lines.append(f"| {h.rank} | [{h.title}]({h.url}) — *{section}* | {h.score:.3f} | {cited} |")
    return "\n".join(lines)


def ask(question: str) -> tuple[str, str, str]:
    """Gradio callback: returns (answer markdown, topic markdown, sources markdown)."""
    if not question or not question.strip():
        return "Please type a question (in French).", "", ""
    res = RAG.answer(question)
    if res.refused:
        why = ("the closest guide passage is below the similarity threshold "
               f"({res.top_score:.3f} < {RAG.threshold})" if res.refusal_reason == "threshold"
               else "the model found no answer in the retrieved passages")
        answer = f"**{res.answer}**\n\n*Refused: {why}.*"
    else:
        body = res.answer.replace("\n", "  \n")  # keep the model's line breaks in Markdown
        answer = f"{body}\n\n{DISCLAIMER}\n\n*Generated locally by {config.LLM_MODEL} in {res.generation_s:.1f} s.*"
    topic = (f"**Detected topic:** {config.TOPIC_LABELS_EN.get(res.topic, res.topic)} "
             f"({config.TOPIC_LABELS_FR.get(res.topic, '')}) — confidence {res.topic_confidence:.0%}  \n"
             f"**Best similarity:** {res.top_score:.3f} (threshold {RAG.threshold})")
    return answer, topic, _sources_markdown(res)


def _metrics_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    m = config.METRICS_DIR
    retrieval = pd.read_csv(m / "retrieval_hit_at_k.csv").round(3)
    retrieval = retrieval[retrieval["mode"] == "lenient"].drop(columns="mode")
    answers = pd.read_csv(m / "answer_metrics.csv").round(3).rename(columns={"Unnamed: 0": "configuration"})
    clf = pd.read_csv(m / "classifier_comparison.csv")
    clf = (clf.pivot_table(index="setting", columns=["model", "metric"], values="value").round(3))
    clf.columns = [f"{a} — {b}" for a, b in clf.columns]
    return retrieval, answers, clf.reset_index()


def build_ui() -> gr.Blocks:
    retrieval, answers, clf = _metrics_tables()
    fig = lambda name: str(config.FIGURES_DIR / name)  # noqa: E731
    with gr.Blocks(title="OptiTP Assistant") as demo:
        gr.Markdown("# OptiTP Assistant\nAnswers French opticians' *tiers payant* questions from 16 public "
                    "guides, with sources. Ask in French.")
        with gr.Tab("Assistant"):
            with gr.Row():
                with gr.Column(scale=3):
                    question = gr.Textbox(label="Your question (in French)", lines=2,
                                          placeholder="Ex. : Que faire quand une mutuelle rejette un dossier ?",
                                          elem_id="question")
                    ask_btn = gr.Button("Ask", variant="primary", elem_id="ask")
                    gr.Examples(EXAMPLES, inputs=question, label="Example questions")
                with gr.Column(scale=4):
                    answer = gr.Markdown(label="Answer", elem_id="answer")
                    topic = gr.Markdown(elem_id="topic")
            gr.Markdown("### Sources (retrieved guide passages)")
            sources = gr.Markdown(elem_id="sources")
            ask_btn.click(ask, inputs=question, outputs=[answer, topic, sources])
            question.submit(ask, inputs=question, outputs=[answer, topic, sources])

        with gr.Tab("Evaluation", elem_id="tab-eval"):
            gr.Markdown("Measured on `data/eval/questions.csv`: 35 in-scope questions with their expected "
                        "guide + 5 deliberately out-of-scope questions. See notebook 03 for details and caveats.")
            gr.Markdown("### Retrieval (hit@k = expected guide among the k first chunks)")
            gr.Dataframe(retrieval, interactive=False)
            gr.Image(fig("11_retrieval_hit_at_k.png"), show_label=False, height=330)
            gr.Markdown("### Answers: naive prompt v1 vs engineered prompt v2 (+ similarity threshold)")
            gr.Dataframe(answers, interactive=False)
            with gr.Row():
                gr.Image(fig("13_prompt_v1_vs_v2.png"), show_label=False, height=300)
                gr.Image(fig("12_refusal_threshold.png"), show_label=False, height=300)
            gr.Markdown("### Topic classifier: TF-IDF + Logistic Regression vs PyTorch MLP")
            gr.Dataframe(clf, interactive=False)
            gr.Image(fig("09_model_comparison.png"), show_label=False, height=300)

        with gr.Tab("About"):
            gr.Markdown(ABOUT)
    return demo


ABOUT = f"""
### How it works
1. The 16 public guides of `vizor.onlee.fr/guides/` are scraped politely, cleaned and cut into
   {len(RAG.store.meta)} chunks of about 120 words.
2. Each chunk is embedded with `{config.EMBEDDING_MODELS[config.DEFAULT_EMBEDDING]}` and stored in a FAISS index.
3. A question is embedded the same way; the {config.TOP_K} closest chunks are retrieved.
4. If the best similarity is below {config.SIMILARITY_THRESHOLD}, the assistant refuses.
5. Otherwise `{config.LLM_MODEL}`, running locally, writes a short French answer citing the chunks [n].

### Ethics and limits
- Only public content is used. No customer or patient data (health data, GDPR) is ever processed.
- Not legal advice: the official text in force prevails.
- A small LLM can still make mistakes: always check the cited source.
- The guides are written by a software vendor (Vizor), so the corpus may favour software solutions.
"""


if __name__ == "__main__":
    # Warm-up: load the LLM once so the first real question is fast.
    RAG.llm.generate([{"role": "user", "content": "Bonjour"}], max_new_tokens=2)
    build_ui().launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7860)),
                      theme=gr.themes.Soft(), show_error=True)
