"""Build presentation/OptiTP_Assistant.pptx from the Developers Institute template.

The template's theme, layouts and title slide are reused; its instruction
slides are filled or removed. Run: python scripts/make_presentation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
TEMPLATE = ROOT / "presentation" / "DI_template.pptx"
OUT = ROOT / "presentation" / "OptiTP_Assistant.pptx"
FIG = ROOT / "reports" / "figures"
REPO = "https://github.com/leeroybenaich7-hash/optitp-assistant"

WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREY = RGBColor(0xBF, 0xC4, 0xCC)
ACCENT = RGBColor(0x6F, 0xB7, 0xE8)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def remove_shape(shape) -> None:
    shape._element.getparent().remove(shape._element)


def drop_time_placeholders(slide) -> None:
    """Remove the red 'Time of presentation' hints of the template."""
    for sh in list(slide.shapes):
        if sh.has_text_frame and sh.text_frame.text.startswith("Time of presentation"):
            remove_shape(sh)


def _no_native_bullet(p) -> None:
    """Template body placeholders add their own bullets: switch them off (we draw ours)."""
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", "0")
    pPr.set("indent", "0")
    for tag in ("a:buChar", "a:buAutoNum", "a:buNone"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    pPr.insert(0, pPr.makeelement(qn("a:buNone"), {}))


def fill(tf, items: list, size: int = 14, space_after: int = 6) -> None:
    """Write bullet items into a text frame.

    An item is a string, or a tuple (bold_prefix, rest). Strings starting with
    '## ' are rendered as small accent headings.
    """
    tf.clear()
    tf.word_wrap = True
    first = True
    for item in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(space_after)
        _no_native_bullet(p)
        if isinstance(item, str) and item.startswith("## "):
            r = p.add_run()
            r.text = item[3:]
            r.font.size, r.font.bold, r.font.color.rgb = Pt(size), True, ACCENT
            continue
        bold, rest = item if isinstance(item, tuple) else ("", item)
        r0 = p.add_run()
        r0.text = "•  "
        r0.font.size, r0.font.color.rgb = Pt(size), ACCENT
        if bold:
            r1 = p.add_run()
            r1.text = bold
            r1.font.size, r1.font.bold, r1.font.color.rgb = Pt(size), True, WHITE
        r2 = p.add_run()
        r2.text = rest
        r2.font.size, r2.font.color.rgb = Pt(size), GREY


def textbox(slide, left, top, width, height, items, size=13):
    tb = slide.shapes.add_textbox(left, top, width, height)
    fill(tb.text_frame, items, size)
    return tb


def set_title(slide, text: str, size: int = 26) -> None:
    t = slide.shapes.title
    t.text = text
    for p in t.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(size)


def picture(slide, path: Path, left, top, width=None, height=None):
    return slide.shapes.add_picture(str(path), left, top, width=width, height=height)


def delete_slide(prs, index: int) -> None:
    ids = prs.slides._sldIdLst
    el = list(ids)[index]
    prs.part.drop_rel(el.rId)
    ids.remove(el)


# --------------------------------------------------------------------------- #
def main() -> None:
    prs = Presentation(str(TEMPLATE))
    L = {layout.name: layout for layout in prs.slide_layouts}
    title_s, overview_s, stack_s, features_s = (prs.slides[i] for i in range(4))

    # 1. Title slide (template slide 0) ------------------------------------ #
    for sh in title_s.shapes:
        if sh.has_text_frame and "MY PROJECT NAME" in sh.text_frame.text:
            tf = sh.text_frame
            lines = [("OptiTP Assistant", 30, True, WHITE),
                     ("A RAG assistant answering opticians' third-party payment (tiers payant) questions",
                      15, False, GREY),
                     ("Leeroy Benaich — Full-Stack & AI Bootcamp 2027, Developers Institute", 14, False, GREY)]
            tf.clear()
            for i, (txt, size, bold, color) in enumerate(lines):
                p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                p.alignment = 2  # center
                p.space_after = Pt(8)
                r = p.add_run()
                r.text = txt
                r.font.size, r.font.bold, r.font.color.rgb = Pt(size), bold, color

    # 2. Project overview (template slide 1) ------------------------------ #
    drop_time_placeholders(overview_s)
    set_title(overview_s, "1. Project overview")
    body = [p for p in overview_s.placeholders if p.placeholder_format.idx == 1][0]
    fill(body.text_frame, [
        ("Real-life problem: ", "with tiers payant, a French optician hands over the glasses and advances the "
         "money; the national health insurance (Sécu) and the client's insurer (mutuelle) pay later."),
        ("Pain: ", "rejected claims, partial payments, prior approvals, payment advice matching, 100 % Santé, "
         "C2S… the rules are scattered and small teams keep asking the same questions."),
        ("Target users: ", "independent opticians and their staff, at the counter or at month-end."),
        ("Purpose: ", "answer in French, only from 16 trusted public guides, always with sources — "
                      "and say « je ne trouve pas » instead of guessing."),
        ("Motivation: ", "I build Vizor, a tiers-payant follow-up tool for opticians; these questions come "
                         "back every week."),
    ], size=14, space_after=9)

    # 3. Tools & technologies (template slide 2, body replaced by 2 columns) #
    drop_time_placeholders(stack_s)
    set_title(stack_s, "2. Tools & technologies")
    body = [p for p in stack_s.placeholders if p.placeholder_format.idx == 1][0]
    remove_shape(body)
    textbox(stack_s, Emu(311700), Emu(1050000), Emu(4200000), Emu(3800000), [
        "## Learned in the bootcamp",
        ("Python: ", "OOP, type hints, package structure"),
        ("pandas, NumPy: ", "data wrangling"),
        ("Matplotlib, Seaborn: ", "13 charts"),
        ("scikit-learn: ", "TF-IDF, Logistic Regression, CV"),
        ("PyTorch: ", "MLP classifier"),
        ("NLP: ", "tokenisation, stopwords, chunking"),
        ("Hugging Face: ", "pre-trained models"),
        ("Prompt engineering, RAG, ", "vector database"),
        ("Git / GitHub: ", "branches, pull requests"),
    ], size=13)
    textbox(stack_s, Emu(4650000), Emu(1050000), Emu(4200000), Emu(3800000), [
        "## Self-taught for this project",
        ("FAISS: ", "IndexFlatIP, save / load"),
        ("multilingual-e5-small: ", "query / passage prefixes"),
        ("Qwen2.5-1.5B-Instruct: ", "local LLM on the Apple GPU (MPS)"),
        ("Gradio: ", "web interface with tabs"),
        ("BeautifulSoup: ", "polite, cached scraping"),
        ("pytest: ", "fake embedder and fake LLM"),
        ("Playwright + ffmpeg: ", "headless demo video"),
        ("python-pptx: ", "these slides, from the DI template"),
    ], size=13)

    # 4. Solution & features (template slide 3) ---------------------------- #
    drop_time_placeholders(features_s)
    set_title(features_s, "3. Solution & features")
    body = [p for p in features_s.placeholders if p.placeholder_format.idx == 1][0]
    body.left, body.top, body.width, body.height = Emu(311700), Emu(1000000), Emu(3500000), Emu(3900000)
    fill(body.text_frame, [
        ("Scraper + cleaning: ", "16 guides → 221 chunks of ~120 words"),
        ("Retrieval: ", "multilingual embeddings in a FAISS index"),
        ("Answer: ", "local LLM, French, citing [n]"),
        ("Two guardrails: ", "similarity threshold + exact refusal sentence"),
        ("Sources shown: ", "title, link, section, score"),
        ("Detected topic: ", "TF-IDF + LogReg classifier"),
        ("Evaluation tab: ", "all metrics in the app"),
        ("Benefit: ", "a sourced answer in ~3 s, free, private"),
    ], size=12, space_after=5)
    from make_demo_video import WORK, architecture_card  # reuse the video's diagram
    WORK.mkdir(parents=True, exist_ok=True)
    picture(features_s, architecture_card(), Emu(3950000), Emu(1050000), width=Emu(4950000))

    # 5. Results: retrieval + prompts -------------------------------------- #
    s = prs.slides.add_slide(L["TITLE_ONLY"])
    set_title(s, "3. Results — retrieval and answers (40 test questions)", 22)
    picture(s, FIG / "13_prompt_v1_vs_v2.png", Emu(250000), Emu(1050000), width=Emu(5300000))
    textbox(s, Emu(5700000), Emu(1000000), Emu(3250000), Emu(3900000), [
        ("Retrieval (E5, small chunks): ", "hit@1 0.89 · hit@3 0.94 · hit@5 1.00 (MiniLM: 0.77 · 0.83 · 0.83)"),
        ("Prompt v1 → v2: ", "answers citing a source 0 % → 86 %; out-of-scope refused 0/5 → 4/5"),
        ("+ threshold 0.855: ", "5/5 refused, 35/35 in-scope answered"),
        ("LLM: ", "Qwen2.5-1.5B, ~3 s per answer, local"),
        ("Honest caveats: ", "threshold tuned on the same questions; 26 % of answers cite all sources"),
    ], size=12)

    # 6. Results: classifier ----------------------------------------------- #
    s = prs.slides.add_slide(L["TITLE_ONLY"])
    set_title(s, "3. Results — topic classifier: classical ML vs deep learning", 22)
    picture(s, FIG / "09_model_comparison.png", Emu(250000), Emu(1100000), width=Emu(5600000))
    textbox(s, Emu(6000000), Emu(1000000), Emu(2950000), Emu(3900000), [
        ("5 topics ", "made by grouping the 16 guides"),
        ("TF-IDF + LogReg: ", "0.92 (5-fold CV), 0.83 on user questions"),
        ("PyTorch MLP on embeddings: ", "0.80 and 0.77"),
        ("Unseen guide: ", "both fall to ~0.3 — the random split was optimistic"),
        ("Choice: ", "TF-IDF in the app (better, faster, explainable)"),
    ], size=12)

    # 7. Demo video + code ------------------------------------------------- #
    s = prs.slides.add_slide(L["TITLE_ONLY"])
    set_title(s, "Demo video + code", 24)
    picture(s, ROOT / "docs" / "screenshots" / "app_assistant.png", Emu(250000), Emu(1050000),
            width=Emu(5000000))
    textbox(s, Emu(5450000), Emu(1000000), Emu(3500000), Emu(3900000), [
        ("Video (3 min): ", f"{REPO}/blob/main/demo/optitp_demo.mp4"),
        ("Code to show: ", "rag.py → answer() and its two guardrails"),
        ("", "prompts.py → prompt v2 and the reminder"),
        ("", "vectorstore.py → FAISS build / search"),
        ("", "classifier.py → PyTorch MLP"),
        ("Run: ", "python -m optitp.build_index, then python app.py"),
    ], size=12)

    # 8. Challenges -------------------------------------------------------- #
    s = prs.slides.add_slide(L["TITLE_AND_BODY"])
    set_title(s, "4. Challenges faced & how I solved them", 24)
    fill(s.placeholders[1].text_frame, [
        ("The 1.5B model ignored the rules: ", "no citations, invented a VAT rate. → Rules repeated right after the "
         "question + 3 few-shot examples: citations 14 % → 86 %, refusals 0 → 4/5."),
        ("Out-of-scope questions look similar: ", "E5 scores sit in 0.84–0.93. → Similarity threshold measured on the "
         "test set + LLM refusal as a second guardrail."),
        ("Optimistic classifier score: ", "0.92 on a random split. → Leave-one-guide-out test revealed ~0.3; "
         "reported honestly."),
        ("faiss + PyTorch crashed on macOS ", "(two OpenMP runtimes). → Import order, single-thread faiss, a test "
         "checking faiss against NumPy."),
        ("Copyright of the corpus: ", "the scraped text is not committed; the code rebuilds it."),
    ], size=13, space_after=8)

    # 9. Ethics ------------------------------------------------------------ #
    s = prs.slides.add_slide(L["TITLE_AND_BODY"])
    set_title(s, "Ethics", 24)
    fill(s.placeholders[1].text_frame, [
        ("Public content only: ", "never customer or patient data — tiers payant files contain health data (GDPR)."),
        ("Not legal advice: ", "disclaimer on every answer; the official text in force prevails."),
        ("Hallucinations: ", "reduced by citations, the refusal sentence and the threshold — not removed."),
        ("Bias: ", "the guides come from one software vendor (Vizor) and may favour software solutions."),
        ("Explainability: ", "sources, scores, cited excerpts and detected topic are shown with every answer."),
        ("Privacy by design: ", "all models run locally; no question leaves the computer."),
    ], size=14, space_after=8)

    # 10. Future steps + links -------------------------------------------- #
    s = prs.slides.add_slide(L["TITLE_AND_BODY"])
    set_title(s, "5. Future steps", 24)
    fill(s.placeholders[1].text_frame, [
        ("More sources: ", "official pages (Ameli, Service-Public) and more guides per topic."),
        ("Better evaluation: ", "questions written by real opticians, a validation set for the threshold, "
         "human or LLM-as-judge scoring of facts."),
        ("Better retrieval: ", "hybrid BM25 + embeddings, a re-ranker, sentence-level citation checks."),
        ("Bigger local model ", "(Qwen2.5-3B/7B, quantised) and streaming answers."),
        "## Links",
        ("GitHub: ", REPO),
        ("Video: ", f"{REPO}/blob/main/demo/optitp_demo.mp4"),
    ], size=14, space_after=7)

    # Remove the template's instruction slides (4..7), keep our order --------- #
    for idx in [7, 6, 5, 4]:
        delete_slide(prs, idx)
    prs.save(str(OUT))
    print(f"{OUT} — {len(prs.slides)} slides")


if __name__ == "__main__":
    main()
