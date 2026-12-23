"""Build the silent demo video ``demo/optitp_demo.mp4`` (captions burned in).

1. Title / problem / architecture cards (Pillow).
2. A headless Playwright recording of the running Gradio app (start it first
   with ``python app.py``), with timed captions.
3. A code walkthrough: key functions rendered with Pygments.
4. Results, ethics and end cards.
Everything is assembled with ffmpeg (libx264, 1280x720, 30 fps).

    python app.py &                      # in another terminal
    python scripts/make_demo_video.py

Set PLAYWRIGHT_CHROMIUM=/path/to/chrome-headless-shell to use an already
installed browser instead of ``playwright install chromium``.
"""
from __future__ import annotations

import asyncio
import inspect
import os
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
WORK = ROOT / "demo" / "work"
OUT = ROOT / "demo" / "optitp_demo.mp4"
W, H, FPS = 1280, 720, 30
URL = os.environ.get("APP_URL", "http://127.0.0.1:7860/")

NAVY, BLUE, GREY, LIGHT, WHITE = "#1F3A5F", "#4F81BD", "#5A6270", "#F3F5F8", "#FFFFFF"
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"
MONO = "/System/Library/Fonts/Menlo.ttc"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(FONT, size, index=1 if bold else 0)
    except OSError:  # non-macOS fallback
        return ImageFont.load_default(size)


# --------------------------------------------------------------------------- #
# Cards
# --------------------------------------------------------------------------- #
def card(title: str, lines: list[str], name: str, subtitle: str = "", footer: str = "") -> Path:
    img = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 8], fill=NAVY)
    d.text((80, 70), title, font=font(46, True), fill=NAVY)
    y = 140
    if subtitle:
        d.text((80, y), subtitle, font=font(26), fill=GREY)
        y += 60
    for line in lines:
        bullet = line.startswith("• ")
        wrapped = textwrap.wrap(line[2:] if bullet else line, width=78)
        for i, w in enumerate(wrapped):
            if bullet and i == 0:
                d.ellipse([84, y + 12, 94, y + 22], fill=BLUE)
            d.text((110 if bullet else 80, y), w, font=font(27), fill="#222222")
            y += 38
        y += 14
    if footer:
        d.text((80, H - 70), footer, font=font(20), fill=GREY)
    path = WORK / f"{name}.png"
    img.save(path)
    return path


def architecture_card() -> Path:
    img = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 8], fill=NAVY)
    d.text((80, 50), "Architecture", font=font(46, True), fill=NAVY)

    def box(x, y, w, h, text, fill=LIGHT, color="#222222"):
        d.rounded_rectangle([x, y, x + w, y + h], radius=12, fill=fill, outline=BLUE, width=2)
        lines = text.split("\n")
        ty = y + h / 2 - len(lines) * 13
        for ln in lines:
            tw = d.textlength(ln, font=font(21))
            d.text((x + (w - tw) / 2, ty), ln, font=font(21), fill=color)
            ty += 26

    def arrow(x1, y1, x2, y2):
        d.line([x1, y1, x2, y2], fill=GREY, width=3)
        if x2 > x1:
            d.polygon([(x2, y2), (x2 - 12, y2 - 7), (x2 - 12, y2 + 7)], fill=GREY)
        else:
            d.polygon([(x2, y2), (x2 - 7, y2 - 12), (x2 + 7, y2 - 12)], fill=GREY)

    d.text((80, 135), "Offline (python -m optitp.build_index)", font=font(22, True), fill=GREY)
    xs = [80, 370, 660, 950]
    texts = ["16 public guides\nscraped politely", "Clean + chunk\n221 × ~120 words",
             "Embeddings\nmultilingual-e5-small", "FAISS index\nIndexFlatIP (cosine)"]
    for i, (x, t) in enumerate(zip(xs, texts)):
        box(x, 175, 250, 90, t)
        if i < 3:
            arrow(x + 250, 220, xs[i + 1], 220)

    d.text((80, 320), "Online (python app.py)", font=font(22, True), fill=GREY)
    ys = 360
    box(80, ys, 220, 90, "Question\n(in French)")
    arrow(300, ys + 45, 340, ys + 45)
    box(340, ys, 240, 90, "Embed + FAISS\ntop-4 chunks")
    arrow(580, ys + 45, 620, ys + 45)
    box(620, ys, 230, 90, "Best score\n< 0.855 ?")
    arrow(850, ys + 45, 890, ys + 45)
    box(890, ys, 310, 90, "Qwen2.5-1.5B-Instruct\nlocal + prompt v2", fill="#E8EEF7")
    arrow(735, ys + 90, 735, 520)
    box(620, 520, 230, 70, "Refusal sentence", fill="#FBEAEA")
    arrow(1045, ys + 90, 1045, 520)
    box(890, 520, 310, 70, "Answer + [n] sources", fill="#EAF4EA")
    box(80, 520, 500, 70, "TF-IDF + LogReg: detected topic (hint)")
    d.text((80, H - 70), "No API key, no paid service: every model runs on the laptop (PyTorch, Apple GPU).",
           font=font(21), fill=GREY)
    path = WORK / "card_architecture.png"
    img.save(path)
    return path


def code_card(title: str, code: str, caption: str, name: str) -> Path:
    from pygments import highlight
    from pygments.formatters import ImageFormatter
    from pygments.lexers import PythonLexer

    png = highlight(textwrap.dedent(code), PythonLexer(),
                    ImageFormatter(font_name="Menlo", font_size=20, line_numbers=False, style="friendly",
                                   image_pad=18, line_pad=4))
    tmp = WORK / f"{name}_raw.png"
    tmp.write_bytes(png)
    code_img = Image.open(tmp).convert("RGB")
    img = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 8], fill=NAVY)
    d.text((60, 30), title, font=font(34, True), fill=NAVY)
    max_w, max_h = W - 120, H - 190
    scale = min(1.0, max_w / code_img.width, max_h / code_img.height)
    code_img = code_img.resize((int(code_img.width * scale), int(code_img.height * scale)), Image.LANCZOS)
    img.paste(code_img, (60, 90))
    d.rectangle([60, 90, 60 + code_img.width, 90 + code_img.height], outline="#D0D5DD", width=1)
    caption_bar(d, caption)
    path = WORK / f"{name}.png"
    img.save(path)
    return path


def caption_bar(d: ImageDraw.ImageDraw, text: str) -> None:
    lines = textwrap.wrap(text, width=90)
    h = 24 + 36 * len(lines)
    d.rectangle([0, H - h, W, H], fill=(20, 30, 45))
    for i, ln in enumerate(lines):
        tw = d.textlength(ln, font=font(27))
        d.text(((W - tw) / 2, H - h + 12 + 36 * i), ln, font=font(27), fill=WHITE)


def caption_png(text: str, name: str) -> Path:
    """Transparent full-frame PNG with only the caption bar (overlaid on the app recording)."""
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    lines = textwrap.wrap(text, width=90)
    h = 24 + 36 * len(lines)
    d.rectangle([0, H - h, W, H], fill=(20, 30, 45, 225))
    for i, ln in enumerate(lines):
        tw = d.textlength(ln, font=font(27))
        d.text(((W - tw) / 2, H - h + 12 + 36 * i), ln, font=font(27), fill=WHITE)
    path = WORK / f"{name}.png"
    img.save(path)
    return path


# --------------------------------------------------------------------------- #
# App recording
# --------------------------------------------------------------------------- #
async def record_app() -> tuple[Path, list[tuple[float, float, str]], float]:
    from playwright.async_api import async_playwright

    raw_dir = WORK / "raw"
    shutil.rmtree(raw_dir, ignore_errors=True)
    events: list[tuple[float, str]] = []
    async with async_playwright() as p:
        kwargs = {"headless": True}
        if os.environ.get("PLAYWRIGHT_CHROMIUM"):
            kwargs["executable_path"] = os.environ["PLAYWRIGHT_CHROMIUM"]
        browser = await p.chromium.launch(**kwargs)
        ctx = await browser.new_context(viewport={"width": W, "height": H}, record_video_dir=str(raw_dir),
                                        record_video_size={"width": W, "height": H})
        t0 = time.monotonic()
        mark = lambda text: events.append((time.monotonic() - t0, text))  # noqa: E731
        pg = await ctx.new_page()
        await pg.goto(URL)
        await pg.wait_for_selector("#question textarea")
        await pg.wait_for_timeout(1500)
        start = time.monotonic() - t0  # the video is trimmed to start here

        async def ask(question: str, caption_typing: str, caption_answer: str, via_example: bool = False,
                      scroll_caption: str | None = None, hold: int = 5000) -> None:
            mark(caption_typing)
            if via_example:
                await pg.get_by_role("button", name=question[:40]).first.click()
                await pg.wait_for_timeout(1200)
            else:
                box = pg.locator("#question textarea")
                await box.fill("")
                await box.press_sequentially(question, delay=45)
                await pg.wait_for_timeout(600)
            prev = await pg.inner_text("#answer")
            await pg.click("#ask")
            # wait until a NEW answer is displayed (the previous one stays on screen meanwhile)
            await pg.wait_for_function(
                "prev => { const a = document.querySelector('#answer').innerText;"
                " return a.length > 20 && a !== prev && document.querySelector('#sources').innerText.includes('Score'); }",
                arg=prev, timeout=90000)
            await pg.wait_for_timeout(800)
            mark(caption_answer)
            await pg.wait_for_timeout(hold)
            if scroll_caption:
                mark(scroll_caption)
                await pg.mouse.wheel(0, 380)
                await pg.wait_for_timeout(6000)
                await pg.mouse.wheel(0, -1000)
                await pg.wait_for_timeout(800)

        await ask("Combien de temps un accord de prise en charge reste-t-il valable ?",
                  "The Gradio app: an optician asks a tiers payant question, in French.",
                  "The local LLM answers only from the retrieved guide passages and cites them [n].",
                  scroll_caption="Every source is shown: guide title with link, section and similarity score.",
                  hold=7000)
        mark("The detected topic comes from the TF-IDF + Logistic Regression classifier.")
        await pg.wait_for_timeout(4500)
        await ask("Comment calculer le reste à charge du client sur une paire de lunettes ?",
                  "Example questions are one click away. Here: the client's out-of-pocket amount.",
                  "Short answer, grounded in the guide on Sécu share, insurer share and out-of-pocket.",
                  via_example=True, hold=7000)
        await ask("Un client C2S doit-il avancer de l'argent pour ses lunettes ?",
                  "A question about C2S (the free complementary health cover).",
                  "Answer with its sources. The disclaimer reminds that this is not legal advice.",
                  via_example=True, hold=7000)
        await ask("Quel est le taux de TVA applicable aux lentilles de contact ?",
                  "Out of scope: VAT on contact lenses is not covered by the 16 guides.",
                  "Best similarity is below the 0.855 threshold: the assistant refuses instead of guessing.",
                  via_example=True, hold=7500)
        mark("Evaluation tab: every number of the project, measured on 40 hand-written questions.")
        await pg.get_by_role("tab", name="Evaluation").click()
        await pg.wait_for_timeout(5000)
        for cap in ["Retrieval: multilingual E5 finds the right guide in the top 3 for 94% of questions.",
                    "Prompt v1 vs v2: citations 0% to 86%; with the threshold, 5/5 out-of-scope refused.",
                    "Topic classifier: TF-IDF + Logistic Regression vs a PyTorch MLP on embeddings."]:
            mark(cap)
            for _ in range(3):
                await pg.mouse.wheel(0, 230)
                await pg.wait_for_timeout(1600)
            await pg.wait_for_timeout(1500)
        end = time.monotonic() - t0
        await ctx.close()
        await browser.close()
    raw = next(raw_dir.glob("*.webm"))
    caps = []
    for i, (t, text) in enumerate(events):
        t_end = events[i + 1][0] if i + 1 < len(events) else end
        caps.append((max(0.0, t - start), t_end - start, text))
    return raw, caps, (start, end)


# --------------------------------------------------------------------------- #
# ffmpeg helpers
# --------------------------------------------------------------------------- #
def ff(*args: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args], check=True)


ENC = ["-c:v", "libx264", "-preset", "medium", "-crf", "26", "-pix_fmt", "yuv420p", "-r", str(FPS)]


def still(png: Path, seconds: float, name: str) -> Path:
    out = WORK / f"{name}.mp4"
    ff("-loop", "1", "-t", str(seconds), "-i", str(png),
       "-vf", f"scale={W}:{H},fade=t=in:st=0:d=0.4,fade=t=out:st={seconds - 0.4}:d=0.4", *ENC, str(out))
    return out


def app_segment(raw: Path, caps: list[tuple[float, float, str]], window: tuple[float, float]) -> Path:
    start, end = window
    inputs = ["-ss", f"{start:.2f}", "-t", f"{end - start:.2f}", "-i", str(raw)]
    filters, last = [], "[0:v]"
    filters.append(f"{last}scale={W}:{H},fps={FPS}[v0]")
    last = "[v0]"
    for i, (a, b, text) in enumerate(caps):
        inputs += ["-i", str(caption_png(text, f"cap_{i:02d}"))]
        filters.append(f"{last}[{i + 1}:v]overlay=0:0:enable='between(t,{a:.2f},{b:.2f})'[v{i + 1}]")
        last = f"[v{i + 1}]"
    out = WORK / "app.mp4"
    ff(*inputs, "-filter_complex", ";".join(filters), "-map", last, *ENC, str(out))
    return out


def concat(parts: list[Path]) -> None:
    lst = WORK / "parts.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ff("-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(OUT))


# --------------------------------------------------------------------------- #
def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    from optitp import classifier, prompts, rag, vectorstore

    parts: list[Path] = []
    parts.append(still(card(
        "OptiTP Assistant",
        ["A RAG assistant answering French opticians' third-party payment (tiers payant) questions.",
         "• Answers in French, only from 16 public guides, always with its sources.",
         "• Says « Je ne trouve pas cette information dans les guides. » when it does not know.",
         "• Runs fully locally: open-source models, no API key, no paid service."],
        "card_title", subtitle="Capstone project — Developers Institute, Full-Stack & AI Bootcamp 2027",
        footer="Leeroy Benaich · github.com/leeroybenaich7-hash/optitp-assistant"), 9, "p01"))
    parts.append(still(card(
        "The real-life problem",
        ["• With tiers payant, the optician delivers the glasses and waits to be paid by the national health "
         "insurance (Sécu) and by the client's complementary insurer (mutuelle).",
         "• Rejected claims, partial payments, payment advice matching, 100% Santé, C2S... the rules are "
         "scattered, and small teams keep asking the same questions.",
         "• Target users: independent opticians and their staff, at the counter or at month-end.",
         "• Goal: fast, sourced answers from trusted public content — and an honest « I don't know »."],
        "card_problem"), 13, "p02"))
    parts.append(still(architecture_card(), 12, "p03"))

    raw, caps, window = asyncio.run(record_app())
    parts.append(app_segment(raw, caps, window))

    parts.append(still(code_card(
        "Code 1/4 — rag.py: the pipeline with two guardrails", inspect.getsource(rag.RAGPipeline.answer),
        "Retrieve, refuse below the similarity threshold, otherwise prompt the local LLM and parse [n] citations.",
        "code_rag"), 10, "p05"))
    src = inspect.getsource(prompts)
    sys_prompt = src[src.index("SYSTEM_V2 = "):src.index("# Reminder repeated")]
    reminder = src[src.index("REMINDER = ("):src.index("# Few-shot examples:")]
    parts.append(still(code_card(
        "Code 2/4 — prompts.py: prompt engineering (v2)", sys_prompt + reminder,
        "Rules, exact refusal sentence, citation format; the reminder after the question made the 1.5B model cite and refuse.",
        "code_prompt"), 10, "p06"))
    parts.append(still(code_card(
        "Code 3/4 — vectorstore.py: FAISS index", inspect.getsource(vectorstore.FaissStore.build)
        + "\n" + inspect.getsource(vectorstore.FaissStore.search),
        "Normalised embeddings + IndexFlatIP = exact cosine similarity search, saved to and loaded from disk.",
        "code_faiss"), 9, "p07"))
    parts.append(still(code_card(
        "Code 4/4 — classifier.py: the PyTorch MLP", inspect.getsource(classifier._MLP),
        "Deep-learning baseline on frozen sentence embeddings, compared with TF-IDF + Logistic Regression.",
        "code_mlp"), 8, "p08"))
    parts.append(still(card(
        "Results (measured, 40 hand-written questions)",
        ["• Retrieval, multilingual-e5-small + 120-word chunks: hit@1 0.89 · hit@3 0.94 · hit@5 1.00 "
         "(MiniLM: 0.77 · 0.83 · 0.83).",
         "• Prompt v1 to v2: answers citing a source 0% to 86%; out-of-scope refused 0/5 to 4/5, "
         "and 5/5 with the similarity threshold; 35/35 in-scope questions answered.",
         "• Topic classifier on user questions: TF-IDF + LogReg 0.83 accuracy vs PyTorch MLP 0.77 "
         "(both collapse to ~0.3 on unseen guides).",
         "• Qwen2.5-1.5B-Instruct runs locally in about 3 s per answer.",
         "• Caveats: small self-written test set, threshold tuned on it, 26% of answers cite all sources."],
        "card_results"), 16, "p09"))
    parts.append(still(card(
        "Ethics and limits",
        ["• Only public guides. Never customer or patient data (health data, GDPR).",
         "• Not legal advice: disclaimer on every answer, the official text prevails.",
         "• Hallucination risk reduced, not removed: citations, refusal sentence, similarity threshold.",
         "• Bias: the guides are written by a software vendor, so they may favour software solutions.",
         "• Explainability: sources, scores and detected topic are shown with every answer."],
        "card_ethics"), 13, "p10"))
    parts.append(still(card(
        "Thank you",
        ["Code, notebooks, metrics and slides:", "github.com/leeroybenaich7-hash/optitp-assistant", "",
         "Built with the help of an AI coding assistant (Claude Code)."],
        "card_end"), 6, "p11"))
    concat(parts)
    dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(OUT)], capture_output=True, text=True).stdout.strip()
    print(f"{OUT}  {float(dur):.1f} s  {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
