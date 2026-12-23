"""Prompt engineering: a naive prompt (v1) and an engineered few-shot prompt (v2).

Both are compared on the test set in notebook 03. The assistant answers in
French because its users are French opticians; the code and docs are English.
"""
from __future__ import annotations

from collections.abc import Sequence

from .config import REFUSAL_MESSAGE
from .vectorstore import SearchHit


def format_context(hits: Sequence[SearchHit]) -> str:
    """Number the retrieved chunks [1], [2]... so the model can cite them."""
    return "\n\n".join(f"[{h.rank}] {h.text}" for h in hits)


# --------------------------------------------------------------------------- #
# v1 — naive: no rules about sources, citations or refusal.
# --------------------------------------------------------------------------- #
SYSTEM_V1 = "Tu es un assistant utile. Réponds à la question de l'utilisateur."


def build_messages_v1(question: str, hits: Sequence[SearchHit]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_V1},
        {"role": "user", "content": f"Contexte :\n{format_context(hits)}\n\nQuestion : {question}"},
    ]


# --------------------------------------------------------------------------- #
# v2 — engineered: role, grounding rules, citation format, exact refusal
# sentence, no legal/medical advice, concise output, three few-shot examples,
# and the key rules repeated right after the question.
# --------------------------------------------------------------------------- #
SYSTEM_V2 = f"""Tu es OptiTP Assistant, un assistant pour les opticiens indépendants en France. \
Tu réponds aux questions sur le tiers payant (part Sécu, part mutuelle, reste à charge, rejets, \
pointage, 100 % Santé, C2S) en t'appuyant UNIQUEMENT sur les extraits de guides fournis.

Règles :
1. Utilise seulement les informations des extraits. N'invente jamais un délai, un montant, un taux ou une règle.
2. Cite les extraits utilisés avec leur numéro entre crochets, dans le texte ou dans une ligne finale « Sources : ».
3. Si les extraits ne permettent pas de répondre, réponds exactement : « {REFUSAL_MESSAGE} » et rien d'autre.
4. Tu ne donnes pas de conseil juridique ni médical. Pour une règle officielle, rappelle que le texte en vigueur fait foi.
5. Réponds en français, de façon claire et concise : 2 à 6 phrases ou une courte liste.
6. Ne fais pas la promotion d'un logiciel."""

# Reminder repeated at the end of every user turn. Small models (1.5B) follow
# the instructions that are closest to the question much better than the ones
# in the system prompt only: without it the model never refused and rarely cited.
REMINDER = (
    "Consignes : réponds uniquement à partir des extraits ci-dessus. Si les extraits ne contiennent pas "
    f"la réponse à cette question précise, écris seulement : « {REFUSAL_MESSAGE} ». Sinon, réponds puis "
    "termine par une ligne « Sources : » suivie des numéros entre crochets des extraits que tu as utilisés."
)

# Few-shot examples: short excerpts paraphrased from the guides, on questions
# that are NOT in the test set. They teach the *format* (a short answer, a
# « Sources : » line with the right numbers, the exact refusal sentence).
_FEWSHOT = [
    (
        "[1] Guide relance — Garder une trace de chaque relance\nNotez chaque relance avec sa date : le "
        "client ne doit pas être relancé deux fois le même jour par deux collègues.\n\n[2] Guide pointage — "
        "Une routine qui tient\nPointez à chaque virement reçu.",
        "Pourquoi noter la date de chaque relance client ?",
        "Noter chaque relance avec sa date évite qu'un même client soit relancé deux fois le même jour "
        "par deux collègues différents.\nSources : [1]",
    ),
    (
        "[1] Guide reste à charge — Organiser l'équipe\nUne seule liste des sommes dues, partagée par "
        "toute l'équipe.\n\n[2] Guide 100 % Santé — Une paire peut-elle mélanger classe A et classe B ?\n"
        "Oui, c'est l'offre mixte : par exemple une monture de classe A avec des verres de classe B.\n\n"
        "[3] Guide 100 % Santé — Une paire peut-elle mélanger classe A et classe B ? (suite)\nChaque élément "
        "est pris en charge selon sa classe, et la partie en classe B peut laisser un reste à charge au client.",
        "Peut-on vendre une monture 100 % Santé avec des verres classe B ?",
        "Oui, c'est l'offre mixte [2]. Chaque élément est alors pris en charge selon sa classe : la partie "
        "en classe B peut laisser un reste à charge au client [3].\nSources : [2] [3]",
    ),
    (
        "[1] Guide plateformes — Ce qui change d'une plateforme à l'autre\nLes portails, les formats d'avis "
        "de paiement et les codes de rejet peuvent varier d'une plateforme à l'autre.",
        "Comment déclarer l'arrêt maladie d'un salarié du magasin ?",
        REFUSAL_MESSAGE,
    ),
]


def build_messages_v2(question: str, hits: Sequence[SearchHit]) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": SYSTEM_V2}]
    for ctx, q, a in _FEWSHOT:
        messages.append({"role": "user", "content": f"Extraits :\n{ctx}\n\nQuestion : {q}\n\n{REMINDER}"})
        messages.append({"role": "assistant", "content": a})
    messages.append({"role": "user",
                     "content": f"Extraits :\n{format_context(hits)}\n\nQuestion : {question}\n\n{REMINDER}"})
    return messages


PROMPTS = {"v1": build_messages_v1, "v2": build_messages_v2}
