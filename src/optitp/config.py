"""Central configuration: paths, URLs, model names and the topic mapping.

Everything that another module might want to tweak lives here, so that the
rest of the code never hard-codes a path or a magic number.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"            # cached HTML pages (gitignored)
PROCESSED_DIR: Path = DATA_DIR / "processed"  # parquet/CSV corpora (gitignored)
INDEX_DIR: Path = DATA_DIR / "index"        # FAISS indexes (gitignored)
EVAL_DIR: Path = DATA_DIR / "eval"          # hand-written test set (committed)
REPORTS_DIR: Path = ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
METRICS_DIR: Path = REPORTS_DIR / "metrics"

# --------------------------------------------------------------------------- #
# Source corpus
# --------------------------------------------------------------------------- #
SITEMAP_URL: str = "https://vizor.onlee.fr/sitemap.xml"
GUIDES_PREFIX: str = "https://vizor.onlee.fr/guides/"
# A descriptive user agent: we identify ourselves as a student project.
USER_AGENT: str = "OptiTP-Assistant/1.0 (Developers Institute student capstone; polite crawler)"
REQUEST_DELAY_S: float = 1.0  # one request per page, 1 second apart

# --------------------------------------------------------------------------- #
# Topic groups (labels for the classifier).
# The 16 guides are grouped by hand into 5 topics. This mapping is documented
# in the README and is the ground truth for notebook 02.
# --------------------------------------------------------------------------- #
TOPIC_OF_GUIDE: dict[str, str] = {
    # 1. Rejections, unpaid claims and late reimbursements
    "rejet-mutuelle-optique": "rejets_impayes",
    "dossier-mutuelle-impaye-opticien": "rejets_impayes",
    "remboursements-mutuelle-optique": "rejets_impayes",
    # 2. Patient out-of-pocket amount and the Social Security / insurer split
    "reste-a-charge-opticien": "reste_a_charge",
    "part-secu-part-mutuelle-reste-a-charge-lunettes": "reste_a_charge",
    "relance-reste-a-charge-client-opticien": "reste_a_charge",
    "hors-tiers-payant-cheque-opticien": "reste_a_charge",
    # 3. Payment reconciliation and month-end closing
    "pointage-avis-de-paiement-mutuelle": "pointage_comptabilite",
    "cloture-mois-comptable-opticien": "pointage_comptabilite",
    # 4. Tools and day-to-day follow-up (method, Excel, software, platforms)
    "suivi-tiers-payant-opticien": "outils_suivi",
    "excel-ou-logiciel-tiers-payant": "outils_suivi",
    "tableau-excel-suivi-tiers-payant-opticien": "outils_suivi",
    "plateformes-tiers-payant-optique": "outils_suivi",
    # 5. Coverage schemes: prior approval, 100% Santé, C2S
    "demande-prise-en-charge-optique": "prise_en_charge_100sante_c2s",
    "100-sante-optique-suivi-reglements": "prise_en_charge_100sante_c2s",
    "c2s-optique-suivi-dossiers": "prise_en_charge_100sante_c2s",
}

TOPIC_LABELS_EN: dict[str, str] = {
    "rejets_impayes": "Rejections & unpaid claims",
    "reste_a_charge": "Out-of-pocket & Sécu/insurer split",
    "pointage_comptabilite": "Payment matching & month-end",
    "outils_suivi": "Tools & follow-up (Excel/software/platforms)",
    "prise_en_charge_100sante_c2s": "Prior approval, 100% Santé & C2S",
}
TOPIC_LABELS_FR: dict[str, str] = {
    "rejets_impayes": "Rejets et impayés",
    "reste_a_charge": "Reste à charge et parts Sécu / mutuelle",
    "pointage_comptabilite": "Pointage et clôture comptable",
    "outils_suivi": "Outils et suivi (Excel, logiciel, plateformes)",
    "prise_en_charge_100sante_c2s": "Prise en charge, 100 % Santé et C2S",
}

# --------------------------------------------------------------------------- #
# Chunking: two strategies compared in notebook 03
# --------------------------------------------------------------------------- #
CHUNK_CONFIGS: dict[str, dict[str, int]] = {
    "small": {"max_words": 120, "overlap": 30},
    "large": {"max_words": 300, "overlap": 60},
}
DEFAULT_CHUNKING: str = "small"

# --------------------------------------------------------------------------- #
# Pre-trained models (all open-source, downloaded once from the Hugging Face Hub;
# no API key, no account, no paid service).
# --------------------------------------------------------------------------- #
EMBEDDING_MODELS: dict[str, str] = {
    "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "e5": "intfloat/multilingual-e5-small",
}
DEFAULT_EMBEDDING: str = "e5"
LLM_MODEL: str = "Qwen/Qwen2.5-1.5B-Instruct"
LLM_FALLBACK_MODEL: str = "Qwen/Qwen2.5-0.5B-Instruct"

# --------------------------------------------------------------------------- #
# Retrieval / generation
# --------------------------------------------------------------------------- #
TOP_K: int = 4
# If the best cosine similarity is below this value we refuse without calling
# the LLM. The value is chosen in notebook 03 (see reports/metrics).
SIMILARITY_THRESHOLD: float = 0.855
REFUSAL_MESSAGE: str = "Je ne trouve pas cette information dans les guides."
RANDOM_SEED: int = 42
