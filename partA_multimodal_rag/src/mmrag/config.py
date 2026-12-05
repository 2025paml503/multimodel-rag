"""Central configuration for the multimodal RAG system (Part A).

All values can be overridden through environment variables so that the same
code runs on a laptop, a Colab notebook or a server without edits.
"""
import os
from pathlib import Path

# --- paths -----------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parents[2]
INDEX_DIR = Path(os.environ.get("MMRAG_INDEX_DIR", PROJECT_DIR / "index"))
ONTOLOGY_PATH = Path(os.environ.get("MMRAG_ONTOLOGY", PROJECT_DIR / "ontology" / "metadata_ontology.json"))
GOLDEN_SET_PATH = Path(os.environ.get("MMRAG_GOLDEN_SET", PROJECT_DIR / "golden_set" / "golden_set.jsonl"))
RESULTS_DIR = Path(os.environ.get("MMRAG_RESULTS_DIR", PROJECT_DIR / "results"))

# --- models ----------------------------------------------------------------
OLLAMA_URL = os.environ.get("MMRAG_OLLAMA_URL", "http://localhost:11434")
# NOTE: index.py is treated as frozen and ships with "embeddinggemma-2", which
# is not installed here. retriever.py points index.py at the locally available
# 768-d embedding model below (same dimensionality as the built FAISS index).
EMBED_MODEL = os.environ.get("MMRAG_EMBED_MODEL", "embeddinggemma:latest")
GENERATION_MODEL = os.environ.get("MMRAG_GEN_MODEL", "qwen3.5:9b")
VISION_MODEL = os.environ.get("MMRAG_VISION_MODEL", "qwen2.5vl:3b")

# Providers used by the evaluation harness. "ollama" hits the local server,
# "mock" is a deterministic offline provider so results are reproducible
# without a running model.
PROVIDER = os.environ.get("MMRAG_PROVIDER", "ollama")

# --- retrieval / prompting defaults ---------------------------------------
DEFAULT_TOP_K = int(os.environ.get("MMRAG_TOP_K", "5"))
DEFAULT_MODE = os.environ.get("MMRAG_MODE", "hybrid")          # dense | bm25 | hybrid
DEFAULT_VARIANT = os.environ.get("MMRAG_VARIANT", "jinja2")    # see prompts.VARIANTS
CONTEXT_CHAR_BUDGET = int(os.environ.get("MMRAG_CONTEXT_CHARS", "6000"))

# --- guardrails / DoS ------------------------------------------------------
MAX_QUERY_CHARS = int(os.environ.get("MMRAG_MAX_QUERY_CHARS", "2000"))
RATE_LIMIT_PER_MIN = int(os.environ.get("MMRAG_RATE_LIMIT", "30"))
GUARDRAIL_LATENCY_BUDGET_S = float(os.environ.get("MMRAG_GUARDRAIL_BUDGET", "6.0"))


def ensure_dirs() -> Path:
    """Create output directories that this package writes to."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR
