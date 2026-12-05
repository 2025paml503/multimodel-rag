"""Rebuild the FAISS + BM25 index from ``index/elements.jsonl``.

``index.py`` is treated as frozen and hard-codes
``EMBED_MODEL = "embeddinggemma-2"``, a name that is not installed (Ollama ships
``embeddinggemma:latest``). This thin wrapper repoints the frozen module at a
model that actually exists *without editing index.py*, then rebuilds in place.

The query path (``src/mmrag/retriever.py``) uses the same ``MMRAG_EMBED_MODEL``
value, so build-time and query-time embeddings stay consistent.

Usage
-----
    python build_index.py                       # uses embeddinggemma:latest
    MMRAG_EMBED_MODEL=nomic-embed-text python build_index.py

Set ``MMRAG_INDEX_DIR`` to write somewhere other than ``index/``.
"""
import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import mmrag.index as index_mod  # noqa: E402


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    model = os.environ.get("MMRAG_EMBED_MODEL", "embeddinggemma:latest")
    index_dir = Path(os.environ.get("MMRAG_INDEX_DIR", project_dir / "index"))

    index_mod.EMBED_MODEL = model
    print(f"Rebuilding index in {index_dir} using embedding model '{model}' ...", flush=True)
    print("(embedding ~tens of thousands of chunks via Ollama; this can take a while)", flush=True)
    index_mod.build_index(index_dir)
    print("Done. faiss.index, bm25.pkl and chunks.jsonl were rewritten.", flush=True)


if __name__ == "__main__":
    main()
