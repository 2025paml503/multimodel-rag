"""Rebuild the FAISS + BM25 index from ``index/elements.jsonl``.

``index.py`` is treated as frozen and hard-codes
``EMBED_MODEL = "embeddinggemma-2"``, a name that is not installed (Ollama ships
``embeddinggemma:latest``). This thin wrapper repoints the frozen module at a
model that actually exists *without editing index.py*, then rebuilds in place.

The query path (``src/mmrag/retriever.py``) uses the same ``MMRAG_EMBED_MODEL``
value, so build-time and query-time embeddings stay consistent.

You can build the **whole** index or only a **subset** (useful to test quickly
without embedding tens of thousands of chunks).

Usage
-----
    python build_index.py                  # incremental: embed only chunks not already indexed
    python build_index.py --limit 500      # index only the first 500 elements (still incremental)
    python build_index.py --max-chunks 2000  # cap the number of chunks embedded
    python build_index.py --rebuild        # force a full rebuild (ignore existing index)

    # different embedder / output dir
    MMRAG_EMBED_MODEL=nomic-embed-text python build_index.py
    MMRAG_INDEX_DIR=index_test python build_index.py --limit 500

Notes
-----
* **Incremental by default.** If ``index/faiss.index`` and ``index/chunks.jsonl``
  already exist, only chunks whose ``chunk_id`` is not already present are
  embedded; new vectors are appended and ``chunks.jsonl`` is rewritten as
  (existing + new). Re-running is therefore cheap and safe. BM25 is rebuilt over
  all chunks each run (it needs no embeddings). Use ``--rebuild`` to ignore the
  existing index and start clean.
* ``--limit`` slices ``elements.jsonl`` *before* chunking (whole documents);
  ``--max-chunks`` caps the chunks *after* chunking. Run with a small ``--limit``
  first, then re-run with a larger value to top the index up incrementally.
* A partial/incremental build writes ``faiss.index`` / ``bm25.pkl`` /
  ``chunks.jsonl`` in the target index dir; point ``MMRAG_INDEX_DIR`` at a
  scratch folder to experiment without touching the main index.
"""
import argparse
import os
import pickle
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import mmrag.index as index_mod  # noqa: E402


def _load_existing(index_dir: Path):
    """Load the existing chunks + FAISS index if they are consistent.

    Returns ``(chunks, faiss_index)`` or ``(None, None)`` when there is nothing
    reusable (missing files, or the vector count does not match chunks.jsonl).
    """
    import faiss

    chunks_path = index_dir / "chunks.jsonl"
    faiss_path = index_dir / "faiss.index"
    if not (chunks_path.exists() and faiss_path.exists()):
        return None, None
    try:
        chunks = index_mod.read_jsonl(chunks_path)
        faiss_index = faiss.read_index(str(faiss_path))
    except Exception as error:  # corrupt artefact -> rebuild from scratch
        print(f"Could not reuse existing index ({type(error).__name__}: {error}); rebuilding.", flush=True)
        return None, None
    if faiss_index.ntotal != len(chunks):
        print(f"Existing index is inconsistent ({faiss_index.ntotal} vectors vs "
              f"{len(chunks)} chunks); rebuilding from scratch.", flush=True)
        return None, None
    return chunks, faiss_index


def build_or_resume(index_dir: Path, element_limit: int | None, max_chunks: int | None,
                    incremental: bool = True) -> None:
    """Build the index, embedding only the chunks that are not already indexed.

    Reuses index.py's own helpers so the artefacts stay compatible. The FAISS
    index stores vectors in the same order as ``chunks.jsonl``; new vectors are
    appended and ``chunks.jsonl`` is rewritten as (existing + new). BM25 is
    cheap (no embeddings) and is always rebuilt over all chunks.
    """
    import faiss
    import numpy as np
    from rank_bm25 import BM25Okapi

    elements = index_mod.read_jsonl(index_dir / "elements.jsonl")
    if element_limit is not None:
        elements = elements[:element_limit]
    target_chunks = index_mod.chunk_elements(elements)
    if max_chunks is not None:
        target_chunks = target_chunks[:max_chunks]
    if not target_chunks:
        raise SystemExit("No chunks selected; increase --limit/--max-chunks.")
    print(f"Selected {len(elements)} elements -> {len(target_chunks)} target chunks", flush=True)

    existing_chunks, faiss_index = (None, None)
    if incremental:
        existing_chunks, faiss_index = _load_existing(index_dir)
    if existing_chunks is None:
        existing_chunks, faiss_index = [], None

    existing_ids = {chunk["chunk_id"] for chunk in existing_chunks}
    new_chunks = [chunk for chunk in target_chunks if chunk["chunk_id"] not in existing_ids]

    if not new_chunks:
        print(f"Index already contains all {len(existing_chunks)} selected chunks; "
              f"nothing to embed. (Use --rebuild to force a full rebuild.)", flush=True)
        return

    texts = [chunk["content"] for chunk in new_chunks]
    print(f"Embedding {len(texts)} new chunks "
          f"(reusing {len(existing_chunks)} already indexed) ...", flush=True)
    vectors = np.asarray(index_mod.embed_texts(texts), dtype="float32")
    vectors = index_mod.normalize_rows(vectors)

    if faiss_index is not None and faiss_index.d != vectors.shape[1]:
        print(f"Embedding dimension changed ({faiss_index.d} -> {vectors.shape[1]}); "
              f"re-embedding all selected chunks.", flush=True)
        existing_chunks, faiss_index = [], None
        new_chunks = target_chunks
        texts = [chunk["content"] for chunk in new_chunks]
        print(f"Embedding {len(texts)} chunks ...", flush=True)
        vectors = index_mod.normalize_rows(np.asarray(index_mod.embed_texts(texts), dtype="float32"))

    if faiss_index is None:
        faiss_index = faiss.IndexFlatIP(vectors.shape[1])
    faiss_index.add(vectors)
    faiss.write_index(faiss_index, str(index_dir / "faiss.index"))

    all_chunks = existing_chunks + new_chunks
    bm25 = BM25Okapi([index_mod.tokenize(chunk["content"]) for chunk in all_chunks])
    with open(index_dir / "bm25.pkl", "wb") as file:
        pickle.dump(bm25, file)
    index_mod.write_jsonl(index_dir / "chunks.jsonl", all_chunks)

    modality_counts: dict = {}
    for chunk in all_chunks:
        modality_counts[chunk["modality"]] = modality_counts.get(chunk["modality"], 0) + 1
    print(f"Index now has {len(all_chunks)} chunks ({len(new_chunks)} embedded this run).", flush=True)
    print(f"Wrote faiss.index, bm25.pkl, chunks.jsonl to {index_dir}", flush=True)
    print(f"Chunks per modality: {modality_counts}", flush=True)


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Rebuild the multimodal RAG index (full or partial).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Use only the first N elements from elements.jsonl before chunking")
    parser.add_argument("--max-chunks", type=int, default=None,
                        help="Cap the number of chunks embedded (applied after chunking)")
    parser.add_argument("--rebuild", action="store_true",
                        help="Force a full rebuild instead of skipping already-indexed chunks")
    parser.add_argument("--embed-model", default=os.environ.get("MMRAG_EMBED_MODEL", "embeddinggemma:latest"),
                        help="Ollama embedding model name")
    parser.add_argument("--index", default=os.environ.get("MMRAG_INDEX_DIR", str(project_dir / "index")),
                        help="Index directory containing elements.jsonl and receiving the artefacts")
    args = parser.parse_args()

    if args.limit is not None and args.limit < 0:
        parser.error("--limit cannot be negative")
    if args.max_chunks is not None and args.max_chunks <= 0:
        parser.error("--max-chunks must be positive")

    index_mod.EMBED_MODEL = args.embed_model
    index_dir = Path(args.index)
    if not (index_dir / "elements.jsonl").exists():
        raise SystemExit(f"Missing {index_dir / 'elements.jsonl'} (run ingest.py first).")

    print(f"Embedding model: {args.embed_model}", flush=True)

    if args.rebuild:
        # Throw away the reusable artefacts so a full rebuild happens.
        for name in ("faiss.index", "bm25.pkl", "chunks.jsonl"):
            (index_dir / name).unlink(missing_ok=True)
        print(f"Forced full rebuild in {index_dir} ...", flush=True)

    build_or_resume(index_dir, args.limit, args.max_chunks, incremental=True)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()

