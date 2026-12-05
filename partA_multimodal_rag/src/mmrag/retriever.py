"""Metadata-filtered multimodal retrieval over the frozen index (Task A2/E3).

``index.py`` is treated as read-only. It ships with ``EMBED_MODEL =
"embeddinggemma-2"`` which is not installed in this environment; the decoder
model is therefore repointed at the locally available 768-d model *from here*
(the file itself is untouched, and the dimensionality matches the built FAISS
index: 748 vectors x 768 dims).
"""
import mmrag.index as index_mod

from mmrag import config, ontology

# Repoint the frozen index module at an embedding model that exists locally.
index_mod.EMBED_MODEL = config.EMBED_MODEL

# Memoise embeddings. index.py calls its module-level ``ollama_embed`` for every
# dense search; caching by input text means the multi-modality fusion below
# costs one embedding call per unique query instead of one per modality.
_ORIGINAL_EMBED = index_mod.ollama_embed
_EMBED_CACHE: dict = {}


def _cached_embed(texts):
    key = tuple(texts)
    cached = _EMBED_CACHE.get(key)
    if cached is None:
        cached = _ORIGINAL_EMBED(texts)
        _EMBED_CACHE[key] = cached
    return cached


index_mod.ollama_embed = _cached_embed

RRF_K = 60

# NOTE: in this corpus ingest.py stored ``chunk["topic"]`` = the document base
# name (a per-document tag), not an ontology topic. index.search can therefore
# only filter on modality. To honour ontology-driven metadata filtering we map
# each ontology topic to the set of documents that belong to it (classified
# from the file name) and post-filter the ranked pool.
_TOPIC_FILES: dict | None = None


def _topic_files() -> dict:
    global _TOPIC_FILES
    if _TOPIC_FILES is None:
        mapping: dict = {}
        seen = set()
        for chunk in index_mod.read_jsonl(config.INDEX_DIR / "chunks.jsonl"):
            file_name = chunk["file_name"]
            if file_name in seen:
                continue
            seen.add(file_name)
            label = file_name.replace("_", " ").replace("-", " ")
            mapping.setdefault(ontology.classify_topic(label), set()).add(file_name)
        _TOPIC_FILES = mapping
    return _TOPIC_FILES


def retrieve(query: str, k: int = config.DEFAULT_TOP_K, mode: str = config.DEFAULT_MODE,
             topic: str | None = None, modality: str | None = None) -> list[dict]:
    """Metadata-filtered retrieval over index.search.

    Filters by *modality* natively and by *ontology topic* via a derived
    document->topic map (with a safe fallback: if a topic maps to no document,
    the filter is skipped so the system never over-filters to zero results).
    """
    pool = max(k * 10, 50)
    results = index_mod.search(
        query, k=pool, mode=mode, topic=None, modality=modality, index_dir=config.INDEX_DIR,
    )
    if topic:
        files = _topic_files().get(topic, set())
        if files:
            filtered = [r for r in results if r["file_name"] in files]
            if filtered:
                results = filtered
    return results[:k]


def _diversify(results: list[dict], k: int, max_per_file: int = 2) -> list[dict]:
    """Cap the number of chunks per document so one large file cannot crowd out
    the rest of the corpus (a simple MMR-style re-ranker, Task A2)."""
    chosen, counts = [], {}
    for result in results:
        if counts.get(result["file_name"], 0) >= max_per_file:
            continue
        chosen.append(result)
        counts[result["file_name"]] = counts.get(result["file_name"], 0) + 1
        if len(chosen) >= k:
            return chosen
    for result in results:
        if result not in chosen:
            chosen.append(result)
            if len(chosen) >= k:
                break
    return chosen[:k]


def retrieve_multimodal(query: str, k: int = config.DEFAULT_TOP_K, mode: str = config.DEFAULT_MODE,
                        topic: str | None = None, per_modality: int = 2) -> list[dict]:
    """Fuse text, table and image results with Reciprocal Rank Fusion.

    Every modality is queried separately so that tables and images are not
    crowded out by long text blocks, then the per-modality rankings are merged
    with RRF. The result therefore tends to show at least one worked example per
    modality when the corpus contains a match (FR2).
    """
    rankings = {
        mod: retrieve(query, k=per_modality, mode=mode, topic=topic, modality=mod)
        for mod in ("text", "table", "image")
    }
    rankings["all"] = retrieve(query, k=k, mode=mode, topic=topic, modality=None)

    scores: dict[str, float] = {}
    store: dict[str, dict] = {}
    for results in rankings.values():
        for rank, result in enumerate(results):
            cid = result["chunk_id"]
            store[cid] = result
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)

    fused = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    ordered = []
    for cid, score in fused:
        result = dict(store[cid])
        result["fused_score"] = round(score, 6)
        ordered.append(result)
    return _diversify(ordered, k)


def topic_filter_for(query: str) -> str | None:
    """Return a topic to filter on, or None when the query is not specific."""
    topic = ontology.classify_topic(query)
    return topic if topic != "other" else None
