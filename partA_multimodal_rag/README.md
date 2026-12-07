# Part A — Multimodal Document Retrieval System

Retrieval-Augmented Generation over a 100+ document corpus of payments PDFs and
PowerPoint decks. The system parses **text, tables and images**, indexes them
(chunk + metadata + dense + BM25), and answers questions with **citations**,
guardrails, conversation memory and a self-improving prompt layer.

> Domain: payments, card fraud, merchant acquiring, tokenisation, payment
> regulation. 103 corpus files → 75 unique documents (28 byte-identical
> duplicates skipped), 73,234 extracted elements (70,764 text, 1,785 table,
> 685 image).

## Layout

```
partA_multimodal_rag/
├── corpus/                     # source PDFs/PPTX (public/sanitised)
├── index/                      # build artefacts
│   ├── elements.jsonl          # per-element multimodal extraction (ingest.py)
│   ├── chunks.jsonl            # chunked elements (index.py)
│   ├── faiss.index, bm25.pkl   # dense + lexical indexes (index.py)
│   ├── preprocessing_record.json, caption_cache.json
├── ontology/metadata_ontology.json
├── golden_set/golden_set.jsonl # 32 hand-curated Q/A with sources
├── src/mmrag/
│   ├── ingest.py    index.py   # (pre-existing) parsing + indexing
│   ├── config.py    ontology.py
│   ├── guardrails.py  memory.py
│   ├── retriever.py   llm.py  prompts.py
│   ├── rag.py        metrics.py  evaluate.py
│   ├── optimize.py   ablation.py  benchmark.py
│   └── cli.py
├── notebooks/
│   ├── build_notebook.py       # regenerates the demo notebook
│   └── mmrag_end_to_end.ipynb  # E10 executable demo (reads the committed index)
├── design/HLD.md   design/LLD.md
└── results/                    # evaluation outputs (created at run time)
```

## Setup

```bash
pip install -r requirements.txt
# Ollama running locally with the embedding + generation models:
ollama pull embeddinggemma:latest        # 768-d embeddings (index + query)
ollama pull qwen2.5vl:3b                  # image captions / OCR (ingest)
ollama pull qwen3.5:9b                    # answer generation
```

Environment overrides (optional): `MMRAG_OLLAMA_URL`, `MMRAG_EMBED_MODEL`,
`MMRAG_GEN_MODEL`, `MMRAG_PROVIDER` (`ollama`|`mock`), `MMRAG_TOP_K`,
`MMRAG_MODE`, `MMRAG_VARIANT`.

> **Note on `index.py`.** `index.py` is treated as frozen. Its `EMBED_MODEL`
> ships as `embeddinggemma-2`, which is not installed here; `retriever.py`
> repoints `index.EMBED_MODEL` at the locally available 768-d model
> (`embeddinggemma:latest`) without editing `index.py`. The FAISS index is
> 768-dimensional, so this is consistent.

### Rebuilding the index (`build_index.py`)

`build_index.py` repoints the frozen `index.py` at an installed embedder (so
`index.py` itself is never edited) and rebuilds the artefacts. It is
**incremental by default**: chunks already present in `index/chunks.jsonl`
(by `chunk_id`) are skipped, only new chunks are embedded, and their vectors are
appended to `index/faiss.index`. BM25 is rebuilt over all chunks (it needs no
embeddings), so re-running is cheap and safe.

```bash
python build_index.py                    # incremental: embed only missing chunks
python build_index.py --limit 500        # index only the first 500 elements
python build_index.py --max-chunks 2000  # cap the number of chunks embedded
python build_index.py --rebuild          # force a full rebuild (ignore existing index)
MMRAG_EMBED_MODEL=nomic-embed-text:latest python build_index.py   # different embedder
MMRAG_INDEX_DIR=index_test python build_index.py --limit 500      # scratch dir
```

Typical workflow: run a small `--limit` to get a fast partial index, then re-run
with a larger `--limit` (or no flag) to top it up — already-embedded chunks are
skipped, so only the delta is embedded.

## Pipeline

Ingestion (pre-existing): `corpus → ingest.py → elements.jsonl → index.py →
chunks + FAISS + BM25`.

Query path (this work):

```
query → DoS + input guardrail → memory follow-up resolve → cache lookup
      → metadata-filtered multimodal retrieval (RRF fusion + MMR diversity)
      → context assembly (numbered, citable blocks) → prompt (Jinja2 + ontology)
      → LLM → grounded answer with [n] citations → output guardrail
```

## Run

```bash
cd partA_multimodal_rag
export PYTHONPATH=src         # Windows: set PYTHONPATH=src

# single question
python -m mmrag.cli ask "How does EMV tokenisation reduce PCI scope?"
# multi-turn demo (E4 memory)
python -m mmrag.cli chat

# evaluate (golden set + automatic label-free approach)
python -m mmrag.cli evaluate --provider mock --limit 30
# prompt ablation (zero-shot / f-string / three-shot / Jinja2 / ReAct)
python -m mmrag.cli ablate --provider mock
# self-improving prompt loop (dev/test split, 3+ iterations)
python -m mmrag.cli optimize --provider mock --iterations 3
# non-functional benchmark (consistency, tokens, P50/P95 latency, guardrail cost)
python -m mmrag.cli benchmark --provider mock --runs 5
```

`--provider ollama` uses real generation; `--provider mock` is a deterministic
offline provider so results are reproducible without a GPU.

## Constraint → design mapping

| Req | Design decision | Where |
|-----|-----------------|-------|
| FR1 (≥100 docs) | 75 unique docs parsed; duplicates skipped by SHA-1 | `ingest.py`, `preprocessing_record.json` |
| FR2 (text/table/image searchable) | one element per modality; RRF fusion guarantees modality coverage | `ingest.py`, `retriever.retrieve_multimodal` |
| FR3 (P95 < 90s) | single embedding per query (cache), top-k chunks only, small context | `retriever`, `benchmark.latency_table` |
| FR4 (guardrails < 6s) | pure-python regex checks, measured overhead | `guardrails.py`, `benchmark.guardrail_overhead` |
| FR5 (self-improving prompts) | critique-and-rewrite loop on a dev split | `optimize.py` |
| NFR1 (consistency) | temp 0, deterministic retrieval, response cache | `rag.py`, `benchmark.consistency` |
| NFR2 (token efficiency) | chunk budget, OCR-to-text, top-k, cache; vs page/doc baseline | `benchmark.token_table` |

See `design/HLD.md` and `design/LLD.md` for the diagrams, schemas and the
sequence diagram of a query.
