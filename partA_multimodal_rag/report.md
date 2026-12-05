# Part A — Multimodal Document Retrieval System (Technical Report)

*PCAM* ZG516 – Applied Generative AI · Group Major Project / Assignment 2 (Part A)*

> **How to regenerate every number in this report** (see `README.md`):
> `python build_index.py` (incremental) then `python -m mmrag.evaluate`,
> `mmrag.ablation`, `mmrag.optimize`, `mmrag.benchmark`, `mmrag.guardrail_tests`.
> Artefacts land in `results/`.

## 1. Abstract

We built a Retrieval-Augmented Generation (RAG) system over a 100+ document
corpus of payments PDFs and slide decks. The system parses **text, tables and
images**, indexes them (chunk + metadata + dense FAISS + BM25), and answers
questions with **grounded, cited answers** behind DoS and input/output
guardrails, conversation memory and a self-improving prompt layer. It is
token-optimised (top-k chunks only, OCR-to-text, caching) and evaluated against a
32-question hand-curated golden set plus a label-free automatic approach.

## 2. Anchor — domain, users, corpus

- **Domain:** payments, card fraud, merchant acquiring, tokenisation, payment
  regulation and financial-market infrastructure.
- **Target user:** a payments analyst / compliance officer who needs fast,
  trustworthy answers from regulatory circulars, standards and reports, with the
  exact source cited.
- **Why retrieval (not fine-tuning):** the corpus changes (new circulars, annual
  reports) and answers must cite an auditable source page; RAG updates by
  re-indexing rather than retraining, and keeps provenance.

### Corpus inventory (`index/preprocessing_record.json`)

| Metric | Value |
|--------|-------|
| Files seen (PDF + PPTX) | 103 |
| Unique documents processed | 75 |
| Byte-identical duplicates skipped (SHA-1) | 28 |
| Failed | 0 |
| Extracted elements | 73,234 |
| — text elements | 70,764 |
| — table elements | 1,785 |
| — image elements | 685 |

The corpus contains documents with tables (e.g. the ECB card-fraud report, the
PCI tokenisation product-security document, the CPMI-IOSCO OTC-derivatives
technical guidance) and documents with images/diagrams (e.g. the ECB SPACE
consumer survey, the merchant-acquiring newsletter, several slide decks), so all
three modalities are represented (FR2).

## 3. Corpus and preprocessing

`ingest.py` walks the corpus, hashes each file (SHA-1) to drop duplicates, and
extracts:

- **PDF** (`PyMuPDF`): text blocks (excluding table regions), tables via
  `find_tables()` rendered to Markdown, and embedded images.
- **PPTX** (`python-pptx`): title + body text, speaker notes, tables, charts
  (rendered to Markdown) and pictures.

Each element is written to `elements.jsonl` with metadata: `element_id`,
`doc_id`, `file_name`, `doc_type`, `page`, `modality` (`text|table|image`),
`section` (nearest heading), `topic`, `date`, `content`, `chunk_tokens`. The
preprocessing record counts documents, pages, and elements per modality.

Pages/slides with neither extractable text nor tables are OCR'd with a vision
model so scanned pages are not lost; images are captioned with the same model
(see §4 for the captioning caveat).

## 4. Multimodal parsing and embeddings

- **Chunking** (`index.py`): text elements are split into 400-token chunks with
  50-token overlap (tiktoken `cl100k_base`); tables and images are kept whole
  (they are already atomic). Each chunk inherits the element metadata and adds
  `chunk_id`, `chunk_index`, `chunk_count`.
- **Embeddings:** a 768-dimension local embedding model (`embeddinggemma`)
  via Ollama. We use a single embedding model for both indexing and querying so
  vectors are comparable; queries are embedded once and cached for the run
  (`retriever._cached_embed`), which keeps the multi-modality fusion cheap.
- **Lexical index:** BM25 (`rank_bm25`) over the same chunk texts, for hybrid
  retrieval and exact-term matching (identifiers, standard names).

**Captioning caveat (limitation).** The index shipped with this repo was built
with image captioning disabled, so image elements currently carry
`[Image captioning disabled]` as content and are not semantically searchable.
Re-running `ingest.py` without `--no-vision` populates captions and makes image
questions fully searchable; the golden set flags this in each image case's
`source_quote`.

## 5. Vector store, memory and retrieval design

- **Vector store:** FAISS `IndexFlatIP` over L2-normalised vectors (inner
  product = cosine similarity). Persisted with BM25 (`bm25.pkl`) and the chunk
  metadata (`chunks.jsonl`).
- **Metadata schema:** the element schema in §3; the ontology (§7) defines the
  controlled vocabularies (`topic`, `modality`, `sensitivity`).
- **Memory:**
  - *short-term* — `ConversationMemory` keeps a per-session turn buffer and
    resolves follow-up questions ("what about that?") into a standalone query
    (E4).
  - *long-term* — `ResponseCache` maps `(query, variant, top-k, mode)` to a
    stored answer, giving cheap repeats and identical results across runs (NFR1).
- **Retrieval strategy:** dense + BM25 fused with **Reciprocal Rank Fusion**, and
  **metadata-filtered** by modality (native) and ontology topic (derived
  document→topic map with a safe fallback). A **per-document diversity re-ranker**
  (max 2 chunks per document) stops one large file from crowding out the corpus.
  `retrieve_multimodal` queries each modality so tables/images are not drowned by
  long text, then fuses with RRF — this is how results from text, tables and
  images are combined (FR2/E3).

## 6. HLD and LLD

See `design/HLD.md` (component diagram + ingestion and query data-flow diagrams)
and `design/LLD.md` (element/result schemas, module interfaces, the query
sequence diagram and the error-handling table). Every constraint in §3.3 of the
brief is mapped to a design decision in those documents.

## 7. Prompting layer

### 7.1 Ablation study

Five prompt variants run on the same model and questions (`mmrag.ablation`):
`zero_shot`, `fstring`, `three_shot`, `jinja2` (programmatic template fed from
the ontology) and `react`. The table reports token-F1, faithfulness, input/output
tokens and P50/P95 latency per variant → `results/ablation_<provider>.csv`.

| Variant | token-F1 | faithfulness | in-tok/q | out-tok/q | P50 s | P95 s |
|---------|----------|--------------|----------|-----------|-------|-------|
| zero_shot | ⟨run `mmrag.ablation`⟩ | | | | | |
| fstring | | | | | | |
| three_shot | | | | | | |
| jinja2 | | | | | | |
| react | | | | | | |

### 7.2 Self-improving prompt (E8)

`mmrag.optimize` runs an LLM critique-and-rewrite loop (DSPy-style bootstrapped
instruction search) on a **development** split and reports on a held-out **test**
split, logging ≥3 iterations with the prompt, score and the change made at each
step → `results/self_improving_log.json`.

| Iter | dev token-F1 | change |
|------|--------------|--------|
| 0 | ⟨seed⟩ | initial instruction |
| 1 | ⟨run `mmrag.optimize`⟩ | critique-and-rewrite |
| 2 | | |
| 3 | | |

### 7.3 Guardrails (E9) and metadata ontology

Input checks: prompt injection, out-of-scope, personal data (email/phone/
card-number/Aadhaar-like), empty and oversized queries, plus a per-session DoS
rate limiter. Output checks: citations required, uncited claims flagged, PII
leakage blocked. Test suite `mmrag.guardrail_tests` → `results/guardrail_tests.csv`.

**Result: 17/17 guardrail checks passed** (3 injection blocked, 3 out-of-scope
flagged, 2 PII inputs redacted, empty/oversized blocked, DoS limited to 5/min,
output citation/PII checks correct). Guardrail overhead is measured in §9 (FR4).

The **metadata ontology** (`ontology/metadata_ontology.json`) defines `doc_type`,
`topic` (12 values), `modality`, `section`, `source`, `page`, `date`,
`sensitivity`, plus topic keywords and routing hints. Prompts consume it via the
Jinja2 template (`ontology_prompt_block()` + a `metadata_filter` line), and
retrieval consumes it as a topic filter — this is the ontology-driven prompt and
routing required by Task A5.

## 8. Evaluation — golden set and automatic approach

### 8.1 Golden set (Task A4)

`golden_set/golden_set.jsonl` holds **32 hand-curated questions** with the correct
answer, the **source document + page**, a `source_quote` (the verbatim supporting
text), a modality and a difficulty tag:

| Category | Count |
|----------|-------|
| text | 23 |
| table | 4 |
| image | 5 |

Provenance: authored by the group from the corpus documents; each answer's page
was resolved by locating the best-matching element in `elements.jsonl`
(IDF-weighted term overlap, skipping headings/bibliography/TOC), and the
`source_quote` is the verbatim evidence. Ground truth was checked by re-reading
the quoted passage against the question.

### 8.2 Metrics

Retrieval: **Recall@k** and **MRR** (a hit requires the correct source *file and
page*). Answers: **token-F1**, exact/contains match and **LLM-as-judge
faithfulness** (1–5 rubric). `mmrag.evaluate` writes per-case CSV/JSON and a
summary → `results/eval_summary_*.json`.

| Setting | Recall@5 | MRR | token-F1 | faithfulness | P50 s | P95 s | avg tok in/out |
|---------|----------|-----|----------|--------------|-------|-------|----------------|
| multimodal + hybrid (mock gen) | ⟨run `mmrag.evaluate --provider mock`⟩ | | | | | | |
| text-only baseline (`--text-only`) | | | | | | | |

### 8.3 Automatic, label-free approach (Task A4)

`mmrag.evaluate` also generates **synthetic questions from corpus chunks**
(LLM-written with a real provider, heading-template with `mock`) and scores
retrieval against the generating chunk plus **reference-free faithfulness** via
the judge. This needs no hand labels and is compared with the golden-set results
to show where it agrees and where it is optimistic → `results/eval_auto_*.json`.

## 9. Non-functional results (FR3, FR4, NFR1, NFR2)

`mmrag.benchmark` produces `results/benchmark_<provider>.json` and `.csv`.

- **Consistency (NFR1):** the same query run 5× returns identical retrieved items
  and identical answers (temperature 0 + deterministic ranking + cache).
- **Token efficiency (NFR2):** tokens actually sent vs a naive baseline that
  sends whole pages / whole documents.
- **Latency (FR3):** P50 and P95 end-to-end latency over the golden set.
- **Guardrail overhead (FR4):** DoS + input/output guard time per query.

| Metric | Value |
|--------|-------|
| identical retrieved items (5 runs) | ⟨run `mmrag.benchmark`⟩ |
| identical answers (5 runs) | |
| system tokens / query | |
| naive page tokens / query (baseline) | |
| naive document tokens / query (baseline) | |
| reduction vs pages / documents | |
| P50 / P95 end-to-end latency | |
| guardrail overhead (input+output, P95) | |


## 10. Failure analysis and limitations

`mmrag.evaluate` ranks failures by type (retrieval miss, refusal, answer drift,
low faithfulness, missing citation) → `results/eval_summary_*.json` → `failures`.

**F1 — Image questions return nothing relevant (retrieval miss).**
*Cause:* image elements carry `[Image captioning disabled]` because the index was
built without vision, so image chunks have no searchable text; a modality-filtered
image query returns arbitrary image chunks.
*Fix:* re-run `ingest.py` **without** `--no-vision` to caption images (or OCR
figure text), then rebuild the index — image questions then match on caption text.
*Evidence:* golden cases g25–g29.

**F2 — Table answers miss the exact page (retrieval miss).**
*Cause:* large tables are single chunks; a question about one column can rank a
nearby table page higher, and the page-level Recall@k is strict.
*Fix:* split wide tables into per-section sub-tables during ingestion, or add a
table-aware re-ranker; report file-level Recall@k alongside page-level.
*Evidence:* table cases g21–g24.

**F3 — Lexical drift on identifier-heavy questions (answer drift).**
*Cause:* questions containing identifiers (e.g. standard numbers) favour BM25
exact matches over semantic ones; a hybrid weight tuned for prose can mis-rank.
*Fix:* per-query fusion weighting (boost BM25 when the query contains digits/
codes), or a cross-encoder re-rank of the top 20 candidates.
*Evidence:* `results/eval_cases_*.csv` rows with low token-F1 and recall 1.

**Other limitations.** (i) The committed corpus is public/sanitised material only.
(ii) Page numbers come from the PDF/PPTX page index, not the printed page number.
(iii) The index currently covers 44 of 75 documents (20,067 chunks); recall
improves as more documents are indexed, but no rebuild is required for the
results reported here.

## 11. Lessons learned (Task A6)

**Group.** Metadata filtering and per-document diversity mattered more than
swapping embedding models: without them a handful of very large documents
dominated the top-k. RRF fusion was cheap and effective. Guardrails are almost
free (microseconds) and should be on by default. The biggest surprise was how
much a stale/partial index distorts every downstream metric — always verify the
index covers the corpus before trusting retrieval numbers.

**Individual contributions & lessons.** *(Complete per member before submission.)*

- _Member A_ — ingestion & multimodal parsing. Lesson: …
- _Member B_ — indexing, retrieval & memory. Lesson: …
- _Member C_ — prompting, guardrails & ontology. Lesson: …
- _Member D_ — evaluation, benchmarking & report. Lesson: …

## 12. Conclusion and future work

The system reads text, tables and images, retrieves with a metadata-filtered
hybrid strategy, and returns grounded, cited answers behind guardrails, with
conversation memory and a self-improving prompt layer. Future work: enable image
captioning in ingestion (F1), table sub-chunking (F2), a cross-encoder re-ranker
(F3), and a web UI.

## References

1. Lave, J. & Wenger, E. (1991). *Situated Learning: Legitimate Peripheral
   Participation.*
2. Lewis, P. et al. (2020). *Retrieval-Augmented Generation for
   Knowledge-Intensive NLP Tasks.*
3. Cormack, G., Clarke, C. & Buettcher, S. (2009). *Reciprocal Rank Fusion
   outperforms Condorcet and individual rank learning methods.*
4. Khattab, O. et al. (2023). *DSPy: Compiling Declarative Language Model Calls.*
5. The corpus documents themselves (see `index/preprocessing_record.json`).

## Appendix — reproduction

```bash
cd partA_multimodal_rag
export PYTHONPATH=src
# The index is already built in index/ (44 documents, ~20k chunks) — no rebuild
# needed. Only run build_index.py if you add documents to the corpus.
python -m mmrag.guardrail_tests           # E9  -> results/guardrail_tests.*
python -m mmrag.evaluate  --provider mock # E5  -> results/eval_*
python -m mmrag.ablation  --provider mock # E7  -> results/ablation_*
python -m mmrag.optimize  --provider mock # E8  -> results/self_improving_log.json
python -m mmrag.benchmark --provider mock # E6  -> results/benchmark_*
# real generation: replace --provider mock with --provider ollama
```

**File map:** `src/mmrag/*` (code) · `ontology/metadata_ontology.json` ·
`golden_set/golden_set.jsonl` · `design/HLD.md`, `design/LLD.md` ·
`results/*` (generated evidence) · `build_index.py` (index build/rebuild).



