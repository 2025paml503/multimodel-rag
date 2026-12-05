# Part A — High-Level Design (HLD)

Target user: a payments analyst / compliance officer who needs fast, cited
answers from a large corpus of PDFs and slide decks containing text, tables and
diagrams.

## Components

| Component | Module | Responsibility |
|-----------|--------|----------------|
| Ingestor | `ingest.py` | Parse PDF/PPTX into per-element records (text/table/image) with metadata; caption/OCR images via a vision model. |
| Chunker + Indexer | `index.py` | Token chunking (400/50), dense embeddings (FAISS, inner product) + BM25, persisted to `index/`. |
| Retriever | `retriever.py` | Metadata-filtered multimodal retrieval; RRF fusion; per-document diversity re-rank; query-embedding cache. |
| Ontology | `ontology.py` | Controlled topic/modality/sensitivity vocabulary; query topic classification; prompt routing hints. |
| Guardrails | `guardrails.py` | DoS rate limiting; input checks (injection/out-of-scope/PII); output checks (grounding/citation/PII). |
| Memory | `memory.py` | Short-term per-session turn buffer with follow-up resolution; long-term response cache. |
| Prompt layer | `prompts.py` | Five prompt variants (zero-shot, f-string, three-shot, Jinja2, ReAct) + evidence formatting. |
| LLM client | `llm.py` | Ollama chat client + offline mock; local token accounting. |
| Orchestrator | `rag.py` | End-to-end query pipeline returning a fully-auditable result dict. |
| Evaluation | `metrics.py`, `evaluate.py` | Golden-set retrieval + answer metrics; label-free automatic approach; failure analysis. |
| Optimiser | `optimize.py` | Self-improving prompt loop (critique-and-rewrite, dev/test split). |
| Ablation | `ablation.py` | Prompt-variant comparison (quality/tokens/latency). |
| Benchmark | `benchmark.py` | Consistency, token efficiency, P50/P95 latency, guardrail overhead. |

## Ingestion data flow

```mermaid
flowchart LR
    C[corpus/*.pdf,*.pptx] --> P{parse by type}
    P -->|PDF| T1[text blocks]
    P -->|PDF| T2[find_tables -> markdown]
    P -->|PDF| T3[images -> vision caption / OCR]
    P -->|PPTX| S1[title + body text + notes]
    P -->|PPTX| S2[tables/charts -> markdown]
    P -->|PPTX| S3[pictures -> vision caption]
    T1 & T2 & T3 & S1 & S2 & S3 --> E[elements.jsonl + preprocessing_record.json]
    E --> CK[chunk 400/50 tokens]
    CK --> EM[dense embeddings]
    EM --> FS[faiss.index]
    CK --> BM[bm25.pkl]
```

## Query data flow

```mermaid
flowchart LR
    Q[user query] --> DOS[DoS guard]
    DOS --> IG[input guardrail]
    IG --> MEM[memory resolve follow-up]
    MEM --> CA{cache hit?}
    CA -->|yes| OUT[return cached result]
    CA -->|no| ONT[classify topic via ontology]
    ONT --> RET[metadata-filtered retrieval]
    RET --> FUSE[RRF fusion + MMR diversity]
    FUSE --> CTX[context assembly with n-citations]
    CTX --> PR[prompt: Jinja2 template + ontology]
    PR --> LLM[LLM generate]
    LLM --> OG[output guardrail]
    OG --> ANS[grounded answer + citations]
    ANS --> MEM2[store turn + cache]
```

## Deployment view

Single-process Python package. Retrieval depends only on local artefacts
(`index/`); generation and image captioning depend on a local Ollama server.
The `mock` provider removes the Ollama dependency for evaluation/CI.

See `LLD.md` for modules, interfaces, schemas and the query sequence diagram.
