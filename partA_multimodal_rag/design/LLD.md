# Part A — Low-Level Design (LLD)

## Element schema (`index/elements.jsonl`)

```json
{
  "element_id": "sha1(doc_id|page|modality|seq|content)",
  "doc_id": "sha1(file bytes)",
  "file_name": "emvco_tokenisation_quick_reference.pdf",
  "doc_type": "pdf|pptx|ppt",
  "page": 1,
  "modality": "text|table|image",
  "section": "nearest heading",
  "topic": "document base name",
  "date": "date if detected",
  "content": "text | markdown table | image caption",
  "chunk_tokens": 1234
}
```

Chunks (`index/chunks.jsonl`) copy the element and add
`chunk_id`, `chunk_index`, `chunk_count`, `chunk_tokens` (post-split).

**Retrieval result** (`retriever.retrieve*`):

```json
{"score": 0.03, "fused_score": 0.05, "chunk_id": "...", "file_name": "...",
 "page": 7, "modality": "table", "topic": "...", "section": "...", "content": "..."}
```

## Modules and key interfaces

| Module | Public API |
|--------|-----------|
| `config` | constants + `ensure_dirs()` |
| `ontology` | `classify_topic`, `topic_filter_for`, `routing_hint`, `ontology_prompt_block`, `validate_element_metadata` |
| `guardrails` | `check_input(query) -> GuardrailResult`, `check_output(answer, citations)`, `DosGuard.check(session)` |
| `memory` | `ConversationMemory.resolve/add_turn/history`, `ResponseCache.get/set/flush` |
| `retriever` | `retrieve(...)`, `retrieve_multimodal(..., per_modality=2)`, `topic_filter_for` |
| `llm` | `get_provider(name)`, `OllamaProvider.generate`, `MockProvider.generate`, `count_tokens` |
| `prompts` | `VARIANTS`, `format_evidence(results)`, `build_messages(variant, query, context, ...)` |
| `rag` | `answer(query, session_id, variant, top_k, mode, provider, ...) -> dict`, `format_result` |
| `metrics` | `recall_at_k`, `reciprocal_rank`, `token_f1`, `judge_faithfulness`, `percentile` |
| `evaluate` | `run_all(...)`, `evaluate_case`, `automatic_approach`, `failure_analysis`, `write_outputs` |
| `optimize` | `optimize(provider, iterations, dev/test)` |
| `ablation` | `run_ablation(provider, variants, ...)` |
| `benchmark` | `run_benchmark(...)` |

## `rag.answer` result schema

```json
{
  "question": "...", "resolved_query": "...", "answer": "...", "citations": [
    {"id": 1, "file_name": "...", "page": 7, "modality": "table", "score": 0.05, "chunk_id": "..."}
  ],
  "topic": "card_fraud", "variant": "jinja2", "mode": "hybrid", "top_k": 5,
  "cached": false, "refused": false,
  "guardrail_input": {"allowed": true, "reasons": [], "flags": {}, "elapsed_s": 0.0001},
  "guardrail_output": {"allowed": true, "reasons": []},
  "timing_s": {"guardrail_input_s": 0.0, "retrieval_s": 0.7, "generation_s": 1.2,
               "guardrail_output_s": 0.0},
  "generation": {"model": "qwen3.5:9b", "prompt_tokens": 2046, "completion_tokens": 35},
  "latency_s": 2.1
}
```

## Sequence diagram — one query (`variant="jinja2"`)

```mermaid
sequenceDiagram
    actor U as User
    participant R as rag.answer
    participant G as guardrails
    participant M as memory
    participant T as retriever
    participant P as prompts
    participant L as llm
    U->>R: query
    R->>G: DosGuard.check + check_input
    G-->>R: allowed? flags
    R->>M: resolve follow-up
    R->>M: cache.get
    alt cache miss
        R->>T: retrieve_multimodal(query, topic)
        T-->>R: ranked chunks (text/table/image)
        R->>P: format_evidence + build_messages
        P-->>R: system, user
        R->>L: generate(system, user)
        L-->>R: raw JSON answer
        R->>R: parse_response -> answer + [n]
        R->>G: check_output(answer, citations)
        R->>M: store turn + cache.set
    end
    R-->>U: grounded answer + citations + timing
```

## Error handling

| Failure | Handling |
|---------|----------|
| Empty / oversized / injection query | input guardrail blocks with a refusal (no LLM call) |
| Rate exceeded | `DosGuard` returns `rate_limited` refusal |
| No retrieval results | grounded refusal (`no_evidence`) |
| Model replies `NO_EVIDENCE` | grounded refusal, keeps retrieved citations for audit |
| Malformed JSON (Jinja2 variant) | `parse_response` falls back to regex `[n]` extraction |
| Ollama unreachable | exception surfaces to caller; `--provider mock` for offline runs |
| Empty index directory | `index.py` raises `FileNotFoundError` with a "run ingest.py" hint |

## Constraint → design mapping

| Req | Design decision | Evidence |
|-----|-----------------|----------|
| FR1 | SHA-1 dedup; 75 unique docs | `preprocessing_record.json` |
| FR2 | modality-tagged elements; RRF fusion; per-modality candidate queries | `retriever.retrieve_multimodal`, `evaluate.by_category` |
| FR3 | query-embedding cache, top-k only, bounded context | `benchmark.latency_table` |
| FR4 | regex guardrails measured in µs | `benchmark.guardrail_overhead` |
| FR5 | critique-and-rewrite loop, dev/test split | `optimize.py`, `results/self_improving_log.json` |
| NFR1 | temp 0.0, deterministic ranking, response cache | `benchmark.consistency` |
| NFR2 | chunk budget + OCR-to-text + top-k + cache | `benchmark.token_table` |
