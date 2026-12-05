"""Multimodal RAG package (Part A).

Modules
-------
ingest   : corpus parsing (text/table/image) -> elements.jsonl   (pre-existing)
index    : chunking + FAISS/BM25 index build & search           (pre-existing)
config   : central configuration and paths
ontology : metadata ontology used by prompts and filters
guardrails : DoS protection and input/output guardrail checks
memory   : short-term conversation memory and long-term cache
retriever : metadata-filtered multimodal retrieval over index.search
llm      : Ollama generation client (with an offline mock provider)
prompts  : prompt variants (zero-shot, f-string, few-shot, Jinja2, ReAct)
rag      : end-to-end query pipeline (guardrails -> retrieve -> cite -> answer)
metrics  : retrieval and answer metrics + LLM-as-judge
evaluate : golden-set evaluation (retrieval + answer metrics + failure analysis)
optimize : self-improving prompt loop
ablation : prompt ablation study
benchmark: non-functional benchmark (consistency, tokens, latency, overhead)
"""

__all__ = ["config"]
