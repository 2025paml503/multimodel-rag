"""Non-functional benchmark (Task A6/E6; FR3, FR4, NFR1, NFR2).

Measures:

* **Consistency (NFR1)** - the same query run N times returns the same retrieved
  items and the same answer.
* **Token efficiency (NFR2)** - tokens actually sent vs a naive baseline that
  sends whole pages / whole documents.
* **Latency (FR3)** - P50 and P95 end-to-end latency over the golden set.
* **Guardrail overhead (FR4)** - DoS + input/output guard time per query.
"""
import argparse
import csv
import json
import time
from pathlib import Path

from mmrag import config, evaluate, guardrails, metrics, rag, retriever


def _load_chunks() -> list[dict]:
    chunks = []
    with open(config.INDEX_DIR / "chunks.jsonl", "r", encoding="utf-8") as file:
        for line in file:
            chunks.append(json.loads(line))
    return chunks


def _page_index(chunks: list[dict]) -> dict:
    index: dict = {}
    for chunk in chunks:
        key = (chunk["file_name"], chunk["page"])
        index[key] = index.get(key, 0) + chunk["chunk_tokens"]
    return index


def _doc_index(chunks: list[dict]) -> dict:
    index: dict = {}
    for chunk in chunks:
        index[chunk["file_name"]] = index.get(chunk["file_name"], 0) + chunk["chunk_tokens"]
    return index


def consistency(queries: list[str], provider: str, runs: int, k: int, mode: str, variant: str) -> dict:
    identical_items_shares, identical_answer_shares = [], []
    for query in queries:
        item_sets, answers = [], []
        for _ in range(runs):
            result = rag.answer(query, variant=variant, top_k=k, mode=mode,
                                provider=provider, use_cache=False, use_memory=False,
                                use_guardrails=False)
            item_sets.append({c["chunk_id"] for c in result.get("citations", [])})
            answers.append(result["answer"])
        base = item_sets[0]
        shares = [len(base & s) / max(1, len(base | s)) for s in item_sets]
        identical_items_shares.append(sum(shares) / len(shares))
        identical_answer_shares.append(sum(1 for a in answers if a == answers[0]) / len(answers))
    n = len(queries) or 1
    return {
        "runs_per_query": runs,
        "identical_retrieved_items": round(sum(identical_items_shares) / n, 4),
        "identical_answers": round(sum(identical_answer_shares) / n, 4),
    }


def token_table(queries: list[str], k: int, mode: str) -> dict:
    chunks = _load_chunks()
    page_index, doc_index = _page_index(chunks), _doc_index(chunks)
    ours, pages, docs = [], [], []
    for query in queries:
        results = retriever.retrieve_multimodal(query, k=k, mode=mode)
        ours.append(sum(r.get("chunk_tokens", len(r["content"]) // 4) for r in results))
        pages.append(sum(page_index.get((r["file_name"], r["page"]), 0) for r in results))
        docs.append(sum(doc_index.get(r["file_name"], 0) for r in results))

    def mean(values):
        return round(sum(values) / len(values), 1) if values else 0.0

    our_mean, page_mean, doc_mean = mean(ours), mean(pages), mean(docs)
    return {
        "system_tokens_per_query": our_mean,
        "naive_page_tokens_per_query": page_mean,
        "naive_document_tokens_per_query": doc_mean,
        "reduction_vs_pages_pct": round(100 * (1 - our_mean / page_mean), 2) if page_mean else None,
        "reduction_vs_documents_pct": round(100 * (1 - our_mean / doc_mean), 2) if doc_mean else None,
    }


def latency_table(queries: list[str], provider: str, k: int, mode: str, variant: str) -> dict:
    latencies = []
    for query in queries:
        result = rag.answer(query, variant=variant, top_k=k, mode=mode, provider=provider,
                            use_cache=False, use_memory=False, use_guardrails=False)
        latencies.append(result["latency_s"])
    return {
        "queries": len(latencies),
        "mean_s": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        "p50_s": metrics.percentile(latencies, 50),
        "p95_s": metrics.percentile(latencies, 95),
        "max_s": round(max(latencies), 3) if latencies else 0.0,
    }


def guardrail_overhead(queries: list[str], repeats: int = 5) -> dict:
    input_times, output_times = [], []
    sample_citations = [{"id": 1, "file_name": "x", "page": 1, "modality": "text"}]
    for _ in range(repeats):
        for query in queries:
            start = time.perf_counter()
            guardrails.check_input(query)
            input_times.append(time.perf_counter() - start)
            start = time.perf_counter()
            guardrails.check_output("Grounded answer [1].", sample_citations)
            output_times.append(time.perf_counter() - start)
    return {
        "input_check_ms_p50": round(metrics.percentile(input_times, 50) * 1000, 3),
        "input_check_ms_p95": round(metrics.percentile(input_times, 95) * 1000, 3),
        "output_check_ms_p50": round(metrics.percentile(output_times, 50) * 1000, 3),
        "output_check_ms_p95": round(metrics.percentile(output_times, 95) * 1000, 3),
        "budget_s": config.GUARDRAIL_LATENCY_BUDGET_S,
    }


def run_benchmark(provider: str, runs: int, k: int, mode: str, variant: str,
                  limit: int | None) -> dict:
    golden = evaluate.load_golden_set()
    if limit:
        golden = golden[:limit]
    queries = [case["question"] for case in golden]
    return {
        "config": {"provider": provider, "k": k, "mode": mode, "variant": variant, "queries": len(queries)},
        "consistency": consistency(queries, provider, runs, k, mode, variant),
        "tokens": token_table(queries, k, mode),
        "latency": latency_table(queries, provider, k, mode, variant),
        "guardrails": guardrail_overhead(queries),
    }


def write_report(report: dict, out_dir: Path | None = None) -> Path:
    out_dir = Path(out_dir) if out_dir else config.ensure_dirs()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"benchmark_{report['config']['provider']}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = out_dir / f"benchmark_{report['config']['provider']}.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["section", "metric", "value"])
        for section in ("consistency", "tokens", "latency", "guardrails"):
            for metric, value in report[section].items():
                writer.writerow([section, metric, value])
    return path


def main():
    parser = argparse.ArgumentParser(description="Non-functional benchmark (consistency, tokens, latency, guardrails).")
    parser.add_argument("--provider", default=config.PROVIDER, choices=["ollama", "mock"])
    parser.add_argument("--runs", type=int, default=5, help="Runs per query for the consistency test")
    parser.add_argument("--k", type=int, default=config.DEFAULT_TOP_K)
    parser.add_argument("--mode", default=config.DEFAULT_MODE, choices=["dense", "bm25", "hybrid"])
    parser.add_argument("--variant", default=config.DEFAULT_VARIANT)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out")
    args = parser.parse_args()

    report = run_benchmark(args.provider, args.runs, args.k, args.mode, args.variant, args.limit)
    print(json.dumps(report, indent=2))
    print("Wrote", write_report(report, Path(args.out) if args.out else None))


if __name__ == "__main__":
    main()

