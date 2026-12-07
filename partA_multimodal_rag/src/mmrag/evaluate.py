"""Golden-set + automatic evaluation harness (Task A4 / E5 / E3).

Runs the frozen golden set through the pipeline and reports:

* retrieval metrics  - Recall@k and MRR (source file + page),
* answer metrics      - token-F1, exact/contains match and LLM-as-judge
                        faithfulness,
* an automatic, label-free approach - synthetic questions generated from the
  corpus plus reference-free faithfulness judging, compared with the golden set,
* failure analysis    - the worst cases, bucketed by error type.

One command reproduces everything:

    python -m mmrag.evaluate --provider mock --limit 30
"""
import argparse
import csv
import json
import random
from pathlib import Path

from mmrag import config, metrics, ontology, prompts, rag, retriever
from mmrag.llm import get_provider


def load_golden_set(path: Path | None = None) -> list[dict]:
    golden_path = Path(path) if path else config.GOLDEN_SET_PATH
    cases = []
    with open(golden_path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def _retrieval_list(question: str, k: int, mode: str, multimodal: bool, topic: str | None,
                    modality: str | None = None) -> list[dict]:
    if multimodal:
        return retriever.retrieve_multimodal(question, k=k, mode=mode, topic=topic)
    return retriever.retrieve(question, k=k, mode=mode, topic=topic, modality=modality)


def evaluate_case(case: dict, provider_name: str, k: int, mode: str, variant: str,
                  multimodal: bool = True, judge=None) -> dict:
    question = case["question"]
    topic = ontology.classify_topic(question)
    topic_filter = topic if topic != "other" else None

    retrieved = _retrieval_list(question, k, mode, multimodal, topic_filter, "text")
    result = rag.answer(question, session_id=f"eval-{case.get('id', 'case')}",
                        variant=variant, top_k=k, mode=mode, provider=provider_name,
                        multimodal=multimodal, use_cache=False, use_memory=False)
    context = "\n".join(c["content"] for c in retrieved)
    if judge is None:
        judge = get_provider(provider_name)
    faith = metrics.judge_faithfulness(judge, question, result["answer"], context)
    generation = result.get("generation") or {}

    return {
        "id": case.get("id"),
        "category": case.get("category", "text"),
        "difficulty": case.get("difficulty", "medium"),
        "question": question,
        "gold_answer": case["answer"],
        "pred_answer": result["answer"],
        "source_file": case["source_file"],
        "source_page": case.get("source_page"),
        "recall_at_k": metrics.recall_at_k(retrieved, case["source_file"], case.get("source_page")),
        "reciprocal_rank": metrics.reciprocal_rank(retrieved, case["source_file"], case.get("source_page")),
        "token_f1": metrics.token_f1(result["answer"], case["answer"]),
        "exact_match": metrics.exact_match(result["answer"], case["answer"]),
        "contains": metrics.contains_answer(result["answer"], case["answer"]),
        "faithfulness_score": faith["score"],
        "faithful": faith["supported"],
        "refused": result.get("refused", False),
        "latency_s": result["latency_s"],
        "input_tokens": generation.get("prompt_tokens", 0),
        "output_tokens": generation.get("completion_tokens", 0),
        "citation_sources": [c["file_name"] for c in result.get("citations", [])],
    }


def summarize(rows: list[dict]) -> dict:
    n = len(rows) or 1
    faith_scores = [r["faithfulness_score"] for r in rows if r["faithfulness_score"] is not None]

    def mean(key):
        return round(sum(r[key] for r in rows) / n, 4)

    latencies = [r["latency_s"] for r in rows]
    return {
        "cases": len(rows),
        "recall_at_k": mean("recall_at_k"),
        "mrr": mean("reciprocal_rank"),
        "token_f1": mean("token_f1"),
        "exact_match": mean("exact_match"),
        "contains": mean("contains"),
        "faithfulness": round(sum(faith_scores) / len(faith_scores), 4) if faith_scores else None,
        "refusal_rate": mean("refused"),
        "avg_latency_s": mean("latency_s"),
        "p50_latency_s": metrics.percentile(latencies, 50),
        "p95_latency_s": metrics.percentile(latencies, 95),
        "avg_input_tokens": round(sum(r["input_tokens"] for r in rows) / n, 1),
        "avg_output_tokens": round(sum(r["output_tokens"] for r in rows) / n, 1),
    }


def by_category(rows: list[dict]) -> dict:
    buckets: dict[str, list[dict]] = {}
    for row in rows:
        buckets.setdefault(row["category"], []).append(row)
    return {cat: summarize(items) for cat, items in buckets.items()}


def generate_synthetic_questions(count: int, provider, seed: int = 13) -> list[dict]:
    """Label-free evaluation input: questions generated from corpus chunks.

    With a real provider the chunk content drives an LLM that writes a question
    answerable from that chunk. With the ``mock`` provider a cheap heading
    template is used so the whole pipeline still runs offline. The generating
    chunk is the ground-truth source, so retrieval can be scored with no labels.
    """
    chunks = []
    with open(config.INDEX_DIR / "chunks.jsonl", "r", encoding="utf-8") as file:
        for line in file:
            chunks.append(json.loads(line))
    random.Random(seed).shuffle(chunks)

    synthetic = []
    for chunk in chunks:
        if len(synthetic) >= count:
            break
        section = (chunk.get("section") or chunk.get("topic") or "").strip()
        content = chunk["content"].strip()
        if len(content) < 200 or not section:
            continue
        if provider.name == "mock":
            question = f"What does the document say about {section}?"
        else:
            prompt = ("Write ONE specific question that this passage answers. "
                      "Return only the question.\n\nPassage:\n" + content[:1500])
            question = provider.generate("You write evaluation questions.", prompt,
                                         max_tokens=64).text.strip()
        synthetic.append({
            "id": f"synth_{len(synthetic)}", "question": question,
            "source_file": chunk["file_name"], "source_page": chunk["page"],
            "modality": chunk["modality"], "reference_context": content,
        })
    return synthetic


def automatic_approach(provider, count: int, k: int, mode: str) -> dict:
    """Reference-free evaluation: synthetic questions + faithfulness judging."""
    rows = []
    for item in generate_synthetic_questions(count, provider):
        retrieved = retriever.retrieve_multimodal(item["question"], k=k, mode=mode)
        result = rag.answer(item["question"], top_k=k, mode=mode, provider=provider.name,
                            use_cache=False, use_memory=False)
        context = "\n".join(c["content"] for c in retrieved)
        faith = metrics.judge_faithfulness(provider, item["question"], result["answer"], context)
        rows.append({
            "id": item["id"], "question": item["question"],
            "recall_at_k": metrics.recall_at_k(retrieved, item["source_file"], item["source_page"]),
            "reciprocal_rank": metrics.reciprocal_rank(retrieved, item["source_file"], item["source_page"]),
            "faithfulness_score": faith["score"], "faithful": faith["supported"],
            "refused": result.get("refused", False),
        })
    return {"count": len(rows), "summary": summarize_auto(rows), "rows": rows}


def summarize_auto(rows: list[dict]) -> dict:
    n = len(rows) or 1
    faith = [r["faithfulness_score"] for r in rows if r["faithfulness_score"] is not None]
    return {
        "count": len(rows),
        "recall_at_k": round(sum(r["recall_at_k"] for r in rows) / n, 4),
        "mrr": round(sum(r["reciprocal_rank"] for r in rows) / n, 4),
        "faithfulness": round(sum(faith) / len(faith), 4) if faith else None,
        "refusal_rate": round(sum(r["refused"] for r in rows) / n, 4),
    }


def failure_analysis(rows: list[dict], top_n: int = 5) -> list[dict]:
    """Bucket and rank failures by type for the report."""
    failures = []
    for row in rows:
        reasons = []
        if row["recall_at_k"] == 0:
            reasons.append("retrieval_miss")
        if row["refused"]:
            reasons.append("refusal")
        if row.get("token_f1", 0) < 0.3 and not row["refused"]:
            reasons.append("answer_drift")
        if row["faithfulness_score"] is not None and row["faithfulness_score"] <= 2:
            reasons.append("low_faithfulness")
        if not row["citation_sources"]:
            reasons.append("missing_citation")
        if reasons:
            failures.append({"id": row["id"], "question": row["question"], "reasons": reasons,
                             "token_f1": row["token_f1"], "recall_at_k": row["recall_at_k"]})
    failures.sort(key=lambda item: (len(item["reasons"]), -item["token_f1"]), reverse=True)
    return failures[:top_n]


def run_all(provider_name: str, k: int, mode: str, variant: str, limit: int | None,
            multimodal: bool, auto_count: int) -> dict:
    golden = load_golden_set()
    if limit:
        golden = golden[:limit]
    provider = get_provider(provider_name)
    rows = [evaluate_case(case, provider_name, k, mode, variant, multimodal, judge=provider)
            for case in golden]
    return {
        "config": {"provider": provider_name, "k": k, "mode": mode, "variant": variant,
                   "multimodal": multimodal, "cases": len(rows)},
        "summary": summarize(rows),
        "by_category": by_category(rows),
        "failures": failure_analysis(rows),
        "rows": rows,
        "automatic": automatic_approach(provider, auto_count, k, mode),
    }


def write_outputs(report: dict, out_dir: Path | None = None) -> dict:
    out_dir = Path(out_dir) if out_dir else config.ensure_dirs()
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{report['config']['provider']}_{report['config']['variant']}"

    summary_path = out_dir / f"eval_summary_{tag}.json"
    summary_path.write_text(json.dumps({key: val for key, val in report.items() if key != "rows"},
                                       ensure_ascii=False, indent=2), encoding="utf-8")

    cases_path = out_dir / f"eval_cases_{tag}.csv"
    fieldnames = list(report["rows"][0].keys()) if report["rows"] else []
    with open(cases_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in report["rows"]:
            writer.writerow({key: (json.dumps(val) if isinstance(val, list) else val)
                             for key, val in row.items()})

    auto_path = out_dir / f"eval_auto_{tag}.json"
    auto_path.write_text(json.dumps(report["automatic"], ensure_ascii=False, indent=2), encoding="utf-8")
    return {"summary": str(summary_path), "cases": str(cases_path), "automatic": str(auto_path)}


def main():
    parser = argparse.ArgumentParser(description="Golden-set + automatic evaluation for multimodal RAG.")
    parser.add_argument("--provider", default=config.PROVIDER, choices=["ollama", "mock"])
    parser.add_argument("--k", type=int, default=config.DEFAULT_TOP_K)
    parser.add_argument("--mode", default=config.DEFAULT_MODE, choices=["dense", "bm25", "hybrid"])
    parser.add_argument("--variant", default=config.DEFAULT_VARIANT, choices=list(prompts.VARIANTS))
    parser.add_argument("--limit", type=int, help="Evaluate only the first N golden cases")
    parser.add_argument("--text-only", action="store_true", help="Disable multimodal fusion (baseline)")
    parser.add_argument("--auto-count", type=int, default=20, help="Cases for the automatic approach")
    parser.add_argument("--out", help="Results directory")
    args = parser.parse_args()

    report = run_all(args.provider, args.k, args.mode, args.variant, args.limit,
                     multimodal=not args.text_only, auto_count=args.auto_count)
    paths = write_outputs(report, Path(args.out) if args.out else None)
    print(json.dumps(report["summary"], indent=2))
    print("Wrote:", json.dumps(paths, indent=2))


if __name__ == "__main__":
    main()
