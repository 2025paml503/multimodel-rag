"""Prompt ablation study (Task A5 / E7).

Runs every prompt variant on the *same* model and the *same* golden questions
and reports answer quality (token-F1 + faithfulness), input/output tokens and
latency so the trade-offs are directly comparable.
"""
import argparse
import csv
import json
from pathlib import Path

from mmrag import config, evaluate, prompts
from mmrag.llm import get_provider


def run_ablation(provider_name: str, variants: list[str], k: int, mode: str,
                 limit: int | None, multimodal: bool = True) -> dict:
    golden = evaluate.load_golden_set()
    if limit:
        golden = golden[:limit]
    provider = get_provider(provider_name)

    results = {}
    for variant in variants:
        rows = [evaluate.evaluate_case(case, provider_name, k, mode, variant, multimodal, judge=provider)
                for case in golden]
        summary = evaluate.summarize(rows)
        summary["input_tokens_per_query"] = summary["avg_input_tokens"]
        summary["output_tokens_per_query"] = summary["avg_output_tokens"]
        results[variant] = {"summary": summary, "rows": rows}
        print(f"[{variant}] f1={summary['token_f1']} faith={summary['faithfulness']} "
              f"in_tok={summary['avg_input_tokens']} out_tok={summary['avg_output_tokens']} "
              f"p95={summary['p95_latency_s']}s", flush=True)
    return {"config": {"provider": provider_name, "k": k, "mode": mode, "multimodal": multimodal},
            "variants": results}


def write_ablation(report: dict, out_dir: Path | None = None) -> Path:
    out_dir = Path(out_dir) if out_dir else config.ensure_dirs()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"ablation_{report['config']['provider']}.csv"
    cols = ["recall_at_k", "mrr", "token_f1", "exact_match", "contains", "faithfulness",
            "avg_input_tokens", "avg_output_tokens", "avg_latency_s", "p50_latency_s",
            "p95_latency_s", "refusal_rate"]
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["variant"] + cols)
        for variant, payload in report["variants"].items():
            writer.writerow([variant] + [payload["summary"].get(col) for col in cols])
    json_path = out_dir / f"ablation_{report['config']['provider']}.json"
    json_path.write_text(json.dumps({v: p["summary"] for v, p in report["variants"].items()},
                                    ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description="Prompt ablation (quality, tokens, latency).")
    parser.add_argument("--provider", default=config.PROVIDER, choices=["ollama", "mock"])
    parser.add_argument("--k", type=int, default=config.DEFAULT_TOP_K)
    parser.add_argument("--mode", default=config.DEFAULT_MODE, choices=["dense", "bm25", "hybrid"])
    parser.add_argument("--variants", nargs="*", default=list(prompts.VARIANTS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--out")
    args = parser.parse_args()

    report = run_ablation(args.provider, args.variants, args.k, args.mode, args.limit,
                          multimodal=not args.text_only)
    print("Wrote", write_ablation(report, Path(args.out) if args.out else None))


if __name__ == "__main__":
    main()
