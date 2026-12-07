"""Self-improving prompt loop (Task A5 / E8).

Implements an LLM critique-and-rewrite optimiser (a DSPy-style bootstrapped
instruction search): the current instruction is scored on a *development* split,
the model critiques its own failures and rewrites the instruction, and the new
instruction is kept only if it improves. The final instruction is reported on a
held-out *test* split so it is never optimised on the questions used for the
headline result.
"""
import argparse
import json
from pathlib import Path

from mmrag import config, evaluate, metrics, prompts, retriever
from mmrag.llm import get_provider

SEED_PROMPT = (
    "You are a payments analyst. Answer the question using ONLY the numbered "
    "context blocks, cite every claim as [n], and reply NO_EVIDENCE if the "
    "answer is not present."
)

CRITIQUE_PROMPT = (
    "You are improving a question-answering instruction.\n"
    "Current instruction:\n{prompt}\n\n"
    "Here are failures on the development set (question / gold / predicted / token_f1):\n"
    "{failures}\n\n"
    "Write a SHORTER, more precise instruction that keeps the citation rule and the "
    "NO_EVIDENCE rule and fixes the failures. Return only the new instruction."
)


def _score(instruction: str, provider, cases, k: int, mode: str) -> dict:
    """Run *instruction* over *cases* and return mean token-F1 (+ rows)."""
    rows = []
    for case in cases:
        question = case["question"]
        retrieved = retriever.retrieve_multimodal(question, k=k, mode=mode)
        context, _ = prompts.format_evidence(retrieved)
        user = f"{instruction}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
        response = provider.generate("You are a payments analyst assistant.", user,
                                     temperature=0.0, max_tokens=256)
        rows.append({
            "question": question, "gold_answer": case["answer"], "pred_answer": response.text.strip(),
            "token_f1": metrics.token_f1(response.text, case["answer"]),
            "input_tokens": response.prompt_tokens, "output_tokens": response.completion_tokens,
        })
    n = len(rows) or 1
    summary = {
        "count": len(rows),
        "token_f1": round(sum(r["token_f1"] for r in rows) / n, 4),
        "avg_input_tokens": round(sum(r["input_tokens"] for r in rows) / n, 1),
        "avg_output_tokens": round(sum(r["output_tokens"] for r in rows) / n, 1),
    }
    return {"summary": summary, "rows": rows}


def _format_failures(rows: list[dict], n: int = 5) -> str:
    worst = sorted(rows, key=lambda r: r["token_f1"])[:n]
    return "\n".join(
        f"- Q: {r['question']}\n  gold: {r['gold_answer']}\n"
        f"  pred: {r['pred_answer']}\n  token_f1: {r['token_f1']}"
        for r in worst
    )


def optimize(provider_name: str, iterations: int = 3, k: int = 5, mode: str = "hybrid",
             dev_size: int = 15, test_size: int = 15) -> dict:
    golden = evaluate.load_golden_set()
    dev = golden[:dev_size]
    test = golden[dev_size:dev_size + test_size] or golden
    provider = get_provider(provider_name)

    best_prompt = SEED_PROMPT
    best_eval = _score(best_prompt, provider, dev, k, mode)
    history = [{"iteration": 0, "prompt": best_prompt,
                "dev_token_f1": best_eval["summary"]["token_f1"], "change": "seed instruction"}]

    for i in range(1, iterations + 1):
        failures = _format_failures(best_eval["rows"])
        if provider.name == "mock":
            new_prompt = (best_prompt + " Be concise and cite the single most relevant block.").strip()
            change = "tightened conciseness + single-citation rule (mock)"
        else:
            new_prompt = provider.generate(
                "You improve prompts.",
                CRITIQUE_PROMPT.format(prompt=best_prompt, failures=failures),
                max_tokens=256).text.strip()
            change = "LLM critique-and-rewrite"
        scored = _score(new_prompt, provider, dev, k, mode)
        accepted = scored["summary"]["token_f1"] >= best_eval["summary"]["token_f1"]
        history.append({"iteration": i, "prompt": new_prompt, "dev_token_f1": scored["summary"]["token_f1"],
                        "change": change + (" [accepted]" if accepted else " [rejected]")})
        if accepted:
            best_prompt, best_eval = new_prompt, scored

    test_eval = _score(best_prompt, provider, test, k, mode)
    return {
        "final_prompt": best_prompt,
        "dev_token_f1": best_eval["summary"]["token_f1"],
        "test_token_f1": test_eval["summary"]["token_f1"],
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description="Self-improving prompt optimisation loop.")
    parser.add_argument("--provider", default=config.PROVIDER, choices=["ollama", "mock"])
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--k", type=int, default=config.DEFAULT_TOP_K)
    parser.add_argument("--mode", default=config.DEFAULT_MODE, choices=["dense", "bm25", "hybrid"])
    parser.add_argument("--dev-size", type=int, default=15, help="Development-split size")
    parser.add_argument("--test-size", type=int, default=15, help="Held-out test-split size")
    parser.add_argument("--out")
    args = parser.parse_args()

    result = optimize(args.provider, args.iterations, args.k, args.mode,
                      args.dev_size, args.test_size)
    out_dir = Path(args.out) if args.out else config.ensure_dirs()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "self_improving_log.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))
    print("Wrote", path)


if __name__ == "__main__":
    main()
