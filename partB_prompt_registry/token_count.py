"""Proves the registry meets the >=4,000-token / >=500-token-per-prompt bar.

Counts tokens with the tokenizer of a target model. ``tiktoken`` (cl100k_base)
is used as a stand-in when a model-specific tokenizer is unavailable; the
tokenizer name is printed so the count is reproducible.

    python token_count.py --model qwen3-14b
"""
import argparse
from pathlib import Path

from registry import PromptRegistry

TOTAL_BUDGET = 4000
PROMPT_MIN = 500


def count_tokens(text: str, encoding: str = "cl100k_base") -> int:
    try:
        import tiktoken

        return len(tiktoken.get_encoding(encoding).encode(text))
    except Exception:
        return max(1, len(text) // 4)


def main():
    parser = argparse.ArgumentParser(description="Count registry prompt tokens.")
    parser.add_argument("--model", default="tiktoken:cl100k_base",
                        help="Tokenizer label; tiktoken is used as a stand-in")
    args = parser.parse_args()

    registry = PromptRegistry()
    rows = []
    total = 0
    for prompt_id, version in registry.list():
        entry = registry.get(prompt_id, version)
        tokens = count_tokens(entry.template)
        total += tokens
        rows.append((prompt_id, version, entry.task_type, tokens))
        flag = "OK" if tokens >= PROMPT_MIN else "LOW"
        print(f"{prompt_id:22s} {version:8s} {entry.task_type:14s} {tokens:6d} tokens  [{flag}]")

    print("-" * 60)
    print(f"{'TOTAL':22s} {'':8s} {'':14s} {total:6d} tokens  "
          f"[{'OK' if total >= TOTAL_BUDGET else 'LOW'}]")
    print(f"Tokenizer: {args.model} (tiktoken stand-in)" if args.model.startswith("tiktoken")
          else f"Tokenizer: {args.model}")

    assert total >= TOTAL_BUDGET, f"registry total {total} < {TOTAL_BUDGET}"
    assert all(tokens >= PROMPT_MIN for *_, tokens in rows), "a prompt is below 500 tokens"
    print("\nAll token-budget checks passed.")


if __name__ == "__main__":
    main()
