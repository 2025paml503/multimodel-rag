"""Run the golden set across the three required open-weight model families.

Evaluates the registry on one model per required family (Qwen, DeepSeek,
gpt-oss) via ``eval/evaluate.py`` and then prints/builds the cross-model
comparison table from ``eval/results/summary.csv``.

    python run_models.py                       # all three models, Ollama
    python run_models.py --models qwen3-14b    # a subset
    python run_models.py --provider mock       # offline smoke test

The model ids must exist in models/config.yaml (and be pulled in Ollama, e.g.
``ollama pull qwen3:14b``).
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_MODELS = ["qwen3-14b", "deepseek-r1-distill-qwen-14b", "gpt-oss-20b"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the registry across model families.")
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    parser.add_argument("--provider", default="ollama", choices=["ollama", "mock"])
    parser.add_argument("--prompt-id")
    parser.add_argument("--prompt-version")
    args = parser.parse_args()

    for model in args.models:
        cmd = [sys.executable, str(ROOT / "eval" / "evaluate.py"),
               "--model", model, "--provider", args.provider]
        if args.prompt_id:
            cmd += ["--prompt-id", args.prompt_id]
        if args.prompt_version:
            cmd += ["--prompt-version", args.prompt_version]
        print(f"\n=== {model} ===", flush=True)
        subprocess.run(cmd, check=False)

    summary = ROOT / "eval" / "results" / "summary.csv"
    if summary.exists():
        print("\n=== comparison (eval/results/summary.csv) ===")
        print(summary.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
