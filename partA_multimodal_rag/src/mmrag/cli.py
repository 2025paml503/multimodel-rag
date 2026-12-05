"""Unified command-line entry point for the multimodal RAG system (Part A).

Examples
--------
Interactive single question:
    python -m mmrag.cli ask "How does EMV tokenisation reduce PCI scope?" --provider ollama

Multi-turn demonstration (Task E4):
    python -m mmrag.cli chat --provider ollama

Reproduce the full evidence set:
    python -m mmrag.cli evaluate --provider mock --limit 30
    python -m mmrag.cli ablate   --provider mock
    python -m mmrag.cli optimize --provider mock --iterations 3
    python -m mmrag.cli benchmark --provider mock
"""
import argparse
import json

from mmrag import ablation, benchmark, config, evaluate, optimize, prompts, rag


def _ask(args):
    result = rag.answer(args.question, session_id=args.session, variant=args.variant,
                        top_k=args.k, mode=args.mode, provider=args.provider,
                        multimodal=not args.text_only, use_cache=not args.no_cache)
    print(rag.format_result(result))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))


def _chat(args):
    session = args.session
    print("Multimodal RAG chat. Type 'exit' to quit.\n")
    while True:
        try:
            query = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if query.lower() in {"exit", "quit", ":q"}:
            break
        if not query:
            continue
        result = rag.answer(query, session_id=session, variant=args.variant,
                            top_k=args.k, mode=args.mode, provider=args.provider)
        print("rag>", result["answer"])
        for c in result.get("citations", []):
            print(f"     [{c['id']}] {c['file_name']} p.{c['page']} ({c['modality']})")
        print(f"     (latency {result['latency_s']}s)\n")


def main():
    parser = argparse.ArgumentParser(description="Multimodal RAG CLI (Part A).")
    parser.add_argument("--provider", default=config.PROVIDER, choices=["ollama", "mock"])
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="Answer a single question")
    ask.add_argument("question")
    ask.add_argument("--k", type=int, default=config.DEFAULT_TOP_K)
    ask.add_argument("--mode", default=config.DEFAULT_MODE, choices=["dense", "bm25", "hybrid"])
    ask.add_argument("--variant", default=config.DEFAULT_VARIANT)
    ask.add_argument("--session", default="default")
    ask.add_argument("--text-only", action="store_true")
    ask.add_argument("--no-cache", action="store_true")
    ask.add_argument("--json", action="store_true")
    ask.set_defaults(func=_ask)

    chat = sub.add_parser("chat", help="Interactive multi-turn session")
    chat.add_argument("--k", type=int, default=config.DEFAULT_TOP_K)
    chat.add_argument("--mode", default=config.DEFAULT_MODE, choices=["dense", "bm25", "hybrid"])
    chat.add_argument("--variant", default=config.DEFAULT_VARIANT)
    chat.add_argument("--session", default="cli")
    chat.set_defaults(func=_chat)

    ev = sub.add_parser("evaluate", help="Golden-set + automatic evaluation")
    ev.add_argument("--k", type=int, default=config.DEFAULT_TOP_K)
    ev.add_argument("--mode", default=config.DEFAULT_MODE, choices=["dense", "bm25", "hybrid"])
    ev.add_argument("--variant", default=config.DEFAULT_VARIANT)
    ev.add_argument("--limit", type=int)
    ev.add_argument("--auto-count", type=int, default=20)
    ev.add_argument("--text-only", action="store_true")
    ev.set_defaults(func=lambda a: print(json.dumps(
        evaluate.run_all(a.provider, a.k, a.mode, a.variant, a.limit, not a.text_only, a.auto_count)["summary"],
        indent=2)))

    ab = sub.add_parser("ablate", help="Prompt ablation study")
    ab.add_argument("--k", type=int, default=config.DEFAULT_TOP_K)
    ab.add_argument("--mode", default=config.DEFAULT_MODE, choices=["dense", "bm25", "hybrid"])
    ab.add_argument("--limit", type=int)
    ab.set_defaults(func=lambda a: print("Wrote", ablation.write_ablation(
        ablation.run_ablation(a.provider, list(prompts.VARIANTS), a.k, a.mode, a.limit))))

    op = sub.add_parser("optimize", help="Self-improving prompt loop")
    op.add_argument("--iterations", type=int, default=3)
    op.add_argument("--k", type=int, default=config.DEFAULT_TOP_K)
    op.set_defaults(func=lambda a: print(json.dumps(
        optimize.optimize(a.provider, a.iterations, a.k), indent=2)))

    bm = sub.add_parser("benchmark", help="Non-functional benchmark")
    bm.add_argument("--runs", type=int, default=5)
    bm.add_argument("--k", type=int, default=config.DEFAULT_TOP_K)
    bm.add_argument("--limit", type=int)
    bm.set_defaults(func=lambda a: print(json.dumps(
        benchmark.run_benchmark(a.provider, a.runs, a.k, config.DEFAULT_MODE,
                                config.DEFAULT_VARIANT, a.limit), indent=2)))

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
