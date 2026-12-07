"""End-to-end query pipeline (Task A2 + A5; minimum workflow in Section 3.6).

    query
      -> DoS + input-guardrail check
      -> conversation-memory follow-up resolution
      -> response cache lookup
      -> metadata-filtered multimodal retrieval
      -> context assembly (numbered, citable blocks)
      -> prompt (template + ontology)
      -> LLM generation
      -> grounded answer with citations
      -> output-guardrail check
"""
import json
import re
import time

from mmrag import config, guardrails, memory, ontology, prompts, retriever
from mmrag.llm import get_provider

_DOS_GUARD = guardrails.DosGuard()
_MEMORY = memory.ConversationMemory()
_CACHE: "memory.ResponseCache | None" = None


def _cache() -> memory.ResponseCache:
    global _CACHE
    if _CACHE is None:
        _CACHE = memory.ResponseCache()
    return _CACHE


def _extract_json(text: str) -> str:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    return match.group(0) if match else text


def parse_response(text: str, variant: str) -> tuple[str, list[int]]:
    """Extract the answer text and the cited block ids from a raw model reply."""
    answer = (text or "").strip()
    if variant == "jinja2":
        try:
            payload = json.loads(_extract_json(answer))
            answer = str(payload.get("answer", "")).strip()
            used = [int(x) for x in payload.get("used_citations", []) if str(x).isdigit()]
            return answer, used
        except (ValueError, json.JSONDecodeError, TypeError):
            pass  # fall through to regex parsing
    used = [int(x) for x in re.findall(r"\[(\d+)\]", answer)]
    return answer, sorted(set(used))


def answer(query: str, session_id: str = "default", variant: str = config.DEFAULT_VARIANT,
           top_k: int = config.DEFAULT_TOP_K, mode: str = config.DEFAULT_MODE,
           provider: str | None = None, multimodal: bool = True,
           use_guardrails: bool = True, use_cache: bool = True,
           use_memory: bool = True, model: str | None = None) -> dict:
    """Answer *query* end-to-end and return a structured, fully-auditable result.

    ``use_memory=False`` makes the call single-turn: the query is *not* resolved
    against conversation history. Evaluation, ablation and benchmarking set this
    so every case is independent and reproducible (a shared session must never
    let one golden case change how the next one is retrieved, NFR1).
    """
    t0 = time.perf_counter()
    timing: dict[str, float] = {}

    # 1. DoS + input guardrails
    gs = time.perf_counter()
    dos = _DOS_GUARD.check(session_id)
    guard = guardrails.check_input(query)
    timing["guardrail_input_s"] = time.perf_counter() - gs
    if use_guardrails and (not dos.allowed or not guard.allowed):
        reasons = dos.reasons + guard.reasons
        return _refusal(query, reasons, timing, t0, guard=guard.to_dict(), dos=dos.to_dict())

    # 2. Memory / follow-up resolution (skipped for single-turn evaluation)
    resolved = _MEMORY.resolve(query, session_id) if use_memory else query

    # 3. Cache
    response_cache = _cache()
    if use_cache:
        cached = response_cache.get(resolved, variant, top_k, mode)
        if cached is not None:
            cached = dict(cached)
            cached["cached"] = True
            cached["latency_s"] = round(time.perf_counter() - t0, 3)
            _MEMORY.add_turn(session_id, "user", query)
            _MEMORY.add_turn(session_id, "assistant", cached["answer"])
            return cached

    # 4. Metadata-filtered multimodal retrieval
    ts = time.perf_counter()
    topic = ontology.classify_topic(resolved)
    topic_filter = topic if topic != "other" else None
    if multimodal:
        results = retriever.retrieve_multimodal(resolved, k=top_k, mode=mode, topic=topic_filter)
    else:
        results = retriever.retrieve(resolved, k=top_k, mode=mode, topic=topic_filter)
    timing["retrieval_s"] = time.perf_counter() - ts
    if not results:
        return _refusal(resolved, ["no_evidence"], timing, t0, guard=guard.to_dict())

    # 5. Context + prompt
    context, citations = prompts.format_evidence(results)
    metadata_filter = f"topic={topic_filter} modality=any" if topic_filter else None
    system, user = prompts.build_messages(variant, resolved, context,
                                          ontology.routing_hint(topic), metadata_filter)
    timing["prompt_build_s"] = round(max(0.0, time.perf_counter() - ts - timing["retrieval_s"]), 4)

    # 6. Generation
    ts = time.perf_counter()
    provider_obj = get_provider(provider)
    response = provider_obj.generate(system, user, model=model, temperature=0.0, max_tokens=512)
    timing["generation_s"] = time.perf_counter() - ts

    raw_answer, used_ids = parse_response(response.text, variant)
    if "NO_EVIDENCE" in raw_answer.upper() or not raw_answer:
        return _refusal(resolved, ["model_reported_no_evidence"], timing, t0,
                        citations=citations, generation=response.to_dict())

    cited = [c for c in citations if not used_ids or c["id"] in used_ids]

    # 7. Output guardrail
    og = time.perf_counter()
    out_guard = guardrails.check_output(raw_answer, cited)
    timing["guardrail_output_s"] = time.perf_counter() - og

    result = {
        "question": query,
        "resolved_query": resolved,
        "answer": raw_answer,
        "citations": cited,
        "topic": topic,
        "variant": variant,
        "mode": mode,
        "top_k": top_k,
        "multimodal": multimodal,
        "cached": False,
        "refused": False,
        "guardrail_input": guard.to_dict(),
        "guardrail_output": out_guard.to_dict(),
        "timing_s": {k: round(v, 4) for k, v in timing.items()},
        "generation": response.to_dict(),
        "latency_s": round(time.perf_counter() - t0, 3),
    }
    _MEMORY.add_turn(session_id, "user", query)
    _MEMORY.add_turn(session_id, "assistant", raw_answer)
    if use_cache:
        response_cache.set(resolved, variant, top_k, mode, result)
        response_cache.flush()
    return result


def _refusal(query: str, reasons: list[str], timing: dict, t0: float,
             guard: dict | None = None, dos: dict | None = None,
             citations: list[dict] | None = None, generation: dict | None = None) -> dict:
    return {
        "question": query,
        "answer": guardrails.REFUSAL_MESSAGE,
        "citations": citations or [],
        "refused": True,
        "refusal_reasons": reasons,
        "guardrail_input": guard,
        "dos": dos,
        "generation": generation,
        "timing_s": {k: round(v, 4) for k, v in timing.items()},
        "latency_s": round(time.perf_counter() - t0, 3),
    }


def format_result(result: dict) -> str:
    """Render a result dict for the CLI / demo transcript."""
    lines = [f"Q: {result['question']}"]
    if result.get("resolved_query") and result["resolved_query"] != result["question"]:
        lines.append(f"(resolved: {result['resolved_query']})")
    lines.append(f"A: {result['answer']}")
    for c in result.get("citations", []):
        lines.append(f"  [{c['id']}] {c['file_name']} p.{c['page']} ({c['modality']})")
    if result.get("refused"):
        lines.append(f"(refused: {', '.join(result.get('refusal_reasons', []))})")
    lines.append(f"(latency {result['latency_s']}s)")
    return "\n".join(lines)
