"""Retrieval and answer metrics (Task A4).

Pure functions so they can be unit-tested without a model. The LLM-as-judge
helper is the only part that needs a provider; it degrades to a lexical
heuristic when the ``mock`` provider is used.
"""
import re
import string

_ARTICLES = {"a", "an", "the"}


def normalize(text: str) -> str:
    text = (text or "").lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(t for t in text.split() if t not in _ARTICLES)


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize(prediction).split()
    gold_tokens = normalize(gold).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    gold_counts: dict[str, int] = {}
    for token in gold_tokens:
        gold_counts[token] = gold_counts.get(token, 0) + 1
    common = 0
    for token in pred_tokens:
        if gold_counts.get(token, 0) > 0:
            common += 1
            gold_counts[token] -= 1
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(gold_tokens)
    return round(2 * precision * recall / (precision + recall), 4)


def exact_match(prediction: str, gold: str) -> float:
    return 1.0 if normalize(prediction) == normalize(gold) else 0.0


def contains_answer(prediction: str, gold: str) -> float:
    return 1.0 if normalize(gold) and normalize(gold) in normalize(prediction) else 0.0


def recall_at_k(retrieved: list[dict], gold_file: str, gold_page: int | None) -> float:
    for hit in retrieved:
        if hit["file_name"] == gold_file and (gold_page is None or hit["page"] == gold_page):
            return 1.0
    return 0.0


def reciprocal_rank(retrieved: list[dict], gold_file: str, gold_page: int | None) -> float:
    for rank, hit in enumerate(retrieved, start=1):
        if hit["file_name"] == gold_file and (gold_page is None or hit["page"] == gold_page):
            return round(1.0 / rank, 4)
    return 0.0


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[index], 4)


def is_refusal(answer: str) -> bool:
    text = (answer or "").lower()
    return "no_evidence" in text or "could not find supporting evidence" in text


JUDGE_PROMPT = (
    "You are grading whether an answer is Faithful to the supplied context.\n"
    "Score 1-5 where 5 = every claim is supported by the context and cites a block, "
    "1 = the answer invents facts not in the context.\n"
    "Return ONLY JSON: {{\"score\": <int>, \"supported\": <bool>}}.\n\n"
    "Context:\n{context}\n\nQuestion: {question}\nAnswer: {answer}"
)


def judge_faithfulness(provider, question: str, answer: str, context: str) -> dict:
    """LLM-as-judge faithfulness (Task A4, alternative automatic approach)."""
    import json

    if getattr(provider, "name", "ollama") == "mock":
        context_words = set(normalize(context).split())
        answer_words = [w for w in normalize(answer).split() if len(w) > 3]
        if not answer_words:
            return {"score": 1, "supported": False, "raw": "empty"}
        overlap = sum(1 for w in answer_words if w in context_words) / len(answer_words)
        return {"score": int(round(overlap * 4)) + 1, "supported": overlap >= 0.5, "raw": "mock"}

    prompt = JUDGE_PROMPT.format(context=context[:4000], question=question, answer=answer)
    response = provider.generate("You are a strict grader.", prompt, temperature=0.0, max_tokens=128)
    match = re.search(r"\{.*\}", response.text, flags=re.DOTALL)
    try:
        payload = json.loads(match.group(0) if match else response.text)
        return {"score": int(payload.get("score", 1)),
                "supported": bool(payload.get("supported", False)), "raw": response.text[:200]}
    except (ValueError, json.JSONDecodeError, TypeError):
        return {"score": None, "supported": False, "raw": response.text[:200]}
