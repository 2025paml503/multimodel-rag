"""Task-appropriate metrics for the prompt registry evaluation (Task B4).

Pure functions, no model dependency, so they are unit-testable:

* schema validity (first-pass and after repair) is computed in ``evaluate.py``
  from the pydantic ValidationError, not here;
* extraction -> per-field exact match and token-F1;
* classification -> per-field accuracy and macro-F1;
* generation -> a rubric score (length + keyword coverage);
* validators -> rule-violation count / action accuracy.
"""
from __future__ import annotations

import re
import string

_ARTICLES = {"a", "an", "the"}


def normalize(text: str) -> str:
    text = str(text or "").lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(t for t in text.split() if t not in _ARTICLES)


def token_f1(prediction, gold) -> float:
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


def _flatten(value, prefix: str = "") -> dict:
    """Flatten nested dicts to dotted keys, ignoring private keys."""
    flat = {}
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).startswith("_"):
                continue
            flat.update(_flatten(item, f"{prefix}{key}."))
    elif isinstance(value, list):
        flat[prefix.rstrip(".")] = " | ".join(normalize(v) for v in value)
    else:
        flat[prefix.rstrip(".")] = value
    return flat


def extraction_scores(predicted: dict, gold: dict, numeric_fields: set | None = None) -> dict:
    """Per-field exact match and token-F1 for extraction prompts."""
    numeric_fields = numeric_fields or set()
    pred_flat, gold_flat = _flatten(predicted), _flatten(gold)
    per_field = {}
    exacts, f1s = [], []
    for field, gold_value in gold_flat.items():
        pred_value = pred_flat.get(field)
        if field in numeric_fields:
            ok = pred_value is not None and abs(float(pred_value) - float(gold_value)) < 1e-6
            f1 = 1.0 if ok else 0.0
        else:
            ok = normalize(pred_value) == normalize(gold_value)
            f1 = token_f1(pred_value, gold_value)
        per_field[field] = {"exact": float(ok), "f1": f1, "pred": pred_value, "gold": gold_value}
        exacts.append(float(ok))
        f1s.append(f1)
    n = len(exacts) or 1
    return {
        "per_field": per_field,
        "exact_match": round(sum(exacts) / n, 4),
        "token_f1": round(sum(f1s) / n, 4),
        "fields_compared": len(exacts),
    }


def macro_f1(y_true: list, y_pred: list, labels: list | None = None) -> float:
    y_pred = [p if p is not None else "__invalid__" for p in y_pred]
    labels = labels or sorted({*y_true, *y_pred})
    f1s = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
    return round(sum(f1s) / len(f1s), 4) if f1s else 0.0


def classification_accuracy(rows: list[dict], field: str) -> float:
    pairs = [(r["gold"].get(field), r["pred"].get(field)) for r in rows]
    correct = sum(1 for gold, pred in pairs if gold == pred)
    return round(correct / len(pairs), 4) if pairs else 0.0


def rubric_score(text: str, keywords: list[str], min_len: int = 10) -> float:
    """Generation rubric: length gate (0.3) + keyword coverage (0.7)."""
    text_norm = normalize(text)
    length_ok = 0.3 if len(str(text or "")) >= min_len else 0.0
    coverage = 0.0
    if keywords:
        coverage = 0.7 * sum(1 for k in keywords if normalize(k) in text_norm) / len(keywords)
    return round(length_ok + coverage, 4)


def rule_violation_count(predicted: dict, gold: dict) -> int:
    """Number of validator rules that disagree with ground truth."""
    pred_valid = predicted.get("is_valid")
    gold_valid = gold.get("is_valid")
    violations = 0 if pred_valid == gold_valid else 1
    if predicted.get("recommended_action") != gold.get("recommended_action"):
        violations += 1
    return violations


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[index], 4)


def strip_think_tags(text: str) -> str:
    """Remove DeepSeek-style  thinking... response blocks."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
