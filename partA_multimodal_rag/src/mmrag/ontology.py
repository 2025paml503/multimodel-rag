"""Metadata ontology for the payments corpus (Task A5).

The ontology is stored as JSON so it can be edited without touching code and is
loaded once per process. It is used in three places:

* to classify a query into a topic (so retrieval can be metadata-filtered),
* to render a compact ontology block into the generation prompt, and
* to resolve the sensitivity / handling class of a document.
"""
import json
from functools import lru_cache
from pathlib import Path

from mmrag import config


@lru_cache(maxsize=4)
def load_ontology(path: str | None = None) -> dict:
    """Load and validate the ontology JSON (cached)."""
    ontology_path = Path(path) if path else config.ONTOLOGY_PATH
    with open(ontology_path, "r", encoding="utf-8") as file:
        ontology = json.load(file)
    if "fields" not in ontology or "topic_keywords" not in ontology:
        raise ValueError(f"Ontology missing required keys: {ontology_path}")
    return ontology


def topics() -> list[str]:
    return list(load_ontology()["topic_keywords"].keys())


def topics_for(text: str) -> list[tuple[str, int]]:
    """Return candidate topics for *text* ordered by keyword hit count."""
    lowered = (text or "").lower()
    keywords = load_ontology()["topic_keywords"]
    scored = []
    for topic, words in keywords.items():
        if topic == "other":
            continue
        hits = sum(1 for word in words if word in lowered)
        if hits:
            scored.append((topic, hits))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored


def classify_topic(text: str) -> str:
    """Return the single best topic for *text*, defaulting to 'other'."""
    candidates = topics_for(text)
    return candidates[0][0] if candidates else "other"


def routing_hint(topic: str) -> str:
    for entry in load_ontology().get("prompt_routing", []):
        if entry["topic"] == topic:
            return entry["hint"]
    return ""


def sensitivity_for(doc_type: str) -> str:
    for rule in load_ontology().get("sensitivity_rules", []):
        if doc_type in rule["if"].get("doc_type", []):
            return rule["sensitivity"]
    return "internal"


def ontology_prompt_block() -> str:
    """Compact, token-efficient ontology description injected into prompts."""
    ontology = load_ontology()
    lines = ["Metadata ontology (use to justify scope and filters):"]
    for topic in ontology["topic_keywords"]:
        if topic == "other":
            continue
        lines.append(f"- {topic}")
    lines.append("Modalities: text | table | image. Sensitivity: public | internal | confidential.")
    return "\n".join(lines)


def validate_element_metadata(element: dict) -> list[str]:
    """Return a list of ontology-violation messages for one element (empty = ok)."""
    ontology = load_ontology()
    problems = []
    modality_values = ontology["fields"]["modality"]["values"]
    if element.get("modality") not in modality_values:
        problems.append(f"modality '{element.get('modality')}' not in {modality_values}")
    for required in ("file_name", "page", "content"):
        if required not in element:
            problems.append(f"missing required field '{required}'")
    return problems
