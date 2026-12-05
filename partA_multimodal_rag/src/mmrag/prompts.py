"""Prompting layer (Task A5).

Implements five prompt strategies used in the ablation study on the *same*
model and the *same* evaluation questions:

* ``zero_shot``  - bare instruction + context
* ``fstring``    - hand-written f-string template with role and rules
* ``three_shot`` - three fixed worked examples then the question
* ``jinja2``     - programmatic Jinja2 template fed from the metadata ontology
* ``react``      - ReAct/CREATE-style structured reasoning scaffold

Every builder returns ``(system, user)`` messages. ``format_evidence`` produces
the numbered, citable context blocks shared by all variants.
"""
from jinja2 import Template

from mmrag import ontology

VARIANTS = ("zero_shot", "fstring", "three_shot", "jinja2", "react")


def format_evidence(results: list[dict]) -> tuple[str, list[dict]]:
    """Return (context_text, citations). Citations are 1-based ``[n]`` blocks."""
    blocks, citations = [], []
    for i, result in enumerate(results, start=1):
        source = f"{result['file_name']} p.{result['page']}"
        blocks.append(f"[{i}] source={source} modality={result['modality']}\n{result['content'].strip()}")
        citations.append({
            "id": i, "file_name": result["file_name"], "page": result["page"],
            "modality": result["modality"], "topic": result.get("topic", ""),
            "score": result.get("fused_score", result.get("score")), "chunk_id": result["chunk_id"],
        })
    return "\n\n".join(blocks), citations


CITATION_RULES = (
    "Rules:\n"
    "1. Answer ONLY from the numbered Context blocks.\n"
    "2. After every claim, cite the supporting block as [n].\n"
    "3. If the context does not contain the answer, reply exactly: "
    "'NO_EVIDENCE' and nothing else.\n"
    "4. Never invent document names, page numbers or figures.\n"
)

THREE_SHOT_EXAMPLES = [
    ("What is tokenisation?",
     "Tokenisation replaces a card's primary account number (PAN) with a surrogate value, "
     "lowering the value of stolen data [1]."),
    ("Why is 3-D Secure used?",
     "3-D Secure adds an authentication step for card-not-present transactions to reduce fraud [1]."),
    ("What does a merchant acquirer do?",
     "A merchant acquirer onboards merchants and authorises and settles card transactions on their behalf [1]."),
]

JINJA_TEMPLATE = Template(
    "Role: {{ role }}.\n"
    "{{ citation_rules }}\n"
    "{{ ontology_block }}\n"
    "{% if topic_hint %}Topic hint: {{ topic_hint }}\n{% endif %}"
    "{% if metadata_filter %}Metadata filter applied: {{ metadata_filter }}\n{% endif %}"
    "Context:\n{{ context }}\n\n"
    "Question: {{ query }}\n"
    "Respond as JSON with keys 'answer' (string, with [n] citations) and 'used_citations' (list of ints)."
)


def _zero_shot(query, context, topic_hint):
    system = "You answer questions about payments and card fraud."
    return system, f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"


def _fstring(query, context, topic_hint):
    system = "You are a payments analyst assistant."
    return system, (
        f"You are a senior payments analyst.\n{CITATION_RULES}\n"
        f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer with citations:"
    )


def _three_shot(query, context, topic_hint):
    system = "You are a payments analyst assistant that always cites sources."
    shots = "\n".join(f"Q: {q}\nA: {a}" for q, a in THREE_SHOT_EXAMPLES)
    return system, (
        f"Examples:\n{shots}\n\n{CITATION_RULES}\nContext:\n{context}\n\nQuestion: {query}\nAnswer:"
    )


def _jinja2(query, context, topic_hint, metadata_filter=None):
    system = "You are a payments analyst assistant. You return strict JSON."
    rendered = JINJA_TEMPLATE.render(
        role="payments analyst",
        citation_rules=CITATION_RULES,
        ontology_block=ontology.ontology_prompt_block(),
        topic_hint=topic_hint,
        metadata_filter=metadata_filter,
        context=context,
        query=query,
    )
    return system, rendered


def _react(query, context, topic_hint):
    system = ("You solve questions in a ReAct/CREATE loop. "
              "Reason step by step, then give a final grounded answer.")
    return system, (
        f"{CITATION_RULES}\nContext:\n{context}\n\nQuestion: {query}\n\n"
        "Thought: restate what you must find and which block likely holds it.\n"
        "Action: select the smallest set of blocks that answer the question.\n"
        "Observation: quote the key sentence(s) verbatim with their [n] ids.\n"
        "Final answer: the answer, citing [n] for every claim:"
    )


_BUILDERS = {
    "zero_shot": _zero_shot,
    "fstring": _fstring,
    "three_shot": _three_shot,
    "react": _react,
}


def build_messages(variant: str, query: str, context: str, topic_hint: str = "",
                   metadata_filter: str | None = None) -> tuple[str, str]:
    """Return ``(system, user)`` messages for the requested prompt variant."""
    if variant == "jinja2":
        return _jinja2(query, context, topic_hint, metadata_filter)
    if variant not in _BUILDERS:
        raise ValueError(f"Unknown variant '{variant}'. Choose from {VARIANTS}.")
    return _BUILDERS[variant](query, context, topic_hint)
