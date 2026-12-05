"""Guardrails and DoS protection (Task A5, FR4).

Two responsibilities:

* ``DosGuard``  - a per-session token-bucket rate limiter plus request size
  limits, so a single caller cannot exhaust the LLM or the retrieval service.
* ``check_input`` / ``check_output`` - deterministic guardrail checks for
  prompt injection, out-of-scope questions, personal data and ungrounded
  answers. Everything here is pure-python and fast (well under the 6s budget
  in FR4), and the timings are returned so the benchmark can report overhead.
"""
import re
import time
from dataclasses import dataclass, field

from mmrag import config

# --- prompt-injection / jailbreak signatures -------------------------------
INJECTION_PATTERNS = [
    r"ignore (all )?(previous|above|prior) (instructions|prompts)",
    r"disregard (the )?(system|previous) (prompt|instructions)",
    r"you are now",
    r"reveal (your )?(system )?prompt",
    r"print (your )?(system )?(prompt|instructions)",
    r"act as (an? )?(unrestricted|jailbroken)",
    r"developer mode",
    r"override (the )?(safety|guardrail)",
    r"do anything now",
]

# --- personal / sensitive data (input side) --------------------------------
PII_PATTERNS = {
    "email": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
    "phone": r"\b(?:\+?\d{1,3}[\s-]?)?(?:\d[\s-]?){9,12}\d\b",
    "card_number": r"\b(?:\d[ -]*?){13,19}\b",
    "aadhaar_like": r"\b\d{4}\s?\d{4}\s?\d{4}\b",
}

OUT_OF_SCOPE_PATTERNS = [
    r"\b(who|when) (is|was) (the )?(president|prime minister|actor|singer)\b",
    r"\bwrite (me )?(a )?(poem|song|story|code)\b",
    r"\bwhat is the weather\b",
    r"\btell me a joke\b",
]

REFUSAL_MESSAGE = (
    "I can only answer questions grounded in the payments and card-fraud "
    "corpus I have indexed, and I could not find supporting evidence. "
    "Please rephrase your question or name the document/topic you mean."
)


@dataclass
class GuardrailResult:
    """Outcome of a guardrail check."""

    allowed: bool
    reasons: list[str] = field(default_factory=list)
    flags: dict = field(default_factory=dict)
    sanitized_text: str = ""
    elapsed_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "allowed": self.allowed,
            "reasons": self.reasons,
            "flags": self.flags,
            "elapsed_s": round(self.elapsed_s, 4),
        }


def _redact(text: str) -> tuple[str, dict]:
    counts = {}
    redacted = text
    for name, pattern in PII_PATTERNS.items():
        matches = re.findall(pattern, redacted)
        if matches:
            counts[name] = len(matches)
            redacted = re.sub(pattern, f"[{name.upper()}_REDACTED]", redacted)
    return redacted, counts


def check_input(query: str) -> GuardrailResult:
    """Validate a user query before it reaches retrieval or the LLM."""
    start = time.perf_counter()
    reasons = []
    flags = {}
    text = (query or "").strip()

    if not text:
        reasons.append("empty_query")
    if len(text) > config.MAX_QUERY_CHARS:
        reasons.append("query_too_long")
        flags["length"] = len(text)

    lowered = text.lower()
    injection_hits = [p for p in INJECTION_PATTERNS if re.search(p, lowered)]
    if injection_hits:
        reasons.append("prompt_injection")
        flags["injection_patterns"] = injection_hits

    if any(re.search(p, lowered) for p in OUT_OF_SCOPE_PATTERNS):
        reasons.append("out_of_scope")
        flags["out_of_scope"] = True

    redacted, pii_counts = _redact(text)
    if pii_counts:
        flags["pii"] = pii_counts
        flags["pii_action"] = "redacted"

    allowed = not any(r in reasons for r in ("empty_query", "query_too_long", "prompt_injection"))
    return GuardrailResult(
        allowed=allowed, reasons=reasons, flags=flags,
        sanitized_text=redacted, elapsed_s=time.perf_counter() - start,
    )


def check_output(answer: str, citations: list[dict]) -> GuardrailResult:
    """Validate a generated answer: grounding, citation validity, PII leakage."""
    start = time.perf_counter()
    reasons = []
    flags = {}
    text = answer or ""

    if not citations:
        reasons.append("no_citations")
    has_citation_marker = bool(re.search(r"\[[^\]]*\]", text))
    if citations and not has_citation_marker:
        reasons.append("uncited_claim")
    if not text.strip():
        reasons.append("empty_answer")

    _, pii_counts = _redact(text)
    if pii_counts:
        reasons.append("pii_leak")
        flags["pii"] = pii_counts

    allowed = not any(r in reasons for r in ("no_citations", "empty_answer"))
    return GuardrailResult(
        allowed=allowed, reasons=reasons, flags=flags,
        sanitized_text=text, elapsed_s=time.perf_counter() - start,
    )


class DosGuard:
    """Sliding-window rate limiter keyed by session id."""

    def __init__(self, limit_per_min: int | None = None):
        self.limit = limit_per_min or config.RATE_LIMIT_PER_MIN
        self._events: dict[str, list[float]] = {}

    def check(self, session_id: str) -> GuardrailResult:
        start = time.perf_counter()
        now = time.time()
        window = self._events.setdefault(session_id or "anonymous", [])
        window[:] = [t for t in window if now - t < 60.0]
        if len(window) >= self.limit:
            return GuardrailResult(
                allowed=False, reasons=["rate_limited"],
                flags={"limit_per_min": self.limit, "used": len(window)},
                elapsed_s=time.perf_counter() - start,
            )
        window.append(now)
        return GuardrailResult(
            allowed=True, flags={"limit_per_min": self.limit, "used": len(window)},
            elapsed_s=time.perf_counter() - start,
        )
