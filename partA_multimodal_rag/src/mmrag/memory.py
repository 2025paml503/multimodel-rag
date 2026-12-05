"""Memory design (Task A2 / E4).

* ``ConversationMemory`` - short-term, per-session buffer of turns used to
  resolve follow-up questions ("what about that?").
* ``ResponseCache`` - long-term cache of (query, variant, top_k) -> answer so
  repeated queries are cheap (token optimisation) and identical across runs
  (consistency, NFR1).
"""
import hashlib
import json
import re
import time
from collections import defaultdict, deque
from pathlib import Path

from mmrag import config

FOLLOWUP_MARKERS = {
    "it", "its", "that", "this", "they", "them", "those", "these", "he", "she",
    "what about", "and", "also", "why", "how about", "explain more", "more detail",
}


class ConversationMemory:
    """Short-term conversational memory with a naive follow-up resolver."""

    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self._sessions: dict[str, deque] = defaultdict(lambda: deque(maxlen=max_turns))

    def add_turn(self, session_id: str, role: str, content: str, **extra) -> None:
        self._sessions[session_id or "anonymous"].append({
            "role": role, "content": content, "ts": time.time(), **extra,
        })

    def history(self, session_id: str) -> list[dict]:
        return list(self._sessions.get(session_id or "anonymous", []))

    def last_user_query(self, session_id: str) -> str:
        for turn in reversed(self.history(session_id)):
            if turn["role"] == "user":
                return turn["content"]
        return ""

    def is_followup(self, query: str) -> bool:
        text = (query or "").strip().lower()
        if not text:
            return False
        words = re.findall(r"[a-z']+", text)
        if len(words) <= 6 and any(w in FOLLOWUP_MARKERS for w in words):
            return True
        return any(text.startswith(m) for m in FOLLOWUP_MARKERS if " " in m)

    def resolve(self, query: str, session_id: str) -> str:
        """Expand a follow-up into a standalone query using recent history."""
        if not self.is_followup(query):
            return query
        previous = self.last_user_query(session_id)
        if not previous:
            return query
        return f"{previous} — {query}"

    def transcript(self, session_id: str) -> str:
        return "\n".join(f"{t['role'].capitalize()}: {t['content']}" for t in self.history(session_id))


class ResponseCache:
    """Persistent cache of answers keyed by (query, variant, top_k, mode)."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else config.RESULTS_DIR / "response_cache.json"
        self.hits = 0
        self.misses = 0
        self._data: dict = {}
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self._data = {}

    @staticmethod
    def _key(query: str, variant: str, top_k: int, mode: str) -> str:
        raw = f"{query.strip().lower()}|{variant}|{top_k}|{mode}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def get(self, query: str, variant: str, top_k: int, mode: str):
        hit = self._data.get(self._key(query, variant, top_k, mode))
        if hit is None:
            self.misses += 1
        else:
            self.hits += 1
        return hit

    def set(self, query: str, variant: str, top_k: int, mode: str, value: dict) -> None:
        self._data[self._key(query, variant, top_k, mode)] = value

    def flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")

    def stats(self) -> dict:
        return {"entries": len(self._data), "hits": self.hits, "misses": self.misses}
