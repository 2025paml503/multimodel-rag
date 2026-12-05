"""LLM client for answer generation (Task A5).

Thin wrapper over the Ollama chat API, plus a deterministic ``MockProvider``
so the evaluation and ablation harnesses are reproducible offline. Token counts
are computed locally with tiktoken (falling back to a regex counter).
"""
import json
import re
import time
import urllib.request

from mmrag import config

try:  # optional but present in this environment
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover - fallback path
    _ENC = None


def count_tokens(text: str) -> int:
    if not text:
        return 0
    if _ENC is not None:
        return len(_ENC.encode(text))
    return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))


class LLMResponse:
    def __init__(self, text: str, prompt_tokens: int, completion_tokens: int, latency_s: float, model: str):
        self.text = text
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.latency_s = latency_s
        self.model = model

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict:
        return {
            "text": self.text, "model": self.model,
            "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens, "latency_s": round(self.latency_s, 3),
        }


class OllamaProvider:
    """Calls a locally running Ollama server."""

    name = "ollama"

    def __init__(self, url: str | None = None):
        self.url = (url or config.OLLAMA_URL).rstrip("/")

    def generate(self, system: str, user: str, model: str | None = None,
                 temperature: float = 0.0, max_tokens: int = 512) -> LLMResponse:
        model = model or config.GENERATION_MODEL
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "think": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        request = urllib.request.Request(
            f"{self.url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        start = time.perf_counter()
        with urllib.request.urlopen(request, timeout=300) as response:
            result = json.loads(response.read().decode("utf-8"))
        latency = time.perf_counter() - start
        text = result.get("message", {}).get("content", "").strip()
        prompt_tokens = result.get("prompt_eval_count") or count_tokens(system + "\n" + user)
        completion_tokens = result.get("eval_count") or count_tokens(text)
        return LLMResponse(text, prompt_tokens, completion_tokens, latency, model)


class MockProvider:
    """Deterministic provider: echoes the first context sentence as the answer.

    It exists so that ``evaluate.py`` / ``ablation.py`` produce stable, cheap
    results during development and in CI without a GPU. It is clearly labelled
    ``model='mock'`` in every result so it can never be mistaken for a real run.
    """

    name = "mock"

    def generate(self, system: str, user: str, model: str | None = None,
                 temperature: float = 0.0, max_tokens: int = 512) -> LLMResponse:
        start = time.perf_counter()
        context = user.split("Context:", 1)[1] if "Context:" in user else user
        match = re.search(r"\[[^\]]*\]\s*(.+)", context)
        snippet = (match.group(1) if match else context).strip()
        snippet = snippet.split("\n")[0][:280]
        if '"answer"' in user and "used_citations" in user:
            text = json.dumps({"answer": f"{snippet} [1]", "used_citations": [1]})
        else:
            text = f"{snippet} [1]" if snippet else "NO_EVIDENCE"
        latency = time.perf_counter() - start
        return LLMResponse(text, count_tokens(system + user), count_tokens(text), latency, "mock")


def get_provider(name: str | None = None):
    name = (name or config.PROVIDER).lower()
    if name == "mock":
        return MockProvider()
    if name == "ollama":
        return OllamaProvider()
    raise ValueError(f"Unknown provider: {name} (use 'ollama' or 'mock')")
