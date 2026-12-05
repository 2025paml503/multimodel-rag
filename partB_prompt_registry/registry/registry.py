"""File-based, versioned prompt registry (Task B2).

Prompts are YAML files under ``registry/prompts/``. A file either describes a
single (id, version) entry, or a ``versions:`` list of entries that share an id.
The registry is accessed through a small Python API:

    registry = PromptRegistry()
    registry.list()                                  # [(id, version), ...]
    entry = registry.get("dispute_classifier", version="1.1.0", model="qwen3-14b")
    system, user = registry.render("dispute_classifier", version="1.1.0", ...)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from jinja2 import Template

DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
REQUIRED_FIELDS = (
    "id", "version", "owner", "description", "task_type",
    "input_schema", "output_schema", "template", "default_params", "changelog", "created_at",
)


def _semver_key(version: str) -> tuple:
    parts = []
    for piece in str(version).split("."):
        parts.append(int(piece) if piece.isdigit() else 0)
    return tuple(parts + [0, 0])[:3]


@dataclass
class PromptEntry:
    """A single versioned prompt and its metadata."""

    id: str
    version: str
    owner: str
    description: str
    task_type: str
    input_schema: str
    output_schema: str
    template: str
    default_params: dict = field(default_factory=dict)
    model_variants: dict = field(default_factory=dict)
    changelog: list = field(default_factory=list)
    created_at: str = ""
    tags: list = field(default_factory=list)

    def params_for(self, model: str | None = None) -> dict:
        """Default params merged with the model-specific variant overrides."""
        params = dict(self.default_params)
        if model and model in self.model_variants:
            params.update(self.model_variants[model])
        return params

    def render(self, **variables: Any) -> str:
        """Render the Jinja2 template with typed variables."""
        return Template(self.template).render(**variables)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "version": self.version, "owner": self.owner,
            "description": self.description, "task_type": self.task_type,
            "input_schema": self.input_schema, "output_schema": self.output_schema,
            "default_params": self.default_params, "model_variants": self.model_variants,
            "changelog": self.changelog, "created_at": self.created_at, "tags": self.tags,
        }


class PromptRegistry:
    """Loads, versions and renders prompts from a directory of YAML files."""

    def __init__(self, prompts_dir: str | Path = DEFAULT_PROMPTS_DIR):
        self.prompts_dir = Path(prompts_dir)
        self._entries: dict[tuple[str, str], PromptEntry] = {}
        self._load()

    def _load(self) -> None:
        for path in sorted(self.prompts_dir.glob("*.yaml")):
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            records = data["versions"] if isinstance(data, dict) and "versions" in data else [data]
            for record in records:
                self._add(record, path)

    def _add(self, record: dict, path: Path) -> None:
        missing = [name for name in REQUIRED_FIELDS if name not in record]
        if missing:
            raise ValueError(f"{path.name}: missing required fields {missing}")
        entry = PromptEntry(
            id=record["id"], version=str(record["version"]), owner=record["owner"],
            description=record["description"], task_type=record["task_type"],
            input_schema=record["input_schema"], output_schema=record["output_schema"],
            template=record["template"], default_params=record.get("default_params", {}),
            model_variants=record.get("model_variants", {}), changelog=record.get("changelog", []),
            created_at=str(record.get("created_at", "")), tags=record.get("tags", []),
        )
        self._entries[(entry.id, entry.version)] = entry

    def list(self) -> list[tuple[str, str]]:
        return sorted(self._entries.keys())

    def ids(self) -> list[str]:
        return sorted({prompt_id for prompt_id, _ in self._entries})

    def versions(self, prompt_id: str) -> list[str]:
        return sorted((v for pid, v in self._entries if pid == prompt_id), key=_semver_key)

    def latest_version(self, prompt_id: str) -> str:
        versions = self.versions(prompt_id)
        if not versions:
            raise KeyError(f"Unknown prompt id: {prompt_id}")
        return versions[-1]

    def get(self, prompt_id: str, version: str | None = None, model: str | None = None) -> PromptEntry:
        """Return the entry for ``id`` at ``version`` (latest if None)."""
        if version is None:
            version = self.latest_version(prompt_id)
        key = (prompt_id, str(version))
        if key not in self._entries:
            raise KeyError(f"Unknown prompt/version: {prompt_id}@{version}")
        return self._entries[key]

    def render(self, prompt_id: str, version: str | None = None, model: str | None = None, **variables: Any) -> str:
        return self.get(prompt_id, version, model).render(**variables)

    def params(self, prompt_id: str, version: str | None = None, model: str | None = None) -> dict:
        return self.get(prompt_id, version, model).params_for(model)

    def inventory(self) -> list[dict]:
        """Report-friendly inventory of every (id, version)."""
        rows = []
        for prompt_id, version in self.list():
            entry = self._entries[(prompt_id, version)]
            rows.append({
                "id": prompt_id, "version": version, "role": entry.task_type, "owner": entry.owner,
                "input_schema": entry.input_schema, "output_schema": entry.output_schema,
            })
        return rows

    def to_json(self) -> str:
        return json.dumps([self._entries[key].to_dict() for key in self.list()], indent=2)

