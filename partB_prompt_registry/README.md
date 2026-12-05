# Part B — Versioned Prompt Registry with Schema-Validated Evaluation

A production-shaped **prompt registry** for a card **dispute / chargeback
triage** use case, with Pydantic v2 I/O contracts, a golden set, a one-command
reproducible evaluation harness and cross-model analysis.

## Repository layout (matches the deliverables checklist)

```
partB_prompt_registry/
├── README.md
├── requirements.txt
├── registry/
│   ├── registry.py            # load / get / list / render API
│   └── prompts/*.yaml         # 4 prompts (5 entries), versioned
├── schemas/
│   └── dispute.py             # Pydantic v2 input/output models
├── data/
│   ├── golden_set.jsonl       # 21 checked cases (5 adversarial/edge)
│   └── DATA_STATEMENT.md
├── eval/
│   ├── evaluate.py            # one-command harness
│   ├── metrics.py             # task-appropriate metrics
│   └── results/               # per-case logs + summary CSV per model
├── models/config.yaml         # endpoints, quantisation, params per model
├── token_count.py             # proves >=4,000 tokens / >=500 per prompt
└── report.md                  # Part B report (<= 8 pages)
```

## Setup

```bash
pip install -r requirements.txt
# Optional, for real model runs (Ollama):
ollama pull qwen3:14b
ollama pull deepseek-r1:14b
ollama pull gpt-oss:20b
```

## Run — ONE command to reproduce the evaluation

```bash
# offline, deterministic (no GPU) — reproduces every table in the report
python eval/evaluate.py --provider mock

# a real model
python eval/evaluate.py --model qwen3-14b --provider ollama
python eval/evaluate.py --model deepseek-r1-distill-qwen-14b --provider ollama
python eval/evaluate.py --model gpt-oss-20b --provider ollama

# pin a prompt version (v1 vs v2 comparison)
python eval/evaluate.py --model qwen3-14b --prompt-id dispute_classifier --prompt-version 1.0.0
```

Outputs land in `eval/results/`: per-case JSON + CSV (`cases_*`), a per-model
summary (`summary__*.json`) and a rolling `summary.csv` across models.

Prove the token budget:

```bash
python token_count.py --model qwen3-14b
```

## Registry API

```python
from registry import PromptRegistry

registry = PromptRegistry()
registry.list()                                            # [(id, version), ...]
entry = registry.get("dispute_classifier", version="1.1.0", model="qwen3-14b")
entry.params_for("qwen3-14b")                              # merged default + variant params
system, user = ...
registry.render("dispute_classifier", version="1.1.0",
                summary="...", amount=1200.0, channel="ecommerce", network="visa",
                system_policy="...", output_json_schema="...")
```

## Prompt inventory

| Prompt ID | Role | Version(s) | Tokens (tiktoken cl100k) | Input schema | Output schema |
|-----------|------|-----------|--------------------------|--------------|---------------|
| dispute_extractor | extraction | 1.0.0 | 995 | `schemas.dispute.ExtractorInput` | `schemas.dispute.ExtractorOutput` |
| dispute_classifier | classification | 1.0.0, 1.1.0 | 729 / 756 | `schemas.dispute.ClassifierInput` | `schemas.dispute.ClassifierOutput` |
| dispute_validator | validation | 1.0.0 | 842 | `schemas.dispute.ValidatorInput` | `schemas.dispute.ValidatorOutput` |
| dispute_summariser | generation | 1.0.0 | 797 | `schemas.dispute.SummariserInput` | `schemas.dispute.SummariserOutput` |
| **Total** | | | **4119** | | |

## Business-rule validators (Pydantic v2)

- `ClassifierOutput.p1_requires_escalation`: **if severity == P1 then
  escalation_team is mandatory.**
- `ValidatorOutput.valid_business_rules`: `is_valid` must be `False` when
  `rule_violations` is non-empty, and a valid dispute cannot be rejected.
- `ExtractorOutput.uppercase_ref`: normalises the transaction reference.

Constraints used: `Enum`/`Literal`, nested models (`PartyInfo`), `Field`
patterns/ranges/lengths, `model_validator(mode="after")`, `field_validator`.

## Models

| Model | Family | Provider | Quantisation | Notes |
|-------|--------|----------|--------------|-------|
| qwen3-14b | Qwen | Ollama | q4_K_M | `enable_thinking: false` |
| deepseek-r1-distill-qwen-14b | DeepSeek | Ollama | q4_K_M | reasoning tags stripped |
| gpt-oss-20b | gpt-oss | Ollama | mxfp4 | native JSON-schema output |

All three are open-weight and one per required family. Recorded per-model
results, the v1-vs-v2 comparison and the migration plan are in `report.md`.
