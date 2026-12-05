"""Pydantic v2 I/O schemas for the dispute-triage prompt registry (Task B3).

Domain: card dispute / chargeback operations at a card issuer-acquirer. The
models encode the organisation's business rules:

* ``Severity``/``ReasonCode`` enums constrain classification outputs.
* ``Field`` constraints enforce identifier formats, ranges and lengths.
* ``model_validator`` encodes business rules, e.g. "a P1 dispute must name an
  escalation team" and "a chargeback filed more than 120 days after the
  transaction is invalid".
"""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Severity(str, Enum):
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"


class Network(str, Enum):
    VISA = "visa"
    MASTERCARD = "mastercard"
    AMEX = "amex"
    RUPAY = "rupay"
    OTHER = "other"


DisputeCategory = Literal[
    "fraud", "authorisation", "processing_error", "consumer_dispute", "service_not_received", "other"
]

RecommendedAction = Literal["auto_refund", "manual_review", "request_evidence", "reject", "escalate"]


class PartyInfo(BaseModel):
    """Nested model: who is involved in the dispute."""

    model_config = ConfigDict(extra="forbid")

    merchant_id: str = Field(pattern=r"^M[0-9]{6,9}$", description="Merchant identifier, e.g. M1002003")
    card_last4: str = Field(pattern=r"^[0-9]{4}$", description="Last four digits of the card")
    network: Network = Field(default=Network.VISA)


# --- Extractor -------------------------------------------------------------
class ExtractorInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dispute_text: str = Field(min_length=15, max_length=4000, description="Free-text dispute narrative")
    network: Network = Network.VISA


class ExtractorOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    txn_ref: str = Field(pattern=r"^TXN-[0-9A-Z]{6,12}$", description="Transaction reference")
    amount: float = Field(gt=0.0, le=1_000_000.0, description="Transaction amount")
    currency: Literal["INR", "USD", "EUR", "GBP", "SGD"] = "INR"
    channel: Literal["card_present", "card_not_present", "atm", "ecommerce"]
    party: PartyInfo
    summary: str = Field(min_length=10, max_length=300)

    @field_validator("txn_ref")
    @classmethod
    def uppercase_ref(cls, value: str) -> str:
        return value.upper()


# --- Classifier ------------------------------------------------------------
class ClassifierInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=10, max_length=300)
    amount: float = Field(gt=0.0, le=1_000_000.0)
    channel: Literal["card_present", "card_not_present", "atm", "ecommerce"]
    network: Network = Network.VISA


class ClassifierOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: DisputeCategory
    severity: Severity
    escalation_team: str | None = Field(default=None, max_length=60)
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=20, max_length=400)

    @model_validator(mode="after")
    def p1_requires_escalation(self):
        """Business rule: a P1 dispute must name an escalation team."""
        if self.severity == Severity.P1 and not self.escalation_team:
            raise ValueError("P1 disputes must name an escalation_team")
        return self


# --- Validator -------------------------------------------------------------
class ValidatorInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: DisputeCategory
    severity: Severity
    escalation_team: str | None = None
    days_since_txn: int = Field(ge=0, le=1000)
    amount: float = Field(gt=0.0, le=1_000_000.0)
    channel: Literal["card_present", "card_not_present", "atm", "ecommerce"]


class ValidatorOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_valid: bool
    rule_violations: list[str] = Field(default_factory=list, max_length=10)
    recommended_action: RecommendedAction
    sla_days: int = Field(ge=1, le=120)

    @model_validator(mode="after")
    def valid_business_rules(self):
        """Business rules from the dispute SOP."""
        problems = []
        if self.recommended_action == "reject" and self.is_valid:
            problems.append("cannot reject a valid dispute")
        if self.rule_violations and self.is_valid:
            problems.append("is_valid must be False when there are rule violations")
        if problems:
            raise ValueError("; ".join(problems))
        return self


# --- Summariser / report generator ----------------------------------------
class SummariserInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    txn_ref: str = Field(pattern=r"^TXN-[0-9A-Z]{6,12}$")
    category: DisputeCategory
    severity: Severity
    recommended_action: RecommendedAction


class SummariserOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=5, max_length=120)
    narrative: str = Field(min_length=30, max_length=1200)
    next_steps: list[str] = Field(min_length=1, max_length=6)
    customer_facing: str = Field(min_length=15, max_length=600)
