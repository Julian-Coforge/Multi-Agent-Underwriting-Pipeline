"""Typed handoff messages between the four agents.

ADR-0001 chooses explicit message passing: each agent receives one frozen message
and returns the next. Freezing (``frozen=True``) means no agent can mutate what it
was handed, and ``extra="forbid"`` means a message cannot silently carry fields its
type does not declare. Together they prevent two memory failures between agents:
stale data and context bleed.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Message(BaseModel):
    """Base for every handoff: immutable and closed to undeclared fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class CoverageType(StrEnum):
    HOME = "home"
    AUTO = "auto"
    LIFE = "life"


# ---------- limits on untrusted input ----------
# The application ID names the trace file (``<trace_dir>/<id>.jsonl``), so it may hold
# only characters that cannot form a path.
APPLICATION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
# Free text is copied into later prompts. Caps keep a hostile or broken input from
# filling the context window; each is far above any real application.
MAX_SUBMITTED_TEXT_CHARS = 20_000
MAX_FULL_NAME_CHARS = 200
MAX_CLAIM_DESCRIPTION_CHARS = 500


class Decision(StrEnum):
    APPROVE = "approve"
    DENY = "deny"
    REFER_TO_HUMAN = "refer_to_human"


# ---------- intake ----------
class RawApplication(_Message):
    """What the applicant submitted, before any interpretation."""

    application_id: str = Field(pattern=APPLICATION_ID_PATTERN)
    submitted_text: str = Field(min_length=1, max_length=MAX_SUBMITTED_TEXT_CHARS)
    form_fields: dict[str, str] = Field(default_factory=dict)


class DeclaredClaim(_Message):
    year: int = Field(ge=1900, le=2100)
    amount_usd: float = Field(ge=0)
    description: str = Field(min_length=1, max_length=MAX_CLAIM_DESCRIPTION_CHARS)


class ApplicantProfile(_Message):
    """Intake output: normalised, validated applicant data."""

    application_id: str = Field(min_length=1)
    full_name: str = Field(min_length=1, max_length=MAX_FULL_NAME_CHARS)
    date_of_birth: date
    national_id: str = Field(min_length=4)
    coverage_type: CoverageType
    sum_insured_usd: float = Field(gt=0)
    property_postcode: str | None = None
    declared_prior_claims: tuple[DeclaredClaim, ...] = ()


# ---------- enrichment ----------
class CreditReport(_Message):
    credit_band: str = Field(pattern=r"^[A-E]$")
    defaults_last_5_years: int = Field(ge=0)


class ClaimRecord(_Message):
    year: int = Field(ge=1900, le=2100)
    amount_usd: float = Field(ge=0)
    cause: str = Field(min_length=1)


class PropertyReport(_Message):
    in_flood_zone: bool
    year_built: int = Field(ge=1600, le=2100)
    construction: str = Field(min_length=1)


class EnrichedCase(_Message):
    """Enrichment output: the profile plus external facts and what the model made of them."""

    profile: ApplicantProfile
    credit: CreditReport
    claims_history: tuple[ClaimRecord, ...] = ()
    property_report: PropertyReport | None = None
    risk_notes: tuple[str, ...] = ()
    conflicts_with_declared: tuple[str, ...] = ()


# ---------- risk scoring ----------
class RiskAssessment(_Message):
    application_id: str = Field(min_length=1)
    risk_score: float = Field(ge=0.0, le=1.0)
    risk_factors: tuple[str, ...] = ()
    rationale: str = Field(min_length=1)


# ---------- recommendation ----------
class Recommendation(_Message):
    application_id: str = Field(min_length=1)
    decision: Decision
    rationale: str = Field(min_length=1)


# ---------- outcome ----------
class Escalation(_Message):
    """A step that could not complete. Its presence means no score was produced."""

    step: str = Field(min_length=1)
    attempts: int = Field(ge=1)
    error: str = Field(min_length=1)


class CaseResult(_Message):
    """Final outcome of one case: either a recommendation or an escalation, never both.

    This invariant is what makes "no silent wrong answer" (failure handling)
    structural: an escalated case cannot carry a decision other than refer.
    """

    application_id: str = Field(min_length=1)
    decision: Decision
    recommendation: Recommendation | None = None
    escalation: Escalation | None = None

    @model_validator(mode="after")
    def _exactly_one_outcome(self) -> Self:
        if (self.recommendation is None) == (self.escalation is None):
            raise ValueError("CaseResult needs exactly one of recommendation or escalation")
        if self.escalation is not None and self.decision is not Decision.REFER_TO_HUMAN:
            raise ValueError("an escalated case must be referred to a human")
        if self.recommendation is not None and self.decision is not self.recommendation.decision:
            raise ValueError("decision must match the recommendation's decision")
        return self
