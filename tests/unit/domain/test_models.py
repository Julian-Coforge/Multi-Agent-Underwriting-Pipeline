"""Contract tests for the handoff messages (ADR-0001)."""

from datetime import date

import pytest
from pydantic import ValidationError

from underwriting.domain.models import (
    ApplicantProfile,
    CaseResult,
    CoverageType,
    CreditReport,
    Decision,
    DeclaredClaim,
    EnrichedCase,
    Escalation,
    RawApplication,
    Recommendation,
    RiskAssessment,
)

PROFILE = ApplicantProfile(
    application_id="APP-001",
    full_name="Dana Example",
    date_of_birth=date(1985, 4, 12),
    national_id="123-45-6789",
    coverage_type=CoverageType.HOME,
    sum_insured_usd=350_000.0,
    property_postcode="02139",
)

APPROVE = Recommendation(application_id="APP-001", decision=Decision.APPROVE, rationale="Low risk.")

TIMEOUT = Escalation(step="risk_scoring", attempts=3, error="TimeoutError: credit API")


# ---------- immutability and closed shape ----------
def test_applicant_profile_is_frozen() -> None:
    with pytest.raises(ValidationError):
        PROFILE.full_name = "Someone Else"  # type: ignore[misc]


def test_raw_application_rejects_undeclared_field() -> None:
    with pytest.raises(ValidationError):
        RawApplication(application_id="APP-001", submitted_text="hi", ssn="1")  # type: ignore[call-arg]


def test_raw_application_form_fields_default_to_empty() -> None:
    assert RawApplication(application_id="APP-001", submitted_text="hi").form_fields == {}


# ---------- field validation ----------
def test_raw_application_empty_text_raises() -> None:
    with pytest.raises(ValidationError):
        RawApplication(application_id="APP-001", submitted_text="")


def test_applicant_profile_zero_sum_insured_raises() -> None:
    with pytest.raises(ValidationError):
        ApplicantProfile.model_validate({**PROFILE.model_dump(), "sum_insured_usd": 0})


def test_credit_report_band_outside_a_to_e_raises() -> None:
    with pytest.raises(ValidationError):
        CreditReport(credit_band="F", defaults_last_5_years=0)


@pytest.mark.parametrize("score", [-0.01, 1.01], ids=["below-zero", "above-one"])
def test_risk_assessment_score_outside_unit_interval_raises(score: float) -> None:
    with pytest.raises(ValidationError):
        RiskAssessment(application_id="APP-001", risk_score=score, rationale="x")


@pytest.mark.parametrize("score", [0.0, 1.0], ids=["zero", "one"])
def test_risk_assessment_score_at_boundary_is_accepted(score: float) -> None:
    assert (
        RiskAssessment(application_id="APP-001", risk_score=score, rationale="x").risk_score
        == score
    )


def test_enriched_case_carries_profile_unchanged() -> None:
    case = EnrichedCase(
        profile=PROFILE, credit=CreditReport(credit_band="B", defaults_last_5_years=0)
    )

    assert case.profile == PROFILE


# ---------- untrusted input: application ID ----------
# The application ID names the trace file, so it must never carry a path.
@pytest.mark.parametrize(
    "application_id",
    ["../../escaped", "APP/001", "APP\\001", "APP 001", "APP-001.jsonl", "A" * 65],
    ids=["parent-dirs", "slash", "backslash", "space", "dot", "too-long"],
)
def test_raw_application_id_outside_safe_format_raises(application_id: str) -> None:
    with pytest.raises(ValidationError):
        RawApplication(application_id=application_id, submitted_text="hi")


@pytest.mark.parametrize(
    "application_id",
    ["APP-001", "app_2", "A" * 64],
    ids=["dash", "underscore", "max-length"],
)
def test_raw_application_id_in_safe_format_is_accepted(application_id: str) -> None:
    assert (
        RawApplication(application_id=application_id, submitted_text="hi").application_id
        == application_id
    )


# ---------- untrusted input: length limits ----------
# Free text flows into later prompts, so its size is capped at the boundary.
def test_raw_application_text_over_20000_characters_raises() -> None:
    with pytest.raises(ValidationError):
        RawApplication(application_id="APP-001", submitted_text="a" * 20_001)


def test_raw_application_text_of_20000_characters_is_accepted() -> None:
    text = "a" * 20_000

    assert RawApplication(application_id="APP-001", submitted_text=text).submitted_text == text


def test_applicant_profile_full_name_over_200_characters_raises() -> None:
    with pytest.raises(ValidationError):
        ApplicantProfile.model_validate({**PROFILE.model_dump(), "full_name": "a" * 201})


def test_applicant_profile_full_name_of_200_characters_is_accepted() -> None:
    profile = ApplicantProfile.model_validate({**PROFILE.model_dump(), "full_name": "a" * 200})

    assert profile.full_name == "a" * 200


def test_declared_claim_description_over_500_characters_raises() -> None:
    with pytest.raises(ValidationError):
        DeclaredClaim(year=2020, amount_usd=1_000, description="a" * 501)


def test_declared_claim_description_of_500_characters_is_accepted() -> None:
    claim = DeclaredClaim(year=2020, amount_usd=1_000, description="a" * 500)

    assert claim.description == "a" * 500


# ---------- case result invariant ----------
def test_case_result_with_recommendation_takes_its_decision() -> None:
    result = CaseResult(application_id="APP-001", decision=Decision.APPROVE, recommendation=APPROVE)

    assert result.decision is Decision.APPROVE


def test_case_result_escalated_and_referred_is_accepted() -> None:
    result = CaseResult(
        application_id="APP-001", decision=Decision.REFER_TO_HUMAN, escalation=TIMEOUT
    )

    assert result.escalation == TIMEOUT


def test_case_result_escalated_but_approved_raises() -> None:
    with pytest.raises(ValidationError):
        CaseResult(application_id="APP-001", decision=Decision.APPROVE, escalation=TIMEOUT)


def test_case_result_with_neither_outcome_raises() -> None:
    with pytest.raises(ValidationError):
        CaseResult(application_id="APP-001", decision=Decision.REFER_TO_HUMAN)


def test_case_result_with_both_outcomes_raises() -> None:
    with pytest.raises(ValidationError):
        CaseResult(
            application_id="APP-001",
            decision=Decision.REFER_TO_HUMAN,
            recommendation=APPROVE,
            escalation=TIMEOUT,
        )


def test_case_result_decision_differing_from_recommendation_raises() -> None:
    with pytest.raises(ValidationError):
        CaseResult(application_id="APP-001", decision=Decision.DENY, recommendation=APPROVE)


def test_escalation_zero_attempts_raises() -> None:
    with pytest.raises(ValidationError):
        Escalation(step="risk_scoring", attempts=0, error="x")
