"""Small, masked views of handoff messages for trace events.

A trace shows what moved between agents without copying personal data into a
file that lives for audit: no names, no dates of birth, no free text, and the
national ID masked to its last four characters.
"""

from typing import Any

from underwriting.domain.models import (
    ApplicantProfile,
    CaseResult,
    EnrichedCase,
    RawApplication,
    Recommendation,
    RiskAssessment,
)
from underwriting.observability.masking import mask_identifier


def summarise_application(application: RawApplication) -> dict[str, Any]:
    return {
        "application_id": application.application_id,
        "submitted_text_chars": len(application.submitted_text),
        "form_fields": sorted(application.form_fields),
    }


def summarise_profile(profile: ApplicantProfile) -> dict[str, Any]:
    return {
        "application_id": profile.application_id,
        "national_id": mask_identifier(profile.national_id),
        "coverage_type": profile.coverage_type.value,
        "sum_insured_usd": profile.sum_insured_usd,
        "property_postcode": profile.property_postcode,
        "declared_prior_claims": len(profile.declared_prior_claims),
    }


def summarise_enriched_case(case: EnrichedCase) -> dict[str, Any]:
    return {
        "credit_band": case.credit.credit_band,
        "defaults_last_5_years": case.credit.defaults_last_5_years,
        "claims_on_record": len(case.claims_history),
        "in_flood_zone": case.property_report.in_flood_zone if case.property_report else None,
        "risk_notes": list(case.risk_notes),
        "conflicts_with_declared": list(case.conflicts_with_declared),
    }


def summarise_assessment(assessment: RiskAssessment) -> dict[str, Any]:
    return {
        "risk_score": assessment.risk_score,
        "risk_factors": list(assessment.risk_factors),
        "rationale": assessment.rationale,
    }


def summarise_recommendation(recommendation: Recommendation) -> dict[str, Any]:
    return {"decision": recommendation.decision.value, "rationale": recommendation.rationale}


def summarise_case_result(result: CaseResult) -> dict[str, Any]:
    """The final outcome: decision plus either the recommendation or the escalation."""
    outcome: dict[str, Any] = {
        "application_id": result.application_id,
        "decision": result.decision.value,
    }
    if result.recommendation is not None:
        outcome["rationale"] = result.recommendation.rationale
    if result.escalation is not None:
        outcome["escalation"] = result.escalation.model_dump()
    return outcome
