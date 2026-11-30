"""Trace summaries carry what moved between agents, without personal data."""

from tests.samples import ASSESSMENT, CASE, NATIONAL_ID, PROFILE, RAW_APPLICATION
from underwriting.domain.models import CaseResult, Decision, Escalation, Recommendation
from underwriting.observability.summaries import (
    summarise_application,
    summarise_assessment,
    summarise_case_result,
    summarise_enriched_case,
    summarise_profile,
    summarise_recommendation,
)

RECOMMENDATION = Recommendation(
    application_id="APP-001", decision=Decision.APPROVE, rationale="Low risk."
)


def test_summarise_application_lists_form_field_names() -> None:
    assert summarise_application(RAW_APPLICATION)["form_fields"] == ["national_id"]


def test_summarise_application_omits_form_field_values() -> None:
    assert NATIONAL_ID not in str(summarise_application(RAW_APPLICATION))


def test_summarise_application_omits_submitted_text() -> None:
    assert "Priya" not in str(summarise_application(RAW_APPLICATION))


def test_summarise_profile_masks_national_id() -> None:
    assert summarise_profile(PROFILE)["national_id"] == "***-**-6789"


def test_summarise_profile_omits_name() -> None:
    assert "Priya" not in str(summarise_profile(PROFILE))


def test_summarise_profile_omits_date_of_birth() -> None:
    assert "1986" not in str(summarise_profile(PROFILE))


def test_summarise_profile_counts_declared_claims() -> None:
    assert summarise_profile(PROFILE)["declared_prior_claims"] == 1


def test_summarise_enriched_case_reports_credit_band() -> None:
    assert summarise_enriched_case(CASE)["credit_band"] == "A"


def test_summarise_enriched_case_reports_flood_zone() -> None:
    assert summarise_enriched_case(CASE)["in_flood_zone"] is False


def test_summarise_enriched_case_without_property_has_no_flood_zone() -> None:
    case = CASE.model_copy(update={"property_report": None})

    assert summarise_enriched_case(case)["in_flood_zone"] is None


def test_summarise_enriched_case_omits_personal_data() -> None:
    assert NATIONAL_ID not in str(summarise_enriched_case(CASE))


def test_summarise_assessment_reports_score() -> None:
    assert summarise_assessment(ASSESSMENT)["risk_score"] == 0.15


def test_summarise_recommendation_reports_decision_value() -> None:
    assert summarise_recommendation(RECOMMENDATION)["decision"] == "approve"


def test_summarise_case_result_with_recommendation_has_rationale() -> None:
    result = CaseResult(
        application_id="APP-001", decision=Decision.APPROVE, recommendation=RECOMMENDATION
    )

    assert summarise_case_result(result)["rationale"] == RECOMMENDATION.rationale


def test_summarise_case_result_with_escalation_reports_it() -> None:
    escalation = Escalation(step="risk_scoring", attempts=3, error="TransientError: timeout")
    result = CaseResult(
        application_id="APP-001", decision=Decision.REFER_TO_HUMAN, escalation=escalation
    )

    assert summarise_case_result(result)["escalation"]["attempts"] == 3
