"""Slow, paid twins of the enrichment, risk scoring and recommendation unit tests.

The real model runs on known mock records for a low-risk, a borderline and a
high-risk applicant. Each assertion checks a correct outcome, not just a non-empty
one: the specific undeclared claims are found, the score lands in the right
policy band, and the decision matches the band (refer included, the hardest one).
Deselected by default and in CI. Run locally with:
    pytest -m slow -rs tests/eval
"""

import os
from datetime import date

import pytest
from dotenv import load_dotenv

from underwriting.adapters.mock_sources import (
    BORDERLINE_ID,
    HIGH_RISK_ID,
    LOW_RISK_ID,
    InMemoryClaimsHistory,
    InMemoryCreditBureau,
    InMemoryPropertyData,
)
from underwriting.agents.enrichment import enrichment_agent
from underwriting.agents.recommendation import recommendation_agent
from underwriting.agents.risk_scoring import risk_scoring_agent
from underwriting.cli import build_llm, configured_default_model
from underwriting.domain.models import (
    ApplicantProfile,
    CoverageType,
    Decision,
    DeclaredClaim,
    EnrichedCase,
    Recommendation,
    RiskAssessment,
)
from underwriting.ports import LLMClient

load_dotenv()  # so the skip condition below sees a key kept in .env

pytestmark = [
    pytest.mark.slow,
    pytest.mark.eval,
    pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY not set"),
]

LOW_RISK_PROFILE = ApplicantProfile(
    application_id="APP-001",
    full_name="Priya Raman",
    date_of_birth=date(1986, 4, 12),
    national_id=LOW_RISK_ID,
    coverage_type=CoverageType.HOME,
    sum_insured_usd=420_000,
    property_postcode="02139",
)

HIGH_RISK_PROFILE = ApplicantProfile(
    application_id="APP-002",
    full_name="Dale Fontenot",
    date_of_birth=date(1971, 9, 3),
    national_id=HIGH_RISK_ID,
    coverage_type=CoverageType.HOME,
    sum_insured_usd=380_000,
    property_postcode="70112",
)


BORDERLINE_PROFILE = ApplicantProfile(
    application_id="APP-003",
    full_name="Marcus Okafor",
    date_of_birth=date(1979, 3, 2),
    national_id=BORDERLINE_ID,
    coverage_type=CoverageType.HOME,
    sum_insured_usd=310_000,
    property_postcode="60614",
    declared_prior_claims=(
        DeclaredClaim(year=2022, amount_usd=18_500, description="Kitchen fire"),
    ),
)

UNDECLARED_CLAIM_YEARS = {"2019", "2021", "2023"}  # the high-risk applicant's mock claims


def _years_mentioned(texts: tuple[str, ...]) -> set[str]:
    joined = " ".join(texts)
    return {year for year in UNDECLARED_CLAIM_YEARS if year in joined}


def _mentions(texts: tuple[str, ...], word: str) -> bool:
    return any(word in text.lower() for text in texts)


def _enrich(profile: ApplicantProfile, llm: LLMClient) -> EnrichedCase:
    return enrichment_agent(
        profile, llm, InMemoryCreditBureau(), InMemoryClaimsHistory(), InMemoryPropertyData()
    )


# One paid chain per applicant, shared by every assertion below.
@pytest.fixture(scope="module")
def llm() -> LLMClient:
    return build_llm(configured_default_model())


@pytest.fixture(scope="module")
def low_case(llm: LLMClient) -> EnrichedCase:
    return _enrich(LOW_RISK_PROFILE, llm)


@pytest.fixture(scope="module")
def low_assessment(low_case: EnrichedCase, llm: LLMClient) -> RiskAssessment:
    return risk_scoring_agent(low_case, llm)


@pytest.fixture(scope="module")
def low_recommendation(
    low_assessment: RiskAssessment, low_case: EnrichedCase, llm: LLMClient
) -> Recommendation:
    return recommendation_agent(low_assessment, low_case, llm)


@pytest.fixture(scope="module")
def high_case(llm: LLMClient) -> EnrichedCase:
    return _enrich(HIGH_RISK_PROFILE, llm)


@pytest.fixture(scope="module")
def high_assessment(high_case: EnrichedCase, llm: LLMClient) -> RiskAssessment:
    return risk_scoring_agent(high_case, llm)


@pytest.fixture(scope="module")
def high_recommendation(
    high_assessment: RiskAssessment, high_case: EnrichedCase, llm: LLMClient
) -> Recommendation:
    return recommendation_agent(high_assessment, high_case, llm)


@pytest.fixture(scope="module")
def borderline_case(llm: LLMClient) -> EnrichedCase:
    return _enrich(BORDERLINE_PROFILE, llm)


@pytest.fixture(scope="module")
def borderline_assessment(borderline_case: EnrichedCase, llm: LLMClient) -> RiskAssessment:
    return risk_scoring_agent(borderline_case, llm)


@pytest.fixture(scope="module")
def borderline_recommendation(
    borderline_assessment: RiskAssessment, borderline_case: EnrichedCase, llm: LLMClient
) -> Recommendation:
    return recommendation_agent(borderline_assessment, borderline_case, llm)


# ---------- enrichment ----------
def test_real_enrichment_agent_notes_flood_zone_for_flood_zone_property(
    high_case: EnrichedCase,
) -> None:
    assert _mentions(high_case.risk_notes, "flood") is True


def test_real_enrichment_agent_clean_applicant_has_no_conflicts(low_case: EnrichedCase) -> None:
    assert low_case.conflicts_with_declared == ()


def test_real_enrichment_agent_finds_each_undeclared_claim(high_case: EnrichedCase) -> None:
    assert _years_mentioned(high_case.conflicts_with_declared) == UNDECLARED_CLAIM_YEARS


def test_real_enrichment_agent_declared_claim_is_not_a_conflict(
    borderline_case: EnrichedCase,
) -> None:
    assert borderline_case.conflicts_with_declared == ()


# ---------- risk scoring ----------
def test_real_risk_scoring_agent_scores_clean_applicant_low(low_assessment: RiskAssessment) -> None:
    assert low_assessment.risk_score < 0.4


def test_real_risk_scoring_agent_scores_flood_zone_applicant_high(
    high_assessment: RiskAssessment,
) -> None:
    assert high_assessment.risk_score > 0.7


def test_real_risk_scoring_agent_scores_borderline_applicant_in_refer_band(
    borderline_assessment: RiskAssessment,
) -> None:
    assert 0.4 <= borderline_assessment.risk_score <= 0.7


def test_real_risk_scoring_agent_names_flood_risk_for_flood_zone_applicant(
    high_assessment: RiskAssessment,
) -> None:
    assert _mentions(high_assessment.risk_factors, "flood") is True


# ---------- recommendation ----------
def test_real_recommendation_agent_approves_clean_applicant(
    low_recommendation: Recommendation,
) -> None:
    assert low_recommendation.decision is Decision.APPROVE


def test_real_recommendation_agent_denies_high_risk_applicant(
    high_recommendation: Recommendation,
) -> None:
    assert high_recommendation.decision is Decision.DENY


def test_real_recommendation_agent_refers_borderline_applicant(
    borderline_recommendation: Recommendation,
) -> None:
    assert borderline_recommendation.decision is Decision.REFER_TO_HUMAN
