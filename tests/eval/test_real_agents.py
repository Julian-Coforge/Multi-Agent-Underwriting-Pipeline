"""Slow, paid twins of the enrichment, risk scoring and recommendation unit tests.

The real model runs on known mock records for a low-risk and a high-risk applicant,
and each agent's output is checked for the behaviour the unit tests script.
Deselected by default and in CI. Run locally with:
    pytest -m slow -rs tests/eval
"""

import os
from datetime import date

import pytest
from dotenv import load_dotenv

from underwriting.adapters.mock_sources import (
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
    application_id="APP-003",
    full_name="Dale Fontenot",
    date_of_birth=date(1971, 9, 3),
    national_id=HIGH_RISK_ID,
    coverage_type=CoverageType.HOME,
    sum_insured_usd=380_000,
    property_postcode="70112",
)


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


# ---------- enrichment ----------
def test_real_enrichment_agent_writes_risk_notes(low_case: EnrichedCase) -> None:
    assert len(low_case.risk_notes) > 0


def test_real_enrichment_agent_clean_applicant_has_no_conflicts(low_case: EnrichedCase) -> None:
    assert low_case.conflicts_with_declared == ()


def test_real_enrichment_agent_flags_undeclared_claims(high_case: EnrichedCase) -> None:
    assert len(high_case.conflicts_with_declared) > 0


# ---------- risk scoring ----------
def test_real_risk_scoring_agent_scores_clean_applicant_low(low_assessment: RiskAssessment) -> None:
    assert low_assessment.risk_score < 0.4


def test_real_risk_scoring_agent_scores_flood_zone_applicant_high(
    high_assessment: RiskAssessment,
) -> None:
    assert high_assessment.risk_score > 0.7


# ---------- recommendation ----------
def test_real_recommendation_agent_approves_clean_applicant(
    low_recommendation: Recommendation,
) -> None:
    assert low_recommendation.decision is Decision.APPROVE


def test_real_recommendation_agent_denies_high_risk_applicant(
    high_recommendation: Recommendation,
) -> None:
    assert high_recommendation.decision is Decision.DENY
