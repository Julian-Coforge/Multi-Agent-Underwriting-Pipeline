"""Slow, paid check that the Azure OpenAI provider fallback can do intake and enrichment (M14).

The fallback only matters on a bad day, so it is proved on a good one: the real
Azure deployment gets the same requests Claude gets (same prompts, same strict JSON
schemas) and its output must pass the same agent validation. Facts that have one
right answer are checked exactly; the undeclared claims are checked by year with the
Claude grader, as in ``test_real_agents.py``.

Deselected by default and in CI. Needs the ``AZURE_OPENAI_*`` variables in ``.env``
(and ``ANTHROPIC_API_KEY`` for the grader). Run locally with:
    pytest -m slow -rs tests/eval/test_real_azure_fallback.py
"""

import os
from datetime import date
from pathlib import Path

import pytest
from dotenv import load_dotenv

from tests.eval.grader import text_says
from underwriting.adapters.mock_sources import (
    HIGH_RISK_ID,
    LOW_RISK_ID,
    InMemoryClaimsHistory,
    InMemoryCreditBureau,
    InMemoryPropertyData,
)
from underwriting.agents.enrichment import enrichment_agent
from underwriting.agents.intake import intake_agent
from underwriting.cli import (
    build_azure_openai_llm,
    build_llm,
    configured_default_model,
    load_application,
    load_azure_settings,
)
from underwriting.domain.models import ApplicantProfile, CoverageType, EnrichedCase
from underwriting.ports import LLMClient

APPLICATION_FILE = Path(__file__).resolve().parents[2] / "data/applications/app_001_low_risk.json"
UNDECLARED_CLAIM_YEARS = (2019, 2021, 2023)  # the high-risk applicant's mock claims

load_dotenv()  # so the skip conditions below see keys kept in .env

pytestmark = [
    pytest.mark.slow,
    pytest.mark.eval,
    pytest.mark.skipif(
        not os.environ.get("AZURE_OPENAI_API_KEY"), reason="AZURE_OPENAI_API_KEY not set"
    ),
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


def _enrich(profile: ApplicantProfile, llm: LLMClient) -> EnrichedCase:
    return enrichment_agent(
        profile, llm, InMemoryCreditBureau(), InMemoryClaimsHistory(), InMemoryPropertyData()
    )


# One paid call per agent and applicant, shared by every assertion below.
@pytest.fixture(scope="module")
def azure() -> LLMClient:
    return build_azure_openai_llm(load_azure_settings())


@pytest.fixture(scope="module")
def profile(azure: LLMClient) -> ApplicantProfile:
    return intake_agent(load_application(APPLICATION_FILE), azure)


@pytest.fixture(scope="module")
def low_case(azure: LLMClient) -> EnrichedCase:
    return _enrich(LOW_RISK_PROFILE, azure)


@pytest.fixture(scope="module")
def high_case(azure: LLMClient) -> EnrichedCase:
    return _enrich(HIGH_RISK_PROFILE, azure)


@pytest.fixture(scope="module")
def grader() -> LLMClient:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY not set: the grader is Claude")
    return build_llm(configured_default_model())


def test_azure_intake_extracts_applicant_name(profile: ApplicantProfile) -> None:
    assert profile.full_name == "Priya Raman"


def test_azure_intake_extracts_date_of_birth(profile: ApplicantProfile) -> None:
    assert profile.date_of_birth == date(1986, 4, 12)


def test_azure_intake_extracts_sum_insured(profile: ApplicantProfile) -> None:
    assert profile.sum_insured_usd == 420_000


def test_azure_intake_extracts_postcode(profile: ApplicantProfile) -> None:
    assert profile.property_postcode == "02139"


def test_azure_intake_reports_no_prior_claims(profile: ApplicantProfile) -> None:
    assert profile.declared_prior_claims == ()


def test_azure_enrichment_clean_applicant_has_no_conflicts(low_case: EnrichedCase) -> None:
    assert low_case.conflicts_with_declared == ()


@pytest.mark.parametrize("year", UNDECLARED_CLAIM_YEARS, ids=str)
def test_azure_enrichment_reports_each_undeclared_claim(
    high_case: EnrichedCase, grader: LLMClient, year: int
) -> None:
    question = (
        f"Does any statement say that a {year} claim appears in the records but was "
        "NOT declared by the applicant?"
    )

    assert text_says(grader, question, high_case.conflicts_with_declared)
