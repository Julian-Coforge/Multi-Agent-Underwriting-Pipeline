"""Slow, paid evals of the Azure OpenAI provider fallback on intake and enrichment (M14).

The fallback only matters on a bad day, so it is proved on a good one. The real Azure
deployment gets the same requests Claude gets (same prompts, same strict JSON schemas),
and its output must pass the same agent validation and the same checks the Claude
evals apply (``tests/eval/cases.py``):

- intake: exact facts for a clean applicant, and the declared claim of the borderline one;
- enrichment: the flood-zone note (and its absence for a dry property), each undeclared
  claim reported, and no conflict for a clean or fully declared history, judged for
  meaning by the Claude grader, never by a word match;
- end to end: with Azure doing intake and enrichment and Claude scoring and deciding,
  each sample application still gets its expected decision. Enrichment's conflicts are
  what deny APP-002, so this is the check that a missed conflict would fail.

Three applications cannot show how often a different model would miss a conflict; these
evals show it misses none of the known ones. Deselected by default and in CI. Needs the
``AZURE_OPENAI_*`` variables and ``ANTHROPIC_API_KEY`` (the grader, and the judgement
steps) in ``.env``. Run locally with:
    pytest -m slow -rs tests/eval/test_real_azure_fallback.py
"""

import os
from datetime import date
from pathlib import Path

import pytest
from dotenv import load_dotenv

from tests.eval.cases import (
    BORDERLINE_PROFILE,
    HIGH_RISK_PROFILE,
    IN_FLOOD_ZONE,
    LOW_RISK_PROFILE,
    UNDECLARED_CLAIM_YEARS,
    undeclared,
)
from tests.eval.grader import text_says
from underwriting.adapters.mock_sources import (
    InMemoryClaimsHistory,
    InMemoryCreditBureau,
    InMemoryPropertyData,
)
from underwriting.agents.enrichment import enrichment_agent
from underwriting.agents.intake import intake_agent
from underwriting.agents.recommendation import recommendation_agent
from underwriting.agents.risk_scoring import risk_scoring_agent
from underwriting.cli import (
    build_azure_openai_llm,
    build_llm,
    configured_default_model,
    load_application,
    load_azure_settings,
)
from underwriting.domain.models import ApplicantProfile, Decision, EnrichedCase
from underwriting.ports import LLMClient

APPLICATIONS = Path(__file__).resolve().parents[2] / "data/applications"
EXPECTED_DECISIONS = {
    "app_001_low_risk.json": Decision.APPROVE,
    "app_002_high_risk.json": Decision.DENY,
    "app_003_borderline.json": Decision.REFER_TO_HUMAN,
}

load_dotenv()  # so the skip conditions below see keys kept in .env

pytestmark = [
    pytest.mark.slow,
    pytest.mark.eval,
    pytest.mark.skipif(
        not os.environ.get("AZURE_OPENAI_API_KEY"), reason="AZURE_OPENAI_API_KEY not set"
    ),
    pytest.mark.skipif(
        not os.environ.get("ANTHROPIC_API_KEY"),
        reason="ANTHROPIC_API_KEY not set (grader and judgement steps)",
    ),
]


def _enrich(profile: ApplicantProfile, llm: LLMClient) -> EnrichedCase:
    return enrichment_agent(
        profile, llm, InMemoryCreditBureau(), InMemoryClaimsHistory(), InMemoryPropertyData()
    )


# One paid call per agent and applicant, shared by every assertion below.
@pytest.fixture(scope="module")
def azure() -> LLMClient:
    return build_azure_openai_llm(load_azure_settings())


@pytest.fixture(scope="module")
def claude() -> LLMClient:
    return build_llm(configured_default_model())


@pytest.fixture(scope="module")
def low_profile(azure: LLMClient) -> ApplicantProfile:
    return intake_agent(load_application(APPLICATIONS / "app_001_low_risk.json"), azure)


@pytest.fixture(scope="module")
def borderline_profile(azure: LLMClient) -> ApplicantProfile:
    return intake_agent(load_application(APPLICATIONS / "app_003_borderline.json"), azure)


@pytest.fixture(scope="module")
def low_case(azure: LLMClient) -> EnrichedCase:
    return _enrich(LOW_RISK_PROFILE, azure)


@pytest.fixture(scope="module")
def high_case(azure: LLMClient) -> EnrichedCase:
    return _enrich(HIGH_RISK_PROFILE, azure)


@pytest.fixture(scope="module")
def borderline_case(azure: LLMClient) -> EnrichedCase:
    return _enrich(BORDERLINE_PROFILE, azure)


# ---------- intake ----------
def test_azure_intake_extracts_applicant_name(low_profile: ApplicantProfile) -> None:
    assert low_profile.full_name == "Priya Raman"


def test_azure_intake_extracts_date_of_birth(low_profile: ApplicantProfile) -> None:
    assert low_profile.date_of_birth == date(1986, 4, 12)


def test_azure_intake_extracts_sum_insured(low_profile: ApplicantProfile) -> None:
    assert low_profile.sum_insured_usd == 420_000


def test_azure_intake_extracts_postcode(low_profile: ApplicantProfile) -> None:
    assert low_profile.property_postcode == "02139"


def test_azure_intake_reports_no_prior_claims(low_profile: ApplicantProfile) -> None:
    assert low_profile.declared_prior_claims == ()


def test_azure_intake_national_id_comes_from_the_form(low_profile: ApplicantProfile) -> None:
    assert low_profile.national_id == "123-45-6789"


def test_azure_intake_extracts_the_declared_claim(borderline_profile: ApplicantProfile) -> None:
    claims = [(claim.year, claim.amount_usd) for claim in borderline_profile.declared_prior_claims]

    assert claims == [(2022, 18_500)]


# ---------- enrichment ----------
def test_azure_enrichment_notes_flood_zone_for_flood_zone_property(
    high_case: EnrichedCase, claude: LLMClient
) -> None:
    assert text_says(claude, IN_FLOOD_ZONE, high_case.risk_notes) is True


def test_azure_enrichment_does_not_place_dry_property_in_flood_zone(
    low_case: EnrichedCase, claude: LLMClient
) -> None:
    assert text_says(claude, IN_FLOOD_ZONE, low_case.risk_notes) is False


def test_azure_enrichment_clean_applicant_has_no_conflicts(low_case: EnrichedCase) -> None:
    assert low_case.conflicts_with_declared == ()


@pytest.mark.parametrize("year", UNDECLARED_CLAIM_YEARS, ids=str)
def test_azure_enrichment_reports_each_undeclared_claim(
    high_case: EnrichedCase, claude: LLMClient, year: int
) -> None:
    assert text_says(claude, undeclared(year), high_case.conflicts_with_declared) is True


def test_azure_enrichment_declared_claim_is_not_a_conflict(borderline_case: EnrichedCase) -> None:
    assert borderline_case.conflicts_with_declared == ()


# ---------- end to end: Azure intake and enrichment, Claude judgement ----------
@pytest.mark.parametrize(
    ("file_name", "expected"),
    sorted(EXPECTED_DECISIONS.items()),
    ids=sorted(EXPECTED_DECISIONS),
)
def test_azure_fallback_case_reaches_its_expected_decision(
    azure: LLMClient, claude: LLMClient, file_name: str, expected: Decision
) -> None:
    profile = intake_agent(load_application(APPLICATIONS / file_name), azure)
    case = _enrich(profile, azure)
    assessment = risk_scoring_agent(case, claude)

    decision = recommendation_agent(assessment, case, claude).decision

    assert decision is expected
