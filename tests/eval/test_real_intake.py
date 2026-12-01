"""Slow, paid twin of the intake unit tests: the real model on the real mock application.

Deselected by default and in CI. Run locally with:
    pytest -m slow -rs tests/eval
"""

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

from underwriting.agents.intake import intake_agent
from underwriting.cli import build_llm, configured_default_model, load_application
from underwriting.domain.models import ApplicantProfile

APPLICATION_FILE = Path(__file__).resolve().parents[2] / "data/applications/app_001_low_risk.json"

load_dotenv()  # so the skip condition below sees a key kept in .env

pytestmark = [
    pytest.mark.slow,
    pytest.mark.eval,
    pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY not set"),
]


@pytest.fixture(scope="module")
def profile() -> ApplicantProfile:
    # One paid call shared by every assertion below.
    return intake_agent(load_application(APPLICATION_FILE), build_llm(configured_default_model()))


def test_real_intake_agent_extracts_applicant_name(profile: ApplicantProfile) -> None:
    assert profile.full_name == "Priya Raman"


def test_real_intake_agent_extracts_sum_insured(profile: ApplicantProfile) -> None:
    assert profile.sum_insured_usd == 420_000


def test_real_intake_agent_reports_no_prior_claims(profile: ApplicantProfile) -> None:
    assert profile.declared_prior_claims == ()
