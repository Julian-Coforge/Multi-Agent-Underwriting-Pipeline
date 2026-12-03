"""Enrichment agent with known in-memory records and a scripted model."""

import json
from collections.abc import Mapping

import pytest

from tests.fakes import ExplodingLLM, ExplodingPropertyData, ScriptedLLM
from tests.samples import CLAIMS, CREDIT, MASKED_NATIONAL_ID, NATIONAL_ID, PROFILE, PROPERTY
from underwriting.adapters.mock_sources import (
    InMemoryClaimsHistory,
    InMemoryCreditBureau,
    InMemoryPropertyData,
)
from underwriting.agents.enrichment import enrichment_agent
from underwriting.domain.errors import PermanentError, TransientError
from underwriting.domain.models import ApplicantProfile, CoverageType, EnrichedCase

NOTES = {
    "risk_notes": ["Credit band A, no defaults.", "Brick house built 2004, not in a flood zone."],
    "conflicts_with_declared": [],
}

CREDIT_BUREAU = InMemoryCreditBureau({NATIONAL_ID: CREDIT})
CLAIMS_HISTORY = InMemoryClaimsHistory({NATIONAL_ID: CLAIMS})
PROPERTY_DATA = InMemoryPropertyData({"02139": PROPERTY})

# Home cover is priced on the property, so these profiles have no property record.
UNREGISTERED_POSTCODE = "99999"
HOME_PROFILE_UNREGISTERED = PROFILE.model_copy(update={"property_postcode": UNREGISTERED_POSTCODE})
HOME_PROFILE_NO_POSTCODE = PROFILE.model_copy(update={"property_postcode": None})
AUTO_PROFILE_NO_POSTCODE = PROFILE.model_copy(
    update={"coverage_type": CoverageType.AUTO, "property_postcode": None}
)
AUTO_PROFILE_UNREGISTERED = PROFILE.model_copy(
    update={"coverage_type": CoverageType.AUTO, "property_postcode": UNREGISTERED_POSTCODE}
)


def _enrich(llm: ScriptedLLM, profile: ApplicantProfile = PROFILE) -> EnrichedCase:
    return enrichment_agent(profile, llm, CREDIT_BUREAU, CLAIMS_HISTORY, PROPERTY_DATA)


def _llm_returning(payload: Mapping[str, object]) -> ScriptedLLM:
    return ScriptedLLM([json.dumps(payload)])


# ---------- happy path ----------
def test_enrichment_agent_attaches_credit_report_from_bureau() -> None:
    assert _enrich(_llm_returning(NOTES)).credit == CREDIT


def test_enrichment_agent_attaches_claims_history() -> None:
    assert _enrich(_llm_returning(NOTES)).claims_history == CLAIMS


def test_enrichment_agent_attaches_property_report_for_postcode() -> None:
    assert _enrich(_llm_returning(NOTES)).property_report == PROPERTY


def test_enrichment_agent_keeps_profile_unchanged() -> None:
    assert _enrich(_llm_returning(NOTES)).profile == PROFILE


def test_enrichment_agent_returns_model_risk_notes() -> None:
    assert _enrich(_llm_returning(NOTES)).risk_notes == tuple(NOTES["risk_notes"])


def test_enrichment_agent_returns_model_conflicts() -> None:
    llm = _llm_returning({**NOTES, "conflicts_with_declared": ["2022 fire claim not declared"]})

    assert _enrich(llm).conflicts_with_declared == ("2022 fire claim not declared",)


def test_enrichment_agent_records_cannot_be_overridden_by_model() -> None:
    llm = _llm_returning({**NOTES, "credit": {"credit_band": "E", "defaults_last_5_years": 9}})

    assert _enrich(llm).credit == CREDIT


# ---------- what is sent to the model ----------
def test_enrichment_agent_masks_national_id_in_prompt() -> None:
    llm = _llm_returning(NOTES)

    _enrich(llm)

    assert NATIONAL_ID not in llm.requests[0].user


def test_enrichment_agent_sends_masked_national_id_in_prompt() -> None:
    llm = _llm_returning(NOTES)

    _enrich(llm)

    assert MASKED_NATIONAL_ID in llm.requests[0].user


def test_enrichment_agent_sends_retrieved_credit_band_to_llm() -> None:
    llm = _llm_returning(NOTES)

    _enrich(llm)

    assert '"credit_band":"A"' in llm.requests[0].user


def test_enrichment_agent_passes_prompt_version_to_llm() -> None:
    llm = _llm_returning(NOTES)

    _enrich(llm)

    assert llm.requests[0].prompt_version == "enrichment_v1"


# ---------- no postcode (cover not priced on a property) ----------
def test_enrichment_agent_auto_cover_without_postcode_has_no_property_report() -> None:
    assert _enrich(_llm_returning(NOTES), AUTO_PROFILE_NO_POSTCODE).property_report is None


def test_enrichment_agent_auto_cover_without_postcode_skips_property_lookup() -> None:
    enrichment_agent(  # raises if property data is called
        AUTO_PROFILE_NO_POSTCODE,
        _llm_returning(NOTES),
        CREDIT_BUREAU,
        CLAIMS_HISTORY,
        ExplodingPropertyData(),
    )


def test_enrichment_agent_auto_cover_with_unregistered_postcode_has_no_property_report() -> None:
    assert _enrich(_llm_returning(NOTES), AUTO_PROFILE_UNREGISTERED).property_report is None


# ---------- home cover needs a property record ----------
# Without one the model would score a home with no hazard data at all, so the case
# goes to a human instead. A retry cannot create a missing record: permanent.
def test_enrichment_agent_home_cover_with_unregistered_postcode_raises_permanent_error() -> None:
    with pytest.raises(PermanentError):
        _enrich(_llm_returning(NOTES), HOME_PROFILE_UNREGISTERED)


def test_enrichment_agent_home_cover_without_postcode_raises_permanent_error() -> None:
    with pytest.raises(PermanentError):
        _enrich(_llm_returning(NOTES), HOME_PROFILE_NO_POSTCODE)


def test_enrichment_agent_home_cover_without_property_record_does_not_call_llm() -> None:
    with pytest.raises(PermanentError):  # ExplodingLLM fails the test if it is reached
        enrichment_agent(
            HOME_PROFILE_UNREGISTERED, ExplodingLLM(), CREDIT_BUREAU, CLAIMS_HISTORY, PROPERTY_DATA
        )


# ---------- failure paths ----------
def test_enrichment_agent_unknown_applicant_raises_permanent_error() -> None:
    profile = PROFILE.model_copy(update={"national_id": "000-00-0000"})

    with pytest.raises(PermanentError):
        _enrich(_llm_returning(NOTES), profile)


def test_enrichment_agent_malformed_json_raises_transient_error() -> None:
    with pytest.raises(TransientError):
        _enrich(ScriptedLLM(["{not json"]))


def test_enrichment_agent_output_failing_validation_raises_transient_error() -> None:
    with pytest.raises(TransientError):
        _enrich(_llm_returning({**NOTES, "risk_notes": "not a list"}))


def test_enrichment_agent_propagates_llm_transient_error() -> None:
    with pytest.raises(TransientError):
        _enrich(ScriptedLLM([TransientError("APITimeoutError")]))
