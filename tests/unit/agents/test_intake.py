"""Intake agent with a hardcoded, known application and a scripted model."""

import json
from datetime import date

import pytest

from tests.fakes import ScriptedLLM
from underwriting.agents.intake import intake_agent
from underwriting.domain.errors import PermanentError, TransientError
from underwriting.domain.models import CoverageType, DeclaredClaim, RawApplication

APPLICATION = RawApplication(
    application_id="APP-001",
    submitted_text="I'm Priya Raman, born 12 April 1986. Home cover of $420,000 for 02139.",
    form_fields={"national_id": "123-45-6789"},
)

EXTRACTION = {
    "full_name": "Priya Raman",
    "date_of_birth": "1986-04-12",
    "national_id": "123-45-6789",
    "coverage_type": "home",
    "sum_insured_usd": 420000,
    "property_postcode": "02139",
    "declared_prior_claims": [{"year": 2021, "amount_usd": 3200, "description": "Burst pipe"}],
    "missing_fields": [],
}


def _llm_returning(payload: dict[str, object]) -> ScriptedLLM:
    return ScriptedLLM([json.dumps(payload)])


# ---------- happy path ----------
def test_intake_agent_known_application_returns_full_name() -> None:
    assert intake_agent(APPLICATION, _llm_returning(EXTRACTION)).full_name == "Priya Raman"


def test_intake_agent_known_application_parses_date_of_birth() -> None:
    assert intake_agent(APPLICATION, _llm_returning(EXTRACTION)).date_of_birth == date(1986, 4, 12)


def test_intake_agent_known_application_returns_coverage_type() -> None:
    assert intake_agent(APPLICATION, _llm_returning(EXTRACTION)).coverage_type is CoverageType.HOME


def test_intake_agent_known_application_parses_declared_claims() -> None:
    profile = intake_agent(APPLICATION, _llm_returning(EXTRACTION))

    assert profile.declared_prior_claims == (
        DeclaredClaim(year=2021, amount_usd=3200, description="Burst pipe"),
    )


def test_intake_agent_application_id_comes_from_input_not_model() -> None:
    llm = _llm_returning({**EXTRACTION, "application_id": "APP-999"})

    assert intake_agent(APPLICATION, llm).application_id == "APP-001"


# ---------- the form is the source of truth for the ID that keys the lookups ----------
FORM_APPLICATION = APPLICATION.model_copy(
    update={"form_fields": {"national_id": "123-45-6789", "coverage_requested": "Home"}}
)


def test_intake_agent_national_id_comes_from_form_not_model() -> None:
    llm = _llm_returning({**EXTRACTION, "national_id": "123 45 6789"})

    assert intake_agent(FORM_APPLICATION, llm).national_id == "123-45-6789"


def test_intake_agent_national_id_differing_from_form_raises_transient_error() -> None:
    llm = _llm_returning({**EXTRACTION, "national_id": "123-45-6798"})  # two digits transposed

    with pytest.raises(TransientError, match="national_id does not match"):
        intake_agent(FORM_APPLICATION, llm)


def test_intake_agent_model_echoing_the_masked_national_id_uses_form_value() -> None:
    llm = _llm_returning({**EXTRACTION, "national_id": "***-**-6789"})

    assert intake_agent(FORM_APPLICATION, llm).national_id == "123-45-6789"


def test_intake_agent_national_id_with_other_last_four_raises_transient_error() -> None:
    llm = _llm_returning({**EXTRACTION, "national_id": "***-**-6780"})

    with pytest.raises(TransientError, match="national_id does not match"):
        intake_agent(FORM_APPLICATION, llm)


def test_intake_agent_coverage_type_comes_from_form() -> None:
    assert (
        intake_agent(FORM_APPLICATION, _llm_returning(EXTRACTION)).coverage_type
        is CoverageType.HOME
    )


def test_intake_agent_coverage_type_differing_from_form_raises_transient_error() -> None:
    llm = _llm_returning({**EXTRACTION, "coverage_type": "auto"})

    with pytest.raises(TransientError, match="coverage_type does not match"):
        intake_agent(FORM_APPLICATION, llm)


def test_intake_agent_without_form_national_id_keeps_model_value() -> None:
    application = APPLICATION.model_copy(update={"form_fields": {}})

    assert intake_agent(application, _llm_returning(EXTRACTION)).national_id == "123-45-6789"


def test_intake_agent_model_omitting_national_id_uses_form_value() -> None:
    extraction = {key: value for key, value in EXTRACTION.items() if key != "national_id"}

    assert intake_agent(FORM_APPLICATION, _llm_returning(extraction)).national_id == "123-45-6789"


# ---------- what is sent to the model ----------
def test_intake_agent_sends_application_text_to_llm() -> None:
    llm = _llm_returning(EXTRACTION)

    intake_agent(APPLICATION, llm)

    assert APPLICATION.submitted_text in llm.requests[0].user


def test_intake_agent_sends_form_fields_to_llm() -> None:
    llm = _llm_returning(EXTRACTION)

    intake_agent(FORM_APPLICATION, llm)

    assert "coverage_requested: Home" in llm.requests[0].user


def test_intake_agent_sends_only_the_masked_national_id_to_llm() -> None:
    llm = _llm_returning(EXTRACTION)

    intake_agent(APPLICATION, llm)

    assert "national_id: ***-**-6789" in llm.requests[0].user


def test_intake_agent_never_sends_the_full_national_id_from_the_form() -> None:
    llm = _llm_returning(EXTRACTION)

    intake_agent(APPLICATION, llm)

    assert "123-45-6789" not in llm.requests[0].user


def test_intake_agent_passes_prompt_version_to_llm() -> None:
    llm = _llm_returning(EXTRACTION)

    intake_agent(APPLICATION, llm)

    assert llm.requests[0].prompt_version == "intake_v3"


def test_intake_agent_without_form_fields_says_none() -> None:
    llm = _llm_returning(EXTRACTION)

    intake_agent(APPLICATION.model_copy(update={"form_fields": {}}), llm)

    assert "(none)" in llm.requests[0].user


# ---------- failure paths ----------
def test_intake_agent_model_reports_missing_field_raises_permanent_error() -> None:
    llm = _llm_returning({**EXTRACTION, "missing_fields": ["date_of_birth"]})

    with pytest.raises(PermanentError):
        intake_agent(APPLICATION, llm)


def test_intake_agent_malformed_json_raises_transient_error() -> None:
    with pytest.raises(TransientError):
        intake_agent(APPLICATION, ScriptedLLM(["{not json"]))


def test_intake_agent_json_array_raises_transient_error() -> None:
    with pytest.raises(TransientError):
        intake_agent(APPLICATION, ScriptedLLM(["[]"]))


def test_intake_agent_output_failing_validation_raises_transient_error() -> None:
    llm = _llm_returning({**EXTRACTION, "sum_insured_usd": -5})

    with pytest.raises(TransientError):
        intake_agent(APPLICATION, llm)


def test_intake_agent_propagates_llm_transient_error() -> None:
    llm = ScriptedLLM([TransientError("APITimeoutError")])

    with pytest.raises(TransientError):
        intake_agent(APPLICATION, llm)
