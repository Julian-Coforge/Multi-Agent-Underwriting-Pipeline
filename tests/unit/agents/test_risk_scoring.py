"""Risk scoring agent with a known enriched case and a scripted model."""

import json
from collections.abc import Mapping

import pytest

from tests.fakes import ScriptedLLM
from tests.samples import CASE, MASKED_NATIONAL_ID, NATIONAL_ID
from underwriting.agents.risk_scoring import risk_scoring_agent
from underwriting.domain.errors import TransientError

SCORE = {
    "risk_score": 0.15,
    "risk_factors": ["prior_claim"],
    "rationale": "One small declared claim, strong credit and no flood exposure.",
}


def _llm_returning(payload: Mapping[str, object]) -> ScriptedLLM:
    return ScriptedLLM([json.dumps(payload)])


# ---------- happy path ----------
def test_risk_scoring_agent_returns_model_score() -> None:
    assert risk_scoring_agent(CASE, _llm_returning(SCORE)).risk_score == 0.15


def test_risk_scoring_agent_returns_risk_factors() -> None:
    assert risk_scoring_agent(CASE, _llm_returning(SCORE)).risk_factors == ("prior_claim",)


def test_risk_scoring_agent_returns_rationale() -> None:
    assert risk_scoring_agent(CASE, _llm_returning(SCORE)).rationale == SCORE["rationale"]


def test_risk_scoring_agent_application_id_comes_from_case_not_model() -> None:
    llm = _llm_returning({**SCORE, "application_id": "APP-999"})

    assert risk_scoring_agent(CASE, llm).application_id == "APP-001"


@pytest.mark.parametrize("score", [0.0, 1.0], ids=["lowest", "highest"])
def test_risk_scoring_agent_accepts_score_at_bounds(score: float) -> None:
    assert (
        risk_scoring_agent(CASE, _llm_returning({**SCORE, "risk_score": score})).risk_score == score
    )


# ---------- what is sent to the model ----------
def test_risk_scoring_agent_masks_national_id_in_prompt() -> None:
    llm = _llm_returning(SCORE)

    risk_scoring_agent(CASE, llm)

    assert NATIONAL_ID not in llm.requests[0].user


def test_risk_scoring_agent_sends_masked_national_id_in_prompt() -> None:
    llm = _llm_returning(SCORE)

    risk_scoring_agent(CASE, llm)

    assert MASKED_NATIONAL_ID in llm.requests[0].user


def test_risk_scoring_agent_sends_enrichment_notes_to_llm() -> None:
    llm = _llm_returning(SCORE)

    risk_scoring_agent(CASE, llm)

    assert CASE.risk_notes[0] in llm.requests[0].user


def test_risk_scoring_agent_passes_prompt_version_to_llm() -> None:
    llm = _llm_returning(SCORE)

    risk_scoring_agent(CASE, llm)

    assert llm.requests[0].prompt_version == "risk_scoring_v2"


# ---------- failure paths ----------
@pytest.mark.parametrize("score", [-0.1, 1.5], ids=["below_zero", "above_one"])
def test_risk_scoring_agent_score_out_of_range_raises_transient_error(score: float) -> None:
    with pytest.raises(TransientError):
        risk_scoring_agent(CASE, _llm_returning({**SCORE, "risk_score": score}))


def test_risk_scoring_agent_missing_rationale_raises_transient_error() -> None:
    llm = _llm_returning({"risk_score": 0.2, "risk_factors": []})

    with pytest.raises(TransientError):
        risk_scoring_agent(CASE, llm)


def test_risk_scoring_agent_malformed_json_raises_transient_error() -> None:
    with pytest.raises(TransientError):
        risk_scoring_agent(CASE, ScriptedLLM(["score: high"]))


def test_risk_scoring_agent_propagates_llm_transient_error() -> None:
    with pytest.raises(TransientError):
        risk_scoring_agent(CASE, ScriptedLLM([TransientError("RateLimitError")]))
