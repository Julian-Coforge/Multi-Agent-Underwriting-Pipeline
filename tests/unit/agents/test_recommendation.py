"""Recommendation agent with known assessments, a scripted model and the policy guard."""

import json
from collections.abc import Mapping

import pytest

from tests.fakes import ScriptedLLM
from tests.samples import ASSESSMENT, CASE, NATIONAL_ID
from underwriting.agents.recommendation import recommendation_agent
from underwriting.domain.errors import TransientError
from underwriting.domain.models import Decision, RiskAssessment

APPROVAL = {"decision": "approve", "rationale": "Low score, strong credit, clean property."}


def _llm_returning(payload: Mapping[str, object]) -> ScriptedLLM:
    return ScriptedLLM([json.dumps(payload)])


def _assessment_scoring(score: float) -> RiskAssessment:
    return ASSESSMENT.model_copy(update={"risk_score": score})


# ---------- happy path ----------
def test_recommendation_agent_low_score_approval_is_returned() -> None:
    result = recommendation_agent(ASSESSMENT, CASE, _llm_returning(APPROVAL))

    assert result.decision is Decision.APPROVE


def test_recommendation_agent_returns_rationale() -> None:
    result = recommendation_agent(ASSESSMENT, CASE, _llm_returning(APPROVAL))

    assert result.rationale == APPROVAL["rationale"]


def test_recommendation_agent_application_id_comes_from_assessment() -> None:
    llm = _llm_returning({**APPROVAL, "application_id": "APP-999"})

    assert recommendation_agent(ASSESSMENT, CASE, llm).application_id == "APP-001"


def test_recommendation_agent_high_score_denial_is_returned() -> None:
    llm = _llm_returning({"decision": "deny", "rationale": "Three flood claims."})

    assert recommendation_agent(_assessment_scoring(0.9), CASE, llm).decision is Decision.DENY


@pytest.mark.parametrize("score", [0.1, 0.55, 0.9], ids=["low", "middle", "high"])
def test_recommendation_agent_referral_is_allowed_at_any_score(score: float) -> None:
    llm = _llm_returning({"decision": "refer_to_human", "rationale": "Needs a human."})

    result = recommendation_agent(_assessment_scoring(score), CASE, llm)

    assert result.decision is Decision.REFER_TO_HUMAN


# ---------- what is sent to the model ----------
def test_recommendation_agent_sends_risk_score_to_llm() -> None:
    llm = _llm_returning(APPROVAL)

    recommendation_agent(ASSESSMENT, CASE, llm)

    assert '"risk_score":0.15' in llm.requests[0].user


def test_recommendation_agent_masks_national_id_in_prompt() -> None:
    llm = _llm_returning(APPROVAL)

    recommendation_agent(ASSESSMENT, CASE, llm)

    assert NATIONAL_ID not in llm.requests[0].user


def test_recommendation_agent_passes_prompt_version_to_llm() -> None:
    llm = _llm_returning(APPROVAL)

    recommendation_agent(ASSESSMENT, CASE, llm)

    assert llm.requests[0].prompt_version == "recommendation_v1"


# ---------- policy guard ----------
def test_recommendation_agent_approval_of_high_score_raises_transient_error() -> None:
    with pytest.raises(TransientError):
        recommendation_agent(_assessment_scoring(0.9), CASE, _llm_returning(APPROVAL))


def test_recommendation_agent_denial_of_low_score_raises_transient_error() -> None:
    llm = _llm_returning({"decision": "deny", "rationale": "No reason."})

    with pytest.raises(TransientError):
        recommendation_agent(ASSESSMENT, CASE, llm)


def test_recommendation_agent_approval_of_middle_score_raises_transient_error() -> None:
    with pytest.raises(TransientError):
        recommendation_agent(_assessment_scoring(0.55), CASE, _llm_returning(APPROVAL))


# ---------- failure paths ----------
def test_recommendation_agent_unknown_decision_raises_transient_error() -> None:
    llm = _llm_returning({"decision": "maybe", "rationale": "Unsure."})

    with pytest.raises(TransientError):
        recommendation_agent(ASSESSMENT, CASE, llm)


def test_recommendation_agent_malformed_json_raises_transient_error() -> None:
    with pytest.raises(TransientError):
        recommendation_agent(ASSESSMENT, CASE, ScriptedLLM(["approve"]))


def test_recommendation_agent_propagates_llm_transient_error() -> None:
    with pytest.raises(TransientError):
        recommendation_agent(ASSESSMENT, CASE, ScriptedLLM([TransientError("APITimeoutError")]))
