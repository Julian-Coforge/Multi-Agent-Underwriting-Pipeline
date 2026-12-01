"""Recommendation agent with known assessments, a scripted model and the policy guard."""

import json
from collections.abc import Mapping

import pytest

from tests.fakes import ScriptedLLM
from tests.samples import ASSESSMENT, CASE, NATIONAL_ID
from underwriting.agents.recommendation import recommendation_agent
from underwriting.domain.errors import PolicyViolationError, TransientError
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


DENIAL = {"decision": "deny", "rationale": "Material risk."}

# Review items 5 and 6: the guard at the exact band edges, one step either side, and
# a denial in the refer-only band (a borderline applicant must never be denied silently).
BLOCKED_DECISIONS = [
    (0.4, APPROVAL),
    (0.4000001, APPROVAL),
    (0.55, DENIAL),
    (0.7, DENIAL),
    (0.6999999, DENIAL),
    (0.7000001, APPROVAL),
    (0.3999999, DENIAL),
]
ALLOWED_DECISIONS = [(0.3999999, APPROVAL), (0.7000001, DENIAL)]


@pytest.mark.parametrize(
    ("score", "reply"),
    BLOCKED_DECISIONS,
    ids=[
        "approve_at_0.4",
        "approve_just_above_0.4",
        "deny_in_refer_band",
        "deny_at_0.7",
        "deny_just_below_0.7",
        "approve_just_above_0.7",
        "deny_just_below_0.4",
    ],
)
def test_recommendation_agent_decision_outside_band_raises_policy_violation(
    score: float, reply: Mapping[str, object]
) -> None:
    with pytest.raises(PolicyViolationError):
        recommendation_agent(_assessment_scoring(score), CASE, _llm_returning(reply))


@pytest.mark.parametrize(
    ("score", "reply"),
    ALLOWED_DECISIONS,
    ids=["approve_just_below_0.4", "deny_just_above_0.7"],
)
def test_recommendation_agent_decision_inside_band_is_returned(
    score: float, reply: Mapping[str, object]
) -> None:
    result = recommendation_agent(_assessment_scoring(score), CASE, _llm_returning(reply))

    assert result.decision.value == reply["decision"]


def test_policy_violation_is_retried_as_transient_error() -> None:
    assert issubclass(PolicyViolationError, TransientError)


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
