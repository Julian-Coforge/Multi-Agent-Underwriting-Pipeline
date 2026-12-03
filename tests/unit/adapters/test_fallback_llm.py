"""Model fallback: when the planned model fails transiently, a second model answers."""

import contextlib

import pytest

from tests.fakes import ExplodingLLM, ScriptedLLM
from underwriting.adapters.fallback_llm import (
    FALLBACK_STEPS,
    FallbackLLM,
    fallback_clients_by_step,
)
from underwriting.domain.errors import PermanentError, TransientError
from underwriting.ports import LLMClient, LLMRequest

OPUS = "claude-opus-5-5"
HAIKU = "claude-haiku-5-5"
REQUEST = LLMRequest(system="s", user="u", output_schema={}, prompt_version="risk_scoring_v2")
TIMEOUT = TransientError("APITimeoutError: Request timed out.")


def _fallback_after_timeout() -> FallbackLLM:
    return FallbackLLM(
        primary=ScriptedLLM([TIMEOUT], model=OPUS),
        primary_model=OPUS,
        fallback=ScriptedLLM(['{"from": "fallback"}'], model=HAIKU),
    )


def _fallback_calls_after(primary_error: Exception) -> int:
    fallback = ScriptedLLM(["{}"], model=HAIKU)
    llm = FallbackLLM(ScriptedLLM([primary_error]), OPUS, fallback)
    with contextlib.suppress(PermanentError):
        llm.complete(REQUEST)
    return len(fallback.requests)


# ---------- the planned model answers ----------
def test_primary_success_returns_primary_response() -> None:
    llm = FallbackLLM(ScriptedLLM(['{"from": "primary"}'], model=OPUS), OPUS, ExplodingLLM())

    assert llm.complete(REQUEST).content == '{"from": "primary"}'


def test_primary_success_is_not_marked_as_fallback() -> None:
    llm = FallbackLLM(ScriptedLLM(["{}"], model=OPUS), OPUS, ExplodingLLM())

    assert llm.complete(REQUEST).fallback_from is None


# ---------- the planned model fails transiently ----------
def test_primary_transient_failure_returns_fallback_content() -> None:
    assert _fallback_after_timeout().complete(REQUEST).content == '{"from": "fallback"}'


def test_fallback_response_reports_the_model_that_answered() -> None:
    assert _fallback_after_timeout().complete(REQUEST).model == HAIKU


def test_fallback_response_names_the_failed_primary_model() -> None:
    reason = _fallback_after_timeout().complete(REQUEST).fallback_from or ""

    assert reason.startswith(f"{OPUS} failed")


def test_fallback_response_keeps_the_primary_error() -> None:
    reason = _fallback_after_timeout().complete(REQUEST).fallback_from or ""

    assert "APITimeoutError" in reason


def test_fallback_receives_the_same_request() -> None:
    fallback = ScriptedLLM(["{}"], model=HAIKU)

    FallbackLLM(ScriptedLLM([TIMEOUT]), OPUS, fallback).complete(REQUEST)

    assert fallback.requests == [REQUEST]


# ---------- failures the fallback cannot fix ----------
def test_primary_permanent_failure_is_raised_unchanged() -> None:
    llm = FallbackLLM(ScriptedLLM([PermanentError("bad request")]), OPUS, ExplodingLLM())

    with pytest.raises(PermanentError, match="bad request"):
        llm.complete(REQUEST)


def test_primary_permanent_failure_never_calls_the_fallback() -> None:
    assert _fallback_calls_after(PermanentError("bad request")) == 0


def test_unclassified_primary_error_is_not_absorbed() -> None:
    llm = FallbackLLM(ScriptedLLM([KeyError("bug")]), OPUS, ExplodingLLM())

    with pytest.raises(KeyError):
        llm.complete(REQUEST)


def test_both_models_failing_transiently_raises_transient_error() -> None:
    llm = FallbackLLM(ScriptedLLM([TIMEOUT]), OPUS, ScriptedLLM([TransientError("overloaded")]))

    with pytest.raises(TransientError, match="fallback also failed"):
        llm.complete(REQUEST)


def test_both_models_failing_names_both_errors() -> None:
    llm = FallbackLLM(ScriptedLLM([TIMEOUT]), OPUS, ScriptedLLM([TransientError("overloaded")]))

    with pytest.raises(TransientError, match=r"APITimeoutError.*overloaded"):
        llm.complete(REQUEST)


def test_fallback_permanent_failure_is_raised() -> None:
    llm = FallbackLLM(ScriptedLLM([TIMEOUT]), OPUS, ScriptedLLM([PermanentError("refused")]))

    with pytest.raises(PermanentError, match="refused"):
        llm.complete(REQUEST)


# ---------- fallback_clients_by_step: only intake and enrichment fall back ----------
PLAN = {"intake": OPUS, "enrichment": OPUS, "risk_scoring": OPUS, "recommendation": OPUS}


def _clients(plan: dict[str, str] = PLAN) -> dict[str, LLMClient]:
    return fallback_clients_by_step(
        plan,
        primary_for_model=lambda m: ScriptedLLM([TIMEOUT], model=m),
        fallback_for_model=lambda m: ScriptedLLM(["{}"], model=m),
        fallback_model=HAIKU,
    )


def test_fallback_steps_are_intake_and_enrichment_only() -> None:
    assert frozenset({"intake", "enrichment"}) == FALLBACK_STEPS


@pytest.mark.parametrize("step", ["intake", "enrichment"], ids=str)
def test_fallback_clients_wrap_a_fallback_step(step: str) -> None:
    assert isinstance(_clients()[step], FallbackLLM)


@pytest.mark.parametrize("step", ["intake", "enrichment"], ids=str)
def test_fallback_step_is_answered_by_the_fallback_model(step: str) -> None:
    assert _clients()[step].complete(REQUEST).model == HAIKU


@pytest.mark.parametrize("step", ["risk_scoring", "recommendation"], ids=str)
def test_fallback_clients_leave_a_judgement_step_unwrapped(step: str) -> None:
    assert not isinstance(_clients()[step], FallbackLLM)


@pytest.mark.parametrize("step", ["risk_scoring", "recommendation"], ids=str)
def test_judgement_step_transient_failure_is_raised_for_the_retry_policy(step: str) -> None:
    with pytest.raises(TransientError):
        _clients()[step].complete(REQUEST)


def test_fallback_step_planned_on_the_fallback_model_is_unwrapped() -> None:
    clients = _clients({**PLAN, "intake": HAIKU})

    assert not isinstance(clients["intake"], FallbackLLM)


def test_fallback_clients_cover_every_planned_step() -> None:
    assert set(_clients()) == set(PLAN)
