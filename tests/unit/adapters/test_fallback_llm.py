"""Model fallback: when the planned model fails transiently, a second model answers."""

import contextlib

import pytest

from tests.fakes import ExplodingLLM, ScriptedLLM
from underwriting.adapters.fallback_llm import FallbackLLM, with_fallback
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


# ---------- with_fallback: one client per routed model ----------
def _built(model: str) -> LLMClient:
    build = with_fallback(
        primary_for_model=lambda m: ScriptedLLM([TIMEOUT], model=m),
        fallback_for_model=lambda m: ScriptedLLM(["{}"], model=m),
        fallback_model=HAIKU,
    )
    return build(model)


def test_with_fallback_wraps_a_model_other_than_the_fallback() -> None:
    assert isinstance(_built(OPUS), FallbackLLM)


def test_with_fallback_wrapped_client_answers_with_the_fallback_model() -> None:
    assert _built(OPUS).complete(REQUEST).model == HAIKU


def test_with_fallback_leaves_the_fallback_model_itself_unwrapped() -> None:
    assert not isinstance(_built(HAIKU), FallbackLLM)
