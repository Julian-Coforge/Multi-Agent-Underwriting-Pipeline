"""Model fallback: when the planned model fails transiently, a second model answers."""

import contextlib

import pytest

from tests.fakes import ExplodingLLM, ScriptedLLM
from underwriting.adapters.fallback_llm import (
    FALLBACK_STEPS,
    PROVIDER_FAILURES,
    FallbackLLM,
    fallback_clients_by_step,
)
from underwriting.domain.errors import PermanentError, ProviderUnavailableError, TransientError
from underwriting.ports import LLMClient, LLMRequest

OPUS = "claude-opus-5-5"
HAIKU = "claude-haiku-5-5"
AZURE = "gpt-4.1-mini"
BAD_KEY = ProviderUnavailableError("AuthenticationError: invalid x-api-key")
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


def test_model_fallback_never_absorbs_provider_unavailable() -> None:
    # A bad Anthropic key fails Haiku too, so the same-provider fallback must not try it.
    assert _fallback_calls_after(BAD_KEY) == 0


# ---------- provider fallback (M14): another provider when the first cannot answer ----------
def _provider_fallback(primary_error: Exception) -> FallbackLLM:
    return FallbackLLM(
        primary=ScriptedLLM([primary_error], model=OPUS),
        primary_model="Anthropic",
        fallback=ScriptedLLM(['{"from": "azure"}'], model=AZURE),
        absorbs=PROVIDER_FAILURES,
    )


def test_provider_failures_are_transient_and_provider_unavailable() -> None:
    assert (TransientError, ProviderUnavailableError) == PROVIDER_FAILURES


def test_provider_fallback_answers_when_the_provider_is_unavailable() -> None:
    assert _provider_fallback(BAD_KEY).complete(REQUEST).model == AZURE


def test_provider_fallback_answers_when_the_provider_fails_transiently() -> None:
    assert _provider_fallback(TIMEOUT).complete(REQUEST).content == '{"from": "azure"}'


def test_provider_fallback_reason_names_the_failed_provider() -> None:
    reason = _provider_fallback(BAD_KEY).complete(REQUEST).fallback_from or ""

    assert reason == "Anthropic failed: AuthenticationError: invalid x-api-key"


def test_provider_fallback_never_absorbs_a_bad_request() -> None:
    with pytest.raises(PermanentError, match="bad request"):
        _provider_fallback(PermanentError("bad request")).complete(REQUEST)


def test_provider_fallback_failing_transiently_names_both_providers_errors() -> None:
    llm = FallbackLLM(
        ScriptedLLM([BAD_KEY]),
        "Anthropic",
        ScriptedLLM([TransientError("Azure overloaded")]),
        absorbs=PROVIDER_FAILURES,
    )

    with pytest.raises(TransientError, match=r"invalid x-api-key.*Azure overloaded"):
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


# ---------- fallback_clients_by_step with a provider fallback (M14) ----------
def _layered(primary_error: Exception, fallback_model: str | None = HAIKU) -> dict[str, LLMClient]:
    """Opus fails with ``primary_error``; Haiku times out; Azure answers."""
    return fallback_clients_by_step(
        PLAN,
        primary_for_model=lambda m: ScriptedLLM([primary_error], model=m),
        fallback_for_model=lambda m: ScriptedLLM([TIMEOUT], model=m),
        fallback_model=fallback_model,
        provider_fallback=ScriptedLLM(["{}"], model=AZURE),
    )


@pytest.mark.parametrize("step", ["intake", "enrichment"], ids=str)
def test_provider_fallback_answers_when_both_claude_models_time_out(step: str) -> None:
    assert _layered(TIMEOUT)[step].complete(REQUEST).model == AZURE


@pytest.mark.parametrize("step", ["intake", "enrichment"], ids=str)
def test_provider_fallback_answers_a_bad_anthropic_key_without_trying_haiku(step: str) -> None:
    clients = fallback_clients_by_step(
        PLAN,
        primary_for_model=lambda m: ScriptedLLM([BAD_KEY], model=m),
        fallback_for_model=lambda _m: ExplodingLLM(),
        fallback_model=HAIKU,
        provider_fallback=ScriptedLLM(["{}"], model=AZURE),
    )

    assert clients[step].complete(REQUEST).model == AZURE


def test_haiku_answers_before_the_provider_fallback_is_tried() -> None:
    clients = fallback_clients_by_step(
        PLAN,
        primary_for_model=lambda m: ScriptedLLM([TIMEOUT], model=m),
        fallback_for_model=lambda m: ScriptedLLM(["{}"], model=m),
        fallback_model=HAIKU,
        provider_fallback=ExplodingLLM(),
    )

    assert clients["intake"].complete(REQUEST).model == HAIKU


def test_provider_fallback_works_without_a_model_fallback() -> None:
    clients = _layered(BAD_KEY, fallback_model=None)

    assert clients["enrichment"].complete(REQUEST).model == AZURE


@pytest.mark.parametrize("step", ["risk_scoring", "recommendation"], ids=str)
def test_judgement_step_never_falls_back_to_another_provider(step: str) -> None:
    with pytest.raises(ProviderUnavailableError):
        _layered(BAD_KEY)[step].complete(REQUEST)


def test_without_any_fallback_every_step_gets_its_planned_client() -> None:
    clients = fallback_clients_by_step(
        PLAN,
        primary_for_model=lambda m: ScriptedLLM(["{}"], model=m),
        fallback_for_model=lambda m: ScriptedLLM(["{}"], model=m),
        fallback_model=None,
    )

    assert not any(isinstance(client, FallbackLLM) for client in clients.values())
