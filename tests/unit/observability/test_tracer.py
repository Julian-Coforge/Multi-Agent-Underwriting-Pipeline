"""The tracer emits one complete event per agent attempt, on success and on failure."""

import contextlib
from typing import Any

import pytest

from tests.fakes import FakeClock, InMemoryTraceSink, ScriptedLLM
from underwriting.domain.errors import PermanentError, TransientError, UnderwritingError
from underwriting.observability.trace_event import TraceEvent, TraceStatus
from underwriting.observability.tracer import Tracer
from underwriting.ports import LLMClient, LLMRequest, LLMResponse

REQUEST = LLMRequest(system="s", user="u", output_schema={}, prompt_version="demo_v1")


def _call_once(llm: LLMClient) -> str:
    return llm.complete(REQUEST).content


def _call_then_fail(llm: LLMClient) -> str:
    llm.complete(REQUEST)
    raise TransientError("model output failed validation")


def _summary(content: str) -> dict[str, Any]:
    return {"content": content}


def _tracer(sink: InMemoryTraceSink | None = None) -> Tracer:
    return Tracer(sink or InMemoryTraceSink(), FakeClock(tick_ms=250.0), "trace-1", "APP-001")


def _span(tracer: Tracer, llm: LLMClient, run: Any = _call_once, step: str = "intake") -> str:
    result: str = tracer.span(
        step=step,
        agent=f"{step}_agent",
        llm=llm,
        run=run,
        input_summary={"source": "applicant"},
        summarise=_summary,
    )
    return result


def _ok_event() -> TraceEvent:
    tracer = _tracer()
    _span(tracer, ScriptedLLM(["{}"], input_tokens=712, output_tokens=214))
    return tracer.events[0]


def _failed_event(llm: LLMClient, run: Any) -> TraceEvent:
    tracer = _tracer()
    with contextlib.suppress(TransientError):
        _span(tracer, llm, run)
    return tracer.events[0]


# ---------- successful span ----------
def test_span_returns_the_agent_result() -> None:
    assert _span(_tracer(), ScriptedLLM(["reply"])) == "reply"


def test_span_success_records_ok_status() -> None:
    assert _ok_event().status is TraceStatus.OK


def test_span_records_agent_name() -> None:
    assert _ok_event().agent == "intake_agent"


def test_span_records_input_summary() -> None:
    assert _ok_event().input == {"source": "applicant"}


def test_span_records_summarised_output() -> None:
    assert _ok_event().output == {"content": "{}"}


def test_span_duration_comes_from_injected_clock() -> None:
    assert _ok_event().duration_ms == 250.0


def test_span_records_token_counts() -> None:
    assert (_ok_event().tokens.input, _ok_event().tokens.output) == (712, 214)


def test_span_records_cost_of_the_call() -> None:
    assert _ok_event().cost_usd == 0.007128


def test_span_records_model_and_prompt_version() -> None:
    assert (_ok_event().model, _ok_event().prompt_version) == ("claude-opus-5-5", "demo_v1")


def test_span_records_trace_and_case_ids() -> None:
    assert (_ok_event().trace_id, _ok_event().case_id) == ("trace-1", "APP-001")


def test_span_emits_event_to_sink() -> None:
    sink = InMemoryTraceSink()
    tracer = _tracer(sink)

    _span(tracer, ScriptedLLM(["{}"]))

    assert sink.events == list(tracer.events)


def test_span_ids_number_spans_in_order() -> None:
    tracer = _tracer()
    _span(tracer, ScriptedLLM(["{}"]), step="intake")
    _span(tracer, ScriptedLLM(["{}"]), step="enrichment")

    span_ids = [event.span_id for event in tracer.events]

    assert span_ids == ["01", "02"]


# ---------- failed span ----------
def test_span_failure_reraises_the_error() -> None:
    with pytest.raises(TransientError):
        _span(_tracer(), ScriptedLLM([TransientError("APITimeoutError")]))


def test_span_failure_records_failed_status() -> None:
    event = _failed_event(ScriptedLLM([TransientError("APITimeoutError")]), _call_once)

    assert event.status is TraceStatus.FAILED


def test_span_failure_records_error_class_and_message() -> None:
    event = _failed_event(ScriptedLLM([TransientError("APITimeoutError")]), _call_once)

    assert event.error == "TransientError: APITimeoutError"


def test_span_failure_has_no_output() -> None:
    event = _failed_event(ScriptedLLM([TransientError("APITimeoutError")]), _call_once)

    assert event.output is None


def test_span_failure_before_any_response_records_zero_tokens() -> None:
    event = _failed_event(ScriptedLLM([TransientError("APITimeoutError")]), _call_once)

    assert event.tokens.total == 0


def test_span_failure_before_any_response_has_no_model() -> None:
    event = _failed_event(ScriptedLLM([TransientError("APITimeoutError")]), _call_once)

    assert event.model is None


def test_span_failure_before_any_response_still_records_prompt_version() -> None:
    event = _failed_event(ScriptedLLM([TransientError("APITimeoutError")]), _call_once)

    assert event.prompt_version == "demo_v1"


def test_span_failure_after_a_response_keeps_paid_tokens() -> None:
    event = _failed_event(ScriptedLLM(["{}"], input_tokens=500, output_tokens=50), _call_then_fail)

    assert event.tokens.total == 550


# ---------- retries and escalation (M7) ----------
def _retryable_event(error: Exception) -> TraceEvent:
    tracer = _tracer()

    def fail(llm: LLMClient) -> str:
        raise error

    with contextlib.suppress(UnderwritingError):
        tracer.span(
            step="risk_scoring",
            agent="risk_scoring_agent",
            llm=ScriptedLLM([]),
            run=fail,
            input_summary={},
            summarise=_summary,
            attempt=1,
            retry_follows=True,
        )
    return tracer.events[0]


def _escalation_event() -> TraceEvent:
    tracer = _tracer()
    tracer.record_escalation("risk_scoring", 3, "TransientError: APITimeoutError")
    return tracer.events[0]


ESCALATION_EVENT = _escalation_event()


def test_transient_failure_with_retry_following_is_marked_retry() -> None:
    assert _retryable_event(TransientError("timeout")).status is TraceStatus.RETRY


def test_permanent_failure_is_failed_even_if_retries_remain() -> None:
    assert _retryable_event(PermanentError("bad request")).status is TraceStatus.FAILED


def test_escalation_event_is_marked_escalated() -> None:
    assert ESCALATION_EVENT.status is TraceStatus.ESCALATED


def test_escalation_event_comes_from_the_orchestrator() -> None:
    assert ESCALATION_EVENT.agent == "orchestrator"


def test_escalation_event_input_names_failed_step_and_attempts() -> None:
    assert ESCALATION_EVENT.input == {"failed_step": "risk_scoring", "attempts": 3}


def test_escalation_event_output_is_refer_to_human() -> None:
    assert ESCALATION_EVENT.output == {"decision": "refer_to_human"}


def test_escalation_event_costs_nothing() -> None:
    assert ESCALATION_EVENT.cost_usd == 0.0


def test_escalation_event_carries_the_error() -> None:
    assert ESCALATION_EVENT.error == "TransientError: APITimeoutError"


def test_escalation_event_is_emitted_to_sink() -> None:
    sink = InMemoryTraceSink()

    _tracer(sink).record_escalation("intake", 1, "PermanentError: bad")

    assert len(sink.events) == 1


# ---------- backoff: waits count in case latency ----------
def _backoff_event() -> TraceEvent:
    tracer = _tracer()
    tracer.record_backoff("risk_scoring", 2, 1.0)
    return tracer.events[0]


BACKOFF_EVENT = _backoff_event()


def test_backoff_event_has_backoff_status() -> None:
    assert BACKOFF_EVENT.status is TraceStatus.BACKOFF


def test_backoff_event_duration_is_the_wait_in_milliseconds() -> None:
    assert BACKOFF_EVENT.duration_ms == 1000.0


def test_backoff_event_names_the_failed_attempt() -> None:
    assert BACKOFF_EVENT.attempt == 2


def test_backoff_event_is_by_the_orchestrator_at_no_cost() -> None:
    assert (BACKOFF_EVENT.agent, BACKOFF_EVENT.cost_usd, BACKOFF_EVENT.tokens.total) == (
        "orchestrator",
        0.0,
        0,
    )


def test_backoff_event_is_emitted_to_sink() -> None:
    sink = InMemoryTraceSink()

    _tracer(sink).record_backoff("intake", 1, 0.5)

    assert len(sink.events) == 1


# ---------- model fallback (M13) ----------
FALLBACK_REASON = "claude-opus-5-5 failed: TransientError: APITimeoutError"


class _FellBackLLM:
    """Answers like a fallback model that stepped in for a failed planned model."""

    def complete(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(
            content="{}",
            input_tokens=700,
            output_tokens=200,
            model="claude-haiku-5-5",
            fallback_from=FALLBACK_REASON,
        )


def test_span_records_fallback_reason() -> None:
    tracer = _tracer()
    _span(tracer, _FellBackLLM())

    assert tracer.events[0].fallback_from == FALLBACK_REASON


def test_span_records_the_fallback_model_as_the_model() -> None:
    tracer = _tracer()
    _span(tracer, _FellBackLLM())

    assert tracer.events[0].model == "claude-haiku-5-5"


def test_span_without_fallback_records_no_fallback_reason() -> None:
    assert _ok_event().fallback_from is None


def test_failed_span_without_response_records_no_fallback_reason() -> None:
    event = _failed_event(ScriptedLLM([TransientError("timeout")]), _call_once)

    assert event.fallback_from is None
