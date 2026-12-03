"""Wraps each agent call in a trace span, so agents contain no tracing code.

One ``Tracer`` exists per case (created fresh by the caller, never shared), which
keeps span numbering and collected events scoped to that case.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from underwriting.domain.errors import TransientError
from underwriting.observability.pricing import call_cost_usd
from underwriting.observability.trace_event import TokenUsage, TraceEvent, TraceStatus
from underwriting.observability.usage import UsageRecorder
from underwriting.ports import Clock, LLMClient, TraceSink


@dataclass(frozen=True, slots=True)
class _OpenSpan:
    """What is known when an attempt starts; closed into a ``TraceEvent`` when it ends."""

    step: str
    agent: str
    attempt: int
    input_summary: dict[str, Any]
    recorder: UsageRecorder
    started_at: datetime
    start_ms: float


class Tracer:
    def __init__(self, sink: TraceSink, clock: Clock, trace_id: str, case_id: str) -> None:
        self._sink = sink
        self._clock = clock
        self._trace_id = trace_id
        self._case_id = case_id
        self._events: list[TraceEvent] = []

    @property
    def trace_id(self) -> str:
        return self._trace_id

    @property
    def events(self) -> tuple[TraceEvent, ...]:
        return tuple(self._events)

    def span[T](
        self,
        *,
        step: str,
        agent: str,
        llm: LLMClient,
        run: Callable[[LLMClient], T],
        input_summary: Mapping[str, Any],
        summarise: Callable[[T], dict[str, Any]],
        attempt: int = 1,
        retry_follows: bool = False,
    ) -> T:
        """Run one agent attempt and emit exactly one event for it, whatever happens.

        ``run`` receives a recording wrapper around ``llm`` so the span sees every
        model call the agent makes, including calls whose output later failed
        validation (their tokens were still paid for). An exception is recorded as
        a failed event and then re-raised unchanged: tracing never swallows it. Its
        status is ``retry`` when the caller will try again (``retry_follows``) and the
        error is transient, otherwise ``failed``.
        """
        span = _OpenSpan(
            step=step,
            agent=agent,
            attempt=attempt,
            input_summary=dict(input_summary),
            recorder=UsageRecorder(llm),
            started_at=self._clock.now(),
            start_ms=self._clock.monotonic_ms(),
        )
        try:
            result = run(span.recorder)
        except Exception as error:
            retrying = retry_follows and isinstance(error, TransientError)
            status = TraceStatus.RETRY if retrying else TraceStatus.FAILED
            self._close(span, status, None, f"{type(error).__name__}: {error}")
            raise
        self._close(span, TraceStatus.OK, summarise(result), None)
        return result

    def record_escalation(self, step: str, attempts: int, error: str) -> None:
        """Emit the orchestrator's decision to hand the case to a human.

        It is an event like any other, with every required field present: no model
        call was made, so tokens and cost are zero and there is no model.
        """
        event = TraceEvent(
            trace_id=self._trace_id,
            case_id=self._case_id,
            span_id=f"{len(self._events) + 1:02d}",
            step=step,
            agent="orchestrator",
            attempt=attempts,
            status=TraceStatus.ESCALATED,
            input={"failed_step": step, "attempts": attempts},
            output={"decision": "refer_to_human"},
            duration_ms=0.0,
            tokens=TokenUsage.of(0, 0),
            cost_usd=0.0,
            model=None,
            prompt_version=None,
            error=error,
            timestamp=self._clock.now(),
        )
        self._events.append(event)
        self._sink.emit(event)

    def record_backoff(self, step: str, after_attempt: int, seconds: float) -> None:
        """Emit the wait between two attempts, so case latency includes it.

        Without this event, a retried case's total would be the sum of its model
        calls only, understating latency by the backoff (1.5 s for two retries).
        """
        event = TraceEvent(
            trace_id=self._trace_id,
            case_id=self._case_id,
            span_id=f"{len(self._events) + 1:02d}",
            step=step,
            agent="orchestrator",
            attempt=after_attempt,
            status=TraceStatus.BACKOFF,
            input={"failed_attempt": after_attempt},
            output={"waited_seconds": seconds},
            duration_ms=round(seconds * 1000, 1),
            tokens=TokenUsage.of(0, 0),
            cost_usd=0.0,
            model=None,
            prompt_version=None,
            error=None,
            timestamp=self._clock.now(),
        )
        self._events.append(event)
        self._sink.emit(event)

    def _close(
        self,
        span: _OpenSpan,
        status: TraceStatus,
        output: dict[str, Any] | None,
        error: str | None,
    ) -> None:
        responses = span.recorder.responses
        requests = span.recorder.requests
        event = TraceEvent(
            trace_id=self._trace_id,
            case_id=self._case_id,
            span_id=f"{len(self._events) + 1:02d}",
            step=span.step,
            agent=span.agent,
            attempt=span.attempt,
            status=status,
            input=span.input_summary,
            output=output,
            duration_ms=round(self._clock.monotonic_ms() - span.start_ms, 1),
            tokens=TokenUsage.of(
                sum(response.input_tokens for response in responses),
                sum(response.output_tokens for response in responses),
            ),
            cost_usd=round(
                sum(call_cost_usd(r.model, r.input_tokens, r.output_tokens) for r in responses),
                6,
            ),
            model=responses[-1].model if responses else None,
            fallback_from=responses[-1].fallback_from if responses else None,
            prompt_version=requests[-1].prompt_version if requests else None,
            error=error,
            timestamp=span.started_at,
        )
        self._events.append(event)
        self._sink.emit(event)
