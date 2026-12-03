"""The console rendering of a trace shows each span and the case totals."""

from datetime import UTC, datetime

import pytest

from underwriting.observability.trace_event import TokenUsage, TraceEvent, TraceStatus
from underwriting.observability.trace_render import render_trace

OK = TraceEvent(
    trace_id="trace-1",
    case_id="APP-001",
    span_id="01",
    step="intake",
    agent="intake_agent",
    attempt=1,
    status=TraceStatus.OK,
    input={"source": "applicant"},
    output={"coverage_type": "home"},
    duration_ms=1840.0,
    tokens=TokenUsage.of(712, 214),
    cost_usd=0.007128,
    model="claude-opus-5-5",
    prompt_version="intake_v1",
    error=None,
    timestamp=datetime(2026, 12, 1, tzinfo=UTC),
)
FAILED = OK.model_copy(
    update={
        "span_id": "02",
        "step": "enrichment",
        "agent": "enrichment_agent",
        "status": TraceStatus.FAILED,
        "output": None,
        "tokens": TokenUsage.of(0, 0),
        "cost_usd": 0.0,
        "error": "TransientError: APITimeoutError",
        "duration_ms": 160.0,
    }
)

RENDERED = render_trace([OK, FAILED])


@pytest.mark.parametrize(
    "expected",
    [
        "trace trace-1  case APP-001",
        "intake_agent",
        "enrichment_agent",
        "failed",
        'in : {"source": "applicant"}',
        'out: {"coverage_type": "home"}',
        "err: TransientError: APITimeoutError",
        "total  2 spans  2000 ms  tokens in 712 out 214  cost $0.007128",
    ],
    ids=["header", "first_agent", "second_agent", "status", "input", "output", "error", "totals"],
)
def test_render_trace_shows(expected: str) -> None:
    assert expected in RENDERED


def test_render_trace_failed_span_has_no_output_line() -> None:
    assert RENDERED.count("out: ") == 1


def test_render_trace_without_events_says_so() -> None:
    assert render_trace([]) == "(no trace events)"


# ---------- fallback (M13) ----------
FELL_BACK = OK.model_copy(
    update={
        "model": "claude-haiku-5-5",
        "fallback_from": "claude-opus-5-5 failed: TransientError: APITimeoutError",
    }
)


def test_render_trace_shows_fallback_reason_and_answering_model() -> None:
    expected = (
        "fallback: claude-opus-5-5 failed: TransientError: APITimeoutError; "
        "answered by claude-haiku-5-5"
    )

    assert expected in render_trace([FELL_BACK])


def test_render_trace_without_fallback_has_no_fallback_line() -> None:
    assert "fallback:" not in RENDERED
