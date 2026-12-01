"""The trace event schema refuses an event that lacks a required field."""

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from underwriting.observability.trace_event import TokenUsage, TraceEvent

EVENT: dict[str, Any] = {
    "trace_id": "t-1",
    "case_id": "APP-001",
    "span_id": "01",
    "step": "intake",
    "agent": "intake_agent",
    "attempt": 1,
    "status": "ok",
    "input": {"application_id": "APP-001"},
    "output": {"coverage_type": "home"},
    "duration_ms": 1840.0,
    "tokens": {"input": 712, "output": 214, "total": 926},
    "cost_usd": 0.007128,
    "model": "claude-opus-5-5",
    "prompt_version": "intake_v1",
    "error": None,
    "timestamp": datetime(2026, 12, 1, tzinfo=UTC),
}

REQUIRED_FIELDS = ["agent", "input", "output", "duration_ms", "tokens"]


def test_trace_event_valid_event_round_trips_through_json() -> None:
    event = TraceEvent.model_validate(EVENT)

    assert TraceEvent.model_validate_json(event.model_dump_json()) == event


@pytest.mark.parametrize("field", REQUIRED_FIELDS, ids=REQUIRED_FIELDS)
def test_trace_event_missing_required_field_is_rejected(field: str) -> None:
    incomplete = {key: value for key, value in EVENT.items() if key != field}

    with pytest.raises(ValidationError):
        TraceEvent.model_validate(incomplete)


def test_trace_event_unknown_status_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TraceEvent.model_validate({**EVENT, "status": "maybe"})


def test_token_usage_of_computes_total() -> None:
    assert TokenUsage.of(712, 214).total == 926


def test_token_usage_inconsistent_total_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TokenUsage(input=1, output=1, total=5)
