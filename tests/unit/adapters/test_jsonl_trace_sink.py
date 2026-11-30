"""The JSONL sink appends one line per event to the case's file."""

from datetime import UTC, datetime
from pathlib import Path

from underwriting.adapters.jsonl_trace_sink import JsonlTraceSink
from underwriting.observability.trace_event import TokenUsage, TraceEvent, TraceStatus

EVENT = TraceEvent(
    trace_id="trace-1",
    case_id="APP-001",
    span_id="01",
    step="intake",
    agent="intake_agent",
    attempt=1,
    status=TraceStatus.OK,
    input={},
    output={},
    duration_ms=1.0,
    tokens=TokenUsage.of(1, 1),
    cost_usd=0.0,
    model="claude-opus-5-5",
    prompt_version="intake_v1",
    error=None,
    timestamp=datetime(2026, 12, 1, tzinfo=UTC),
)


def test_jsonl_sink_writes_file_named_after_case(tmp_path: Path) -> None:
    JsonlTraceSink(tmp_path).emit(EVENT)

    assert (tmp_path / "APP-001.jsonl").exists()


def test_jsonl_sink_creates_missing_directory(tmp_path: Path) -> None:
    JsonlTraceSink(tmp_path / "traces").emit(EVENT)

    assert (tmp_path / "traces" / "APP-001.jsonl").exists()


def test_jsonl_sink_line_parses_back_to_the_event(tmp_path: Path) -> None:
    JsonlTraceSink(tmp_path).emit(EVENT)

    line = (tmp_path / "APP-001.jsonl").read_text().splitlines()[0]

    assert TraceEvent.model_validate_json(line) == EVENT


def test_jsonl_sink_appends_rather_than_overwrites(tmp_path: Path) -> None:
    sink = JsonlTraceSink(tmp_path)
    sink.emit(EVENT)
    sink.emit(EVENT)

    lines = (tmp_path / "APP-001.jsonl").read_text().splitlines()

    assert len(lines) == 2


def test_jsonl_sink_path_for_names_case_file(tmp_path: Path) -> None:
    assert JsonlTraceSink(tmp_path).path_for("APP-002") == tmp_path / "APP-002.jsonl"
