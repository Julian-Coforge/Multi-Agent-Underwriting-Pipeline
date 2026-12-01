"""Intake and enrichment connected through the orchestrator, with every call traced.

Real orchestrator, real tracer and mock data sources; only the model is scripted.
"""

import contextlib
from typing import Any

import pytest

from tests.fakes import FakeClock, InMemoryTraceSink, RecordingSleeper, ScriptedLLM
from tests.samples import ENRICHMENT_REPLY, INTAKE_REPLY, NATIONAL_ID, RAW_APPLICATION
from underwriting.adapters.mock_sources import (
    InMemoryClaimsHistory,
    InMemoryCreditBureau,
    InMemoryPropertyData,
)
from underwriting.domain.errors import TransientError
from underwriting.domain.models import EnrichedCase
from underwriting.observability.trace_event import TraceEvent, TraceStatus
from underwriting.observability.tracer import Tracer
from underwriting.pipeline.orchestrator import PipelineDeps, run_intake_and_enrichment
from underwriting.pipeline.retry import StepEscalatedError

REQUIRED_FIELDS = ("agent", "input", "output", "duration_ms", "tokens")
TIMEOUTS = [TransientError("APITimeoutError") for _ in range(3)]


def _deps(llm: ScriptedLLM) -> PipelineDeps:
    return PipelineDeps(
        llm=llm,
        credit_bureau=InMemoryCreditBureau(),
        claims_history=InMemoryClaimsHistory(),
        property_data=InMemoryPropertyData(),
        sleeper=RecordingSleeper(),
    )


def _tracer() -> Tracer:
    return Tracer(InMemoryTraceSink(), FakeClock(), "trace-1", RAW_APPLICATION.application_id)


def _failed_run_tracer() -> Tracer:
    tracer = _tracer()
    deps = _deps(ScriptedLLM([INTAKE_REPLY, *TIMEOUTS]))
    with contextlib.suppress(StepEscalatedError):
        run_intake_and_enrichment(RAW_APPLICATION, deps, tracer)
    return tracer


SUCCESS_TRACER = _tracer()
SUCCESS_CASE: EnrichedCase = run_intake_and_enrichment(
    RAW_APPLICATION, _deps(ScriptedLLM([INTAKE_REPLY, ENRICHMENT_REPLY])), SUCCESS_TRACER
)
FAILED_TRACER = _failed_run_tracer()
ALL_EVENTS = SUCCESS_TRACER.events + FAILED_TRACER.events


# ---------- handoff ----------
def test_pipeline_enriches_the_profile_intake_produced() -> None:
    assert SUCCESS_CASE.profile.national_id == NATIONAL_ID


def test_pipeline_enrichment_uses_mock_credit_record() -> None:
    assert SUCCESS_CASE.credit.credit_band == "A"


# ---------- trace shape ----------
def test_trace_has_one_span_per_agent_in_order() -> None:
    agents = [event.agent for event in SUCCESS_TRACER.events]

    assert agents == ["intake_agent", "enrichment_agent"]


def test_trace_enrichment_input_names_intake_as_source() -> None:
    assert SUCCESS_TRACER.events[1].input["source"] == "intake_agent"


def test_trace_spans_share_one_trace_id() -> None:
    assert {event.trace_id for event in SUCCESS_TRACER.events} == {"trace-1"}


def test_trace_contains_no_unmasked_national_id() -> None:
    dumped = "".join(event.model_dump_json() for event in ALL_EVENTS)

    assert NATIONAL_ID not in dumped


@pytest.mark.parametrize(
    "event",
    ALL_EVENTS,
    ids=[f"{e.agent}-{e.status.value}-{i}" for i, e in enumerate(ALL_EVENTS)],
)
def test_every_trace_event_has_all_required_fields(event: TraceEvent) -> None:
    dumped: dict[str, Any] = event.model_dump()

    assert set(REQUIRED_FIELDS) <= dumped.keys()


# ---------- failure ----------
def test_failing_enrichment_traces_each_attempt() -> None:
    statuses = [event.status for event in FAILED_TRACER.events]

    assert statuses == [
        TraceStatus.OK,
        TraceStatus.RETRY,
        TraceStatus.BACKOFF,
        TraceStatus.RETRY,
        TraceStatus.BACKOFF,
        TraceStatus.FAILED,
    ]


def test_failing_enrichment_raises_step_escalated() -> None:
    tracer = Tracer(InMemoryTraceSink(), FakeClock(), "trace-2", "APP-001")
    deps = _deps(ScriptedLLM([INTAKE_REPLY, *TIMEOUTS]))

    with pytest.raises(StepEscalatedError):
        run_intake_and_enrichment(RAW_APPLICATION, deps, tracer)
