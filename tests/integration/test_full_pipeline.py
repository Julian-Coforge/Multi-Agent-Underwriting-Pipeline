"""All four agents through the real orchestrator and tracer; only the model is scripted."""

import pytest

from tests.fakes import FakeClock, InMemoryTraceSink, RecordingSleeper, ScriptedLLM
from tests.samples import (
    ENRICHMENT_REPLY,
    FULL_PIPELINE_SCRIPT,
    INTAKE_REPLY,
    NATIONAL_ID,
    RAW_APPLICATION,
    RECOMMENDATION_REPLY,
    RISK_REPLY,
    SECOND_APPLICATION,
    SECOND_INTAKE_REPLY,
)
from underwriting.adapters.mock_sources import (
    InMemoryClaimsHistory,
    InMemoryCreditBureau,
    InMemoryPropertyData,
)
from underwriting.domain.models import CaseResult, Decision, RawApplication
from underwriting.observability.trace_event import TraceEvent, TraceStatus
from underwriting.observability.tracer import Tracer
from underwriting.pipeline.orchestrator import PipelineDeps, run_case

AGENTS_IN_ORDER = ["intake_agent", "enrichment_agent", "risk_scoring_agent", "recommendation_agent"]
REQUIRED_FIELDS = ("agent", "input", "output", "duration_ms", "tokens")
POLICY_BREAKING_DENIAL = '{"decision": "deny", "rationale": "No reason."}'


def _deps(llm: ScriptedLLM) -> PipelineDeps:
    return PipelineDeps(
        llm=llm,
        credit_bureau=InMemoryCreditBureau(),
        claims_history=InMemoryClaimsHistory(),
        property_data=InMemoryPropertyData(),
        sleeper=RecordingSleeper(),
    )


def _tracer(application: RawApplication, trace_id: str = "trace-1") -> Tracer:
    return Tracer(InMemoryTraceSink(), FakeClock(), trace_id, application.application_id)


POLICY_BREAKING_SCRIPT: list[str | Exception] = [
    INTAKE_REPLY,
    ENRICHMENT_REPLY,
    RISK_REPLY,
    *[POLICY_BREAKING_DENIAL] * 3,
]


def _failed_run_tracer() -> Tracer:
    tracer = _tracer(RAW_APPLICATION)
    run_case(RAW_APPLICATION, _deps(ScriptedLLM(POLICY_BREAKING_SCRIPT)), tracer)
    return tracer


TRACER = _tracer(RAW_APPLICATION)
RESULT: CaseResult = run_case(RAW_APPLICATION, _deps(ScriptedLLM(FULL_PIPELINE_SCRIPT)), TRACER)
FAILED_TRACER = _failed_run_tracer()
ALL_EVENTS = TRACER.events + FAILED_TRACER.events

# Context bleed: two different cases, one after the other, sharing one model client.
SHARED_LLM = ScriptedLLM(
    [*FULL_PIPELINE_SCRIPT, SECOND_INTAKE_REPLY, ENRICHMENT_REPLY, RISK_REPLY, RECOMMENDATION_REPLY]
)
run_case(RAW_APPLICATION, _deps(SHARED_LLM), _tracer(RAW_APPLICATION))
SECOND_TRACER = _tracer(SECOND_APPLICATION, "trace-2")
SECOND_RESULT = run_case(SECOND_APPLICATION, _deps(SHARED_LLM), SECOND_TRACER)
SECOND_CASE_PROMPTS = "".join(request.user for request in SHARED_LLM.requests[4:])


# ---------- outcome ----------
def test_run_case_returns_the_recommendation_decision() -> None:
    assert RESULT.decision is Decision.APPROVE


def test_run_case_result_carries_the_application_id() -> None:
    assert RESULT.application_id == "APP-001"


def test_run_case_success_has_no_escalation() -> None:
    assert RESULT.escalation is None


# ---------- wiring and trace ----------
def test_trace_has_four_spans_in_pipeline_order() -> None:
    assert [event.agent for event in TRACER.events] == AGENTS_IN_ORDER


@pytest.mark.parametrize(
    ("span", "source"),
    [(0, "applicant"), (1, "intake_agent"), (2, "enrichment_agent"), (3, "risk_scoring_agent")],
    ids=["intake", "enrichment", "risk_scoring", "recommendation"],
)
def test_each_span_input_names_the_previous_agent(span: int, source: str) -> None:
    assert TRACER.events[span].input["source"] == source


def test_recommendation_input_shows_the_enriched_case_it_received() -> None:
    # The recommendation agent receives the assessment and the enriched case.
    assert TRACER.events[3].input["enriched_case"]["source"] == "enrichment_agent"


def test_recommendation_input_shows_conflicts_from_enrichment() -> None:
    assert "conflicts_with_declared" in TRACER.events[3].input["enriched_case"]


def test_risk_score_reaches_recommendation_input() -> None:
    assert TRACER.events[3].input["risk_score"] == 0.15


def test_trace_contains_no_unmasked_national_id() -> None:
    assert NATIONAL_ID not in "".join(event.model_dump_json() for event in ALL_EVENTS)


@pytest.mark.parametrize(
    "event",
    ALL_EVENTS,
    ids=[f"{e.agent}-{e.status.value}-{i}" for i, e in enumerate(ALL_EVENTS)],
)
def test_every_trace_event_has_all_required_fields(event: TraceEvent) -> None:
    assert set(REQUIRED_FIELDS) <= event.model_dump().keys()


# ---------- a recommendation that keeps breaking policy is escalated ----------
def test_policy_breaking_recommendation_ends_with_escalation_event() -> None:
    assert FAILED_TRACER.events[-1].status is TraceStatus.ESCALATED


def test_policy_breaking_recommendation_is_referred_to_human() -> None:
    llm = ScriptedLLM(POLICY_BREAKING_SCRIPT)

    result = run_case(RAW_APPLICATION, _deps(llm), _tracer(RAW_APPLICATION))

    assert result.decision is Decision.REFER_TO_HUMAN


# ---------- context bleed: nothing leaks from one case to the next ----------
def test_second_case_result_is_for_the_second_application() -> None:
    assert SECOND_RESULT.application_id == "APP-002"


def test_second_case_trace_contains_no_first_case_id() -> None:
    assert "APP-001" not in "".join(e.model_dump_json() for e in SECOND_TRACER.events)


def test_second_case_trace_contains_no_first_applicant_identifier() -> None:
    assert "6789" not in "".join(e.model_dump_json() for e in SECOND_TRACER.events)


def test_second_case_prompts_contain_no_first_applicant_data() -> None:
    assert "Priya" not in SECOND_CASE_PROMPTS
