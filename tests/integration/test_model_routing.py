"""Mixed model routing through the real orchestrator, tracer and fault injection (M9)."""

from tests.fakes import FakeClock, InMemoryTraceSink, RecordingSleeper, ReplyByStepLLM
from tests.samples import (
    ENRICHMENT_REPLY,
    INTAKE_REPLY,
    RAW_APPLICATION,
    RECOMMENDATION_REPLY,
    RISK_REPLY,
)
from underwriting.adapters.fault_injection import FaultInjectingLLM
from underwriting.adapters.mock_sources import (
    InMemoryClaimsHistory,
    InMemoryCreditBureau,
    InMemoryPropertyData,
)
from underwriting.adapters.model_router import routed_llm
from underwriting.model_routing import HAIKU, OPUS, resolve_routing
from underwriting.observability.pricing import call_cost_usd
from underwriting.observability.trace_event import TraceEvent
from underwriting.observability.tracer import Tracer
from underwriting.pipeline.orchestrator import PipelineDeps, run_case
from underwriting.ports import LLMClient

REPLIES = {
    "intake": INTAKE_REPLY,
    "enrichment": ENRICHMENT_REPLY,
    "risk_scoring": RISK_REPLY,
    "recommendation": RECOMMENDATION_REPLY,
}


def _mixed_llm() -> LLMClient:
    return routed_llm(resolve_routing(OPUS, "mixed"), lambda m: ReplyByStepLLM(REPLIES, model=m))


def _events(llm: LLMClient) -> tuple[TraceEvent, ...]:
    tracer = Tracer(InMemoryTraceSink(), FakeClock(), "trace-1", RAW_APPLICATION.application_id)
    deps = PipelineDeps(
        llm=llm,
        credit_bureau=InMemoryCreditBureau(),
        claims_history=InMemoryClaimsHistory(),
        property_data=InMemoryPropertyData(),
        sleeper=RecordingSleeper(),
    )
    run_case(RAW_APPLICATION, deps, tracer)
    return tracer.events


MIXED_EVENTS = _events(_mixed_llm())


def test_mixed_routing_traces_planned_model_for_each_agent() -> None:
    assert [e.model for e in MIXED_EVENTS] == [HAIKU, HAIKU, OPUS, OPUS]


def test_mixed_routing_prices_each_span_on_its_own_model() -> None:
    # ReplyByStepLLM reports 700 input and 200 output tokens per call.
    assert MIXED_EVENTS[0].cost_usd == round(call_cost_usd(HAIKU, 700, 200), 6)


def test_mixed_routing_still_reaches_a_decision() -> None:
    assert (MIXED_EVENTS[-1].output or {}).get("decision") == "approve"


def test_fault_injection_wraps_routed_model_and_still_recovers() -> None:
    events = _events(FaultInjectingLLM(_mixed_llm(), {"intake": 1}))

    assert [(e.agent, e.attempt, e.model) for e in events[:3]] == [
        ("intake_agent", 1, None),
        ("orchestrator", 1, None),
        ("intake_agent", 2, HAIKU),
    ]
