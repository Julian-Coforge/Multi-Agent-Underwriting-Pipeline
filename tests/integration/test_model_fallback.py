"""Model fallback through the real orchestrator, tracer and fault injection (M13).

The planned model times out; the fallback model answers in the same attempt, so the
step succeeds without a retry, and the trace records which model answered and why.
"""

from tests.fakes import FakeClock, InMemoryTraceSink, RecordingSleeper, ReplyByStepLLM
from tests.samples import (
    ENRICHMENT_REPLY,
    INTAKE_REPLY,
    RAW_APPLICATION,
    RECOMMENDATION_REPLY,
    RISK_REPLY,
)
from underwriting.adapters.fallback_llm import with_fallback
from underwriting.adapters.fault_injection import FaultInjectingLLM
from underwriting.adapters.mock_sources import (
    InMemoryClaimsHistory,
    InMemoryCreditBureau,
    InMemoryPropertyData,
)
from underwriting.adapters.model_router import routed_llm
from underwriting.model_routing import HAIKU, OPUS, resolve_routing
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


def _model(model: str) -> LLMClient:
    return ReplyByStepLLM(REPLIES, model=model)


def _events(faults: dict[str, int]) -> tuple[TraceEvent, ...]:
    """All agents planned on Opus; ``faults`` time out Opus calls; Haiku is the fallback."""
    llm = routed_llm(
        resolve_routing(OPUS),
        with_fallback(
            primary_for_model=lambda m: FaultInjectingLLM(_model(m), faults),
            fallback_for_model=_model,
            fallback_model=HAIKU,
        ),
    )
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


RISK_TIMES_OUT_ONCE = _events({"risk_scoring": 1})


def test_fallback_keeps_one_span_per_agent() -> None:
    assert len(RISK_TIMES_OUT_ONCE) == 4


def test_fallback_answers_the_failed_step() -> None:
    assert [e.model for e in RISK_TIMES_OUT_ONCE] == [OPUS, OPUS, HAIKU, OPUS]


def test_fallback_span_records_why_the_planned_model_did_not_answer() -> None:
    assert (RISK_TIMES_OUT_ONCE[2].fallback_from or "").startswith(f"{OPUS} failed: injected fault")


def test_spans_answered_by_the_planned_model_record_no_fallback() -> None:
    assert RISK_TIMES_OUT_ONCE[3].fallback_from is None


def test_fallback_still_reaches_a_decision() -> None:
    assert (RISK_TIMES_OUT_ONCE[-1].output or {}).get("decision") == "approve"


def test_each_faulted_step_falls_back_on_its_own() -> None:
    events = _events({"risk_scoring": 1, "recommendation": 1})

    assert [e.model for e in events] == [OPUS, OPUS, HAIKU, HAIKU]
