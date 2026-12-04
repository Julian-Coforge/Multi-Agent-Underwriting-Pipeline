"""Model fallback through the real orchestrator, tracer and fault injection (M13).

When the planned model times out on intake or enrichment, the fallback model answers
in the same attempt, so the step succeeds without a retry, and the trace records which
model answered and why. Risk scoring and recommendation never fall back: a transient
failure there is retried on the planned model and then referred to a human.
"""

from tests.fakes import (
    FakeClock,
    InMemoryTraceSink,
    RecordingSleeper,
    ReplyByStepLLM,
    UnavailableLLM,
)
from tests.samples import (
    ENRICHMENT_REPLY,
    INTAKE_REPLY,
    RAW_APPLICATION,
    RECOMMENDATION_REPLY,
    RISK_REPLY,
)
from underwriting.adapters.fallback_llm import fallback_clients_by_step
from underwriting.adapters.fault_injection import FaultInjectingLLM
from underwriting.adapters.mock_sources import (
    InMemoryClaimsHistory,
    InMemoryCreditBureau,
    InMemoryPropertyData,
)
from underwriting.adapters.model_router import ModelRoutingLLM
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
    llm = ModelRoutingLLM(
        fallback_clients_by_step(
            resolve_routing(OPUS),
            primary_for_model=lambda m: FaultInjectingLLM(_model(m), faults),
            fallback_for_model=_model,
            fallback_model=HAIKU,
        )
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


ENRICHMENT_TIMES_OUT_ONCE = _events({"enrichment": 1})
RISK_TIMES_OUT_ONCE = _events({"risk_scoring": 1})
RISK_KEEPS_TIMING_OUT = _events({"risk_scoring": 3})


def test_fallback_keeps_one_span_per_agent() -> None:
    assert len(ENRICHMENT_TIMES_OUT_ONCE) == 4


def test_fallback_answers_the_failed_step() -> None:
    assert [e.model for e in ENRICHMENT_TIMES_OUT_ONCE] == [OPUS, HAIKU, OPUS, OPUS]


def test_fallback_span_records_why_the_planned_model_did_not_answer() -> None:
    reason = ENRICHMENT_TIMES_OUT_ONCE[1].fallback_from or ""

    assert reason.startswith(f"{OPUS} failed: injected fault")


def test_spans_answered_by_the_planned_model_record_no_fallback() -> None:
    assert ENRICHMENT_TIMES_OUT_ONCE[2].fallback_from is None


def test_fallback_still_reaches_a_decision() -> None:
    assert (ENRICHMENT_TIMES_OUT_ONCE[-1].output or {}).get("decision") == "approve"


def test_each_faulted_fallback_step_falls_back_on_its_own() -> None:
    events = _events({"intake": 1, "enrichment": 1})

    assert [e.model for e in events] == [HAIKU, HAIKU, OPUS, OPUS]


# ---------- judgement steps never fall back ----------
def test_risk_scoring_timeout_is_retried_not_sent_to_the_fallback() -> None:
    assert HAIKU not in [e.model for e in RISK_TIMES_OUT_ONCE]


def test_risk_scoring_timeout_costs_a_retry_and_a_backoff() -> None:
    assert len(RISK_TIMES_OUT_ONCE) == 6


def test_risk_scoring_that_keeps_timing_out_is_referred_to_a_human() -> None:
    assert (RISK_KEEPS_TIMING_OUT[-1].output or {}).get("decision") == "refer_to_human"


# ---------- provider fallback (M14): Anthropic unavailable, Azure OpenAI answers ----------
AZURE = "gpt-4.1-mini"


def _outage_events(fallback_model: str | None = HAIKU) -> tuple[TraceEvent, ...]:
    """Every Claude call is rejected (bad key); Azure OpenAI is the provider fallback."""
    llm = ModelRoutingLLM(
        fallback_clients_by_step(
            resolve_routing(OPUS),
            primary_for_model=lambda _m: UnavailableLLM(),
            fallback_for_model=lambda _m: UnavailableLLM(),
            fallback_model=fallback_model,
            provider_fallback=_model(AZURE),
        )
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


ANTHROPIC_DOWN = _outage_events()


def test_provider_outage_intake_and_enrichment_are_answered_by_azure() -> None:
    assert [e.model for e in ANTHROPIC_DOWN[:2]] == [AZURE, AZURE]


def test_provider_outage_span_records_that_anthropic_failed() -> None:
    reason = ANTHROPIC_DOWN[0].fallback_from or ""

    assert reason.startswith("Anthropic failed: AuthenticationError")


def test_provider_outage_risk_scoring_is_not_retried() -> None:
    # intake, enrichment, one failed risk scoring attempt, escalation: no backoff, no retry
    assert len(ANTHROPIC_DOWN) == 4


def test_provider_outage_risk_scoring_is_never_answered_by_azure() -> None:
    assert AZURE not in [e.model for e in ANTHROPIC_DOWN[2:]]


def test_provider_outage_is_referred_to_a_human() -> None:
    assert (ANTHROPIC_DOWN[-1].output or {}).get("decision") == "refer_to_human"


def test_provider_outage_escalation_names_risk_scoring() -> None:
    assert ANTHROPIC_DOWN[-1].step == "risk_scoring"


def test_provider_outage_without_a_model_fallback_still_reaches_azure() -> None:
    assert [e.model for e in _outage_events(fallback_model=None)[:2]] == [AZURE, AZURE]
