"""Failures from outside the model fault injector: the real SDK, a data source, a bug.

A real SDK timeout raised at the HTTP layer, a data source timing out mid-enrichment,
and an unclassified exception: each must end with the case referred to a human,
never with ``run_case`` raising.
"""

import anthropic
import httpx2

from tests.fakes import (
    BrokenLLM,
    FakeClock,
    FlakyCreditBureau,
    InMemoryTraceSink,
    RecordingSleeper,
    ScriptedLLM,
)
from tests.samples import FULL_PIPELINE_SCRIPT, RAW_APPLICATION
from underwriting.adapters.anthropic_llm import AnthropicLLM
from underwriting.adapters.mock_sources import (
    InMemoryClaimsHistory,
    InMemoryCreditBureau,
    InMemoryPropertyData,
)
from underwriting.domain.models import CaseResult, Decision, Escalation
from underwriting.observability.trace_event import TraceEvent, TraceStatus
from underwriting.observability.tracer import Tracer
from underwriting.pipeline.orchestrator import PipelineDeps, run_case
from underwriting.ports import CreditBureau, LLMClient, PropertyData


class _Run:
    def __init__(
        self,
        llm: LLMClient,
        credit_bureau: CreditBureau | None = None,
        property_data: PropertyData | None = None,
    ) -> None:
        self.sleeper = RecordingSleeper()
        self.tracer = Tracer(InMemoryTraceSink(), FakeClock(), "trace-1", "APP-001")
        deps = PipelineDeps(
            llm=llm,
            credit_bureau=credit_bureau or InMemoryCreditBureau(),
            claims_history=InMemoryClaimsHistory(),
            property_data=property_data or InMemoryPropertyData(),
            sleeper=self.sleeper,
        )
        self.result: CaseResult = run_case(RAW_APPLICATION, deps, self.tracer)

    def events(self, step: str) -> list[TraceEvent]:
        """The agent's own attempt events for a step (not the orchestrator's escalation)."""
        return [
            event
            for event in self.tracer.events
            if event.step == step and event.agent != "orchestrator"
        ]


def _escalation(run: _Run) -> Escalation:
    if run.result.escalation is None:
        raise ValueError("expected the case to be escalated")
    return run.result.escalation


def _timing_out_sdk() -> LLMClient:
    """The real Anthropic SDK and adapter, with an HTTP layer that always times out."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("simulated read timeout", request=request)

    http_client = httpx2.Client(transport=httpx2.MockTransport(handler))
    client = anthropic.Anthropic(api_key="test-key", max_retries=0, http_client=http_client)
    return AnthropicLLM(client, model="claude-opus-5-5")


SDK_TIMEOUT = _Run(_timing_out_sdk())
BUREAU_RECOVERED = _Run(ScriptedLLM(FULL_PIPELINE_SCRIPT), FlakyCreditBureau(failures=1))
BUREAU_ESCALATED = _Run(ScriptedLLM(FULL_PIPELINE_SCRIPT), FlakyCreditBureau(failures=3))
UNCLASSIFIED = _Run(BrokenLLM())


# ---------- a real SDK timeout ----------
def test_real_sdk_timeout_refers_case_to_human() -> None:
    assert SDK_TIMEOUT.result.decision is Decision.REFER_TO_HUMAN


def test_real_sdk_timeout_escalation_names_the_sdk_error() -> None:
    assert "APITimeoutError" in _escalation(SDK_TIMEOUT).error


def test_real_sdk_timeout_is_retried_with_backoff() -> None:
    assert SDK_TIMEOUT.sleeper.waits == [0.5, 1.0]


def test_real_sdk_timeout_traces_retry_retry_failed() -> None:
    assert [e.status for e in SDK_TIMEOUT.events("intake")] == [
        TraceStatus.RETRY,
        TraceStatus.RETRY,
        TraceStatus.FAILED,
    ]


# ---------- a data source times out mid-enrichment ----------
def test_bureau_timeout_once_still_reaches_a_decision() -> None:
    assert BUREAU_RECOVERED.result.decision is Decision.APPROVE


def test_bureau_timeout_once_traces_enrichment_retry_then_ok() -> None:
    assert [e.status for e in BUREAU_RECOVERED.events("enrichment")] == [
        TraceStatus.RETRY,
        TraceStatus.OK,
    ]


def test_bureau_timeout_attempt_costs_no_model_tokens() -> None:
    # The lookup runs before the model call, so the failed attempt never reached the model.
    assert BUREAU_RECOVERED.events("enrichment")[0].tokens.total == 0


def test_bureau_timeout_three_times_escalates_enrichment() -> None:
    assert _escalation(BUREAU_ESCALATED).step == "enrichment"


def test_bureau_timeout_three_times_never_scores_risk() -> None:
    assert BUREAU_ESCALATED.events("risk_scoring") == []


# ---------- an exception nobody classified ----------
def test_unclassified_exception_refers_case_to_human() -> None:
    assert UNCLASSIFIED.result.decision is Decision.REFER_TO_HUMAN


def test_unclassified_exception_is_escalated_as_permanent_without_retry() -> None:
    assert _escalation(UNCLASSIFIED).attempts == 1


def test_unclassified_exception_escalation_names_the_original_error() -> None:
    assert "unclassified KeyError" in _escalation(UNCLASSIFIED).error


# ---------- home cover with no property record ----------
# The sample application is home cover; an empty register has no record for it.
NO_PROPERTY_RECORD = _Run(ScriptedLLM(FULL_PIPELINE_SCRIPT), property_data=InMemoryPropertyData({}))


def test_home_cover_without_property_record_escalates_enrichment_after_one_attempt() -> None:
    escalation = _escalation(NO_PROPERTY_RECORD)

    assert (escalation.step, escalation.attempts) == ("enrichment", 1)


def test_home_cover_without_property_record_never_scores_risk() -> None:
    assert NO_PROPERTY_RECORD.events("risk_scoring") == []
