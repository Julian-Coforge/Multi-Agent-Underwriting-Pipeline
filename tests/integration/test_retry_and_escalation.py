"""Retry then escalate through the real orchestrator: recover, or refer to a human.

Faults come from the same ``FaultInjectingLLM`` the CLI uses, so these tests and
the screenshot runs exercise one code path.
"""

from tests.fakes import (
    FakeClock,
    ForbiddenStepLLM,
    InMemoryTraceSink,
    RecordingSleeper,
    ScriptedLLM,
)
from tests.samples import (
    ENRICHMENT_REPLY,
    FULL_PIPELINE_SCRIPT,
    INTAKE_REPLY,
    RAW_APPLICATION,
)
from underwriting.adapters.fault_injection import FaultInjectingLLM
from underwriting.adapters.mock_sources import (
    InMemoryClaimsHistory,
    InMemoryCreditBureau,
    InMemoryPropertyData,
)
from underwriting.domain.errors import PermanentError
from underwriting.domain.models import CaseResult, Decision, Escalation
from underwriting.observability.trace_event import TraceStatus
from underwriting.observability.tracer import Tracer
from underwriting.pipeline.orchestrator import PipelineDeps, run_case
from underwriting.ports import LLMClient


class _Run:
    """One case run with everything it produced, for assertions."""

    def __init__(self, llm: LLMClient) -> None:
        self.sleeper = RecordingSleeper()
        self.tracer = Tracer(InMemoryTraceSink(), FakeClock(), "trace-1", "APP-001")
        deps = PipelineDeps(
            llm=llm,
            credit_bureau=InMemoryCreditBureau(),
            claims_history=InMemoryClaimsHistory(),
            property_data=InMemoryPropertyData(),
            sleeper=self.sleeper,
        )
        self.result: CaseResult = run_case(RAW_APPLICATION, deps, self.tracer)

    def statuses(self, step: str) -> list[TraceStatus]:
        return [event.status for event in self.tracer.events if event.step == step]


def _faulted(failures: int) -> LLMClient:
    inner = ScriptedLLM(FULL_PIPELINE_SCRIPT)
    return ForbiddenStepLLM(FaultInjectingLLM(inner, {"risk_scoring": failures}), "recommendation")


RECOVERED = _Run(FaultInjectingLLM(ScriptedLLM(FULL_PIPELINE_SCRIPT), {"risk_scoring": 2}))
ESCALATED = _Run(_faulted(3))
PERMANENT = _Run(ScriptedLLM([INTAKE_REPLY, ENRICHMENT_REPLY, PermanentError("bad request")]))


# ---------- transient fault below the limit: the step recovers ----------
def test_recovered_case_reaches_a_decision() -> None:
    assert RECOVERED.result.decision is Decision.APPROVE


def test_recovered_case_has_no_escalation() -> None:
    assert RECOVERED.result.escalation is None


def test_recovered_step_traces_two_retries_then_success() -> None:
    assert RECOVERED.statuses("risk_scoring") == [
        TraceStatus.RETRY,
        TraceStatus.BACKOFF,
        TraceStatus.RETRY,
        TraceStatus.BACKOFF,
        TraceStatus.OK,
    ]


def test_recovered_step_traces_attempt_numbers() -> None:
    attempts = [e.attempt for e in RECOVERED.tracer.events if e.agent == "risk_scoring_agent"]

    assert attempts == [1, 2, 3]


def test_recovery_traces_each_backoff_wait_in_milliseconds() -> None:
    waits = [e.duration_ms for e in RECOVERED.tracer.events if e.status is TraceStatus.BACKOFF]

    assert waits == [500.0, 1000.0]


def test_recovered_case_latency_includes_backoff() -> None:
    # FakeClock: each of 6 model attempts lasts 250 ms; the backoff adds 1500 ms.
    assert sum(e.duration_ms for e in RECOVERED.tracer.events) == 6 * 250.0 + 1500.0


def test_recovery_backs_off_between_attempts() -> None:
    assert RECOVERED.sleeper.waits == [0.5, 1.0]


# ---------- transient fault at the limit: the case is escalated ----------
def test_escalated_case_is_referred_to_human() -> None:
    assert ESCALATED.result.decision is Decision.REFER_TO_HUMAN


def test_escalated_case_records_the_failed_step() -> None:
    expected = Escalation(
        step="risk_scoring",
        attempts=3,
        error="TransientError: injected fault: simulated timeout calling the model (risk_scoring)",
    )

    assert ESCALATED.result.escalation == expected


def test_escalated_case_has_no_recommendation() -> None:
    assert ESCALATED.result.recommendation is None


def test_escalated_case_never_calls_recommendation() -> None:
    assert "recommendation" not in {event.step for event in ESCALATED.tracer.events}


def test_escalated_step_traces_retry_retry_failed() -> None:
    expected = [
        TraceStatus.RETRY,
        TraceStatus.BACKOFF,
        TraceStatus.RETRY,
        TraceStatus.BACKOFF,
        TraceStatus.FAILED,
        TraceStatus.ESCALATED,
    ]

    assert ESCALATED.statuses("risk_scoring") == expected


def test_escalation_is_the_last_trace_event() -> None:
    assert ESCALATED.tracer.events[-1].agent == "orchestrator"


def test_escalated_trace_contains_no_risk_score() -> None:
    outputs = "".join(str(event.output) for event in ESCALATED.tracer.events)

    assert "risk_score" not in outputs


# ---------- permanent error: escalated at once, never retried ----------
def test_permanent_error_escalates_after_one_attempt() -> None:
    assert PERMANENT.result.escalation is not None


def test_permanent_error_attempts_once() -> None:
    assert PERMANENT.statuses("risk_scoring") == [TraceStatus.FAILED, TraceStatus.ESCALATED]


def test_permanent_error_is_never_waited_on() -> None:
    assert PERMANENT.sleeper.waits == []
