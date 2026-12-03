"""Code-controlled orchestration: the fixed order of agents, each call traced and retried.

``run_case`` runs all four agents in order. The orchestrator passes each agent's
output to the next as a frozen message (ADR-0001), wraps every attempt in a tracer
span, retries transient failures, and escalates a step that cannot succeed. Agents
know nothing of tracing, retries or escalation.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from underwriting.agents.enrichment import enrichment_agent
from underwriting.agents.intake import intake_agent
from underwriting.agents.recommendation import recommendation_agent
from underwriting.agents.risk_scoring import risk_scoring_agent
from underwriting.domain.models import (
    ApplicantProfile,
    CaseResult,
    Decision,
    EnrichedCase,
    Escalation,
    RawApplication,
    Recommendation,
    RiskAssessment,
)
from underwriting.observability.summaries import (
    summarise_application,
    summarise_assessment,
    summarise_enriched_case,
    summarise_profile,
    summarise_recommendation,
)
from underwriting.observability.tracer import Tracer
from underwriting.pipeline.retry import RetryPolicy, StepEscalatedError, call_with_retry
from underwriting.ports import ClaimsHistory, CreditBureau, LLMClient, PropertyData, Sleeper


@dataclass(frozen=True, slots=True)
class PipelineDeps:
    """Every external dependency the pipeline needs, injected as ports."""

    llm: LLMClient
    credit_bureau: CreditBureau
    claims_history: ClaimsHistory
    property_data: PropertyData
    sleeper: Sleeper
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)


class _TracedSleeper:
    """Records each backoff wait in the trace before sleeping, so latency includes it."""

    def __init__(self, inner: Sleeper, tracer: Tracer, step: str) -> None:
        self._inner = inner
        self._tracer = tracer
        self._step = step
        self._waits = 0

    def sleep(self, seconds: float) -> None:
        self._waits += 1
        self._tracer.record_backoff(self._step, self._waits, seconds)
        self._inner.sleep(seconds)


def _traced_step[T](
    *,
    step: str,
    deps: PipelineDeps,
    tracer: Tracer,
    run: Callable[[LLMClient], T],
    input_summary: Mapping[str, Any],
    summarise: Callable[[T], dict[str, Any]],
) -> T:
    """One step: each attempt is its own trace span; failures retry, then escalate."""
    return call_with_retry(
        lambda attempt, retry_follows: tracer.span(
            step=step,
            agent=f"{step}_agent",
            llm=deps.llm,
            run=run,
            input_summary=input_summary,
            summarise=summarise,
            attempt=attempt,
            retry_follows=retry_follows,
        ),
        step,
        deps.retry_policy,
        _TracedSleeper(deps.sleeper, tracer, step),
    )


def run_intake(application: RawApplication, deps: PipelineDeps, tracer: Tracer) -> ApplicantProfile:
    """Intake step: returns a profile.

    Raises ``StepEscalatedError`` if intake cannot succeed.
    """
    return _traced_step(
        step="intake",
        deps=deps,
        tracer=tracer,
        run=lambda llm: intake_agent(application, llm),
        input_summary={"source": "applicant", **summarise_application(application)},
        summarise=summarise_profile,
    )


def run_enrichment(profile: ApplicantProfile, deps: PipelineDeps, tracer: Tracer) -> EnrichedCase:
    """Enrichment step: returns an enriched case.

    Raises ``StepEscalatedError`` if enrichment cannot succeed.
    """
    return _traced_step(
        step="enrichment",
        deps=deps,
        tracer=tracer,
        run=lambda llm: enrichment_agent(
            profile, llm, deps.credit_bureau, deps.claims_history, deps.property_data
        ),
        input_summary={"source": "intake_agent", **summarise_profile(profile)},
        summarise=summarise_enriched_case,
    )


def run_risk_scoring(case: EnrichedCase, deps: PipelineDeps, tracer: Tracer) -> RiskAssessment:
    """Risk scoring step: returns a risk assessment.

    Raises ``StepEscalatedError`` if risk scoring cannot succeed.
    """
    return _traced_step(
        step="risk_scoring",
        deps=deps,
        tracer=tracer,
        run=lambda llm: risk_scoring_agent(case, llm),
        input_summary={"source": "enrichment_agent", **summarise_enriched_case(case)},
        summarise=summarise_assessment,
    )


def run_recommendation(
    assessment: RiskAssessment, case: EnrichedCase, deps: PipelineDeps, tracer: Tracer
) -> Recommendation:
    """Recommendation step: returns a recommendation.

    Raises ``StepEscalatedError`` if recommendation cannot succeed.
    """
    return _traced_step(
        step="recommendation",
        deps=deps,
        tracer=tracer,
        run=lambda llm: recommendation_agent(assessment, case, llm),
        # The agent receives both messages, so the trace input shows both.
        input_summary={
            "source": "risk_scoring_agent",
            **summarise_assessment(assessment),
            "enriched_case": {"source": "enrichment_agent", **summarise_enriched_case(case)},
        },
        summarise=summarise_recommendation,
    )


def run_intake_and_enrichment(
    application: RawApplication, deps: PipelineDeps, tracer: Tracer
) -> EnrichedCase:
    """Intake, then enrichment on intake's output. A step that cannot succeed raises."""
    profile = run_intake(application, deps, tracer)
    return run_enrichment(profile, deps, tracer)


def run_case(application: RawApplication, deps: PipelineDeps, tracer: Tracer) -> CaseResult:
    """Run all four agents in order and return the case outcome. Never raises for a step failure.

    Each local variable below is this case's short-term memory (ADR-0001): it is
    created here, handed forward as a frozen message and discarded on return, so
    nothing can carry over into the next case.

    If any step escalates, the case is referred to a human at once: the later
    agents are never called, so no risk score or decision is invented for a step
    that failed (no silent wrong answer). The escalation is traced.
    """
    try:
        case = run_intake_and_enrichment(application, deps, tracer)
        assessment = run_risk_scoring(case, deps, tracer)
        recommendation = run_recommendation(assessment, case, deps, tracer)
    except StepEscalatedError as escalated:
        tracer.record_escalation(escalated.step, escalated.attempts, escalated.error)
        return CaseResult(
            application_id=application.application_id,
            decision=Decision.REFER_TO_HUMAN,
            escalation=Escalation(
                step=escalated.step, attempts=escalated.attempts, error=escalated.error
            ),
        )
    return CaseResult(
        application_id=application.application_id,
        decision=recommendation.decision,
        recommendation=recommendation,
    )
