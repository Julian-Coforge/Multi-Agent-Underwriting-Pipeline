"""Code-controlled orchestration: the fixed order of agents, each call traced.

``run_case`` runs all four agents in order. The orchestrator passes each agent's
output to the next as a frozen message (ADR-0001) and wraps every call in a tracer
span; agents know nothing of either.
"""

from dataclasses import dataclass

from underwriting.agents.enrichment import enrichment_agent
from underwriting.agents.intake import intake_agent
from underwriting.agents.recommendation import recommendation_agent
from underwriting.agents.risk_scoring import risk_scoring_agent
from underwriting.domain.models import (
    ApplicantProfile,
    CaseResult,
    EnrichedCase,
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
from underwriting.ports import ClaimsHistory, CreditBureau, LLMClient, PropertyData


@dataclass(frozen=True, slots=True)
class PipelineDeps:
    """Every external dependency the pipeline needs, injected as ports."""

    llm: LLMClient
    credit_bureau: CreditBureau
    claims_history: ClaimsHistory
    property_data: PropertyData


def run_intake(application: RawApplication, deps: PipelineDeps, tracer: Tracer) -> ApplicantProfile:
    return tracer.span(
        step="intake",
        agent="intake_agent",
        llm=deps.llm,
        run=lambda llm: intake_agent(application, llm),
        input_summary={"source": "applicant", **summarise_application(application)},
        summarise=summarise_profile,
    )


def run_enrichment(profile: ApplicantProfile, deps: PipelineDeps, tracer: Tracer) -> EnrichedCase:
    return tracer.span(
        step="enrichment",
        agent="enrichment_agent",
        llm=deps.llm,
        run=lambda llm: enrichment_agent(
            profile, llm, deps.credit_bureau, deps.claims_history, deps.property_data
        ),
        input_summary={"source": "intake_agent", **summarise_profile(profile)},
        summarise=summarise_enriched_case,
    )


def run_risk_scoring(case: EnrichedCase, deps: PipelineDeps, tracer: Tracer) -> RiskAssessment:
    return tracer.span(
        step="risk_scoring",
        agent="risk_scoring_agent",
        llm=deps.llm,
        run=lambda llm: risk_scoring_agent(case, llm),
        input_summary={"source": "enrichment_agent", **summarise_enriched_case(case)},
        summarise=summarise_assessment,
    )


def run_recommendation(
    assessment: RiskAssessment, case: EnrichedCase, deps: PipelineDeps, tracer: Tracer
) -> Recommendation:
    return tracer.span(
        step="recommendation",
        agent="recommendation_agent",
        llm=deps.llm,
        run=lambda llm: recommendation_agent(assessment, case, llm),
        input_summary={"source": "risk_scoring_agent", **summarise_assessment(assessment)},
        summarise=summarise_recommendation,
    )


def run_intake_and_enrichment(
    application: RawApplication, deps: PipelineDeps, tracer: Tracer
) -> EnrichedCase:
    """Intake, then enrichment on intake's output. Errors propagate (retry comes in M7)."""
    profile = run_intake(application, deps, tracer)
    return run_enrichment(profile, deps, tracer)


def run_case(application: RawApplication, deps: PipelineDeps, tracer: Tracer) -> CaseResult:
    """Run all four agents in order and return the case outcome.

    Each local variable below is this case's short-term memory (ADR-0001): it is
    created here, handed forward as a frozen message and discarded on return, so
    nothing can carry over into the next case. Errors propagate for now; M7 turns
    them into a retry and then an escalation.
    """
    case = run_intake_and_enrichment(application, deps, tracer)
    assessment = run_risk_scoring(case, deps, tracer)
    recommendation = run_recommendation(assessment, case, deps, tracer)
    return CaseResult(
        application_id=application.application_id,
        decision=recommendation.decision,
        recommendation=recommendation,
    )
