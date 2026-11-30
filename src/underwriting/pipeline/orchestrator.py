"""Code-controlled orchestration: the fixed order of agents, each call traced.

M3 connects the first two agents. M4 extends this to all four (``run_case``).
The orchestrator passes each agent's output to the next as a frozen message
(ADR-0001) and wraps every call in a tracer span; agents know nothing of either.
"""

from dataclasses import dataclass

from underwriting.agents.enrichment import enrichment_agent
from underwriting.agents.intake import intake_agent
from underwriting.domain.models import ApplicantProfile, EnrichedCase, RawApplication
from underwriting.observability.summaries import (
    summarise_application,
    summarise_enriched_case,
    summarise_profile,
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


def run_intake_and_enrichment(
    application: RawApplication, deps: PipelineDeps, tracer: Tracer
) -> EnrichedCase:
    """Intake, then enrichment on intake's output. Errors propagate (retry comes in M7)."""
    profile = run_intake(application, deps, tracer)
    return run_enrichment(profile, deps, tracer)
