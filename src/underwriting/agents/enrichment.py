"""Enrichment agent: ApplicantProfile in, EnrichedCase out (ADR-0001).

The external lookups are deterministic port calls; the model only interprets
what came back. Records are fetched by code, never by the model, so the model
cannot invent a credit report or a claim.
"""

from underwriting.agents._masking import masked_profile
from underwriting.agents._output import parse_json_object, validate_output
from underwriting.domain.models import (
    ApplicantProfile,
    ClaimRecord,
    CreditReport,
    EnrichedCase,
    PropertyReport,
)
from underwriting.ports import ClaimsHistory, CreditBureau, LLMClient, LLMRequest, PropertyData
from underwriting.prompts import enrichment as prompt

AGENT = "enrichment"


def build_enrichment_request(
    profile: ApplicantProfile,
    credit: CreditReport,
    claims: tuple[ClaimRecord, ...],
    property_report: PropertyReport | None,
) -> LLMRequest:
    """Build the model call. The national ID is masked: the model never needs it."""
    claims_json = "[" + ", ".join(claim.model_dump_json() for claim in claims) + "]"
    return LLMRequest(
        system=prompt.SYSTEM_PROMPT,
        user=prompt.USER_TEMPLATE.format(
            profile=masked_profile(profile).model_dump_json(),
            credit=credit.model_dump_json(),
            claims=claims_json,
            property_report=(
                property_report.model_dump_json() if property_report else "(not applicable)"
            ),
        ),
        output_schema=prompt.OUTPUT_SCHEMA,
        prompt_version=prompt.PROMPT_VERSION,
        max_tokens=prompt.MAX_TOKENS,
    )


def enrichment_agent(
    profile: ApplicantProfile,
    llm: LLMClient,
    credit_bureau: CreditBureau,
    claims_history: ClaimsHistory,
    property_data: PropertyData,
) -> EnrichedCase:
    """Fetch external records for the applicant and have the model note what matters.

    Property data is looked up only when the profile has a postcode. A data source
    that does not know the applicant raises ``PermanentError`` from the port, and
    that error passes through unchanged: retrying cannot create a missing record.
    """
    credit = credit_bureau.credit_report(profile.national_id)
    claims = claims_history.claims_for(profile.national_id)
    property_report = (
        property_data.property_report(profile.property_postcode)
        if profile.property_postcode
        else None
    )

    response = llm.complete(build_enrichment_request(profile, credit, claims, property_report))
    data = parse_json_object(response.content, AGENT)

    return validate_output(
        EnrichedCase,
        {
            **data,
            "profile": profile,
            "credit": credit,
            "claims_history": claims,
            "property_report": property_report,
        },
        AGENT,
    )
