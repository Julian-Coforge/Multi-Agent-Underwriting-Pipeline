"""Risk scoring agent: EnrichedCase in, RiskAssessment out (ADR-0001)."""

from underwriting.agents._masking import masked_case_json
from underwriting.agents._output import parse_json_object, validate_output
from underwriting.domain.models import EnrichedCase, RiskAssessment
from underwriting.ports import LLMClient, LLMRequest
from underwriting.prompts import escape_tags
from underwriting.prompts import risk_scoring as prompt

AGENT = "risk_scoring"


def build_risk_scoring_request(case: EnrichedCase) -> LLMRequest:
    return LLMRequest(
        system=prompt.SYSTEM_PROMPT,
        user=prompt.USER_TEMPLATE.format(case=escape_tags(masked_case_json(case))),
        output_schema=prompt.OUTPUT_SCHEMA,
        prompt_version=prompt.PROMPT_VERSION,
        max_tokens=prompt.MAX_TOKENS,
    )


def risk_scoring_agent(case: EnrichedCase, llm: LLMClient) -> RiskAssessment:
    """Score an enriched case from 0.0 (lowest risk) to 1.0 (highest).

    The application ID comes from the input. A score outside 0..1 fails
    validation and is a ``TransientError``, so a retry may get a valid score.
    """
    response = llm.complete(build_risk_scoring_request(case))
    data = parse_json_object(response.content, AGENT)
    return validate_output(
        RiskAssessment, {**data, "application_id": case.profile.application_id}, AGENT
    )
