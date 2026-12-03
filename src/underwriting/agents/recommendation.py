"""Recommendation agent: RiskAssessment and EnrichedCase in, Recommendation out (ADR-0001)."""

from underwriting.agents._masking import masked_case_json
from underwriting.agents._output import parse_json_object, validate_output
from underwriting.domain.errors import PolicyViolationError
from underwriting.domain.models import EnrichedCase, Recommendation, RiskAssessment
from underwriting.domain.policy import allowed_decisions
from underwriting.ports import LLMClient, LLMRequest
from underwriting.prompts import escape_tags
from underwriting.prompts import recommendation as prompt

AGENT = "recommendation"


def build_recommendation_request(assessment: RiskAssessment, case: EnrichedCase) -> LLMRequest:
    return LLMRequest(
        system=prompt.SYSTEM_PROMPT,
        user=prompt.USER_TEMPLATE.format(
            assessment=escape_tags(assessment.model_dump_json()),
            case=escape_tags(masked_case_json(case)),
        ),
        output_schema=prompt.OUTPUT_SCHEMA,
        prompt_version=prompt.PROMPT_VERSION,
        max_tokens=prompt.MAX_TOKENS,
    )


def recommendation_agent(
    assessment: RiskAssessment, case: EnrichedCase, llm: LLMClient
) -> Recommendation:
    """Recommend approve, deny or refer, within the underwriting policy.

    The policy guard (``domain.policy``) is code, not prompt: a decision the policy
    does not allow for this score (for example approve at 0.9) is rejected as a
    ``PolicyViolationError`` (a ``TransientError``) so a retry can produce a
    compliant one. If retries run out,
    the pipeline escalates (M7), so a non-compliant decision is never returned.
    """
    response = llm.complete(build_recommendation_request(assessment, case))
    data = parse_json_object(response.content, AGENT)
    recommendation = validate_output(
        Recommendation, {**data, "application_id": assessment.application_id}, AGENT
    )
    allowed = allowed_decisions(assessment.risk_score)
    if recommendation.decision not in allowed:
        raise PolicyViolationError(
            f"{AGENT}: decision {recommendation.decision.value!r} breaks policy for "
            f"risk score {assessment.risk_score}; allowed: {sorted(d.value for d in allowed)}"
        )
    return recommendation
