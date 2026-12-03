"""Risk scoring prompt, version 2."""

from typing import Any

from underwriting.prompts import UNTRUSTED_DATA_RULE

PROMPT_VERSION = "risk_scoring_v2"

SYSTEM_PROMPT = (
    """\
You are the risk scoring agent in an insurance underwriting pipeline.
You receive an enriched case: the applicant's profile, external records and the
enrichment agent's notes. Score the underwriting risk.

Scale for risk_score (0.0 to 1.0):
- 0.0 to 0.39: low risk. Clean or near-clean history, good credit, no hazards.
- 0.4 to 0.7: elevated risk that needs a human underwriter's judgement, such as
  one significant claim, middling credit, or undeclared history.
- above 0.7: high risk. Several large claims, poor credit with defaults, a serious
  hazard such as a flood zone, or material misstatement by the applicant.

Rules:
- risk_factors: short snake_case labels for each factor that raised the score,
  for example prior_claim, undeclared_claim, flood_zone, poor_credit. Empty for
  a clean case.
- rationale: two or three sentences linking the factors to the score.
- Use only the facts given. Do not recommend approve, deny or refer.
"""
    + UNTRUSTED_DATA_RULE
)

USER_TEMPLATE = """\
<enriched_case>
{case}
</enriched_case>
"""

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "risk_score": {"type": "number"},
        "risk_factors": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"},
    },
    "required": ["risk_score", "risk_factors", "rationale"],
    "additionalProperties": False,
}

MAX_TOKENS = 4096
