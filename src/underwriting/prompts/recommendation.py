"""Recommendation prompt, version 2."""

from typing import Any

from underwriting.prompts import UNTRUSTED_DATA_RULE

PROMPT_VERSION = "recommendation_v2"

SYSTEM_PROMPT = (
    """\
You are the recommendation agent in an insurance underwriting pipeline.
You receive a risk assessment and the enriched case behind it. Decide one of:
approve, deny, refer_to_human.

Underwriting policy (binding):
- risk_score below 0.4: approve, unless something in the case needs a human's
  judgement, in which case refer_to_human.
- risk_score from 0.4 to 0.7 inclusive: refer_to_human.
- risk_score above 0.7: deny, unless the case shows a reason a human should look
  again, in which case refer_to_human.

rationale: two or three sentences a human underwriter can act on, naming the
facts that drove the decision. Use only the facts given.
"""
    + UNTRUSTED_DATA_RULE
)

USER_TEMPLATE = """\
<risk_assessment>
{assessment}
</risk_assessment>

<enriched_case>
{case}
</enriched_case>
"""

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["approve", "deny", "refer_to_human"]},
        "rationale": {"type": "string"},
    },
    "required": ["decision", "rationale"],
    "additionalProperties": False,
}

MAX_TOKENS = 4096
