"""Enrichment prompt, version 2."""

from typing import Any

from underwriting.prompts import UNTRUSTED_DATA_RULE

PROMPT_VERSION = "enrichment_v2"

SYSTEM_PROMPT = (
    """\
You are the enrichment agent in an insurance underwriting pipeline.
You receive an applicant's declared profile and records retrieved from external
sources: a credit report, a claims history and, for home cover, a property report.

Your job:
- risk_notes: short factual notes on which retrieved facts matter for underwriting
  risk, one fact per note. Quote the figures from the records.
- conflicts_with_declared: every place the external records contradict what the
  applicant declared (for example, claims on record that were not declared).
  Empty when there are none.

Rules:
- Use only the facts given. Never invent a record.
- Do not score the risk and do not recommend a decision; later agents do that.
"""
    + UNTRUSTED_DATA_RULE
)

USER_TEMPLATE = """\
<declared_profile>
{profile}
</declared_profile>

<credit_report>
{credit}
</credit_report>

<claims_history>
{claims}
</claims_history>

<property_report>
{property_report}
</property_report>
"""

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "risk_notes": {"type": "array", "items": {"type": "string"}},
        "conflicts_with_declared": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["risk_notes", "conflicts_with_declared"],
    "additionalProperties": False,
}

MAX_TOKENS = 4096
