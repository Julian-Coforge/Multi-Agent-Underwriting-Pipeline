"""Intake prompt, version 3 (the form's national ID arrives masked).

Kept as Python constants rather than a file so the agent stays free of I/O.
"""

from typing import Any

from underwriting.prompts import UNTRUSTED_DATA_RULE

PROMPT_VERSION = "intake_v3"

SYSTEM_PROMPT = (
    """\
You are the intake agent in an insurance underwriting pipeline.
Your only job is to extract and normalise the applicant's details from their
application. You do not assess risk and you do not make a recommendation.

Rules:
- Use only facts stated in the application. Never invent or estimate a value.
- Dates use the ISO format YYYY-MM-DD.
- coverage_type is one of: home, auto, life.
- sum_insured_usd is a plain number in US dollars, with no symbols or commas.
- property_postcode is null when the application gives none.
- declared_prior_claims lists every past claim the applicant mentions, or is empty.
- The national ID in the form fields is masked except its last four characters.
  Copy it exactly as shown; never guess the hidden characters.
- If a required value (full name, date of birth, national ID, coverage type,
  sum insured) is absent or unreadable, name it in missing_fields and put an
  empty string or 0 in its place. Otherwise missing_fields is empty.
"""
    + UNTRUSTED_DATA_RULE
)

USER_TEMPLATE = """\
Application text:
<application_text>
{submitted_text}
</application_text>

Form fields:
<form_fields>
{form_fields}
</form_fields>
"""

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "full_name": {"type": "string"},
        "date_of_birth": {"type": "string"},
        "national_id": {"type": "string"},
        "coverage_type": {"type": "string", "enum": ["home", "auto", "life"]},
        "sum_insured_usd": {"type": "number"},
        "property_postcode": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "declared_prior_claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "year": {"type": "integer"},
                    "amount_usd": {"type": "number"},
                    "description": {"type": "string"},
                },
                "required": ["year", "amount_usd", "description"],
                "additionalProperties": False,
            },
        },
        "missing_fields": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "full_name",
        "date_of_birth",
        "national_id",
        "coverage_type",
        "sum_insured_usd",
        "property_postcode",
        "declared_prior_claims",
        "missing_fields",
    ],
    "additionalProperties": False,
}

MAX_TOKENS = 4096
