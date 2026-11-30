"""Intake agent: RawApplication in, ApplicantProfile out (ADR-0001)."""

import json
from typing import Any

from pydantic import ValidationError

from underwriting.domain.errors import PermanentError, TransientError
from underwriting.domain.models import ApplicantProfile, RawApplication
from underwriting.ports import LLMClient, LLMRequest
from underwriting.prompts import intake as prompt


def build_intake_request(application: RawApplication) -> LLMRequest:
    form_fields = "\n".join(f"{key}: {value}" for key, value in application.form_fields.items())
    return LLMRequest(
        system=prompt.SYSTEM_PROMPT,
        user=prompt.USER_TEMPLATE.format(
            submitted_text=application.submitted_text, form_fields=form_fields or "(none)"
        ),
        output_schema=prompt.OUTPUT_SCHEMA,
        prompt_version=prompt.PROMPT_VERSION,
        max_tokens=prompt.MAX_TOKENS,
    )


def _parse_json(content: str) -> dict[str, Any]:
    try:
        data = json.loads(content)
    except json.JSONDecodeError as error:
        raise TransientError(f"intake: model returned invalid JSON: {error}") from error
    if not isinstance(data, dict):
        raise TransientError("intake: model returned JSON that is not an object")
    return data


def intake_agent(application: RawApplication, llm: LLMClient) -> ApplicantProfile:
    """Extract a validated applicant profile from a raw application.

    The application ID always comes from the input, never from the model, so the
    model cannot attach its output to a different case. A model-reported missing
    field is permanent (the application itself is incomplete, so a retry cannot
    fix it); output that fails validation is transient (a retry may succeed).
    """
    response = llm.complete(build_intake_request(application))
    data = _parse_json(response.content)

    missing = data.pop("missing_fields", [])
    if missing:
        raise PermanentError(f"intake: application is missing required fields: {missing}")

    try:
        return ApplicantProfile.model_validate(
            {**data, "application_id": application.application_id}
        )
    except ValidationError as error:
        raise TransientError(f"intake: model output failed validation: {error}") from error
