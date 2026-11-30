"""Intake agent: RawApplication in, ApplicantProfile out (ADR-0001)."""

from underwriting.agents._output import parse_json_object, validate_output
from underwriting.domain.errors import PermanentError
from underwriting.domain.models import ApplicantProfile, RawApplication
from underwriting.ports import LLMClient, LLMRequest
from underwriting.prompts import intake as prompt

AGENT = "intake"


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


def intake_agent(application: RawApplication, llm: LLMClient) -> ApplicantProfile:
    """Extract a validated applicant profile from a raw application.

    The application ID always comes from the input, never from the model, so the
    model cannot attach its output to a different case. A model-reported missing
    field is permanent (the application itself is incomplete, so a retry cannot
    fix it); output that fails validation is transient (a retry may succeed).
    """
    response = llm.complete(build_intake_request(application))
    data = parse_json_object(response.content, AGENT)

    missing = data.pop("missing_fields", [])
    if missing:
        raise PermanentError(f"{AGENT}: application is missing required fields: {missing}")

    return validate_output(
        ApplicantProfile, {**data, "application_id": application.application_id}, AGENT
    )
