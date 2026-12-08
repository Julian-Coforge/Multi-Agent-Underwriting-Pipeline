"""Intake agent: RawApplication in, ApplicantProfile out (ADR-0001)."""

from underwriting.agents._output import parse_json_object, validate_output
from underwriting.domain.errors import PermanentError, TransientError
from underwriting.domain.models import ApplicantProfile, RawApplication
from underwriting.observability.masking import VISIBLE_CHARACTERS, mask_identifier
from underwriting.ports import LLMClient, LLMRequest
from underwriting.prompts import escape_tags
from underwriting.prompts import intake as prompt

AGENT = "intake"

# Form fields that are the source of truth for the profile field of the same meaning.
# The national ID keys the credit and claims lookups, so a model misreading it would
# score the wrong person; the form value is used, and a disagreement is an error.
FORM_FIELD_FOR = {"national_id": "national_id", "coverage_type": "coverage_requested"}

# Form fields the model only ever sees masked (M14). The national ID is a full SSN and
# the model never needs it: the profile takes it from the form. Masking keeps it out of
# every model provider's hands, including the Azure OpenAI fallback.
MASKED_FORM_FIELDS = frozenset({"national_id"})


def _normalise(field: str, value: object) -> str:
    """Comparable form of a value. A national ID compares on its last four characters,
    the only ones the model sees."""
    text = str(value).strip()
    if field == "national_id":
        alphanumeric = "".join(character for character in text if character.isalnum())
        return alphanumeric[-VISIBLE_CHARACTERS:]
    return text.lower()


def reconcile_with_form(data: dict[str, object], application: RawApplication) -> dict[str, object]:
    """Overwrite model-extracted identity fields with the submitted form values.

    A field the form does not carry keeps the model's value. A field the model read
    differently from the form raises ``TransientError``: the model misread the
    application, so a retry may succeed, and the case is never scored on a guess.
    The national ID is compared on its last four characters, the only ones the model
    is shown (``MASKED_FORM_FIELDS``).
    """
    reconciled = dict(data)
    for field, form_key in FORM_FIELD_FOR.items():
        if form_key not in application.form_fields:
            continue
        form_value = application.form_fields[form_key].strip()
        extracted = reconciled.get(field)
        if extracted is not None and _normalise(field, extracted) != _normalise(field, form_value):
            raise TransientError(f"{AGENT}: extracted {field} does not match the submitted form")
        reconciled[field] = form_value.lower() if field == "coverage_type" else form_value
    return reconciled


def _form_value_for_prompt(key: str, value: str) -> str:
    return mask_identifier(value) if key in MASKED_FORM_FIELDS else value


def build_intake_request(application: RawApplication) -> LLMRequest:
    """Build the model call. The form's national ID is masked: the model never needs it."""
    form_fields = "\n".join(
        f"{key}: {_form_value_for_prompt(key, value)}"
        for key, value in application.form_fields.items()
    )
    return LLMRequest(
        system=prompt.SYSTEM_PROMPT,
        user=prompt.USER_TEMPLATE.format(
            submitted_text=escape_tags(application.submitted_text),
            form_fields=escape_tags(form_fields) or "(none)",
        ),
        output_schema=prompt.OUTPUT_SCHEMA,
        prompt_version=prompt.PROMPT_VERSION,
        max_tokens=prompt.MAX_TOKENS,
    )


def intake_agent(application: RawApplication, llm: LLMClient) -> ApplicantProfile:
    """Extract a validated applicant profile from a raw application.

    The application ID always comes from the input, never from the model, so the
    model cannot attach its output to a different case. The national ID and
    coverage type come from the form when it has them (``reconcile_with_form``).
    A model-reported missing field is permanent (the application itself is
    incomplete, so a retry cannot fix it); output that fails validation, or an
    identity field that disagrees with the form, is transient (a retry may succeed).
    """
    response = llm.complete(build_intake_request(application))
    data = parse_json_object(response.content, AGENT)

    missing = data.pop("missing_fields", [])
    if missing:
        raise PermanentError(f"{AGENT}: application is missing required fields: {missing}")

    reconciled = reconcile_with_form(data, application)
    return validate_output(
        ApplicantProfile, {**reconciled, "application_id": application.application_id}, AGENT
    )
