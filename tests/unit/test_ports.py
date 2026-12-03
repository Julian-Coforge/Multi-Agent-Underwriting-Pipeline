"""Ports carry provider-neutral data; these tests pin their shape."""

import dataclasses

import pytest

from underwriting.ports import LLMRequest, LLMResponse

REQUEST = LLMRequest(
    system="You are an intake agent.",
    user="Applicant text",
    output_schema={"type": "object"},
    prompt_version="intake_v1",
)


def test_llm_request_max_tokens_defaults_to_1024() -> None:
    assert REQUEST.max_tokens == 1024


def test_llm_request_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        REQUEST.user = "changed"  # type: ignore[misc]


def test_llm_response_keeps_token_counts() -> None:
    response = LLMResponse(content="{}", input_tokens=712, output_tokens=214, model="m")

    assert (response.input_tokens, response.output_tokens) == (712, 214)


def test_llm_response_is_not_a_fallback_by_default() -> None:
    response = LLMResponse(content="{}", input_tokens=1, output_tokens=1, model="m")

    assert response.fallback_from is None
