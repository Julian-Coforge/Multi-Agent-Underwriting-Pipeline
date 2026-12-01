"""Step names and reading the step from a request's prompt version."""

import pytest

from underwriting.ports import LLMRequest
from underwriting.steps import STEPS, step_of


def _request(prompt_version: str) -> LLMRequest:
    return LLMRequest(system="s", user="u", output_schema={}, prompt_version=prompt_version)


# ---------- step_of ----------
@pytest.mark.parametrize("step", STEPS, ids=list(STEPS))
def test_step_of_strips_prompt_version_suffix(step: str) -> None:
    assert step_of(_request(f"{step}_v1")) == step


def test_step_of_multi_digit_version_strips_whole_suffix() -> None:
    assert step_of(_request("risk_scoring_v12")) == "risk_scoring"


# ---------- STEPS ----------
def test_steps_are_in_pipeline_order() -> None:
    assert STEPS == ("intake", "enrichment", "risk_scoring", "recommendation")
