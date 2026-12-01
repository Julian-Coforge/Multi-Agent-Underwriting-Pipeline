"""Fault injection: the first N calls for a step fail with a simulated timeout."""

import contextlib

import pytest

from tests.fakes import ScriptedLLM
from underwriting.adapters.fault_injection import FaultInjectingLLM, step_of
from underwriting.domain.errors import TransientError
from underwriting.ports import LLMRequest


def _request(prompt_version: str) -> LLMRequest:
    return LLMRequest(system="s", user="u", output_schema={}, prompt_version=prompt_version)


RISK = _request("risk_scoring_v1")
INTAKE = _request("intake_v1")


def _inner_calls_after_two_faults() -> int:
    inner = ScriptedLLM(["{}"])
    llm = FaultInjectingLLM(inner, {"risk_scoring": 2})
    for _ in range(2):
        with contextlib.suppress(TransientError):
            llm.complete(RISK)
    llm.complete(RISK)
    return len(inner.requests)


def test_step_of_strips_prompt_version_suffix() -> None:
    assert step_of(RISK) == "risk_scoring"


def test_faulted_step_raises_transient_error() -> None:
    llm = FaultInjectingLLM(ScriptedLLM([]), {"risk_scoring": 1})

    with pytest.raises(TransientError, match="injected fault"):
        llm.complete(RISK)


def test_faulted_call_never_reaches_the_real_model() -> None:
    inner = ScriptedLLM([])
    llm = FaultInjectingLLM(inner, {"risk_scoring": 1})

    with contextlib.suppress(TransientError):
        llm.complete(RISK)

    assert inner.requests == []


def test_calls_after_the_faults_reach_the_real_model() -> None:
    assert _inner_calls_after_two_faults() == 1


def test_other_steps_are_not_faulted() -> None:
    llm = FaultInjectingLLM(ScriptedLLM(["{}"]), {"risk_scoring": 3})

    assert llm.complete(INTAKE).content == "{}"


def test_unknown_step_is_rejected() -> None:
    with pytest.raises(ValueError, match="pricing"):
        FaultInjectingLLM(ScriptedLLM([]), {"pricing": 1})
