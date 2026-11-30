"""Deliberate failures for demonstrating and testing retry then escalate (M7).

``FaultInjectingLLM`` wraps a real ``LLMClient`` and makes the first N calls for a
chosen step fail with a simulated timeout, before any request is sent (so a failed
attempt costs nothing). With N below the retry limit the step recovers; with N at
or above it the step escalates. The step is read from the request's prompt
version (``risk_scoring_v1`` is step ``risk_scoring``), so agents are untouched.
"""

from collections.abc import Mapping

from underwriting.domain.errors import TransientError
from underwriting.ports import LLMClient, LLMRequest, LLMResponse

STEPS = ("intake", "enrichment", "risk_scoring", "recommendation")


def step_of(request: LLMRequest) -> str:
    return request.prompt_version.rsplit("_v", 1)[0]


class FaultInjectingLLM:
    def __init__(self, inner: LLMClient, failures_per_step: Mapping[str, int]) -> None:
        unknown = set(failures_per_step) - set(STEPS)
        if unknown:
            raise ValueError(f"unknown step(s) for fault injection: {sorted(unknown)}")
        self._inner = inner
        self._remaining = dict(failures_per_step)

    def complete(self, request: LLMRequest) -> LLMResponse:
        step = step_of(request)
        if self._remaining.get(step, 0) > 0:
            self._remaining[step] -= 1
            raise TransientError(f"injected fault: simulated timeout calling the model ({step})")
        return self._inner.complete(request)
