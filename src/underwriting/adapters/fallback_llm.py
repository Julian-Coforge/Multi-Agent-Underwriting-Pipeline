"""Model fallback (M13): a second model answers when the planned one fails transiently.

``FallbackLLM`` wraps the planned model's client. If that call raises a
``TransientError`` (timeout, rate limit, overload, server error), the same request
goes to the fallback model in the same attempt, so the step can succeed without a
retry and its backoff. The response says which model answered (``model``) and why
the planned one did not (``fallback_from``), and the trace records both.

What it does not absorb:
- A ``PermanentError`` from the planned model (bad request, refusal, spend limit):
  the same request would fail on any model, so it is raised unchanged.
- An unclassified exception: that is a bug, and the orchestrator escalates it.
- A fallback that also fails transiently: a ``TransientError`` naming both errors
  goes to the retry policy, whose next attempt starts with the planned model again.

Output validation happens in the agents, after this wrapper returns, so malformed
output is retried by the retry policy, not handed to the fallback model.
"""

import dataclasses
from collections.abc import Callable

from underwriting.domain.errors import TransientError
from underwriting.ports import LLMClient, LLMRequest, LLMResponse


class FallbackLLM:
    def __init__(self, primary: LLMClient, primary_model: str, fallback: LLMClient) -> None:
        self._primary = primary
        self._primary_model = primary_model
        self._fallback = fallback

    def complete(self, request: LLMRequest) -> LLMResponse:
        try:
            return self._primary.complete(request)
        except TransientError as primary_error:
            reason = f"{self._primary_model} failed: {primary_error}"
            try:
                response = self._fallback.complete(request)
            except TransientError as fallback_error:
                raise TransientError(
                    f"{reason}; fallback also failed: {fallback_error}"
                ) from fallback_error
            return dataclasses.replace(response, fallback_from=reason)


def with_fallback(
    primary_for_model: Callable[[str], LLMClient],
    fallback_for_model: Callable[[str], LLMClient],
    fallback_model: str,
) -> Callable[[str], LLMClient]:
    """Turn a per-model client factory into one whose clients fall back to ``fallback_model``.

    Pass the result to ``routed_llm``. A step already planned on the fallback model
    gets a plain client: falling back to the same model would only repeat the call.
    ``primary_for_model`` and ``fallback_for_model`` are separate so a demo can inject
    faults into the planned model while the fallback stays healthy.
    """

    def build(model: str) -> LLMClient:
        primary = primary_for_model(model)
        if model == fallback_model:
            return primary
        return FallbackLLM(primary, model, fallback_for_model(fallback_model))

    return build
