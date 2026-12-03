"""Model fallback (M13): a second model answers when the planned one fails transiently.

Only intake and enrichment fall back (``FALLBACK_STEPS``). Risk scoring and
recommendation make the judgement, and the routing comparison found the cheaper
model not trusted there (it scored the borderline case 0.45 against Opus's 0.50,
next to the 0.4 band edge). A transient failure on a judgement step is therefore
retried on the planned model and then referred to a human, never answered by a
different model.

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
from collections.abc import Callable, Mapping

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


FALLBACK_STEPS = frozenset({"intake", "enrichment"})


def fallback_clients_by_step(
    plan: Mapping[str, str],
    primary_for_model: Callable[[str], LLMClient],
    fallback_for_model: Callable[[str], LLMClient],
    fallback_model: str,
) -> dict[str, LLMClient]:
    """Give each planned step its client, with fallback only for ``FALLBACK_STEPS``.

    Pass the result to ``ModelRoutingLLM``. Steps planned on the same model share
    one primary client. A fallback step already planned on the fallback model gets
    a plain client: falling back to the same model would only repeat the call.
    ``primary_for_model`` and ``fallback_for_model`` are separate so a demo can inject
    faults into the planned model while the fallback stays healthy.
    """
    primaries = {model: primary_for_model(model) for model in dict.fromkeys(plan.values())}
    fallback = fallback_for_model(fallback_model)
    clients: dict[str, LLMClient] = {}
    for step, model in plan.items():
        primary = primaries[model]
        if step in FALLBACK_STEPS and model != fallback_model:
            clients[step] = FallbackLLM(primary, model, fallback)
        else:
            clients[step] = primary
    return clients
