"""Model fallback (M13) and provider fallback (M14) for intake and enrichment.

M13: a second model answers when the planned one fails transiently.
M14: a second provider answers when the first provider cannot (see the end of this text).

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
- A ``PermanentError`` from the planned model (bad request, refusal): the same
  request would fail on any model, so it is raised unchanged.
- A ``ProviderUnavailableError`` (rejected key, spend limit): the fallback model uses
  the same Anthropic account and would be rejected too, so it is raised unchanged;
  only the provider fallback below absorbs it.
- An unclassified exception: that is a bug, and the orchestrator escalates it.
- A fallback that also fails transiently: a ``TransientError`` naming both errors
  goes to the retry policy, whose next attempt starts with the planned model again.

Output validation happens in the agents, after this wrapper returns, so malformed
output is retried by the retry policy, not handed to the fallback model.

Provider fallback (M14). The model fallback goes through the same Anthropic account,
so a provider-level failure (an outage, a rejected key, a spent budget) defeats both
models. ``fallback_clients_by_step`` can therefore add an outer ``FallbackLLM`` whose
fallback is another provider's client (Azure OpenAI) and which also absorbs
``ProviderUnavailableError`` (``PROVIDER_FAILURES``). Its order for intake and
enrichment: planned Claude model, then the fallback Claude model on a transient
failure, then the other provider when Anthropic as a whole cannot answer. The other
provider's output passes the same validation in the agents as Claude's.
"""

import dataclasses
from collections.abc import Callable, Mapping

from underwriting.domain.errors import (
    ProviderUnavailableError,
    TransientError,
    UnderwritingError,
)
from underwriting.ports import LLMClient, LLMRequest, LLMResponse

# What each kind of fallback absorbs. A same-provider model fallback cannot help when
# the provider rejects the account, so it absorbs transient failures only.
TRANSIENT_FAILURES: tuple[type[UnderwritingError], ...] = (TransientError,)
PROVIDER_FAILURES: tuple[type[UnderwritingError], ...] = (TransientError, ProviderUnavailableError)

PRIMARY_PROVIDER = "Anthropic"


class FallbackLLM:
    """Send the request to ``fallback`` when ``primary`` fails with an ``absorbs`` error.

    ``primary_model`` names what failed in the trace's ``fallback_from`` text: a model
    for the model fallback, a provider for the provider fallback.
    """

    def __init__(
        self,
        primary: LLMClient,
        primary_model: str,
        fallback: LLMClient,
        absorbs: tuple[type[UnderwritingError], ...] = TRANSIENT_FAILURES,
    ) -> None:
        self._primary = primary
        self._primary_model = primary_model
        self._fallback = fallback
        self._absorbs = absorbs

    def complete(self, request: LLMRequest) -> LLMResponse:
        try:
            return self._primary.complete(request)
        except self._absorbs as primary_error:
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
    fallback_model: str | None,
    provider_fallback: LLMClient | None = None,
) -> dict[str, LLMClient]:
    """Give each planned step its client, with fallback only for ``FALLBACK_STEPS``.

    Pass the result to ``ModelRoutingLLM``. Steps planned on the same model share
    one primary client. A fallback step already planned on the fallback model gets
    no model fallback: falling back to the same model would only repeat the call.
    ``primary_for_model`` and ``fallback_for_model`` are separate so a demo can inject
    faults into the planned model while the fallback stays healthy.

    ``fallback_model`` (M13, same provider) and ``provider_fallback`` (M14, another
    provider) are each optional; with both, the provider fallback wraps the model
    fallback, so it is tried only after both Claude models have failed, or at once
    when Anthropic rejects the account.
    """
    primaries = {model: primary_for_model(model) for model in dict.fromkeys(plan.values())}
    fallback = fallback_for_model(fallback_model) if fallback_model is not None else None
    clients: dict[str, LLMClient] = {}
    for step, model in plan.items():
        client = primaries[model]
        if step in FALLBACK_STEPS:
            if fallback is not None and model != fallback_model:
                client = FallbackLLM(client, model, fallback)
            if provider_fallback is not None:
                client = FallbackLLM(
                    client, PRIMARY_PROVIDER, provider_fallback, absorbs=PROVIDER_FAILURES
                )
        clients[step] = client
    return clients
