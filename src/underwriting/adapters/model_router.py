"""Per-agent model routing (M9): one ``LLMClient`` that sends each step to its own model.

``ModelRoutingLLM`` holds one client per step and forwards each request to the
client for the step that sent it. Agents and the orchestrator are untouched: they
still see a single ``LLMClient``. The trace records the model that actually
answered (``LLMResponse.model``), so a routed run is auditable span by span.
"""

from collections.abc import Callable, Mapping

from underwriting.ports import LLMClient, LLMRequest, LLMResponse
from underwriting.steps import STEPS, step_of


class ModelRoutingLLM:
    def __init__(self, clients_by_step: Mapping[str, LLMClient]) -> None:
        missing = [step for step in STEPS if step not in clients_by_step]
        if missing:
            raise ValueError(f"no model client for step(s) {missing}")
        unknown = sorted(set(clients_by_step) - set(STEPS))
        if unknown:
            raise ValueError(f"unknown step(s) for model routing: {unknown}")
        self._clients = dict(clients_by_step)

    def complete(self, request: LLMRequest) -> LLMResponse:
        step = step_of(request)
        if step not in self._clients:
            raise ValueError(f"request from unknown step {step!r} cannot be routed")
        return self._clients[step].complete(request)


def routed_llm(plan: Mapping[str, str], client_for_model: Callable[[str], LLMClient]) -> LLMClient:
    """Build a router for a step-to-model plan, with one client per distinct model.

    Steps that share a model share its client, so an all-Opus plan opens one
    connection, not four.
    """
    clients = {model: client_for_model(model) for model in dict.fromkeys(plan.values())}
    return ModelRoutingLLM({step: clients[model] for step, model in plan.items()})
