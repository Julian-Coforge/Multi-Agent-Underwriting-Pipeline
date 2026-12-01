"""Per-agent model routing: each step's requests reach that step's model only (M9)."""

import pytest

from tests.fakes import ExplodingLLM, ScriptedLLM
from underwriting.adapters.model_router import ModelRoutingLLM, routed_llm
from underwriting.model_routing import HAIKU, OPUS, resolve_routing
from underwriting.ports import LLMClient, LLMRequest
from underwriting.steps import STEPS


def _request(step: str) -> LLMRequest:
    return LLMRequest(system="s", user="u", output_schema={}, prompt_version=f"{step}_v1")


def _clients_with(step: str, client: LLMClient) -> dict[str, LLMClient]:
    return {**dict.fromkeys(STEPS, ExplodingLLM()), step: client}


def _factory_calls_for_mixed_plan() -> list[str]:
    calls: list[str] = []

    def factory(model: str) -> LLMClient:
        calls.append(model)
        return ScriptedLLM([], model=model)

    routed_llm(resolve_routing(OPUS, "mixed"), factory)
    return calls


# ---------- ModelRoutingLLM ----------
def test_router_sends_request_to_its_step_client() -> None:
    router = ModelRoutingLLM(_clients_with("risk_scoring", ScriptedLLM(["{}"], model=OPUS)))

    assert router.complete(_request("risk_scoring")).model == OPUS


def test_router_passes_request_through_unchanged() -> None:
    client = ScriptedLLM(["{}"])
    request = _request("intake")

    ModelRoutingLLM(_clients_with("intake", client)).complete(request)

    assert client.requests == [request]


def test_router_missing_step_client_raises() -> None:
    clients = {step: ScriptedLLM([]) for step in STEPS[:3]}

    with pytest.raises(ValueError, match="no model client for step"):
        ModelRoutingLLM(clients)


def test_router_unknown_step_client_raises() -> None:
    clients = {**{step: ScriptedLLM([]) for step in STEPS}, "pricing": ScriptedLLM([])}

    with pytest.raises(ValueError, match="unknown step"):
        ModelRoutingLLM(clients)


def test_router_request_from_unknown_step_raises() -> None:
    router = ModelRoutingLLM({step: ScriptedLLM([]) for step in STEPS})

    with pytest.raises(ValueError, match="cannot be routed"):
        router.complete(_request("pricing"))


# ---------- routed_llm ----------
@pytest.mark.parametrize(
    ("step", "model"),
    [("intake", HAIKU), ("enrichment", HAIKU), ("risk_scoring", OPUS), ("recommendation", OPUS)],
    ids=list(STEPS),
)
def test_routed_llm_mixed_plan_answers_step_with_planned_model(step: str, model: str) -> None:
    llm = routed_llm(resolve_routing(OPUS, "mixed"), lambda m: ScriptedLLM(["{}"], model=m))

    assert llm.complete(_request(step)).model == model


def test_routed_llm_builds_one_client_per_distinct_model() -> None:
    assert _factory_calls_for_mixed_plan() == [HAIKU, OPUS]
