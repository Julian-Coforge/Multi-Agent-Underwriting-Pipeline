"""The pipeline's step names, and how a model request says which step sent it.

Shared by every wrapper that treats steps differently (fault injection in M7,
per-agent model routing in M9), so none of them has to import another. The step
is read from the request's prompt version (``risk_scoring_v1`` is step
``risk_scoring``), so agents stay unaware of who is listening.
"""

from underwriting.ports import LLMRequest

STEPS = ("intake", "enrichment", "risk_scoring", "recommendation")


def step_of(request: LLMRequest) -> str:
    return request.prompt_version.rsplit("_v", 1)[0]
