"""Records every model response that passes through, without changing it.

A decorator around any ``LLMClient``: agents stay unaware of measurement, and
the caller reads token usage afterwards. M3's tracer builds on this.
"""

from underwriting.ports import LLMClient, LLMRequest, LLMResponse


class UsageRecorder:
    def __init__(self, inner: LLMClient) -> None:
        self._inner = inner
        self._responses: list[LLMResponse] = []

    @property
    def responses(self) -> tuple[LLMResponse, ...]:
        return tuple(self._responses)

    def complete(self, request: LLMRequest) -> LLMResponse:
        response = self._inner.complete(request)
        self._responses.append(response)
        return response
