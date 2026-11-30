"""Records every model request and response that passes through, without changing them.

A decorator around any ``LLMClient``: agents stay unaware of measurement, and
the caller reads usage afterwards. The tracer wraps each agent call in a fresh
recorder, so a span's tokens and cost are exactly that agent's calls.
"""

from underwriting.ports import LLMClient, LLMRequest, LLMResponse


class UsageRecorder:
    def __init__(self, inner: LLMClient) -> None:
        self._inner = inner
        self._requests: list[LLMRequest] = []
        self._responses: list[LLMResponse] = []

    @property
    def requests(self) -> tuple[LLMRequest, ...]:
        """Every request sent, including ones whose call then failed."""
        return tuple(self._requests)

    @property
    def responses(self) -> tuple[LLMResponse, ...]:
        return tuple(self._responses)

    def complete(self, request: LLMRequest) -> LLMResponse:
        self._requests.append(request)
        response = self._inner.complete(request)
        self._responses.append(response)
        return response
