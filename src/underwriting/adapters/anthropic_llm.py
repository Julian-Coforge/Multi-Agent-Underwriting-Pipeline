"""Claude adapter: the only module that imports the Anthropic SDK.

It turns an ``LLMRequest`` into one Messages API call with a JSON-schema
output format and turns the response into our own ``LLMResponse``, so no SDK
type crosses into the core. SDK errors are mapped onto the pipeline's
transient/permanent taxonomy here, once.
"""

from typing import Any, Literal

import anthropic

from underwriting.domain.errors import PermanentError, TransientError
from underwriting.ports import LLMRequest, LLMResponse

Effort = Literal["low", "medium", "high", "xhigh", "max"]

# Retryable by our own policy (M7): the request may succeed on another attempt.
# Classified by type first, then by HTTP status. Every SDK error class must have an
# expected category in the adapter tests, so a new class fails the build until classified.
_TRANSIENT_ERRORS: tuple[type[Exception], ...] = (
    anthropic.APIConnectionError,  # includes APITimeoutError (a client-side timeout)
    anthropic.RetryableError,
)
_TRANSIENT_STATUSES = frozenset({408, 409, 429})  # request timeout, conflict, rate limit
# A spend limit is reported as a 429 but does not clear within our backoff window,
# and a 501 means the endpoint does not exist, so retrying cannot help.
_PERMANENT_DESPITE_STATUS: tuple[type[Exception], ...] = (
    anthropic.EnforcedSpendLimitReachedError,
    anthropic.ContractSpendLimitReachedError,
    anthropic.HTTPNotImplementedError,
)


def classify_sdk_error(error: Exception) -> type[TransientError] | type[PermanentError]:
    """Map any Anthropic SDK exception onto the pipeline's error taxonomy.

    Anything not known to be worth retrying is permanent, so no SDK error can
    escape the retry policy unclassified and make the orchestrator raise.
    """
    if isinstance(error, _PERMANENT_DESPITE_STATUS):
        return PermanentError
    if isinstance(error, _TRANSIENT_ERRORS):
        return TransientError
    if isinstance(error, anthropic.APIStatusError) and (
        error.status_code in _TRANSIENT_STATUSES or error.status_code >= 500
    ):
        return TransientError
    return PermanentError


class AnthropicLLM:
    """``LLMClient`` backed by the Claude Messages API.

    The client should be built with ``max_retries=0``: retries belong to the
    pipeline's retry policy so that every attempt is visible in the trace.
    """

    def __init__(self, client: anthropic.Anthropic, model: str, effort: Effort = "low") -> None:
        self._client = client
        self._model = model
        self._effort = effort

    def complete(self, request: LLMRequest) -> LLMResponse:
        output_config: Any = {
            "effort": self._effort,
            "format": {"type": "json_schema", "schema": request.output_schema},
        }
        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=request.max_tokens,
                system=request.system,
                messages=[{"role": "user", "content": request.user}],
                output_config=output_config,
            )
        except anthropic.AnthropicError as error:
            raise classify_sdk_error(error)(f"{type(error).__name__}: {error}") from error

        if response.stop_reason == "refusal":
            raise PermanentError("model refused the request")
        if response.stop_reason == "max_tokens":
            raise PermanentError(f"output hit max_tokens={request.max_tokens}")

        text = next((block.text for block in response.content if block.type == "text"), None)
        if text is None:
            raise TransientError("model response had no text block")

        return LLMResponse(
            content=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            model=response.model,
        )
