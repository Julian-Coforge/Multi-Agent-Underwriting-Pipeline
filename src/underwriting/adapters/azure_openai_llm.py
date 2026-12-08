"""Azure OpenAI adapter (M14): the only module that imports the OpenAI SDK.

It serves as the provider fallback for intake and enrichment, so a failure of
Anthropic as a whole (an outage, a rejected key, a spent budget) does not stop
those steps. It turns an ``LLMRequest`` into one Chat Completions call with a
strict JSON-schema response format, sent to an Azure OpenAI deployment, and turns
the answer into our own ``LLMResponse``. SDK errors are mapped onto the pipeline's
error taxonomy here, once, as the Claude adapter does for the Anthropic SDK.

Chat Completions, not the newer Responses API, because structured outputs are
generally available on it in the dated API version this project is configured with
(``AZURE_OPENAI_API_VERSION``, default 2024-10-21).
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Self
from urllib.parse import urlsplit

import openai

from underwriting.domain.errors import PermanentError, ProviderUnavailableError, TransientError
from underwriting.ports import LLMRequest, LLMResponse

DEFAULT_API_VERSION = "2024-10-21"
REQUIRED_ENV_VARS = ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT")

# Retryable by our own policy: the same request may succeed on another attempt.
_TRANSIENT_STATUSES = frozenset({408, 409, 429})  # request timeout, conflict, rate limit
# Our key or account cannot use this provider at all.
_PROVIDER_UNAVAILABLE_STATUSES = frozenset({401, 403})
# A 429 with this code is an exhausted quota, which does not clear within our backoff.
_EXHAUSTED_QUOTA_CODE = "insufficient_quota"


def resource_url(endpoint: str) -> str:
    """Trim an endpoint to its resource URL (``https://<resource>.<domain>/``).

    The Foundry portal shows full request URLs (``.../openai/v1/responses``,
    ``.../openai/deployments/<name>/chat/completions?api-version=...``). The SDK adds
    its own path, so a pasted path would make every call a 404. Raises ``ValueError``
    when there is no scheme and host to keep.
    """
    parts = urlsplit(endpoint)
    if not parts.scheme or not parts.netloc:
        raise ValueError("AZURE_OPENAI_ENDPOINT must be a URL such as https://<resource>...")
    return f"{parts.scheme}://{parts.netloc}/"


@dataclass(frozen=True, slots=True)
class AzureOpenAISettings:
    """Where the fallback deployment is and how to price it. The key is never printed.

    ``model`` is the model the deployment runs (``gpt-6.1-sol`` in this project), used
    to price each call; it defaults to the deployment name, which in Foundry is often
    the same.
    """

    endpoint: str
    api_key: str = field(repr=False)
    deployment: str
    api_version: str
    model: str

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Self:
        """Read the settings from environment variables; a blank value counts as missing.

        Raises ``ValueError`` naming every missing variable, never any value.
        """
        values = {name: env.get(name, "").strip() for name in REQUIRED_ENV_VARS}
        missing = [name for name, value in values.items() if not value]
        if missing:
            raise ValueError(f"missing environment variable(s): {', '.join(missing)}")
        deployment = values["AZURE_OPENAI_DEPLOYMENT"]
        return cls(
            endpoint=resource_url(values["AZURE_OPENAI_ENDPOINT"]),
            api_key=values["AZURE_OPENAI_API_KEY"],
            deployment=deployment,
            api_version=env.get("AZURE_OPENAI_API_VERSION", "").strip() or DEFAULT_API_VERSION,
            model=env.get("AZURE_OPENAI_MODEL", "").strip() or deployment,
        )


def classify_openai_error(error: Exception) -> type[TransientError] | type[PermanentError]:
    """Map any OpenAI SDK exception onto the pipeline's error taxonomy.

    Anything not known to be worth retrying is permanent, so no SDK error can escape
    the retry policy unclassified. A permanent error that rules out the whole
    provider is ``ProviderUnavailableError``.
    """
    if isinstance(error, openai.APIConnectionError):  # includes APITimeoutError
        return TransientError
    if not isinstance(error, openai.APIStatusError):
        return PermanentError
    if error.status_code in _PROVIDER_UNAVAILABLE_STATUSES or (
        error.status_code == 429 and error.code == _EXHAUSTED_QUOTA_CODE
    ):
        return ProviderUnavailableError
    if error.status_code in _TRANSIENT_STATUSES or error.status_code >= 500:
        return TransientError
    return PermanentError


class AzureOpenAILLM:
    """``LLMClient`` backed by an Azure OpenAI deployment.

    The client should be built with ``max_retries=0``: retries belong to the
    pipeline's retry policy so that every attempt is visible in the trace. The
    response reports ``model`` (the configured model), so the trace and the cost
    report price it with the same name the CLI checked at start-up.
    """

    def __init__(self, client: openai.AzureOpenAI, deployment: str, model: str) -> None:
        self._client = client
        self._deployment = deployment
        self._model = model

    def complete(self, request: LLMRequest) -> LLMResponse:
        response_format: Any = {
            "type": "json_schema",
            "json_schema": {
                "name": request.prompt_version,
                "schema": request.output_schema,
                "strict": True,
            },
        }
        try:
            completion = self._client.chat.completions.create(
                model=self._deployment,
                messages=[
                    {"role": "system", "content": request.system},
                    {"role": "user", "content": request.user},
                ],
                response_format=response_format,
                max_completion_tokens=request.max_tokens,
            )
        except openai.OpenAIError as error:
            raise classify_openai_error(error)(f"{type(error).__name__}: {error}") from error

        if not completion.choices:
            raise TransientError("Azure OpenAI response had no choices")
        choice = completion.choices[0]
        if choice.message.refusal:
            raise PermanentError("Azure OpenAI model refused the request")
        if choice.finish_reason in ("length", "content_filter"):
            raise PermanentError(
                f"Azure OpenAI stopped early: finish_reason={choice.finish_reason}"
            )
        if choice.message.content is None:
            raise TransientError("Azure OpenAI response had no content")
        if completion.usage is None:
            raise TransientError("Azure OpenAI response had no usage, so its cost is unknown")

        return LLMResponse(
            content=choice.message.content,
            input_tokens=completion.usage.prompt_tokens,
            output_tokens=completion.usage.completion_tokens,
            model=self._model,
        )
