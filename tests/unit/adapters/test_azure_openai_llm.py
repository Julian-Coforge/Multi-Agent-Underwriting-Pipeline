"""Azure OpenAI adapter against a fake SDK client: no network, no key (M14)."""

from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest

from underwriting.adapters.azure_openai_llm import (
    AzureOpenAILLM,
    AzureOpenAISettings,
    classify_openai_error,
)
from underwriting.domain.errors import PermanentError, ProviderUnavailableError, TransientError
from underwriting.ports import LLMRequest, LLMResponse

SCHEMA = {"type": "object", "properties": {}, "additionalProperties": False}
REQUEST = LLMRequest(
    system="system prompt",
    user="user prompt",
    output_schema=SCHEMA,
    prompt_version="intake_v2",
    max_tokens=4096,
)
DEPLOYMENT = "uw-fallback"
MODEL = "gpt-4.1-mini"
HTTP_REQUEST = httpx2.Request("POST", "https://example.openai.azure.com/openai/v1/chat")


def _completion(
    content: str | None = '{"ok": true}',
    finish_reason: str = "stop",
    refusal: str | None = None,
    usage: SimpleNamespace | None = None,
) -> SimpleNamespace:
    message = SimpleNamespace(content=content, refusal=refusal)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
        model="gpt-4.1-mini-2025-04-14",
        usage=usage or SimpleNamespace(prompt_tokens=650, completion_tokens=180),
    )


class _FakeCompletions:
    def __init__(self, outcome: Any) -> None:
        self._outcome = outcome
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


def _adapter(outcome: Any) -> tuple[AzureOpenAILLM, _FakeCompletions]:
    completions = _FakeCompletions(outcome)
    client: Any = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return AzureOpenAILLM(client, deployment=DEPLOYMENT, model=MODEL), completions


def _status_error(cls: Any, status: int, code: str | None = None) -> Exception:
    body = {"code": code, "message": "simulated"} if code else None
    error: Exception = cls(
        "error", response=httpx2.Response(status, request=HTTP_REQUEST), body=body
    )
    return error


# ---------- success ----------
def test_complete_returns_content_and_usage() -> None:
    adapter, _ = _adapter(_completion())

    assert adapter.complete(REQUEST) == LLMResponse(
        content='{"ok": true}', input_tokens=650, output_tokens=180, model=MODEL
    )


def test_complete_sends_the_deployment_as_model() -> None:
    adapter, completions = _adapter(_completion())

    adapter.complete(REQUEST)

    assert completions.calls[0]["model"] == DEPLOYMENT


def test_complete_sends_system_then_user_message() -> None:
    adapter, completions = _adapter(_completion())

    adapter.complete(REQUEST)

    assert completions.calls[0]["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user prompt"},
    ]


def test_complete_sends_output_schema_as_strict_json_schema() -> None:
    adapter, completions = _adapter(_completion())

    adapter.complete(REQUEST)

    assert completions.calls[0]["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "intake_v2", "schema": SCHEMA, "strict": True},
    }


def test_complete_sends_request_max_tokens_as_max_completion_tokens() -> None:
    adapter, completions = _adapter(_completion())

    adapter.complete(REQUEST)

    assert completions.calls[0]["max_completion_tokens"] == 4096


# ---------- unusable responses ----------
def test_complete_refusal_raises_permanent_error() -> None:
    adapter, _ = _adapter(_completion(content=None, refusal="I can't help with that."))

    with pytest.raises(PermanentError, match="refused"):
        adapter.complete(REQUEST)


@pytest.mark.parametrize("finish_reason", ["length", "content_filter"], ids=str)
def test_complete_unusable_finish_reason_raises_permanent_error(finish_reason: str) -> None:
    adapter, _ = _adapter(_completion(finish_reason=finish_reason))

    with pytest.raises(PermanentError, match=finish_reason):
        adapter.complete(REQUEST)


def test_complete_without_content_raises_transient_error() -> None:
    adapter, _ = _adapter(_completion(content=None))

    with pytest.raises(TransientError):
        adapter.complete(REQUEST)


def test_complete_without_choices_raises_transient_error() -> None:
    adapter, _ = _adapter(SimpleNamespace(choices=[], usage=None))

    with pytest.raises(TransientError):
        adapter.complete(REQUEST)


def test_complete_without_usage_raises_transient_error() -> None:
    completion = _completion()
    completion.usage = None
    adapter, _ = _adapter(completion)

    with pytest.raises(TransientError, match="usage"):
        adapter.complete(REQUEST)


# ---------- error mapping through the adapter ----------
def test_complete_timeout_raises_transient_error() -> None:
    adapter, _ = _adapter(openai.APITimeoutError(request=HTTP_REQUEST))

    with pytest.raises(TransientError, match="APITimeoutError"):
        adapter.complete(REQUEST)


def test_complete_bad_key_raises_provider_unavailable_error() -> None:
    adapter, _ = _adapter(_status_error(openai.AuthenticationError, 401))

    with pytest.raises(ProviderUnavailableError):
        adapter.complete(REQUEST)


# ---------- every SDK error class has a reviewed classification ----------
T, P, U = TransientError, PermanentError, ProviderUnavailableError

# Every public error class the pinned SDK exports, with the HTTP status it is raised
# for (None: not an HTTP error) and the expected category. A class missing from this
# table fails the build, so an SDK upgrade cannot add an error nobody has classified.
EXPECTED_SDK_ERRORS: dict[str, tuple[int | None, type[Exception]]] = {
    # not HTTP errors
    "OpenAIError": (None, P),
    "APIError": (None, P),
    "APIConnectionError": (None, T),
    "APITimeoutError": (None, T),
    "APIResponseValidationError": (200, P),
    "ContentFilterFinishReasonError": (None, P),
    "LengthFinishReasonError": (None, P),
    "WebSocketConnectionClosedError": (None, P),
    "WebSocketQueueFullError": (None, P),
    # generic status error: classified by its status
    "APIStatusError": (500, T),
    # 4xx: the request must change
    "BadRequestError": (400, P),
    "NotFoundError": (404, P),
    "UnprocessableEntityError": (422, P),
    # 4xx: our key or account cannot use this provider at all
    "AuthenticationError": (401, U),
    "OAuthError": (401, U),
    "PermissionDeniedError": (403, U),
    # 4xx worth retrying
    "ConflictError": (409, T),
    "RateLimitError": (429, T),
    # 5xx: server-side and usually temporary
    "InternalServerError": (500, T),
}

SDK_ERROR_NAMES = {
    name
    for name, value in dict(vars(openai)).items()
    if not name.startswith("_")
    and isinstance(value, type)
    and issubclass(value, openai.OpenAIError)
}


def _instance_of(error_class: Any, status: int | None) -> Exception:
    """Build an SDK error the way the SDK does, whatever its constructor needs."""
    response = httpx2.Response(500 if status is None else status, request=HTTP_REQUEST)
    constructors: list[Callable[[], Exception]] = [
        lambda: error_class("e", response=response, body=None),
        lambda: error_class(response=response, body=None),
        lambda: error_class(response, None),
        lambda: error_class(request=HTTP_REQUEST),
        lambda: error_class("e", HTTP_REQUEST, body=None),
        lambda: error_class(completion=SimpleNamespace(usage=None)),
        lambda: error_class("e", unsent_messages=[]),
        lambda: error_class("e"),
    ]
    return next(_first_that_builds(constructors))


def _first_that_builds(constructors: list[Callable[[], Exception]]) -> Iterator[Exception]:
    for build in constructors:
        try:
            yield build()
        except TypeError:
            continue


def test_every_sdk_error_class_has_an_expected_classification() -> None:
    unclassified = SDK_ERROR_NAMES - EXPECTED_SDK_ERRORS.keys()

    assert unclassified == set()


def test_expected_classifications_name_only_real_sdk_errors() -> None:
    unknown = EXPECTED_SDK_ERRORS.keys() - SDK_ERROR_NAMES

    assert unknown == set()


@pytest.mark.parametrize(
    ("name", "status", "expected"),
    [(name, status, expected) for name, (status, expected) in sorted(EXPECTED_SDK_ERRORS.items())],
    ids=sorted(EXPECTED_SDK_ERRORS),
)
def test_classify_openai_error_maps_sdk_error_to_expected_category(
    name: str, status: int | None, expected: type[Exception]
) -> None:
    error = _instance_of(getattr(openai, name), status)

    result = classify_openai_error(error)

    assert result is expected


@pytest.mark.parametrize(
    ("status", "expected"),
    [(408, T), (409, T), (429, T), (500, T), (502, T), (503, T), (400, P), (404, P), (401, U)],
    ids=str,
)
def test_classify_openai_error_generic_status_maps_to_expected_category(
    status: int, expected: type[Exception]
) -> None:
    error = _status_error(openai.APIStatusError, status)

    assert classify_openai_error(error) is expected


def test_classify_openai_error_exhausted_quota_means_provider_unavailable() -> None:
    error = _status_error(openai.RateLimitError, 429, code="insufficient_quota")

    assert classify_openai_error(error) is ProviderUnavailableError


# ---------- real SDK client over a fake HTTP layer ----------
def _sdk_over(handler: Any) -> AzureOpenAILLM:
    http_client = httpx2.Client(transport=httpx2.MockTransport(handler))
    client = openai.AzureOpenAI(
        azure_endpoint="https://example.openai.azure.com",
        api_key="test-key",
        api_version="2024-10-21",
        max_retries=0,
        http_client=http_client,
    )
    return AzureOpenAILLM(client, deployment=DEPLOYMENT, model=MODEL)


def _status_handler(status: int) -> Any:
    def handler(request: httpx2.Request) -> httpx2.Response:
        error = {"error": {"code": "simulated", "message": "simulated"}}
        return httpx2.Response(status, json=error, request=request)

    return handler


@pytest.mark.parametrize(
    ("status", "expected"),
    [(401, U), (403, U), (400, P), (429, T), (500, T), (503, T)],
    ids=str,
)
def test_complete_http_status_from_real_sdk_maps_to_expected_error(
    status: int, expected: type[Exception]
) -> None:
    with pytest.raises(expected):
        _sdk_over(_status_handler(status)).complete(REQUEST)


def test_complete_real_sdk_reads_a_chat_completion() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        body = {
            "id": "c1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4.1-mini-2025-04-14",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": '{"ok": true}', "refusal": None},
                }
            ],
            "usage": {"prompt_tokens": 650, "completion_tokens": 180, "total_tokens": 830},
        }
        return httpx2.Response(200, json=body, request=request)

    assert _sdk_over(handler).complete(REQUEST).content == '{"ok": true}'


# ---------- settings from the environment ----------
ENV = {
    "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com",
    "AZURE_OPENAI_API_KEY": "secret-key",
    "AZURE_OPENAI_DEPLOYMENT": "gpt-4.1-mini",
    "AZURE_OPENAI_API_VERSION": "2024-10-21",
}


def test_settings_from_env_reads_the_deployment() -> None:
    assert AzureOpenAISettings.from_env(ENV).deployment == "gpt-4.1-mini"


def test_settings_model_defaults_to_the_deployment_name() -> None:
    assert AzureOpenAISettings.from_env(ENV).model == "gpt-4.1-mini"


def test_settings_model_can_differ_from_the_deployment_name() -> None:
    env = {**ENV, "AZURE_OPENAI_DEPLOYMENT": "uw-fallback", "AZURE_OPENAI_MODEL": "gpt-4.1-mini"}

    assert AzureOpenAISettings.from_env(env).model == "gpt-4.1-mini"


@pytest.mark.parametrize(
    "pasted",
    [
        "https://example.services.ai.azure.com/openai/v1/responses",
        "https://example.services.ai.azure.com/openai/deployments/x/chat/completions?api-version=1",
        "https://example.services.ai.azure.com",
    ],
    ids=["v1-responses-path", "deployment-path-and-query", "no-trailing-slash"],
)
def test_settings_endpoint_is_trimmed_to_the_resource_url(pasted: str) -> None:
    settings = AzureOpenAISettings.from_env({**ENV, "AZURE_OPENAI_ENDPOINT": pasted})

    assert settings.endpoint == "https://example.services.ai.azure.com/"


def test_settings_endpoint_without_a_host_is_rejected() -> None:
    with pytest.raises(ValueError, match="AZURE_OPENAI_ENDPOINT"):
        AzureOpenAISettings.from_env({**ENV, "AZURE_OPENAI_ENDPOINT": "not a url"})


def test_settings_api_version_has_a_default() -> None:
    env = {k: v for k, v in ENV.items() if k != "AZURE_OPENAI_API_VERSION"}

    assert AzureOpenAISettings.from_env(env).api_version == "2024-10-21"


@pytest.mark.parametrize(
    "missing", ["AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT"], ids=str
)
def test_settings_missing_required_variable_is_named(missing: str) -> None:
    env = {k: v for k, v in ENV.items() if k != missing}

    with pytest.raises(ValueError, match=missing):
        AzureOpenAISettings.from_env(env)


def test_settings_blank_variable_counts_as_missing() -> None:
    with pytest.raises(ValueError, match="AZURE_OPENAI_API_KEY"):
        AzureOpenAISettings.from_env({**ENV, "AZURE_OPENAI_API_KEY": "  "})


def test_settings_repr_never_shows_the_key() -> None:
    assert "secret-key" not in repr(AzureOpenAISettings.from_env(ENV))
