"""Claude adapter against a fake SDK client: no network, no key."""

from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest

from underwriting.adapters.anthropic_llm import AnthropicLLM, classify_sdk_error
from underwriting.domain.errors import PermanentError, ProviderUnavailableError, TransientError
from underwriting.ports import LLMRequest, LLMResponse

REQUEST = LLMRequest(
    system="system prompt",
    user="user prompt",
    output_schema={"type": "object"},
    prompt_version="intake_v1",
    max_tokens=4096,
)

HTTP_REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def _message(
    text: str | None = '{"ok": true}',
    stop_reason: str = "end_turn",
) -> SimpleNamespace:
    content = [SimpleNamespace(type="thinking", thinking="")]
    if text is not None:
        content.append(SimpleNamespace(type="text", text=text))
    return SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        model="claude-opus-5-5",
        usage=SimpleNamespace(input_tokens=712, output_tokens=214),
    )


def _status_error(cls: type[anthropic.APIStatusError], status: int) -> anthropic.APIStatusError:
    response = httpx2.Response(status, request=HTTP_REQUEST)
    return cls("error", response=response, body=None)


class _FakeMessages:
    def __init__(self, outcome: Any) -> None:
        self._outcome = outcome
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


def _adapter(outcome: Any) -> tuple[AnthropicLLM, _FakeMessages]:
    messages = _FakeMessages(outcome)
    client: Any = SimpleNamespace(messages=messages)
    return AnthropicLLM(client, model="claude-opus-5-5", effort="low"), messages


# ---------- success ----------
def test_complete_returns_text_and_usage() -> None:
    adapter, _ = _adapter(_message())

    assert adapter.complete(REQUEST) == LLMResponse(
        content='{"ok": true}', input_tokens=712, output_tokens=214, model="claude-opus-5-5"
    )


def test_complete_sends_output_schema_as_json_schema_format() -> None:
    adapter, messages = _adapter(_message())

    adapter.complete(REQUEST)

    assert messages.calls[0]["output_config"]["format"] == {
        "type": "json_schema",
        "schema": {"type": "object"},
    }


def test_complete_sends_configured_effort() -> None:
    adapter, messages = _adapter(_message())

    adapter.complete(REQUEST)

    assert messages.calls[0]["output_config"]["effort"] == "low"


def test_complete_sends_request_max_tokens() -> None:
    adapter, messages = _adapter(_message())

    adapter.complete(REQUEST)

    assert messages.calls[0]["max_tokens"] == 4096


# ---------- error mapping ----------
@pytest.mark.parametrize(
    "error",
    [
        anthropic.APITimeoutError(request=HTTP_REQUEST),
        anthropic.APIConnectionError(request=HTTP_REQUEST),
        _status_error(anthropic.RateLimitError, 429),
        _status_error(anthropic.InternalServerError, 500),
    ],
    ids=["timeout", "connection", "rate-limit", "server-error"],
)
def test_complete_retryable_sdk_error_raises_transient_error(error: Exception) -> None:
    adapter, _ = _adapter(error)

    with pytest.raises(TransientError):
        adapter.complete(REQUEST)


@pytest.mark.parametrize(
    "error",
    [
        _status_error(anthropic.BadRequestError, 400),
        _status_error(anthropic.AuthenticationError, 401),
    ],
    ids=["bad-request", "authentication"],
)
def test_complete_non_retryable_sdk_error_raises_permanent_error(error: Exception) -> None:
    adapter, _ = _adapter(error)

    with pytest.raises(PermanentError):
        adapter.complete(REQUEST)


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"], ids=["refusal", "max-tokens"])
def test_complete_unusable_stop_reason_raises_permanent_error(stop_reason: str) -> None:
    adapter, _ = _adapter(_message(stop_reason=stop_reason))

    with pytest.raises(PermanentError):
        adapter.complete(REQUEST)


def test_complete_without_text_block_raises_transient_error() -> None:
    adapter, _ = _adapter(_message(text=None))

    with pytest.raises(TransientError):
        adapter.complete(REQUEST)


# ---------- every SDK error class has a reviewed classification ----------
T, P, U = TransientError, PermanentError, ProviderUnavailableError

# Every error class the pinned SDK exports, with the HTTP status the SDK raises it for
# (None: not an HTTP error) and the category we expect. A class missing from this table
# fails the build, so an SDK upgrade cannot add an error nobody has classified.
EXPECTED_SDK_ERRORS: dict[str, tuple[int | None, type[Exception]]] = {
    # not HTTP errors
    "AnthropicError": (None, P),
    "APIError": (None, P),
    "APIConnectionError": (None, T),
    "APITimeoutError": (None, T),
    "APIResponseValidationError": (200, P),
    "APIWebhookValidationError": (None, P),
    "CredentialsError": (None, U),
    "IdentityTokenFileError": (None, U),
    "WorkloadIdentityError": (None, P),
    "RetryableError": (None, T),
    # generic status error: classified by its status
    "APIStatusError": (500, T),
    # 4xx: the request or the account must change, so retrying cannot help.
    # U (ProviderUnavailableError): our key or account cannot use this provider at all,
    # so no request to it can succeed, but another provider can still answer (M14).
    "BadRequestError": (400, P),
    "CMEKKeyDisabledError": (400, P),
    "CMEKKeyNetworkBlockedError": (400, P),
    "ClaudeCodeKeyCreatorNotMemberError": (400, P),
    "ClaudeCodeVersionTooOldError": (400, P),
    "OrganizationOnHoldError": (400, U),
    "OrganizationTypeNotSupportedError": (400, P),
    "ParentOrganizationRequiredError": (400, P),
    "RequestBodyEncodingInvalidError": (400, P),
    "RequestBodyEncodingUnsupportedError": (400, P),
    "WorkspaceHumanReviewDisabledError": (400, P),
    "AuthenticationError": (401, U),
    "PaymentRequiredError": (402, U),
    "LinkedOrganizationBillingUnavailableError": (402, U),
    "LinkedOrganizationSpendLimitReachedError": (402, U),
    "PermissionDeniedError": (403, U),
    "SandboxEgressRestrictedError": (403, U),
    "NotFoundError": (404, P),
    "PreconditionFailedError": (412, P),
    "ContentTooLargeError": (413, P),
    "RequestTooLargeError": (413, P),
    "RequestBodyTooLargeAfterDecodingError": (413, P),
    "UnprocessableEntityError": (422, P),
    "RequestHeaderFieldsTooLargeError": (431, P),
    "ClientClosedRequestError": (499, P),
    # 4xx worth retrying: the same request can succeed shortly
    "RequestTimeoutError": (408, T),
    "ConflictError": (409, T),
    "RateLimitError": (429, T),
    "RampLimitExceededError": (429, T),
    # 429s that do not clear within the backoff window: the account, not the request
    "EnforcedSpendLimitReachedError": (429, U),
    "ContractSpendLimitReachedError": (429, U),
    # 5xx: server-side and usually temporary
    "InternalServerError": (500, T),
    "HTTPNotImplementedError": (501, P),
    "ServiceUnavailableError": (503, T),
    "CMEKContextUnavailableError": (503, T),
    "CMEKKeyUnreachableError": (503, T),
    "StorageNotReadyError": (503, T),
    "GatewayTimeoutError": (504, T),
    "DeadlineExceededError": (504, T),
    "OverloadedError": (529, T),
}

SDK_ERROR_NAMES = {
    name
    for name, value in vars(anthropic).items()
    if isinstance(value, type) and issubclass(value, anthropic.AnthropicError)
}


def _instance_of(error_class: Any, status: int | None) -> Exception:
    """Build an SDK error the way the SDK does, whatever its constructor needs."""
    response_status = 500 if status is None else status
    constructors: list[Callable[[], Exception]] = [
        lambda: error_class(
            "e", response=httpx2.Response(response_status, request=HTTP_REQUEST), body=None
        ),
        lambda: error_class(request=HTTP_REQUEST),
        lambda: error_class(
            response=httpx2.Response(response_status, request=HTTP_REQUEST), body=None
        ),
        lambda: error_class("e", request=HTTP_REQUEST, body=None),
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
def test_classify_sdk_error_maps_sdk_error_to_expected_category(
    name: str, status: int | None, expected: type[Exception]
) -> None:
    error = _instance_of(getattr(anthropic, name), status)

    result = classify_sdk_error(error)

    assert result is expected


STATUS_CLASSIFICATION = [
    (400, PermanentError),
    (401, ProviderUnavailableError),
    (402, ProviderUnavailableError),
    (403, ProviderUnavailableError),
    (404, PermanentError),
    (408, TransientError),
    (409, TransientError),
    (413, PermanentError),
    (422, PermanentError),
    (429, TransientError),
    (500, TransientError),
    (501, PermanentError),
    (502, TransientError),
    (503, TransientError),
    (504, TransientError),
    (529, TransientError),
]


def _sdk_over(handler: Any) -> AnthropicLLM:
    """A real SDK client whose HTTP layer is ``handler``: no network, real SDK errors."""
    http_client = httpx2.Client(transport=httpx2.MockTransport(handler))
    client = anthropic.Anthropic(api_key="test-key", max_retries=0, http_client=http_client)
    return AnthropicLLM(client, model="claude-opus-5-5")


def _status_handler(status: int) -> Any:
    def handler(request: httpx2.Request) -> httpx2.Response:
        error = {"type": "error", "error": {"type": "api_error", "message": "simulated"}}
        return httpx2.Response(status, json=error, request=request)

    return handler


def _read_timeout(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ReadTimeout("simulated read timeout", request=request)


@pytest.mark.parametrize(
    ("status", "expected"),
    STATUS_CLASSIFICATION,
    ids=[str(status) for status, _ in STATUS_CLASSIFICATION],
)
def test_complete_http_status_from_real_sdk_maps_to_expected_error(
    status: int, expected: type[Exception]
) -> None:
    with pytest.raises(expected):
        _sdk_over(_status_handler(status)).complete(REQUEST)


def test_complete_real_sdk_read_timeout_raises_transient_error() -> None:
    with pytest.raises(TransientError, match="APITimeoutError"):
        _sdk_over(_read_timeout).complete(REQUEST)


def test_classify_sdk_error_spend_limit_means_provider_unavailable() -> None:
    error = _status_error(anthropic.EnforcedSpendLimitReachedError, 429)

    assert classify_sdk_error(error) is ProviderUnavailableError


def test_classify_sdk_error_bad_request_is_not_provider_unavailable() -> None:
    error = _status_error(anthropic.BadRequestError, 400)

    assert classify_sdk_error(error) is PermanentError


def test_classify_sdk_error_response_validation_error_is_permanent() -> None:
    error = anthropic.APIResponseValidationError(
        response=httpx2.Response(200, request=HTTP_REQUEST), body=None
    )

    assert classify_sdk_error(error) is PermanentError
