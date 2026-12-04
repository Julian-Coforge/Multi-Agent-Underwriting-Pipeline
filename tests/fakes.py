"""Deterministic fakes shared by unit and integration tests. No network, no clock."""

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

from underwriting.adapters.mock_sources import InMemoryCreditBureau
from underwriting.domain.errors import ProviderUnavailableError, TransientError
from underwriting.domain.models import CreditReport, PropertyReport
from underwriting.observability.trace_event import TraceEvent
from underwriting.ports import LLMClient, LLMRequest, LLMResponse
from underwriting.steps import step_of

FAKE_MODEL = "claude-opus-5-5"


class UnexpectedCallError(BaseException):
    """Raised by exploding fakes. A ``BaseException``, not an ``Exception``, so the
    pipeline's escalate-anything safety net cannot swallow it: the test fails."""


class ScriptedLLM:
    """Returns scripted outputs in order and records every request it receives.

    A script entry is either the content string to return or an exception to raise,
    so one fake covers success, malformed output and failure paths.
    """

    def __init__(
        self,
        script: Sequence[str | Exception],
        input_tokens: int = 700,
        output_tokens: int = 200,
        model: str = FAKE_MODEL,
    ) -> None:
        self._script = list(script)
        self._model = model
        self._input_tokens = input_tokens
        self._output_tokens = output_tokens
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        step = self._script.pop(0)
        if isinstance(step, Exception):
            raise step
        return LLMResponse(
            content=step,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            model=self._model,
        )


class ReplyByStepLLM:
    """Answers each request with the reply for its step, as ``model``.

    Unlike ``ScriptedLLM`` the order of calls does not matter, so one fake serves
    any routing plan: each model client answers whichever steps are routed to it.
    """

    def __init__(self, replies_by_step: Mapping[str, str], model: str = FAKE_MODEL) -> None:
        self._replies = dict(replies_by_step)
        self._model = model

    def complete(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(
            content=self._replies[step_of(request)],
            input_tokens=700,
            output_tokens=200,
            model=self._model,
        )


class ExplodingLLM:
    """Fails the test if called. Proves a request was routed elsewhere."""

    def complete(self, request: LLMRequest) -> LLMResponse:
        raise UnexpectedCallError(f"this model must not be called ({request.prompt_version})")


class ExplodingPropertyData:
    """Fails the test if called. Proves a lookup is skipped (``# raises if`` tests)."""

    def property_report(self, postcode: str) -> PropertyReport | None:
        raise UnexpectedCallError(f"property data must not be called (postcode {postcode!r})")


class FakeClock:
    """A fixed wall time, and a monotonic clock that advances ``tick_ms`` per reading.

    The tracer reads the monotonic clock once at the start and once at the end of
    a span, so every span lasts exactly ``tick_ms``.
    """

    def __init__(
        self, wall: datetime = datetime(2026, 12, 1, 14, 0, tzinfo=UTC), tick_ms: float = 250.0
    ) -> None:
        self._wall = wall
        self._tick_ms = tick_ms
        self._readings = 0

    def now(self) -> datetime:
        return self._wall

    def monotonic_ms(self) -> float:
        reading = self._readings * self._tick_ms
        self._readings += 1
        return reading


class InMemoryTraceSink:
    def __init__(self) -> None:
        self.events: list[TraceEvent] = []

    def emit(self, event: TraceEvent) -> None:
        self.events.append(event)


class RecordingSleeper:
    """Records requested waits instead of sleeping, so retry tests take no time."""

    def __init__(self) -> None:
        self.waits: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)


class ForbiddenStepLLM:
    """Delegates to ``inner`` but fails the test if a forbidden step calls the model."""

    def __init__(self, inner: LLMClient, forbidden_step: str) -> None:
        self._inner = inner
        self._forbidden = forbidden_step

    def complete(self, request: LLMRequest) -> LLMResponse:
        if request.prompt_version.startswith(self._forbidden):
            raise UnexpectedCallError(f"{self._forbidden} must not be called")
        return self._inner.complete(request)


class FlakyCreditBureau:
    """A credit bureau whose first ``failures`` lookups time out, then answers normally."""

    def __init__(self, failures: int) -> None:
        self._remaining = failures
        self._inner = InMemoryCreditBureau()
        self.calls = 0

    def credit_report(self, national_id: str) -> CreditReport:
        self.calls += 1
        if self._remaining > 0:
            self._remaining -= 1
            raise TransientError("credit bureau timed out")
        return self._inner.credit_report(national_id)


class BrokenLLM:
    """Raises an exception the pipeline does not classify, like a bug would."""

    def complete(self, request: LLMRequest) -> LLMResponse:
        raise KeyError("unexpected_field")


class UnavailableLLM:
    """A provider that rejects every call, like one with a bad key or a spent budget."""

    def __init__(self, reason: str = "AuthenticationError: invalid x-api-key") -> None:
        self._reason = reason
        self.calls = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        raise ProviderUnavailableError(self._reason)
