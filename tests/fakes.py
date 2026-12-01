"""Deterministic fakes shared by unit and integration tests. No network, no clock."""

from collections.abc import Sequence
from datetime import UTC, datetime

from underwriting.domain.models import PropertyReport
from underwriting.observability.trace_event import TraceEvent
from underwriting.ports import LLMClient, LLMRequest, LLMResponse

FAKE_MODEL = "claude-opus-5-5"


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
    ) -> None:
        self._script = list(script)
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
            model=FAKE_MODEL,
        )


class ExplodingPropertyData:
    """Fails the test if called. Proves a lookup is skipped (``# raises if`` tests)."""

    def property_report(self, postcode: str) -> PropertyReport | None:
        raise AssertionError(f"property data must not be called (postcode {postcode!r})")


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
            raise AssertionError(f"{self._forbidden} must not be called")
        return self._inner.complete(request)
