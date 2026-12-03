"""Ports: the only shapes the core knows external dependencies by.

Agents and the orchestrator take these Protocols as arguments. Real
implementations live in ``adapters/`` and are wired only in the CLI entry
point; tests pass small deterministic fakes. This keeps vendor SDK types out
of the core (production standards: one adapter per vendor).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from underwriting.domain.models import ClaimRecord, CreditReport, PropertyReport
from underwriting.observability.trace_event import TraceEvent


@dataclass(frozen=True, slots=True)
class LLMRequest:
    """One model call, independent of any provider SDK."""

    system: str
    user: str
    output_schema: dict[str, Any]
    prompt_version: str
    max_tokens: int = 1024


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """What the core needs back from a model call, including what tracing needs."""

    content: str
    input_tokens: int
    output_tokens: int
    model: str
    # Set only when a fallback model answered: which model failed first, and why (M13).
    fallback_from: str | None = None


class LLMClient(Protocol):
    def complete(self, request: LLMRequest) -> LLMResponse: ...


class Clock(Protocol):
    """Injected so durations and timestamps are deterministic in tests."""

    def now(self) -> datetime: ...

    def monotonic_ms(self) -> float: ...


class Sleeper(Protocol):
    """Injected so retry backoff takes no real time in tests."""

    def sleep(self, seconds: float) -> None: ...


class CreditBureau(Protocol):
    def credit_report(self, national_id: str) -> CreditReport: ...


class ClaimsHistory(Protocol):
    def claims_for(self, national_id: str) -> tuple[ClaimRecord, ...]: ...


class PropertyData(Protocol):
    def property_report(self, postcode: str) -> PropertyReport | None: ...


class TraceSink(Protocol):
    """Where trace events go: a JSONL file in production, a list in tests."""

    def emit(self, event: TraceEvent) -> None: ...
