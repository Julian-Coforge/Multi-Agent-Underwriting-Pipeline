"""The trace event schema: one event per agent attempt (plan: tracing and logging).

The lab requires agent, input, output, duration and tokens on every step. They
are required fields here, so an event missing one cannot be built at all. A failed
attempt still carries ``output=None`` and explicit token counts (zero when the
model was never reached), never an omitted field.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TraceStatus(StrEnum):
    OK = "ok"
    RETRY = "retry"  # this attempt failed transiently and another attempt follows
    FAILED = "failed"  # this attempt failed and no attempt follows
    ESCALATED = "escalated"  # the orchestrator gave the case to a human
    BACKOFF = "backoff"  # the orchestrator waited before the next attempt (no model call)


class TokenUsage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    input: int = Field(ge=0)
    output: int = Field(ge=0)
    total: int = Field(ge=0)

    @model_validator(mode="after")
    def _total_is_sum(self) -> Self:
        if self.total != self.input + self.output:
            raise ValueError("total must equal input + output")
        return self

    @classmethod
    def of(cls, input_tokens: int, output_tokens: int) -> TokenUsage:
        return cls(input=input_tokens, output=output_tokens, total=input_tokens + output_tokens)


class TraceEvent(BaseModel):
    """One attempt of one agent within one case: one line of the JSONL trace."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trace_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    span_id: str = Field(min_length=1)
    step: str = Field(min_length=1)
    agent: str = Field(min_length=1)
    attempt: int = Field(ge=1)
    status: TraceStatus
    input: dict[str, Any]
    output: dict[str, Any] | None
    duration_ms: float = Field(ge=0)
    tokens: TokenUsage
    cost_usd: float = Field(ge=0)
    model: str | None
    # The planned model that failed before ``model`` answered, and its error (M13).
    # Defaults to None so traces written before M13 still load.
    fallback_from: str | None = None
    prompt_version: str | None
    error: str | None
    timestamp: datetime
