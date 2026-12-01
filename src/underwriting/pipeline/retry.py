"""Retry then escalate (plan: failure handling; Integration lecture, Use Case 5).

A transient failure (timeout, rate limit, malformed or policy-breaking output) is
retried with exponential backoff. A permanent failure, or a transient one that
outlasts every attempt, becomes ``StepEscalatedError``: the orchestrator then refers the
case to a human instead of guessing. Nothing here sleeps for real; the ``Sleeper``
is injected, so tests take no time and can check the delays.
"""

from collections.abc import Callable
from dataclasses import dataclass

from underwriting.domain.errors import PermanentError, TransientError, UnderwritingError
from underwriting.ports import Sleeper


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """``max_attempts`` tries in total; the wait doubles after each failed try."""

    max_attempts: int = 3
    base_delay_seconds: float = 0.5

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.base_delay_seconds < 0:
            raise ValueError("base_delay_seconds cannot be negative")

    def delay_after(self, attempt: int) -> float:
        """Seconds to wait after failed attempt ``attempt`` (1-based): 0.5, then 1.0, ..."""
        return self.base_delay_seconds * 2.0 ** (attempt - 1)


class StepEscalatedError(UnderwritingError):
    """A step could not produce a valid result; the case must go to a human."""

    def __init__(self, step: str, attempts: int, error: UnderwritingError) -> None:
        self.step = step
        self.attempts = attempts
        self.permanent = isinstance(error, PermanentError)
        self.error = f"{type(error).__name__}: {error}"
        super().__init__(f"{step} escalated after {attempts} attempt(s): {self.error}")


def call_with_retry[T](
    attempt_once: Callable[[int, bool], T],
    step: str,
    policy: RetryPolicy,
    sleeper: Sleeper,
) -> T:
    """Call ``attempt_once(attempt, retry_follows)`` until it succeeds or must escalate.

    ``retry_follows`` tells the attempt whether a failure would be retried, so the
    trace can mark it ``retry`` or ``failed``. A ``PermanentError`` is never retried.
    Any other exception (an unclassified error or a bug) is treated as permanent and
    escalated, so a step failure always ends with the case referred to a human,
    never with the orchestrator raising.
    """
    for attempt in range(1, policy.max_attempts):
        try:
            return attempt_once(attempt, True)
        except TransientError:
            sleeper.sleep(policy.delay_after(attempt))
        except Exception as error:
            raise StepEscalatedError(step, attempt, _as_underwriting_error(error)) from error
    try:
        return attempt_once(policy.max_attempts, False)
    except Exception as error:
        raise StepEscalatedError(
            step, policy.max_attempts, _as_underwriting_error(error)
        ) from error


def _as_underwriting_error(error: Exception) -> UnderwritingError:
    if isinstance(error, UnderwritingError):
        return error
    return PermanentError(f"unclassified {type(error).__name__}: {error}")
