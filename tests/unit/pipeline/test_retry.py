"""Retry then escalate: transient failures are retried, permanent ones are not."""

import contextlib
from collections.abc import Callable

import pytest

from tests.fakes import RecordingSleeper
from underwriting.domain.errors import PermanentError, TransientError
from underwriting.pipeline.retry import RetryPolicy, StepEscalatedError, call_with_retry

POLICY = RetryPolicy(max_attempts=3, base_delay_seconds=0.5)


class _FailingAttempts:
    """An attempt function that raises scripted errors first, then returns "done"."""

    def __init__(self, errors: list[Exception]) -> None:
        self._errors = list(errors)
        self.calls: list[tuple[int, bool]] = []

    def __call__(self, attempt: int, retry_follows: bool) -> str:
        self.calls.append((attempt, retry_follows))
        if self._errors:
            raise self._errors.pop(0)
        return "done"


def _timeouts(count: int) -> list[Exception]:
    return [TransientError("APITimeoutError") for _ in range(count)]


def _escalation(attempts: Callable[[int, bool], str]) -> StepEscalatedError:
    try:
        call_with_retry(attempts, "risk_scoring", POLICY, RecordingSleeper())
    except StepEscalatedError as escalated:
        return escalated
    raise AssertionError("expected the step to escalate")


TRANSIENT_ESCALATION = _escalation(_FailingAttempts(_timeouts(3)))
PERMANENT_ESCALATION = _escalation(_FailingAttempts([PermanentError("bad request")]))


# ---------- recovery ----------
def test_first_attempt_success_returns_result() -> None:
    result = call_with_retry(_FailingAttempts([]), "risk_scoring", POLICY, RecordingSleeper())

    assert result == "done"


def test_success_on_third_attempt_returns_result() -> None:
    attempts = _FailingAttempts(_timeouts(2))

    result = call_with_retry(attempts, "risk_scoring", POLICY, RecordingSleeper())

    assert result == "done"


def test_success_on_first_attempt_never_waits() -> None:
    sleeper = RecordingSleeper()

    call_with_retry(_FailingAttempts([]), "risk_scoring", POLICY, sleeper)

    assert sleeper.waits == []


def test_waits_back_off_between_attempts() -> None:
    sleeper = RecordingSleeper()

    call_with_retry(_FailingAttempts(_timeouts(2)), "risk_scoring", POLICY, sleeper)

    assert sleeper.waits == [0.5, 1.0]


def test_only_last_attempt_is_told_no_retry_follows() -> None:
    attempts = _FailingAttempts(_timeouts(2))

    call_with_retry(attempts, "risk_scoring", POLICY, RecordingSleeper())

    assert attempts.calls == [(1, True), (2, True), (3, False)]


# ---------- escalation ----------
def test_transient_failures_up_to_limit_escalate() -> None:
    with pytest.raises(StepEscalatedError):
        call_with_retry(_FailingAttempts(_timeouts(3)), "risk_scoring", POLICY, RecordingSleeper())


def test_transient_escalation_names_the_step() -> None:
    assert TRANSIENT_ESCALATION.step == "risk_scoring"


def test_transient_escalation_counts_every_attempt() -> None:
    assert TRANSIENT_ESCALATION.attempts == 3


def test_transient_escalation_is_not_permanent() -> None:
    assert TRANSIENT_ESCALATION.permanent is False


def test_escalation_records_error_class_and_message() -> None:
    assert TRANSIENT_ESCALATION.error == "TransientError: APITimeoutError"


def test_escalation_stops_calling_after_the_limit() -> None:
    attempts = _FailingAttempts(_timeouts(5))

    _escalation(attempts)

    assert len(attempts.calls) == 3


def test_permanent_error_escalates_after_one_attempt() -> None:
    assert PERMANENT_ESCALATION.attempts == 1


def test_permanent_escalation_is_marked_permanent() -> None:
    assert PERMANENT_ESCALATION.permanent is True


def test_permanent_error_is_never_waited_on() -> None:
    sleeper = RecordingSleeper()

    with contextlib.suppress(StepEscalatedError):
        call_with_retry(_FailingAttempts([PermanentError("bad")]), "intake", POLICY, sleeper)

    assert sleeper.waits == []


# ---------- policy ----------
@pytest.mark.parametrize(
    ("attempt", "expected"),
    [(1, 0.5), (2, 1.0), (3, 2.0)],
    ids=["after-first", "after-second", "after-third"],
)
def test_delay_doubles_after_each_attempt(attempt: int, expected: float) -> None:
    assert POLICY.delay_after(attempt) == expected


def test_default_policy_allows_three_attempts() -> None:
    assert RetryPolicy().max_attempts == 3


def test_policy_rejects_zero_attempts() -> None:
    with pytest.raises(ValueError, match="max_attempts"):
        RetryPolicy(max_attempts=0)


def test_policy_rejects_negative_delay() -> None:
    with pytest.raises(ValueError, match="base_delay_seconds"):
        RetryPolicy(base_delay_seconds=-0.1)


def test_single_attempt_policy_escalates_without_waiting() -> None:
    sleeper = RecordingSleeper()
    policy = RetryPolicy(max_attempts=1)

    with contextlib.suppress(StepEscalatedError):
        call_with_retry(_FailingAttempts(_timeouts(1)), "intake", policy, sleeper)

    assert sleeper.waits == []


# ---------- unclassified exceptions escalate instead of crashing the case ----------
UNCLASSIFIED_ESCALATION = _escalation(_FailingAttempts([KeyError("surprise")]))


def test_call_with_retry_unclassified_exception_escalates_after_one_attempt() -> None:
    assert UNCLASSIFIED_ESCALATION.attempts == 1


def test_call_with_retry_unclassified_exception_escalates_as_permanent() -> None:
    assert UNCLASSIFIED_ESCALATION.permanent is True


def test_call_with_retry_unclassified_exception_on_last_attempt_escalates() -> None:
    escalated = _escalation(_FailingAttempts([*_timeouts(2), KeyError("surprise")]))

    assert escalated.error == "PermanentError: unclassified KeyError: 'surprise'"
