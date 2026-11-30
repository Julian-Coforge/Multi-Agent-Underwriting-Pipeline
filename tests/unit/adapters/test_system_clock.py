"""The real clock: UTC wall time and a monotonic millisecond counter."""

from datetime import UTC

from underwriting.adapters.system_clock import SystemClock


def test_system_clock_now_is_utc() -> None:
    assert SystemClock().now().tzinfo is UTC


def test_system_clock_monotonic_never_goes_backwards() -> None:
    clock = SystemClock()
    first = clock.monotonic_ms()

    second = clock.monotonic_ms()

    assert second >= first
