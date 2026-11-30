"""The real sleeper waits for the requested time."""

import time

from underwriting.adapters.system_sleeper import SystemSleeper


def test_system_sleeper_waits_at_least_the_requested_time() -> None:
    start = time.monotonic()

    SystemSleeper().sleep(0.01)

    assert time.monotonic() - start >= 0.01
