"""The real ``Clock``: wall time in UTC for timestamps, a monotonic clock for durations."""

import time
from datetime import UTC, datetime


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)

    def monotonic_ms(self) -> float:
        return time.monotonic() * 1000
