"""The real ``Sleeper``: waits for real between retry attempts."""

import time


class SystemSleeper:
    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)
