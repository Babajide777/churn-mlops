"""A small in-memory limit on requests per minute."""

import math
import time
from collections import deque
from collections.abc import Callable
from threading import Lock
from typing import Final

WINDOW_SECONDS: Final = 60


class RateLimiter:
    """Allows `per_minute` requests in any 60-second period."""

    def __init__(self, per_minute: int, clock: Callable[[], float] = time.monotonic) -> None:
        self._per_minute = per_minute
        self._clock = clock
        self._recent: deque[float] = deque()
        self._lock = Lock()  # requests run in several threads

    def seconds_to_wait(self) -> int:
        """Count this request and return 0, or return how long to wait if over the limit."""
        with self._lock:
            now = self._clock()
            while self._recent and now - self._recent[0] >= WINDOW_SECONDS:
                self._recent.popleft()
            if len(self._recent) >= self._per_minute:
                return math.ceil(WINDOW_SECONDS - (now - self._recent[0]))
            self._recent.append(now)
            return 0
