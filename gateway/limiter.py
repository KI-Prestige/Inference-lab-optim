"""Sliding-window RPM and concurrency admission control for the gateway."""

from collections import defaultdict, deque
from contextlib import contextmanager
from threading import Lock
import time


class AdmissionError(Exception):
    def __init__(self, reason: str, status_code: int, message: str, retry_after_seconds: float = 1.0):
        super().__init__(message)
        self.reason = reason
        self.status_code = status_code
        self.message = message
        self.retry_after_seconds = retry_after_seconds


class AdmissionController:
    def __init__(self, *, global_max_concurrent: int, clock=time.monotonic):
        self.global_max_concurrent = global_max_concurrent
        self._clock = clock
        self._lock = Lock()
        self._global_in_flight = 0
        self._user_in_flight: dict[str, int] = defaultdict(int)
        self._user_timestamps: dict[str, deque[float]] = defaultdict(deque)

    @contextmanager
    def admit(self, *, user_id: str, rpm_limit: int, user_max_concurrent: int):
        now = self._clock()
        with self._lock:
            window = self._user_timestamps[user_id]
            while window and now - window[0] >= 60.0:
                window.popleft()
            if len(window) >= rpm_limit:
                retry = max(1.0, 60.0 - (now - window[0]))
                raise AdmissionError(
                    "rpm", 429,
                    f"User rate limit exceeded ({rpm_limit} requests/min).",
                    retry_after_seconds=retry,
                )
            if self._user_in_flight[user_id] >= user_max_concurrent:
                raise AdmissionError(
                    "user_concurrency", 429,
                    f"Per-user concurrency limit exceeded ({user_max_concurrent} in-flight).",
                    retry_after_seconds=2.0,
                )
            if self._global_in_flight >= self.global_max_concurrent:
                raise AdmissionError(
                    "global_concurrency", 503,
                    f"Server capacity limit reached ({self.global_max_concurrent} in-flight). Retry shortly.",
                    retry_after_seconds=2.0,
                )
            window.append(now)
            self._user_in_flight[user_id] += 1
            self._global_in_flight += 1
        try:
            yield
        finally:
            with self._lock:
                self._user_in_flight[user_id] = max(0, self._user_in_flight[user_id] - 1)
                self._global_in_flight = max(0, self._global_in_flight - 1)
