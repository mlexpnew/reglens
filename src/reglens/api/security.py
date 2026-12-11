"""API key authentication and per-key rate limiting (in-process token bucket)."""

from __future__ import annotations

import hashlib
import hmac
import threading
import time


def key_id(key: str) -> str:
    """Short, non-reversible id for a key, safe to put in logs and metrics."""
    return hashlib.sha256(key.encode()).hexdigest()[:8]


class ApiKeys:
    """Constant-time check against a fixed set of keys. An empty set rejects everything."""

    def __init__(self, keys: list[str]) -> None:
        self._keys = [k for k in (k.strip() for k in keys) if k]

    def __len__(self) -> int:
        return len(self._keys)

    def valid(self, presented: str | None) -> bool:
        if not presented:
            return False
        # compare against every key so timing does not reveal which one matched
        ok = False
        for k in self._keys:
            ok |= hmac.compare_digest(presented.encode(), k.encode())
        return ok


class RateLimiter:
    """Token bucket per caller: `per_minute` requests, refilled continuously.

    Fine for one process. Behind several replicas, move the buckets to Redis.
    """

    def __init__(self, per_minute: int, clock=time.monotonic) -> None:
        self.capacity = float(max(per_minute, 1))
        self.rate = self.capacity / 60.0
        self._clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def acquire(self, caller: str) -> float:
        """Take one token. Returns 0 if allowed, else seconds until a token is free."""
        now = self._clock()
        with self._lock:
            tokens, last = self._buckets.get(caller, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens >= 1:
                self._buckets[caller] = (tokens - 1, now)
                return 0.0
            self._buckets[caller] = (tokens, now)
            return (1 - tokens) / self.rate
