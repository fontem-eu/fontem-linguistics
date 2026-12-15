"""How many requests a provider may be sent a minute, from this process.

Verda allows 100 requests a minute per account (x-ratelimit-limit-requests,
2026-12-15), and the assistant's key may share that account. Past it, every
request is refused with 429 until the minute rolls over; the breaker counted
those as failures and opened, and whole translation jobs came back unanswered.
Spacing requests out here keeps the service under the limit instead of
finding it.

One pod serves every environment, so a limit per process is the limit.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class RequestRateLimit:
    """At most ``per_minute`` requests in any 60 seconds; 0 means no limit.
    A caller over the limit waits for the oldest request to leave the window."""

    per_minute: int
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], object] = asyncio.sleep
    _sent: deque = field(default_factory=deque)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def acquire(self) -> None:
        if self.per_minute <= 0:
            return
        async with self._lock:
            while True:
                now = self.clock()
                while self._sent and now - self._sent[0] >= 60.0:
                    self._sent.popleft()
                if len(self._sent) < self.per_minute:
                    self._sent.append(now)
                    return
                await self.sleep(60.0 - (now - self._sent[0]))
