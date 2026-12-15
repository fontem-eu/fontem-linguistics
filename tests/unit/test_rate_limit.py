"""The hosted provider's requests-per-minute limit, and its 429s."""
from __future__ import annotations

import asyncio

import httpx
import pytest

from src.backends.hosted import HostedTransientError
from src.backends.openai_chat import post_with_retries
from src.infra.rate_limit import RequestRateLimit

pytestmark = pytest.mark.asyncio


class _Clock:
    """Time that moves only when something sleeps."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(round(seconds, 3))
        self.now += seconds


async def test_the_limit_spaces_requests_out_over_the_minute():
    clock = _Clock()
    limit = RequestRateLimit(3, clock=clock, sleep=clock.sleep)
    for _ in range(3):
        await limit.acquire()
        clock.now += 1.0
    assert not clock.slept
    await limit.acquire()                    # the 4th waits for the 1st to leave the minute
    assert clock.slept == [57.0]


async def test_no_limit_never_waits():
    clock = _Clock()
    limit = RequestRateLimit(0, clock=clock, sleep=clock.sleep)
    for _ in range(500):
        await limit.acquire()
    assert not clock.slept


async def test_every_attempt_is_throttled_and_a_429_waits_what_it_says(monkeypatch):
    calls: list[str] = []
    slept: list[float] = []

    async def no_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", no_sleep)

    async def throttle() -> None:
        calls.append("throttle")

    responses = iter([httpx.Response(429, headers={"retry-after": "7"}, text="tenant rpm"),
                      httpx.Response(200, json={"ok": True})])

    async def handler(_request: httpx.Request) -> httpx.Response:
        calls.append("post")
        return next(responses)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler),
                                 base_url="https://provider.example/v1") as client:
        got = await post_with_retries(client, "/chat/completions", {}, max_retries=2,
                                      transient_cls=HostedTransientError, error_cls=ValueError,
                                      throttle=throttle)
    assert got == {"ok": True}
    assert calls == ["throttle", "post", "throttle", "post"]
    assert slept and slept[0] >= 7.0
