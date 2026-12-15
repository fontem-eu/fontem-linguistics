"""The spend limits in Postgres: they hold across pods and restarts, which a
count in each process did not. Skips without Docker."""
from __future__ import annotations

import asyncio
from datetime import date

import pytest

from src.api.app import _ensure_schema
from src.cache.postgres import PostgresCache
from src.domain.models import SpendCapExceeded
from src.infra.spend_cap import PostgresSpendCap

pytestmark = pytest.mark.asyncio


@pytest.fixture(scope="module")
def pg_dsn():
    try:
        from testcontainers.postgres import PostgresContainer  # pylint: disable=import-outside-toplevel
    except ImportError:
        pytest.skip("testcontainers not installed")
    try:
        ctr = PostgresContainer("postgres:16-alpine")
        ctr.start()
    except Exception as exc:  # pylint: disable=broad-exception-caught
        pytest.skip(f"cannot start postgres container: {exc}")
    yield ctr.get_connection_url().replace("postgresql+psycopg2://", "postgresql://")
    ctr.stop()


@pytest.fixture(name="pool")
async def _pool(pg_dsn):
    cache = await PostgresCache.connect(dsn=pg_dsn)
    await _ensure_schema(cache)
    await _ensure_schema(cache)          # twice: every pod start runs it
    async with cache.pool.acquire() as con:
        await con.execute("TRUNCATE spend_ledger")
    yield cache.pool
    await cache.close()


def _cap(pool, day, daily=10.0, monthly=0.0, backend="hosted"):
    return PostgresSpendCap(pool, backend, daily, monthly, today=lambda: day["d"])


async def test_a_restart_does_not_give_the_day_back(pool):
    day = {"d": date(2026, 12, 9)}
    first = _cap(pool, day)
    await first.reserve(6.0)
    await first.finalize(6.0, 7.5)            # billed more than estimated
    restarted = _cap(pool, day)                # a new pod, a new process
    assert await restarted.spent() == pytest.approx(7.5)
    with pytest.raises(SpendCapExceeded, match="daily cap"):
        await restarted.reserve(3.0)
    await restarted.reserve(2.5)


async def test_two_pods_reserving_at_once_share_one_limit(pool):
    day = {"d": date(2026, 12, 10)}
    pods = [_cap(pool, day), _cap(pool, day)]

    async def take(cap):
        try:
            await cap.reserve(1.0)
            return True
        except SpendCapExceeded:
            return False

    granted = await asyncio.gather(*(take(pods[i % 2]) for i in range(30)))
    assert sum(granted) == 10
    assert await pods[0].spent() == pytest.approx(10.0)


async def test_the_month_is_counted_across_its_days_and_starts_again(pool):
    day = {"d": date(2026, 12, 1)}
    cap = _cap(pool, day, daily=10.0, monthly=15.0)
    await cap.reserve(9.0)
    day["d"] = date(2026, 12, 20)
    await cap.reserve(5.0)
    with pytest.raises(SpendCapExceeded, match="monthly cap"):
        await cap.reserve(2.0)
    status = await cap.status()
    assert status["spent_today_usd"] == 5.0 and status["spent_this_month_usd"] == 14.0
    assert await cap.exhausted() is None        # $1 of the month is left
    day["d"] = date(2027, 1, 1)
    await cap.reserve(9.0)


async def test_a_released_call_gives_its_reservation_back_and_never_below_zero(pool):
    day = {"d": date(2026, 12, 11)}
    cap = _cap(pool, day)
    await cap.reserve(4.0)
    await cap.release(4.0)
    await cap.release(1.0)
    assert await cap.spent() == 0.0


async def test_each_backend_counts_on_its_own(pool):
    day = {"d": date(2026, 12, 12)}
    hosted, mistral = _cap(pool, day), _cap(pool, day, backend="mistral")
    await hosted.reserve(9.0)
    await mistral.reserve(9.0)
    assert await hosted.spent() == 9.0 and await mistral.spent() == 9.0
