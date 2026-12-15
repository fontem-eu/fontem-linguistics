"""SpendCap: reservation/finalize/release lifecycle + rollover."""
from __future__ import annotations

from datetime import date, timedelta

import pytest

from src.domain.models import SpendCapExceeded
from src.infra.spend_cap import SpendCap


pytestmark = pytest.mark.asyncio


async def test_reserve_under_cap_succeeds():
    cap = SpendCap(daily_cap_usd=1.0)
    await cap.reserve(0.3)
    await cap.reserve(0.2)
    assert await cap.spent() == pytest.approx(0.5)


async def test_reserve_over_cap_raises():
    cap = SpendCap(daily_cap_usd=1.0)
    await cap.reserve(0.7)
    with pytest.raises(SpendCapExceeded):
        await cap.reserve(0.5)
    # Failed reservation must not be added.
    assert await cap.spent() == pytest.approx(0.7)


async def test_finalize_adjusts_to_actual():
    cap = SpendCap(daily_cap_usd=10.0)
    await cap.reserve(1.0)           # estimated
    await cap.finalize(1.0, 0.4)     # actual less than estimate
    assert await cap.spent() == pytest.approx(0.4)

    await cap.reserve(0.2)
    await cap.finalize(0.2, 1.1)     # actual more than estimate
    assert await cap.spent() == pytest.approx(0.4 + 1.1)


async def test_release_rolls_back_reservation():
    cap = SpendCap(daily_cap_usd=10.0)
    await cap.reserve(1.5)
    await cap.release(1.5)
    assert await cap.spent() == pytest.approx(0.0)


async def test_release_never_goes_negative():
    cap = SpendCap(daily_cap_usd=10.0)
    await cap.release(5.0)
    assert await cap.spent() == pytest.approx(0.0)


async def test_rollover_on_new_day(monkeypatch):
    cap = SpendCap(daily_cap_usd=1.0)
    await cap.reserve(0.8)
    assert await cap.spent() == pytest.approx(0.8)

    # A day passes.
    tomorrow = date.today() + timedelta(days=1)
    cap.today = lambda: tomorrow
    await cap.reserve(0.5)
    assert await cap.spent() == pytest.approx(0.5)


async def test_the_month_has_its_own_limit():
    day = {"d": date(2026, 12, 1)}
    cap = SpendCap(daily_cap_usd=10.0, monthly_cap_usd=15.0, today=lambda: day["d"])
    await cap.reserve(9.0)
    day["d"] = date(2026, 12, 2)
    await cap.reserve(5.0)
    with pytest.raises(SpendCapExceeded, match="monthly cap"):
        await cap.reserve(2.0)            # 16 > 15, though the day has room
    day["d"] = date(2027, 1, 1)
    await cap.reserve(9.0)                # a new month starts again


async def test_status_and_exhausted_say_where_the_limits_stand():
    cap = SpendCap(daily_cap_usd=2.0, monthly_cap_usd=0.0, backend="hosted")
    assert await cap.exhausted() is None
    await cap.reserve(2.0)
    assert "daily cap" in await cap.exhausted()
    status = await cap.status()
    assert status["backend"] == "hosted" and status["spent_today_usd"] == 2.0
    assert status["monthly_cap_usd"] is None
