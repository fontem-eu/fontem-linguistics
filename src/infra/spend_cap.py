"""What a provider may cost, a day and a calendar month (UTC).

`reserve(est)` on entry, then `finalize(est, actual)` with what the provider
billed, or `release(est)` if the call failed. A reservation that would pass
the day's or the month's limit raises SpendCapExceeded (a 429 for callers).

Two implementations of one contract:

* `PostgresSpendCap`, what the service runs. Spend is a row per backend and
  day in ``spend_ledger``, so the limits hold across every pod and every
  restart. Until 2026-12-15 the count lived in each process and started at
  zero whenever a pod restarted or was replaced; on 9, 10 and 13 December
  that let the hosted provider spend $20-30 a day against a $10 limit.
* `SpendCap`, the same rules in memory: for tests, and for nothing else.

A reservation the process never finalizes (it died mid-call) stays counted:
the ledger errs towards having spent too much, never too little.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Callable

from src.domain.models import SpendCapExceeded

#: One row per backend and UTC day.
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS spend_ledger (
    backend     TEXT             NOT NULL,
    day         DATE             NOT NULL,
    spent_usd   DOUBLE PRECISION NOT NULL DEFAULT 0,
    updated_at  TIMESTAMPTZ      NOT NULL DEFAULT NOW(),
    PRIMARY KEY (backend, day)
)
"""


def _utc_today() -> date:
    return datetime.now(UTC).date()


def _refusal(spent_day: float, spent_month: float, estimated_usd: float,
             daily_cap_usd: float, monthly_cap_usd: float) -> str | None:
    """Why a reservation of ``estimated_usd`` may not go ahead, or None."""
    if spent_day + estimated_usd > daily_cap_usd:
        return (f"daily cap ${daily_cap_usd:.2f} would be exceeded "
                f"(spent=${spent_day:.2f}, request≈${estimated_usd:.4f})")
    if 0 < monthly_cap_usd < spent_month + estimated_usd:
        return (f"monthly cap ${monthly_cap_usd:.2f} would be exceeded "
                f"(spent=${spent_month:.2f}, request≈${estimated_usd:.4f})")
    return None


def _status(backend: str, spent_day: float, spent_month: float,
            daily_cap_usd: float, monthly_cap_usd: float) -> dict[str, Any]:
    return {
        "backend": backend,
        "spent_today_usd": round(spent_day, 4),
        "spent_this_month_usd": round(spent_month, 4),
        "daily_cap_usd": daily_cap_usd,
        "monthly_cap_usd": monthly_cap_usd or None,
    }


@dataclass
class PostgresSpendCap:
    """The limits, counted in Postgres. ``backend`` keys the ledger ("hosted",
    "mistral"): a change of hosted provider mid-month keeps counting."""

    pool: Any                     # asyncpg.Pool
    backend: str
    daily_cap_usd: float
    monthly_cap_usd: float = 0.0
    today: Callable[[], date] = _utc_today

    async def reserve(self, estimated_usd: float) -> None:
        """Count ``estimated_usd`` against today and this month, or refuse.

        Today's row is locked for the length of the check, so two pods
        reserving at once are counted one after the other.
        """
        day = self.today()
        async with self.pool.acquire() as con:
            async with con.transaction():
                await con.execute(
                    "INSERT INTO spend_ledger (backend, day) VALUES ($1, $2) "
                    "ON CONFLICT DO NOTHING", self.backend, day)
                spent_day = await con.fetchval(
                    "SELECT spent_usd FROM spend_ledger WHERE backend = $1 AND day = $2 "
                    "FOR UPDATE", self.backend, day)
                spent_month = await self._month(con, day)
                refusal = _refusal(spent_day, spent_month, estimated_usd,
                                   self.daily_cap_usd, self.monthly_cap_usd)
                if refusal:
                    raise SpendCapExceeded(refusal)
                await self._add(con, day, estimated_usd)

    async def finalize(self, estimated_usd: float, actual_usd: float) -> None:
        """Correct the reservation to what the provider billed."""
        await self._adjust(actual_usd - estimated_usd)

    async def release(self, estimated_usd: float) -> None:
        """Give back a reservation whose call failed."""
        await self._adjust(-estimated_usd)

    async def spent(self) -> float:
        """What has been counted today."""
        async with self.pool.acquire() as con:
            value = await con.fetchval(
                "SELECT spent_usd FROM spend_ledger WHERE backend = $1 AND day = $2",
                self.backend, self.today())
        return float(value or 0.0)

    async def status(self) -> dict[str, Any]:
        """Today's and this month's spend against the limits."""
        day = self.today()
        async with self.pool.acquire() as con:
            spent_day = await con.fetchval(
                "SELECT spent_usd FROM spend_ledger WHERE backend = $1 AND day = $2",
                self.backend, day)
            spent_month = await self._month(con, day)
        return _status(self.backend, float(spent_day or 0.0), spent_month,
                       self.daily_cap_usd, self.monthly_cap_usd)

    async def exhausted(self) -> str | None:
        """Why nothing more may be spent today, or None while there is room."""
        status = await self.status()
        return _refusal(status["spent_today_usd"], status["spent_this_month_usd"], 0.0,
                        self.daily_cap_usd - 1e-9, self.monthly_cap_usd and
                        self.monthly_cap_usd - 1e-9)

    async def _month(self, con: Any, day: date) -> float:
        value = await con.fetchval(
            "SELECT coalesce(sum(spent_usd), 0) FROM spend_ledger "
            "WHERE backend = $1 AND day >= $2 AND day <= $3",
            self.backend, day.replace(day=1), day)
        return float(value or 0.0)

    async def _add(self, con: Any, day: date, delta: float) -> None:
        await con.execute(
            "UPDATE spend_ledger "
            "SET spent_usd = greatest(0, spent_usd + $3::double precision), updated_at = NOW() "
            "WHERE backend = $1 AND day = $2", self.backend, day, delta)

    async def _adjust(self, delta: float) -> None:
        if not delta:
            return
        day = self.today()
        async with self.pool.acquire() as con:
            await con.execute(
                "INSERT INTO spend_ledger (backend, day, spent_usd) "
                "VALUES ($1, $2, greatest(0, $3::double precision)) "
                "ON CONFLICT (backend, day) DO UPDATE "
                "SET spent_usd = greatest(0, spend_ledger.spent_usd + $3::double precision), "
                "updated_at = NOW()",
                self.backend, day, delta)


@dataclass
class SpendCap:
    """The same limits in memory, for tests: nothing survives the process."""

    daily_cap_usd: float
    monthly_cap_usd: float = 0.0
    backend: str = "memory"
    today: Callable[[], date] = _utc_today
    _by_day: dict[date, float] = field(default_factory=dict)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def spent_usd(self) -> float:
        """What has been counted today."""
        return self._by_day.get(self.today(), 0.0)

    def _month(self, day: date) -> float:
        return sum(v for d, v in self._by_day.items() if d.replace(day=1) == day.replace(day=1)
                   and d <= day)

    async def reserve(self, estimated_usd: float) -> None:
        async with self._lock:
            day = self.today()
            refusal = _refusal(self._by_day.get(day, 0.0), self._month(day), estimated_usd,
                               self.daily_cap_usd, self.monthly_cap_usd)
            if refusal:
                raise SpendCapExceeded(refusal)
            self._by_day[day] = self._by_day.get(day, 0.0) + estimated_usd

    async def finalize(self, estimated_usd: float, actual_usd: float) -> None:
        await self._adjust(actual_usd - estimated_usd)

    async def release(self, estimated_usd: float) -> None:
        await self._adjust(-estimated_usd)

    async def _adjust(self, delta: float) -> None:
        async with self._lock:
            day = self.today()
            self._by_day[day] = max(0.0, self._by_day.get(day, 0.0) + delta)

    async def spent(self) -> float:
        async with self._lock:
            return self.spent_usd

    async def status(self) -> dict[str, Any]:
        async with self._lock:
            day = self.today()
            return _status(self.backend, self._by_day.get(day, 0.0), self._month(day),
                           self.daily_cap_usd, self.monthly_cap_usd)

    async def exhausted(self) -> str | None:
        status = await self.status()
        return _refusal(status["spent_today_usd"], status["spent_this_month_usd"], 0.0,
                        self.daily_cap_usd - 1e-9, self.monthly_cap_usd and
                        self.monthly_cap_usd - 1e-9)
