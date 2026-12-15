"""GET /spend: what each paid backend has cost today and this month, from
the ledger the limits are enforced from."""
from __future__ import annotations

from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.deps import Services
from src.api.routes import router
from src.infra.spend_cap import SpendCap


def test_spend_names_the_provider_and_both_limits():
    hosted = SpendCap(daily_cap_usd=5.0, monthly_cap_usd=30.0, backend="hosted")
    mistral = SpendCap(daily_cap_usd=50.0, backend="mistral")
    app = FastAPI()
    app.include_router(router)
    app.state.services = Services(
        translation=SimpleNamespace(hosted_spend_cap=hosted, mistral_spend_cap=mistral),
        embedding=None)
    app.state.settings = SimpleNamespace(hosted_provider="verda",
                                         hosted_chat_model="deepseek-4-1-flash-1017")
    client = TestClient(app)
    import asyncio  # pylint: disable=import-outside-toplevel
    asyncio.run(hosted.reserve(1.25))
    body = client.get("/spend").json()["backends"]
    assert body[0] == {"backend": "hosted", "provider": "verda", "model": "deepseek-4-1-flash-1017",
                       "spent_today_usd": 1.25, "spent_this_month_usd": 1.25,
                       "daily_cap_usd": 5.0, "monthly_cap_usd": 30.0}
    assert body[1]["backend"] == "mistral" and body[1]["monthly_cap_usd"] is None
