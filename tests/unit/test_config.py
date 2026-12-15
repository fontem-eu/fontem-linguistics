"""Settings smoke test — ensures env parsing and defaults stay consistent."""
from __future__ import annotations


def test_settings_loads_defaults(monkeypatch):
    from src.infra.config import Settings
    monkeypatch.delenv("DATABASE_URL", raising=False)
    s = Settings(_env_file=None)  # ignore any local .env
    assert s.tablespace == "linguistics_ts"
    assert s.breaker_failure_threshold == 0.05
    assert s.spend_cap_usd_daily == 50.0
    # pylint sees the pydantic Field default as a FieldInfo object rather
    # than the resolved string at runtime; the assertion runs against the
    # real value.
    assert s.mistral_chat_model.startswith("mistral-")  # pylint: disable=no-member


def test_settings_reads_env(monkeypatch):
    from src.infra.config import Settings
    monkeypatch.setenv("SPEND_CAP_USD_DAILY", "12.5")
    monkeypatch.setenv("MISTRAL_CHAT_MODEL", "mistral-large-latest")
    s = Settings(_env_file=None)
    assert s.spend_cap_usd_daily == 12.5
    assert s.mistral_chat_model == "mistral-large-latest"


def test_local_quantize_int8_default_off():
    # Counter-intuitive but measured: eager-mode `quantize_dynamic` on
    # NLLB-200 on our torch 2.11 / transformers 5.5 stack grows RSS
    # (fp32 0.84 GB → ~3.4 GB quantised). Default off; fp32 is smaller.
    from src.infra.config import Settings
    s = Settings(_env_file=None)
    assert s.local_quantize_int8 is False


def test_local_quantize_int8_overridable(monkeypatch):
    from src.infra.config import Settings
    monkeypatch.setenv("LOCAL_QUANTIZE_INT8", "true")
    s = Settings(_env_file=None)
    assert s.local_quantize_int8 is True



def test_the_hosted_provider_is_configuration(monkeypatch):
    """Which provider, which model: nothing of either is in the code."""
    from src.infra.config import Settings  # pylint: disable=import-outside-toplevel
    for name in ("HOSTED_CHAT_MODEL", "HOSTED_CHAT_EXTRA", "HOSTED_API_URL", "HOSTED_PROVIDER",
                 "NEBIUS_CHAT_MODEL", "NEBIUS_CHAT_EXTRA", "NEBIUS_API_URL"):
        monkeypatch.delenv(name, raising=False)
    s = Settings(_env_file=None, database_url="postgresql://x")
    assert s.hosted_chat_model == "" and s.hosted_api_url == "" and s.hosted_provider == "hosted"
    assert s.hosted_chat_extra == {"reasoning_effort": "none"}
    monkeypatch.setenv("HOSTED_PROVIDER", "verda")
    monkeypatch.setenv("HOSTED_API_URL", "https://inference.verda.com/v1")
    monkeypatch.setenv("HOSTED_CHAT_MODEL", "deepseek-4-1-flash-1017")
    monkeypatch.setenv("HOSTED_CHAT_EXTRA", "{}")
    monkeypatch.setenv("HOSTED_SPEND_CAP_USD_MONTHLY", "30")
    s = Settings(_env_file=None, database_url="postgresql://x")
    assert (s.hosted_provider, s.hosted_api_url, s.hosted_chat_model, s.hosted_chat_extra,
            s.hosted_spend_cap_usd_monthly) == (
        "verda", "https://inference.verda.com/v1", "deepseek-4-1-flash-1017", {}, 30.0)


def test_the_old_nebius_names_still_configure_it(monkeypatch):
    """A deployment rendered before the rename keeps working with the new image."""
    from src.infra.config import Settings  # pylint: disable=import-outside-toplevel
    for name in ("HOSTED_CHAT_MODEL", "HOSTED_API_KEY", "HOSTED_SPEND_CAP_USD_DAILY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NEBIUS_CHAT_MODEL", "google/gemma-3-27b-it")
    monkeypatch.setenv("NEBIUS_API_KEY", "k")
    monkeypatch.setenv("NEBIUS_SPEND_CAP_USD_DAILY", "7")
    s = Settings(_env_file=None, database_url="postgresql://x")
    assert (s.hosted_chat_model, s.hosted_api_key, s.hosted_spend_cap_usd_daily) == (
        "google/gemma-3-27b-it", "k", 7.0)
    monkeypatch.setenv("HOSTED_CHAT_MODEL", "deepseek-4-1-flash-1017")
    assert Settings(_env_file=None, database_url="postgresql://x").hosted_chat_model == (
        "deepseek-4-1-flash-1017")
