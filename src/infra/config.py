"""Runtime configuration — loaded from env, frozen once."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore",
                                      populate_by_name=True)

    # Database — no default: DATABASE_URL must be provided explicitly in all
    # environments so no credential can leak via a dev fallback.
    database_url: str = Field(
        default="",
        description="asyncpg DSN for the linguistics cache DB (required).",
    )
    tablespace: str = Field(default="linguistics_ts")

    # Mistral backend
    mistral_api_url: str = Field(default="https://api.mistral.ai/v1")
    mistral_api_key: str | None = Field(default=None)
    mistral_chat_model: str = Field(default="mistral-medium-latest")
    mistral_embed_model: str = Field(default="mistral-embed")
    mistral_timeout_s: float = Field(default=30.0)
    mistral_max_retries: int = Field(default=3)

    # The hosted backend: any provider that speaks the OpenAI chat-completions
    # protocol, chosen entirely here (translation, detection, summaries).
    # Changing provider is a change of these settings, never of code. Each
    # also reads its old NEBIUS_* name, from when Nebius was the only one.
    # Embeddings deliberately stay on LaBSE: a second embedding provider
    # would produce vectors in a space the consolidator may not compare.
    hosted_provider: str = Field(
        default="hosted", validation_alias=AliasChoices("HOSTED_PROVIDER", "hosted_provider"),
        description="The provider's name, for logs, metrics, errors and detection provenance.")
    hosted_api_url: str = Field(
        default="", validation_alias=AliasChoices("HOSTED_API_URL", "NEBIUS_API_URL",
                                                  "hosted_api_url"))
    hosted_api_key: str | None = Field(
        default=None, validation_alias=AliasChoices("HOSTED_API_KEY", "NEBIUS_API_KEY",
                                                    "hosted_api_key"))
    hosted_chat_model: str = Field(
        default="", validation_alias=AliasChoices("HOSTED_CHAT_MODEL", "NEBIUS_CHAT_MODEL",
                                                  "hosted_chat_model"),
        description=(
            "The provider's name for the model. DeepSeek-V4-Flash was chosen "
            "2026-10-03 over gemma-3-27b-it on 224 prod names and titles, judged "
            "blind by three models: first with all three (89 vs 80 with the "
            "neutral judge), half the bad translations, complete JSON every time, "
            "language detection at least as good. V4.1-Flash-1017 since 2026-12-05."
        ),
    )
    # The key translations are cached under: "hosted:<model>" unless set. Set it
    # to the key an earlier provider of the same model used, and what that
    # provider translated is still found rather than paid for again.
    hosted_cache_key: str = Field(
        default="", validation_alias=AliasChoices("HOSTED_CACHE_KEY", "hosted_cache_key"))
    # Request parameters the model needs beyond the prompt, merged into every
    # chat request (translation, detection, batch lines). DeepSeek-V4-Flash
    # reasons by default: it spent its whole token budget thinking and cut
    # the translation off, unless told reasoning_effort "none".
    hosted_chat_extra: dict = Field(
        default_factory=lambda: {"reasoning_effort": "none"},
        validation_alias=AliasChoices("HOSTED_CHAT_EXTRA", "NEBIUS_CHAT_EXTRA",
                                      "hosted_chat_extra"))
    # Requests a minute the hosted provider may be sent (0: no limit). Verda
    # allows 100 per account, which the assistant's key may share.
    hosted_max_requests_per_minute: int = Field(
        default=0, ge=0, validation_alias=AliasChoices(
            "HOSTED_MAX_REQUESTS_PER_MINUTE", "hosted_max_requests_per_minute"))
    hosted_timeout_s: float = Field(
        default=120.0, validation_alias=AliasChoices("HOSTED_TIMEOUT_S", "NEBIUS_TIMEOUT_S",
                                                     "hosted_timeout_s"))
    hosted_max_retries: int = Field(
        default=3, validation_alias=AliasChoices("HOSTED_MAX_RETRIES", "NEBIUS_MAX_RETRIES",
                                                 "hosted_max_retries"))

    # What the provider charges, in dollars per million tokens. Spend is
    # charged from the usage block the provider returns, so a wrong price here
    # skews the accounting, and with it the caps below. Change them with the
    # model or the provider. The defaults are DeepSeek-V4.1-Flash's list price
    # (Nebius, and Verda before its discount, 2026-12-15).
    hosted_price_input_per_mtok: float = Field(
        default=0.30, validation_alias=AliasChoices(
            "HOSTED_PRICE_INPUT_PER_MTOK", "NEBIUS_PRICE_INPUT_PER_MTOK",
            "hosted_price_input_per_mtok"))
    # Input the provider serves from its prompt cache. None: priced as input.
    hosted_price_cached_input_per_mtok: float | None = Field(
        default=None, validation_alias=AliasChoices(
            "HOSTED_PRICE_CACHED_INPUT_PER_MTOK", "hosted_price_cached_input_per_mtok"))
    hosted_price_output_per_mtok: float = Field(
        default=1.20, validation_alias=AliasChoices(
            "HOSTED_PRICE_OUTPUT_PER_MTOK", "NEBIUS_PRICE_OUTPUT_PER_MTOK",
            "hosted_price_output_per_mtok"))
    # Batch inference, where the provider has it (Nebius: half price).
    hosted_batch_price_input_per_mtok: float = Field(
        default=0.15, validation_alias=AliasChoices(
            "HOSTED_BATCH_PRICE_INPUT_PER_MTOK", "NEBIUS_BATCH_PRICE_INPUT_PER_MTOK",
            "hosted_batch_price_input_per_mtok"))
    hosted_batch_price_output_per_mtok: float = Field(
        default=0.60, validation_alias=AliasChoices(
            "HOSTED_BATCH_PRICE_OUTPUT_PER_MTOK", "NEBIUS_BATCH_PRICE_OUTPUT_PER_MTOK",
            "hosted_batch_price_output_per_mtok"))
    # What the hosted provider may cost, a day and a calendar month (UTC),
    # counted in Postgres across every pod and every restart
    # (src/infra/spend_cap.py). 0: no monthly limit.
    hosted_spend_cap_usd_daily: float = Field(
        default=10.0, validation_alias=AliasChoices(
            "HOSTED_SPEND_CAP_USD_DAILY", "NEBIUS_SPEND_CAP_USD_DAILY",
            "hosted_spend_cap_usd_daily"))
    hosted_spend_cap_usd_monthly: float = Field(
        default=0.0, ge=0, validation_alias=AliasChoices(
            "HOSTED_SPEND_CAP_USD_MONTHLY", "hosted_spend_cap_usd_monthly"))

    # One /translate/batch request may carry 256 items. Firing all of them at
    # a hosted provider at once invites 429s and turns a batch into a retry
    # storm, so items run through a bounded window.
    batch_max_concurrency: int = Field(default=8, ge=1, le=64)

    # Translation jobs (POST /translate/jobs): a caller hands over a whole
    # set of texts and polls for the result. "provider" runs it as a provider
    # batch (half price, hours not seconds); "realtime" runs it here through
    # the ordinary translate path; "auto" tries the provider first and runs
    # it here when the provider will not take a batch.
    job_mode: Literal["auto", "provider", "realtime"] = Field(default="auto")
    # Realtime jobs share one window of provider calls across every job in
    # the pod. Nebius allowed gemma-3-27b-it 600 requests and 400k tokens a
    # minute; one title is ~1k tokens and ~12 s, so 32 in flight is ~160
    # titles a minute, well inside both.
    job_max_concurrency: int = Field(default=32, ge=1, le=128)
    # After the provider refuses a batch, how long "auto" runs jobs here
    # before offering the provider another one.
    job_provider_retry_s: float = Field(default=900.0, ge=0)
    # A realtime job is claimed by one pod, which renews the claim while it
    # runs; a claim not renewed for this long is taken over (pod restart).
    job_lease_s: float = Field(default=120.0, ge=10)
    job_poll_s: float = Field(default=5.0, gt=0)
    job_retention_days: int = Field(default=14, ge=1)

    # Stability
    breaker_failure_threshold: float = Field(
        default=0.05, description="Open above this ratio in window."
    )
    breaker_window_s: int = Field(default=60)
    breaker_cooldown_s: int = Field(default=30)
    breaker_min_requests: int = Field(default=20)
    spend_cap_usd_daily: float = Field(default=50.0)
    # Mistral's month, as the hosted one's. 0: no monthly limit.
    spend_cap_usd_monthly: float = Field(default=0.0, ge=0)

    # Token cost for spend tracking (USD per 1M tokens; approximate mistral-small pricing).
    # mistral-medium-latest pricing (Apr 2026): $0.40 / $2.00 per MTok.
    mistral_price_input_per_mtok: float = Field(default=0.40)
    mistral_price_output_per_mtok: float = Field(default=2.00)
    mistral_price_embed_per_mtok: float = Field(default=0.10)

    # Local models
    nllb_model: str = Field(default="facebook/nllb-200-distilled-600M")
    # LaBSE is loaded from a local path populated by the pod's InitContainer
    # (oras-pulled, cosign-verified OCI artifact). `labse_model` stays as a
    # legacy config knob but is no longer read by the backend — every
    # labse-local deploy must set labse_model_path + labse_encoder_id.
    labse_model: str = Field(default="sentence-transformers/LaBSE")
    labse_model_path: str = Field(
        default="/models/labse-1.0.0",
        description="Filesystem path to the mirrored LaBSE snapshot.",
    )
    labse_encoder_id: str = Field(
        default="labse@1.0.0-836121a",
        description=(
            "Signed-mirror identity of the loaded LaBSE, surfaced on every "
            "/embed response. Must match the tag under which the artifact "
            "was pushed by the mirror-labse workflow."
        ),
    )
    local_models_path: str = Field(default="/models")
    # Dynamic int8 quantisation on nn.Linear layers. Intuition says this
    # should shrink the resident footprint; in practice, measured on
    # torch 2.11 + transformers 5.5, eager-mode `quantize_dynamic` on
    # NLLB-200 allocates per-layer scale + zero-point tensors AND keeps
    # the fp32 state alive long enough that total RSS goes UP (0.84 GB
    # fp32 → ~3.4 GB quantised, observed in prod pod). Default off.
    # Leave the toggle in place so we can re-enable once we migrate to
    # torchao's int8_weight_only (the non-deprecated API) and confirm
    # the savings there.
    local_quantize_int8: bool = Field(default=False)

    # LRU
    inprocess_lru_size: int = Field(default=1024)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
