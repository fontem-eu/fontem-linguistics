"""FastAPI app factory + lifespan."""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from loguru import logger

from src.api.deps import Services
from src.api.routes import router
from src.backends.labse_local import LabseLocalBackend
from src.backends.mistral import MistralBackend
from src.backends.hosted import HostedBackend
from src.backends.nllb_local import NllbLocalBackend
from src.cache.jobs import SCHEMA_SQL as JOBS_SCHEMA_SQL
from src.cache.jobs import JobStore
from src.cache.postgres import PostgresCache
from src.infra.circuit_breaker import CircuitBreaker
from src.infra.config import Settings, get_settings
from src.infra.spend_cap import SCHEMA_SQL as SPEND_SCHEMA_SQL, PostgresSpendCap
from src.services.embedding import EmbeddingService
from src.services.jobs import TranslationJobs
from src.services.translation import TranslationService


def _build_hosted_backends(
    settings: Settings,
) -> tuple[MistralBackend | None, HostedBackend | None]:
    """The two paid providers, each built only if it has a key.

    Lifted out of `lifespan` because it is configuration assembly, not
    startup sequencing, and because a provider without a key must come back
    as None rather than as a backend that fails on first use.
    """
    mistral: MistralBackend | None = None
    if settings.mistral_api_key:
        mistral = MistralBackend.build(
            api_url=settings.mistral_api_url,
            api_key=settings.mistral_api_key,
            chat_model=settings.mistral_chat_model,
            embed_model=settings.mistral_embed_model,
            timeout_s=settings.mistral_timeout_s,
            max_retries=settings.mistral_max_retries,
            price_input_per_mtok=settings.mistral_price_input_per_mtok,
            price_output_per_mtok=settings.mistral_price_output_per_mtok,
            price_embed_per_mtok=settings.mistral_price_embed_per_mtok,
        )

    hosted: HostedBackend | None = None
    if settings.hosted_api_key:
        hosted = HostedBackend.build(
            api_url=settings.hosted_api_url,
            api_key=settings.hosted_api_key,
            chat_model=settings.hosted_chat_model,
            timeout_s=settings.hosted_timeout_s,
            max_retries=settings.hosted_max_retries,
            price_input_per_mtok=settings.hosted_price_input_per_mtok,
            price_output_per_mtok=settings.hosted_price_output_per_mtok,
            batch_price_input_per_mtok=settings.hosted_batch_price_input_per_mtok,
            batch_price_output_per_mtok=settings.hosted_batch_price_output_per_mtok,
            chat_extra=settings.hosted_chat_extra,
            provider=settings.hosted_provider,
            price_cached_input_per_mtok=settings.hosted_price_cached_input_per_mtok,
            max_requests_per_minute=settings.hosted_max_requests_per_minute,
        )
    return mistral, hosted


def _build_jobs(settings: Settings, cache: PostgresCache,
                translation: TranslationService) -> TranslationJobs:
    """Translation jobs over the cache's pool, as configured."""
    return TranslationJobs(
        JobStore(cache.pool), translation,
        mode=settings.job_mode, max_concurrency=settings.job_max_concurrency,
        provider_retry_s=settings.job_provider_retry_s, lease_s=settings.job_lease_s,
        poll_s=settings.job_poll_s, retention_days=settings.job_retention_days,
    )


# Startup sequence: five backends, two breakers, two budgets and two
# services, in dependency order. The count is the point — splitting it
# further only moves the locals into a helper with seven parameters.
@asynccontextmanager
async def lifespan(  # pylint: disable=too-many-locals
    application: FastAPI,
) -> AsyncGenerator[None, None]:
    settings: Settings = application.state.settings

    cache = await PostgresCache.connect(
        dsn=_asyncpg_dsn(settings.database_url),
        lru_size=settings.inprocess_lru_size,
    )
    await _ensure_schema(cache)
    application.state.cache = cache

    mistral, hosted = _build_hosted_backends(settings)

    nllb = NllbLocalBackend(
        model_name=settings.nllb_model,
        local_path=settings.local_models_path,
        quantize=settings.local_quantize_int8,
    )
    labse = LabseLocalBackend(
        model_path=settings.labse_model_path,
        encoder_id=settings.labse_encoder_id,
        quantize=settings.local_quantize_int8,
    )

    def _breaker() -> CircuitBreaker:
        return CircuitBreaker(
            failure_threshold=settings.breaker_failure_threshold,
            window_s=settings.breaker_window_s,
            cooldown_s=settings.breaker_cooldown_s,
            min_requests=settings.breaker_min_requests,
        )

    breaker = _breaker()
    spend_cap = PostgresSpendCap(cache.pool, "mistral", settings.spend_cap_usd_daily,
                                 settings.spend_cap_usd_monthly)
    # Its own breaker and its own budget: Mistral degrading must not close
    # the door on the hosted provider, and a bulk translation run must not
    # spend the budget the assistant's traffic depends on.
    hosted_breaker = _breaker()
    hosted_spend_cap = PostgresSpendCap(cache.pool, "hosted", settings.hosted_spend_cap_usd_daily,
                                        settings.hosted_spend_cap_usd_monthly)

    translation = TranslationService(
        cache=cache, mistral=mistral, nllb=nllb,
        mistral_breaker=breaker, mistral_spend_cap=spend_cap,
        hosted=hosted, hosted_breaker=hosted_breaker,
        hosted_spend_cap=hosted_spend_cap, hosted_cache_key=settings.hosted_cache_key,
    )
    embedding = EmbeddingService(
        cache=cache, mistral=mistral, labse=labse,
        mistral_breaker=breaker, mistral_spend_cap=spend_cap,
    )
    jobs = _build_jobs(settings, cache, translation)
    application.state.services = Services(translation=translation, embedding=embedding,
                                          jobs=jobs)

    # Warm the local encoder BEFORE opening the port. Its first call takes
    # ~2s, and without this the first /embed after every pod restart makes
    # a caller wait for it (the assistant's router gives up after 3s). NLLB
    # is translation-only and heavier; leave it lazy.
    try:
        await labse.embed("warmup")
        logger.info("labse preload OK")
    except Exception as exc:  # pylint: disable=broad-except
        logger.warning("labse preload skipped: {}", exc)

    logger.info(
        "fontem-linguistics ready (mistral={}, nllb={}, labse={})",
        mistral is not None, True, True,
    )

    # Realtime translation jobs run in the pod; a job claimed by a pod that
    # went away is picked up here once its claim lapses.
    jobs.start()
    try:
        yield
    finally:
        await jobs.stop()
        for provider in (mistral, hosted):
            if provider is not None:
                await provider.aclose()
        await cache.close()


def _asyncpg_dsn(url: str) -> str:
    """asyncpg uses postgres:// rather than postgresql+asyncpg://."""
    if url.startswith("postgresql+asyncpg://"):
        return "postgresql://" + url[len("postgresql+asyncpg://") :]
    return url


async def _ensure_schema(cache: PostgresCache) -> None:
    """Create tables on first startup. Tablespace assumed pre-provisioned at DB level."""
    async with cache.pool.acquire() as con:
        await con.execute("""
            CREATE TABLE IF NOT EXISTS translations (
                source_hash   BYTEA       NOT NULL,
                source_text   TEXT        NOT NULL,
                source_lang   TEXT        NOT NULL,
                target_lang   TEXT        NOT NULL,
                translation   TEXT        NOT NULL,
                backend       TEXT        NOT NULL,
                created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY (source_hash, target_lang, backend)
            )
        """)
        await con.execute(
            "CREATE INDEX IF NOT EXISTS translations_backend_idx ON translations (backend)"
        )
        await con.execute("""
            CREATE TABLE IF NOT EXISTS embeddings (
                source_hash   BYTEA       NOT NULL,
                source_text   TEXT        NOT NULL,
                dim           INT         NOT NULL,
                vector        FLOAT4[]    NOT NULL,
                backend       TEXT        NOT NULL,
                created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY (source_hash, backend)
            )
        """)
        await con.execute(
            "CREATE INDEX IF NOT EXISTS embeddings_backend_idx ON embeddings (backend)"
        )
        await con.execute(JOBS_SCHEMA_SQL)
        await con.execute(SPEND_SCHEMA_SQL)


def build_app(settings: Settings | None = None) -> FastAPI:
    s = settings or get_settings()
    application = FastAPI(title="fontem-linguistics", version="0.1.0", lifespan=lifespan)
    application.state.settings = s
    application.include_router(router)
    return application


app = build_app()
