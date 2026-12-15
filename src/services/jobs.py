"""TranslationJobs — a whole set of texts, translated behind a job id.

A caller that does not need its translations this minute hands over up to a
few thousand texts at once and polls. Two ways to run a job:

* provider — one provider batch: the requests go up as a file, the provider works
  through them at half the real-time price and outside our rate limits, and
  a poll that finds the batch finished reads the results back. Texts the
  translation cache already holds are answered from it and never sent.
* realtime — here, through the ordinary translate path (cache, breaker,
  budget, provider), every job in the pod sharing one window of calls.

"auto" offers the provider the job and runs it in real time when the
provider refuses batches, then leaves the provider alone for a while.

A realtime job is claimed by one worker, which renews the claim while it
runs. A worker that dies stops renewing; the next claim pass (any pod)
takes the job over, and what was translated before comes from the cache.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import time
import uuid
from dataclasses import dataclass

from loguru import logger

from src.backends.mistral import MistralError, MistralTransientError
from src.backends.hosted import (
    BATCH_WORKING,
    HostedBackend,
    HostedBatchRefused,
    HostedRefused,
    HostedError,
    HostedTransientError,
)
from src.backends.openai_chat import cut_short, parse_translation_response
from src.cache.jobs import (
    COMPLETED,
    FAILED,
    FINAL,
    QUEUED,
    RUNNING,
    SUMMARIZE,
    TRANSLATE,
    ItemResult,
    JobItem,
    JobRecord,
    JobStore,
)
from src.domain.models import (
    BackendUnavailable,
    CircuitOpen,
    SpendCapExceeded,
    TranslationBackend,
)
from src.infra.metrics import (
    TRANSLATION_JOB_ITEMS,
    TRANSLATION_JOBS,
    TRANSLATION_TAGGED_RETRIES,
)
from src.services.translation import TranslationService, cache_source

AUTO, PROVIDER, REALTIME = "auto", "provider", "realtime"

#: A summary's length when the item does not say: a tweet.
DEFAULT_SUMMARY_CHARS = 280

#: A batch line that came back with one of these can succeed another time.
_RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})

#: Words in the code of a batch line's error (a line with no HTTP status)
#: that put the failure on the provider's side rather than on the request.
_RETRYABLE_ERROR_WORDS = ("expired", "cancel", "timeout", "rate", "server", "unavailable")

#: Realtime jobs claimed per pass. Their items share one window anyway.
_CLAIM_LIMIT = 8

#: Attempts per realtime item through an open breaker or a provider hiccup.
_ITEM_ATTEMPTS = 4


class JobRefused(Exception):
    """The job cannot be taken today: the provider budget is spent."""


def _new_id() -> str:
    return uuid.uuid4().hex


def _describe(exc: BaseException | None) -> str:
    return f"{type(exc).__name__}: {exc}"[:300] if exc else "no answer"


def _today() -> dt.date:
    return dt.datetime.now(dt.UTC).date()


# The knobs are the settings' job_* fields, one each.
class TranslationJobs:  # pylint: disable=too-many-instance-attributes
    def __init__(  # pylint: disable=too-many-arguments
        self, store: JobStore, translation: TranslationService, *,
        mode: str = AUTO, max_concurrency: int = 32, provider_retry_s: float = 900.0,
        lease_s: float = 120.0, poll_s: float = 5.0, retention_days: int = 14,
        backoff_s: float = 5.0, clock=time.monotonic,
    ) -> None:
        self.store = store
        self.translation = translation
        self.mode = mode
        self.provider_retry_s = provider_retry_s
        self.lease_s = lease_s
        self.poll_s = poll_s
        self.retention_days = retention_days
        self.backoff_s = backoff_s
        self.worker_id = f"worker-{_new_id()[:12]}"
        self._clock = clock
        self._window = asyncio.Semaphore(max_concurrency)
        self._provider_refused_until = float("-inf")
        self._running: dict[str, asyncio.Task] = {}
        self._refreshing: dict[str, asyncio.Lock] = {}
        self._wake = asyncio.Event()
        self._worker: asyncio.Task | None = None
        self._next_purge = float("-inf")

    # ── Submission ────────────────────────────────────────────────

    async def submit(self, items: list[JobItem], backend: TranslationBackend,
                     mode: str | None = None) -> JobRecord:
        """Accept a job. Raises ValueError for a malformed one, JobRefused
        when the budget is spent, HostedBatchRefused when ``mode="provider"``
        and the provider will not take it."""
        _validate(items)
        wanted = mode or self.mode
        if wanted not in (AUTO, PROVIDER, REALTIME):
            raise ValueError(f"unknown job mode {wanted!r}")
        if any(i.task == SUMMARIZE for i in items):
            # A summary is two steps — write it, translate it — and a batch
            # carries one request per line: summaries are made here.
            if wanted == PROVIDER:
                raise ValueError("summaries are made here, never in a provider batch")
            return await self._submit_realtime(items, backend)
        if any("\n" in i.text.strip() for i in items):
            # Such a text goes a line at a time (HostedBackend._by_line);
            # a batch line is one request for the whole text.
            if wanted == PROVIDER:
                raise ValueError("texts of several lines are translated here, a line at a time, "
                                 "never in a provider batch")
            return await self._submit_realtime(items, backend)
        if wanted == PROVIDER:
            return await self._submit_provider(items, backend, self._hosted(backend))
        if wanted == AUTO and self._provider_ready(backend):
            try:
                return await self._submit_provider(items, backend, self._hosted(backend))
            except (HostedBatchRefused, HostedRefused) as exc:
                # Refused, or a provider with no batch API at all (404 on
                # /files): the work is done here instead.
                self._provider_refused_until = self._clock() + self.provider_retry_s
                TRANSLATION_JOBS.labels(mode=PROVIDER, event="refused").inc()
                logger.warning("provider refused a batch, running jobs here for {:.0f}s: {}",
                               self.provider_retry_s, exc)
        return await self._submit_realtime(items, backend)

    def _provider_ready(self, backend: TranslationBackend) -> bool:
        return (backend is TranslationBackend.HOSTED and self.translation.hosted is not None
                and self._clock() >= self._provider_refused_until)

    def _hosted(self, backend: TranslationBackend) -> HostedBackend:
        if backend is not TranslationBackend.HOSTED:
            raise ValueError("provider batches are served by the hosted backend only")
        if self.translation.hosted is None or self.translation.hosted_spend_cap is None:
            raise BackendUnavailable("hosted backend not configured")
        return self.translation.hosted

    async def _submit_realtime(self, items: list[JobItem],
                               backend: TranslationBackend) -> JobRecord:
        caps = {TranslationBackend.HOSTED: self.translation.hosted_spend_cap,
                TranslationBackend.MISTRAL: self.translation.mistral_spend_cap}
        cap = caps.get(backend)
        if cap is not None and (spent := await cap.exhausted()):
            raise JobRefused(spent)
        job = await self.store.insert(JobRecord(
            job_id=_new_id(), mode=REALTIME, backend=backend.value, status=QUEUED, items=items))
        TRANSLATION_JOBS.labels(mode=REALTIME, event="submitted").inc()
        self._wake.set()
        return job

    async def _submit_provider(self, items: list[JobItem], backend: TranslationBackend,
                               hosted: HostedBackend) -> JobRecord:
        prefilled, todo = await self._from_cache(items, backend)
        job_id = _new_id()
        if not todo:
            job = await self.store.insert(JobRecord(
                job_id=job_id, mode=PROVIDER, backend=backend.value, status=QUEUED,
                items=items, prefilled=prefilled))
            return await self.store.finish(job_id, status=COMPLETED, results=prefilled,
                                           cost_usd=0.0) or job
        cap = self.translation.hosted_spend_cap
        assert cap is not None  # _hosted checked it
        estimate = sum(hosted.estimate_batch_usd(len(i.text), len(i.targets)) for i in todo)
        try:
            await cap.reserve(estimate)
        except SpendCapExceeded as exc:
            raise JobRefused(str(exc)) from exc
        try:
            batch_id, file_id = await hosted.submit_batch(
                [hosted.batch_line(i.id, i.text, i.source_lang, i.targets) for i in todo],
                {"job_id": job_id})
        except (HostedError, HostedTransientError):
            await cap.release(estimate)
            raise
        logger.info("job {}: provider batch {} with {} of {} items (${:.4f} reserved)",
                    job_id, batch_id, len(todo), len(items), estimate)
        TRANSLATION_JOBS.labels(mode=PROVIDER, event="submitted").inc()
        return await self.store.insert(JobRecord(
            job_id=job_id, mode=PROVIDER, backend=backend.value, status=QUEUED, items=items,
            provider_batch_id=batch_id, provider_file_id=file_id, reserved_usd=estimate,
            reserved_on=_today(), prefilled=prefilled))

    async def _from_cache(self, items: list[JobItem], backend: TranslationBackend
                          ) -> tuple[list[ItemResult], list[JobItem]]:
        """(items the cache answers in full, items still to send)."""
        answered, todo = [], []
        for item in items:
            cached = await self.translation.cache.get_translations(
                item.text, cache_source(item.source_lang), item.targets,
                self.translation.cache_backend(backend))
            if all(t in cached for t in item.targets):
                answered.append(ItemResult(item.id, {t: cached[t] for t in item.targets}))
            else:
                todo.append(item)
        return answered, todo

    # ── Status ────────────────────────────────────────────────────

    async def status(self, job_id: str) -> JobRecord | None:
        """The job as it stands; a provider job still open is asked about
        first, and read back when the provider has finished it."""
        job = await self.store.get(job_id)
        if job is None or job.status in FINAL or job.mode != PROVIDER:
            return job
        lock = self._refreshing.setdefault(job_id, asyncio.Lock())
        async with lock:
            job = await self.store.get(job_id)
            if job is None or job.status in FINAL:
                return job
            return await self._refresh_provider(job)

    async def _refresh_provider(self, job: JobRecord) -> JobRecord:
        hosted = self._hosted(TranslationBackend(job.backend))
        batch = await hosted.get_batch(job.provider_batch_id or "")
        state = batch.get("status")
        if state in BATCH_WORKING:
            if job.status == QUEUED and state != "validating":
                await self.store.set_running(job.job_id)
                job.status = RUNNING
            return job
        by_id = {i.id: i for i in job.items}
        results = {r.id: r for r in job.prefilled}
        answered = await self._read_batch_files(batch, by_id, hosted, results)
        if state != "completed" and not answered:
            TRANSLATION_JOBS.labels(mode=PROVIDER, event="failed").inc()
            await self._settle(job, 0.0)
            return await self._finished(job, FAILED, None, 0.0,
                                        f"provider batch {state}: {batch.get('errors')}"[:500])
        for item in job.items:
            results.setdefault(item.id, ItemResult(
                item.id, error=f"provider batch {state} without this item", retryable=True))
        retagged = await _retag_unreadable(results, by_id, hosted)
        ordered = [results[i.id] for i in job.items]
        prefilled = {r.id for r in job.prefilled}
        for r in ordered:
            if r.translations and r.id not in prefilled:
                item = by_id[r.id]
                await self.translation.cache.put_translations(
                    item.text, cache_source(item.source_lang),
                    self.translation.cache_backend(TranslationBackend(job.backend)),
                    r.translations)
        cost = sum(r.cost_usd for r in ordered)
        hosted.record_batch_spend(cost - retagged)      # the retries were chat calls
        await self._settle(job, cost)
        _count_items(PROVIDER, ordered)
        TRANSLATION_JOBS.labels(mode=PROVIDER, event="completed").inc()
        logger.info("job {}: provider batch {} {}: {} items, ${:.4f}",
                    job.job_id, job.provider_batch_id, state, len(ordered), cost)
        return await self._finished(job, COMPLETED, ordered, cost, None)

    @staticmethod
    async def _read_batch_files(batch: dict, by_id: dict[str, JobItem], hosted: HostedBackend,
                                results: dict[str, ItemResult]) -> int:
        """Add the output and error files' answers to ``results``; how many."""
        answered = 0
        for file_id in (batch.get("output_file_id"), batch.get("error_file_id")):
            if not file_id:
                continue
            for line in await hosted.file_lines(file_id):
                result = _line_result(line, by_id, hosted)
                if result is not None and result.id not in results:
                    results[result.id] = result
                    answered += 1
        return answered

    async def _settle(self, job: JobRecord, cost: float) -> None:
        """Replace today's reservation with the real cost. A reservation made
        on an earlier day, or by a pod since restarted, is no longer held."""
        cap = self.translation.hosted_spend_cap
        if cap is not None and job.reserved_on == _today():
            await cap.finalize(job.reserved_usd, cost)

    async def _finished(self, job: JobRecord, status: str, results: list[ItemResult] | None,
                        cost: float, error: str | None) -> JobRecord:
        done = await self.store.finish(job.job_id, status=status, results=results,
                                       cost_usd=cost, error=error)
        return done or await self.store.get(job.job_id) or job

    # ── Realtime worker ───────────────────────────────────────────

    def start(self) -> None:
        self._worker = asyncio.create_task(self.run(), name="translation-jobs")

    async def stop(self) -> None:
        """Stop working and hand back the claims, so a pod taking over need
        not wait for them to lapse."""
        claimed = list(self._running)
        tasks = [t for t in (self._worker, *self._running.values()) if t is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for job_id in claimed:
            try:
                await self.store.release(job_id, self.worker_id)
            except Exception as exc:  # pylint: disable=broad-exception-caught
                logger.warning("could not release job {}: {}", job_id, exc)
        self._running.clear()

    async def run(self) -> None:
        """Claim realtime jobs as they come, forever. A failing pass is
        logged and the next one tries again: the store may be restarting."""
        while True:
            try:
                await self._claim()
                await self._purge()
            except Exception as exc:  # pylint: disable=broad-exception-caught
                logger.warning("translation jobs worker: {}", _describe(exc))
            try:
                await asyncio.wait_for(self._wake.wait(), self.poll_s)
            except TimeoutError:
                pass
            self._wake.clear()

    async def _claim(self) -> None:
        for job in await self.store.claim_realtime(self.worker_id, self.lease_s, _CLAIM_LIMIT):
            if job.job_id not in self._running:
                self._running[job.job_id] = asyncio.create_task(self._run_realtime(job))

    async def _purge(self) -> None:
        if self._clock() >= self._next_purge:
            self._next_purge = self._clock() + 3600
            removed = await self.store.purge(self.retention_days)
            if removed:
                logger.info("translation jobs: purged {} finished jobs", removed)

    async def _run_realtime(self, job: JobRecord) -> None:
        beat = asyncio.create_task(self._heartbeat(job.job_id))
        try:
            backend = TranslationBackend(job.backend)
            results = list(await asyncio.gather(
                *(self._translate_item(item, backend) for item in job.items)))
            cost = sum(r.cost_usd for r in results)
            await self.store.finish(job.job_id, status=COMPLETED, results=results, cost_usd=cost)
            _count_items(REALTIME, results)
            TRANSLATION_JOBS.labels(mode=REALTIME, event="completed").inc()
            logger.info("job {}: {} items in real time, ${:.4f}", job.job_id, len(results), cost)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.warning("job {} stopped: {}; handing it back", job.job_id, _describe(exc))
            await self.store.release(job.job_id, self.worker_id)
        finally:
            beat.cancel()
            self._running.pop(job.job_id, None)

    async def _heartbeat(self, job_id: str) -> None:
        while True:
            await asyncio.sleep(self.lease_s / 3)
            try:
                if not await self.store.heartbeat(job_id, self.worker_id):
                    logger.warning("job {}: claim taken over by another worker", job_id)
            except Exception as exc:  # pylint: disable=broad-exception-caught
                logger.warning("job {}: heartbeat failed: {}", job_id, _describe(exc))

    async def _translate_item(self, item: JobItem, backend: TranslationBackend) -> ItemResult:
        """One item through the translate path, never raising. An open
        breaker or a provider hiccup is waited out a few times; a spent
        budget ends the item at once, for the caller to send again later."""
        last: Exception | None = None
        for attempt in range(_ITEM_ATTEMPTS):
            async with self._window:
                try:
                    if item.task == SUMMARIZE:
                        summary = await self.translation.summarize(
                            item.text, item.source_lang, item.targets, backend,
                            max_chars=item.max_chars or DEFAULT_SUMMARY_CHARS, about=item.about)
                        return ItemResult(item.id, dict(summary.summaries),
                                          cost_usd=summary.cost_usd)
                    result = await self.translation.translate(
                        text=item.text, source_lang=item.source_lang,
                        targets=item.targets, backend=backend)
                    return ItemResult(item.id, dict(result.translations),
                                      cost_usd=result.cost_usd)
                except (SpendCapExceeded, BackendUnavailable) as exc:
                    return ItemResult(item.id, error=_describe(exc), retryable=True)
                except (CircuitOpen, HostedTransientError, MistralTransientError) as exc:
                    last = exc
                except HostedRefused as exc:
                    # The provider refused the account (no credit, revoked
                    # key, model withdrawn), not the text: it goes back with
                    # its attempts intact, as when the budget is spent.
                    return ItemResult(item.id, error=_describe(exc), retryable=True)
                except (HostedError, MistralError, ValueError) as exc:
                    return ItemResult(item.id, error=_describe(exc))
            if attempt + 1 < _ITEM_ATTEMPTS:
                await asyncio.sleep(self.backoff_s * 2 ** attempt)
        return ItemResult(item.id, error=_describe(last), retryable=True)


def _validate(items: list[JobItem]) -> None:
    if not items:
        raise ValueError("a job needs at least one item")
    ids = [i.id for i in items]
    if len(set(ids)) != len(ids):
        raise ValueError("item ids must be unique within a job")
    for item in items:
        if not item.text.strip() or not item.targets:
            raise ValueError(f"item {item.id}: empty text or no targets")
        if item.task not in (TRANSLATE, SUMMARIZE):
            raise ValueError(f"item {item.id}: unknown task {item.task!r}")


def _line_result(line: dict, by_id: dict[str, JobItem],
                 hosted: HostedBackend) -> ItemResult | None:
    """One line of a batch's output or error file, or None for a line that
    names no item of this job."""
    item = by_id.get(str(line.get("custom_id")))
    if item is None:
        return None
    response = line.get("response") or {}
    code, body, error = response.get("status_code"), response.get("body"), line.get("error")
    if error or code != 200 or not isinstance(body, dict):
        detail = error.get("message") if isinstance(error, dict) else error or body
        return ItemResult(item.id, error=f"provider status={code}: {detail}"[:300],
                          retryable=_retryable(code, error))
    try:
        translations, usage = parse_translation_response(body, item.targets, HostedError)
    except HostedError as exc:
        return _UnreadableAnswer(item.id, error=_describe(exc),
                                 cost_usd=hosted.batch_chat_usd(body.get("usage") or {}))
    if cut_short(item.text, translations):
        return _UnreadableAnswer(item.id, translations, cost_usd=hosted.batch_chat_usd(usage))
    return ItemResult(item.id, translations, cost_usd=hosted.batch_chat_usd(usage))


@dataclass
class _UnreadableAnswer(ItemResult):
    """A batch line whose JSON would not parse, or that cut a translation
    short (``translations`` then holds the answer as read): the text gets
    one more try, as tagged lines, before the job completes."""


async def _retag_unreadable(results: dict[str, ItemResult], by_id: dict[str, JobItem],
                            hosted: HostedBackend) -> float:
    """Ask every unreadable line again now, tagged (see
    `build_tagged_translate_prompt`) — a line that only cut some
    translations short, for those languages alone — in place in
    ``results``; what those calls cost. Each result carries the broken
    line's cost as well."""
    spent = 0.0
    for item_id, broken in list(results.items()):
        if not isinstance(broken, _UnreadableAnswer):
            continue
        item = by_id[item_id]
        try:
            if broken.translations:     # read, but with translations cut short
                translations, cost = await hosted.ask_short_again(
                    item.text, item.source_lang, broken.translations, "batch")
            else:
                TRANSLATION_TAGGED_RETRIES.labels(path="batch").inc()
                translations, cost = await hosted.translate_tagged_with_cost(
                    item.text, item.source_lang, item.targets)
        except (HostedError, HostedTransientError) as exc:
            results[item_id] = ItemResult(item_id, error=_describe(exc), cost_usd=broken.cost_usd,
                                          retryable=isinstance(exc, HostedTransientError))
            continue
        spent += cost
        results[item_id] = ItemResult(item_id, translations, cost_usd=broken.cost_usd + cost)
    return spent


def _retryable(code, error) -> bool:
    """A failed batch line worth sending again: a retryable HTTP status, or
    without one an error the provider's side caused (the batch expired or
    was cancelled before reaching it, a rate limit, a server error)."""
    if code is not None:
        return code in _RETRYABLE_STATUS
    kind = str(error.get("code") if isinstance(error, dict) else "").lower()
    return any(word in kind for word in _RETRYABLE_ERROR_WORDS)


def _count_items(mode: str, results: list[ItemResult]) -> None:
    for r in results:
        if not r.error:
            outcome = "ok"
        elif r.retryable:
            outcome = "retryable"
        else:
            outcome = "failed"
        TRANSLATION_JOB_ITEMS.labels(mode=mode, outcome=outcome).inc()
