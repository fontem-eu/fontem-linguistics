"""Domain types — plain values, no IO, no framework dependencies."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class TranslationBackend(str, Enum):
    """Who translates. ``hosted`` is whichever OpenAI-compatible provider the
    deployment configures (HOSTED_API_URL); which one it is, is configuration."""
    MISTRAL = "mistral"
    HOSTED = "hosted"
    NLLB_LOCAL = "nllb-local"

    @classmethod
    def _missing_(cls, value: object) -> "TranslationBackend | None":
        # "nebius" named the hosted backend when Nebius was the only provider.
        # Callers that still send it get the hosted backend, whoever serves it.
        if isinstance(value, str) and value.strip().lower() == "nebius":
            return cls.HOSTED
        return None


class EmbeddingBackend(str, Enum):
    MISTRAL_EMBED = "mistral-embed"
    LABSE_LOCAL = "labse-local"


@dataclass(frozen=True)
class TranslationRequest:
    text: str
    source_lang: str
    targets: tuple[str, ...]
    backend: TranslationBackend


@dataclass(frozen=True)
class TranslationResult:
    translations: dict[str, str]   # target_lang -> translation
    backend: TranslationBackend
    cached_targets: frozenset[str]
    #: What the provider charged for this call, as it reported it. Zero for
    #: a cache hit and for the local backends. A bulk caller working to a
    #: budget needs the real figure, not its own estimate of one.
    cost_usd: float = 0.0

    @property
    def fully_cached(self) -> bool:
        return self.cached_targets == frozenset(self.translations.keys())


@dataclass(frozen=True)
class SummaryResult:
    """A short summary in the language it was written in, and its machine
    translations into the languages asked for."""

    #: language -> summary; the summary's own language included.
    summaries: dict[str, str]
    #: The language the summary was written in: the source's, or English
    #: when the source's is undetermined or not an EU language.
    lang: str
    backend: TranslationBackend
    #: The summary itself came from the cache (its translations may have too).
    cached: bool
    cost_usd: float = 0.0


@dataclass(frozen=True)
class DetectionResult:
    """Each text's language as the model identified it, and at what price."""

    #: ISO 639-1 code, "und" where the text has no words to judge by, None
    #: where the model gave no usable answer for that text.
    langs: list[str | None]
    #: Which model answered, as "<backend>:<model>", so a caller that keeps
    #: the answer can say where it came from.
    model: str
    cost_usd: float = 0.0


@dataclass(frozen=True)
class EmbeddingRequest:
    text: str
    backend: EmbeddingBackend


@dataclass(frozen=True)
class EmbeddingResult:
    vector: list[float]
    dim: int
    backend: EmbeddingBackend
    cached: bool
    # Stamps the signed-mirror identity of the encoder that produced this
    # vector, so downstream stores can reject cross-version comparisons.
    # Format: "{backend}@{mirror_version}-{hf_sha7}", e.g.
    # "labse@1.0.0-836121a". Mistral-embed (a hosted API we don't mirror)
    # reports a best-effort "mistral-embed@api".
    encoder_id: str


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half-open"


class SpendCapExceeded(Exception):
    """Raised when the configured daily spend cap for a paid backend is hit."""


class CircuitOpen(Exception):
    """Raised when the backend circuit breaker is open."""


class BackendUnavailable(Exception):
    """Raised when a backend's dependencies or runtime state preclude use."""
