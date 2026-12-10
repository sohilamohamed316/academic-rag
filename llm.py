from __future__ import annotations

import inspect
import json
import logging
import math
import re
import time
import unicodedata
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Sequence
from urllib.parse import urlsplit

from config import HTTP_USER_AGENT, ConfigurationError, Settings, get_settings
from prompts import (
    ANSWER_JSON_SCHEMA,
    QUESTIONS_JSON_SCHEMA,
    VERIFY_JSON_SCHEMA,
    build_messages,
    build_repair_messages,
    build_suggestion_messages,
    build_verify_messages,
)
from retriever import RetrievedChunk, tokenize_for_bm25


logger = logging.getLogger(__name__)

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_CHAT_URL = (
    "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
)
# HTTP statuses that fall through to the next provider.  Connection errors,
# timeouts, 408/429 and 5xx are transient; 401/403/404 (bad key / unknown
# model) also fall through so one misconfigured provider cannot take the
# whole chain down — the aggregated error still names every failure.
_FALLTHROUGH_STATUSES = {400, 401, 403, 404, 408, 429}


class LLMError(RuntimeError):
    """Base error for model communication and answer validation."""


class LLMConnectionError(LLMError):
    """A provider is unreachable or the configured model is unavailable."""


class LLMTimeoutError(LLMError):
    """The model did not respond before the configured timeout."""


class CloudPolicyDisabledError(LLMConnectionError):
    """Cloud providers are forbidden by the server-side deployment policy."""


PROVIDER_MODE_OLLAMA_PRIMARY = "ollama_primary"
PROVIDER_MODE_GROQ_PRIMARY = "groq_primary"
PROVIDER_MODES = (PROVIDER_MODE_OLLAMA_PRIMARY, PROVIDER_MODE_GROQ_PRIMARY)


class LLMResponseError(LLMError):
    """The model returned an invalid response after the single repair attempt."""


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    cited_chunk_ids: tuple[str, ...]
    valid_chunk_ids: tuple[str, ...]
    invalid_chunk_ids: tuple[str, ...]
    unsupported: bool
    repaired_json: bool
    # Fraction of answer content terms found in cited chunks (None when not
    # measurable, e.g. answer/evidence languages differ).  ``provider`` is
    # the provider that actually answered ("ollama"/"groq"/"gemini").
    support_score: float | None = None
    provider: str | None = None


class LLMAdapter(ABC):
    """Provider-neutral interface used by answer generation."""

    #: Name of the provider that produced the last response, if known.
    last_provider: str | None = None

    @abstractmethod
    def generate(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        """Return the assistant's raw text response.

        ``json_schema`` is a hint for providers with structured-output
        support; providers without it may ignore the parameter.
        """
        raise NotImplementedError


def _call_generate(
    adapter: LLMAdapter,
    messages: Sequence[dict[str, str]],
    json_schema: dict[str, Any] | None,
) -> str:
    """Call ``adapter.generate``, tolerating adapters without the schema arg."""
    try:
        parameters = inspect.signature(adapter.generate).parameters
    except (TypeError, ValueError):
        parameters = {}
    accepts_schema = "json_schema" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    if accepts_schema:
        return adapter.generate(messages, json_schema=json_schema)
    return adapter.generate(messages)


def _read_http_error(
    error: urllib.error.HTTPError, *, limit: int = 300
) -> str:
    try:
        detail = error.read().decode("utf-8", errors="replace").strip()
    except OSError:
        detail = ""
    return (detail or str(error.reason))[:limit]


# Optional cloud parameters that may be removed and retried ONLY when a
# provider's HTTP 400 body actually names that parameter.  Aliases cover
# snake_case, spaced, and camelCase spellings used by provider errors.
_FIXABLE_CLOUD_PARAMETERS: dict[str, tuple[str, ...]] = {
    "temperature": ("temperature",),
    "top_p": ("top_p", "top p"),
    "top_k": ("top_k", "top k"),
    "response_format": (
        "response_format",
        "response format",
        "responseformat",
    ),
    "reasoning_effort": (
        "reasoning_effort",
        "reasoning effort",
        "reasoning",
    ),
}


def _parameters_named_in_error(
    detail: str, payload: dict[str, Any]
) -> tuple[str, ...]:
    """Fixable parameters present in ``payload`` and named by ``detail``.

    Matching is deliberately textual and bounded to the allow-list above:
    an unrelated 400 must not cause blind parameter stripping.  CamelCase
    names (``responseFormat``, ``topP``) are split before normalization so
    they match the same aliases as snake_case names.
    """
    camel_split = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", detail)
    normalized = re.sub(r"[^a-z0-9]+", " ", camel_split.casefold()).strip()
    named: list[str] = []
    for parameter, aliases in _FIXABLE_CLOUD_PARAMETERS.items():
        if parameter not in payload:
            continue
        for alias in aliases:
            alias_normalized = re.sub(
                r"[^a-z0-9]+", " ", alias.casefold()
            ).strip()
            if re.search(rf"\b{re.escape(alias_normalized)}\b", normalized):
                named.append(parameter)
                break
    return tuple(named)


class _ProviderFailure(LLMError):
    """One provider failed in a way the fallback chain may fall through."""

    def __init__(self, provider: str, message: str, *, timeout: bool = False):
        super().__init__(message)
        self.provider = provider
        self.timeout = timeout


class OpenAICompatibleAdapter(LLMAdapter):
    """Groq/Gemini via their OpenAI-compatible chat-completions endpoints.

    Uses stdlib ``urllib`` like the Ollama path, so no new dependency is
    needed.  JSON mode is requested via ``response_format`` and the tolerant
    JSON parser downstream handles replies if that parameter has to be
    dropped.  Reasoning models (gpt-oss) get ``reasoning_effort="low"``
    because their reasoning tokens count against ``max_tokens`` and can
    otherwise starve the actual answer into emptiness.

    HTTP 400 retries are error-text-driven: only optional parameters the
    provider's error body actually names (temperature, top_p, top_k,
    response_format, reasoning_effort) are stripped, each at most once.
    An unrelated 400 is not retried blindly; it falls through to the next
    provider.  Gemini requests omit sampling parameters entirely because
    current Gemini models deprecate/reject them.
    """

    def __init__(
        self,
        *,
        provider: str,
        endpoint: str,
        api_key: str,
        model: str,
        timeout_seconds: float,
        num_predict: int,
    ) -> None:
        self.provider = provider
        self.endpoint = endpoint
        self._api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.num_predict = num_predict
        self.last_provider: str | None = None

    def generate(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        # json_schema is not sent to cloud providers: response_format
        # json_object is the common denominator across Groq/Gemini, and the
        # tolerant parser + repair flow handles the rest.
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "max_tokens": self.num_predict,
            "response_format": {"type": "json_object"},
        }
        if self.provider.casefold() != "gemini":
            payload["temperature"] = 0.1
        if "gpt-oss" in self.model.casefold():
            payload["reasoning_effort"] = "low"
        removed_parameters: set[str] = set()
        # Initial attempt plus at most one retry per distinct fixable
        # parameter.  In practice the payload starts with at most three
        # such parameters, so this is a small hard bound.
        for _attempt in range(len(_FIXABLE_CLOUD_PARAMETERS) + 1):
            request = urllib.request.Request(
                self.endpoint,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._api_key}",
                    # Required: Cloudflare in front of api.groq.com blocks
                    # urllib's default User-Agent with error 1010 (403).
                    "User-Agent": HTTP_USER_AGENT,
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(
                    request, timeout=self.timeout_seconds
                ) as response:
                    response_body = response.read().decode("utf-8", errors="replace")
            except urllib.error.HTTPError as exc:
                # Read enough of the body to find a named parameter even
                # in a verbose JSON error; only a short excerpt is ever
                # included in the aggregated failure message.
                detail = _read_http_error(exc, limit=4000)
                named_parameters = (
                    _parameters_named_in_error(detail, payload)
                    if exc.code == 400
                    else ()
                )
                removable = tuple(
                    parameter
                    for parameter in named_parameters
                    if parameter not in removed_parameters
                )
                if removable:
                    for parameter in removable:
                        payload.pop(parameter, None)
                        removed_parameters.add(parameter)
                    logger.warning(
                        "%s rejected %s; retrying without %s.",
                        self.provider,
                        ", ".join(removable),
                        "them" if len(removable) > 1 else "it",
                    )
                    continue
                raise _ProviderFailure(
                    self.provider,
                    f"{self.provider} returned HTTP {exc.code}: "
                    f"{detail[:300]}",
                ) from exc
            except (TimeoutError, urllib.error.URLError, OSError) as exc:
                reason = getattr(exc, "reason", exc)
                raise _ProviderFailure(
                    self.provider,
                    f"{self.provider} is not reachable: {reason}",
                    timeout=isinstance(reason, TimeoutError)
                    or isinstance(exc, TimeoutError),
                ) from exc
            content = _extract_openai_content(response_body)
            if content is None:
                raise _ProviderFailure(
                    self.provider,
                    f"{self.provider} returned a response in an unexpected format.",
                )
            if not content.strip():
                raise _ProviderFailure(
                    self.provider, f"{self.provider} returned an empty answer."
                )
            self.last_provider = self.provider
            return content
        raise _ProviderFailure(self.provider, f"{self.provider} request failed.")


def _extract_openai_content(response_body: str) -> str | None:
    try:
        payload = json.loads(response_body)
        content = payload["choices"][0]["message"]["content"]
    except (json.JSONDecodeError, KeyError, IndexError, TypeError):
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict)
        ]
        return "".join(parts) or None
    return None


def _evidence_chunk_ids(messages: Sequence[dict[str, str]]) -> tuple[str, ...]:
    """Chunk IDs a payload carries as evidence, for the cloud audit log.

    Walks the JSON payloads built by prompts.py (answer, repair, suggestion,
    and verify shapes) collecting ``evidence_chunks[].id`` and
    ``allowed_chunk_ids``.  Only IDs are read -- never question or evidence
    text -- and anything unparseable simply contributes no IDs.
    """
    found: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            evidence = value.get("evidence_chunks")
            if isinstance(evidence, list):
                for item in evidence:
                    if isinstance(item, dict) and isinstance(item.get("id"), str):
                        found.append(item["id"])
            allowed = value.get("allowed_chunk_ids")
            if isinstance(allowed, list):
                found.extend(item for item in allowed if isinstance(item, str))
            for nested in value.values():
                walk(nested)
        elif isinstance(value, list):
            for nested in value:
                walk(nested)

    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            continue
        try:
            walk(json.loads(content))
        except (json.JSONDecodeError, TypeError):
            continue
    return tuple(dict.fromkeys(found))


class OllamaAdapter(LLMAdapter):
    """Provider-chain adapter with selectable primary provider.

    ``provider_mode="ollama_primary"`` (default) is Ollama -> Groq ->
    Gemini. ``provider_mode="groq_primary"`` is Groq -> Gemini and never
    calls Ollama. The class name is retained for backward compatibility.

    Every LLM call in the app (answers, JSON repair, starter/follow-up
    questions) goes through ``generate`` on this adapter, so the chain
    covers all of them without call-site changes.  Providers without an API
    key are skipped; with no cloud keys configured the behaviour — including
    error types and messages — is exactly the previous local-only behaviour.
    Passing an empty string for a key explicitly disables that provider.

    Cloud policy: ``settings.allow_cloud_fallback=False`` (deployment
    policy) overrides the ``allow_cloud_fallback`` argument / UI mode --
    the chain then never calls Groq/Gemini. In Ollama-primary mode it
    surfaces the local error; in Groq-primary mode (where Ollama is
    excluded) it raises :class:`CloudPolicyDisabledError`.
    When a cloud provider actually answers, an INFO audit line records the
    provider, model, timestamp, and the evidence chunk IDs sent (never the
    question, evidence text, or any key).
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
        num_predict: int | None = None,
        num_ctx: int | None = None,
        api_key: str | None = None,
        groq_api_key: str | None = None,
        groq_model: str | None = None,
        gemini_api_key: str | None = None,
        gemini_model: str | None = None,
        settings: Settings | None = None,
        allow_cloud_fallback: bool = True,
        ollama_known_offline: bool = False,
        provider_mode: str = PROVIDER_MODE_OLLAMA_PRIMARY,
    ) -> None:
        normalized_mode = str(provider_mode).strip().lower()
        if normalized_mode not in PROVIDER_MODES:
            raise ValueError(
                "provider_mode must be 'ollama_primary' or 'groq_primary'."
            )
        self.provider_mode = normalized_mode
        # allow_cloud_fallback=False is the privacy switch: when Ollama
        # fails, raise its error instead of sending the question + evidence
        # excerpts to a cloud provider.  ollama_known_offline (from the
        # latest health check) skips the full local timeout and goes
        # straight to the standbys when any are configured.
        self.ollama_known_offline = ollama_known_offline
        config = settings
        if config is None:
            try:
                config = get_settings()
            except ConfigurationError:
                if base_url is None or model is None:
                    raise
                config = None  # explicit local config; no cloud fallback
        # Deployment policy wins over the caller/UI toggle: when
        # settings.allow_cloud_fallback is False the chain must never call
        # a cloud provider, even if the caller passes True (e.g. a UI
        # UI mode).  AND semantics -- either side can turn cloud
        # off, neither can force it back on.  getattr defaults keep older
        # Settings constructions (without the round-3 fields) working.
        self.cloud_disabled_by_policy = bool(
            config is not None
            and not getattr(config, "allow_cloud_fallback", True)
        )
        self.allow_cloud_fallback = bool(allow_cloud_fallback) and not (
            self.cloud_disabled_by_policy
        )
        # Opt-in LLM support verification (see generate_answer); carried on
        # the adapter so callers that only pass an adapter still honour the
        # settings flag.  Default off.
        self.verify_support_with_llm = bool(
            getattr(config, "verify_support_with_llm", False) if config else False
        )
        self.base_url = (
            base_url
            if base_url is not None
            else config.ollama_base_url if config else "http://localhost:11434"
        ).strip().rstrip("/")
        self.model = (
            model
            if model is not None
            else config.ollama_model if config else ""
        ).strip()
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else config.ollama_timeout_seconds if config else 180.0
        )
        self.max_retries = (
            max_retries
            if max_retries is not None
            else config.ollama_max_retries if config else 0
        )
        self.num_predict = (
            num_predict
            if num_predict is not None
            else config.ollama_num_predict if config else 800
        )
        self.num_ctx = (
            num_ctx
            if num_ctx is not None
            else getattr(config, "ollama_num_ctx", 8192) if config else 8192
        )
        self._api_key = (
            api_key
            if api_key is not None
            else getattr(config, "ollama_api_key", None) if config else None
        ) or None
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero.")
        if (
            isinstance(self.max_retries, bool)
            or not isinstance(self.max_retries, int)
            or self.max_retries < 0
        ):
            raise ValueError("max_retries cannot be negative.")
        if (
            isinstance(self.num_predict, bool)
            or not isinstance(self.num_predict, int)
            or self.num_predict <= 0
        ):
            raise ValueError("num_predict must be greater than zero.")
        if (
            isinstance(self.num_ctx, bool)
            or not isinstance(self.num_ctx, int)
            or self.num_ctx <= self.num_predict
        ):
            raise ValueError("num_ctx must be greater than num_predict.")
        if not self.model.strip():
            raise ValueError("The Ollama model name cannot be empty.")
        parsed_base_url = urlsplit(self.base_url)
        if parsed_base_url.scheme not in {"http", "https"} or not parsed_base_url.netloc:
            raise ValueError("base_url must be an absolute HTTP or HTTPS URL.")

        # Cloud standbys get one attempt each (falling through beats retrying
        # a rate-limited provider) and a capped timeout so a hung standby
        # cannot stack the full local timeout three times.
        cloud_timeout = min(self.timeout_seconds, 60.0)
        self._fallbacks: list[OpenAICompatibleAdapter] = []
        groq_key = (
            groq_api_key
            if groq_api_key is not None
            else getattr(config, "groq_api_key", None) if config else None
        )
        if groq_key and groq_key.strip():
            self._fallbacks.append(
                OpenAICompatibleAdapter(
                    provider="groq",
                    endpoint=GROQ_CHAT_URL,
                    api_key=groq_key.strip(),
                    model=(
                        groq_model
                        or (getattr(config, "groq_model", None) if config else None)
                        or "openai/gpt-oss-120b"
                    ).strip(),
                    timeout_seconds=cloud_timeout,
                    num_predict=self.num_predict,
                )
            )
        gemini_key = (
            gemini_api_key
            if gemini_api_key is not None
            else getattr(config, "gemini_api_key", None) if config else None
        )
        if gemini_key and gemini_key.strip():
            self._fallbacks.append(
                OpenAICompatibleAdapter(
                    provider="gemini",
                    endpoint=GEMINI_CHAT_URL,
                    api_key=gemini_key.strip(),
                    model=(
                        gemini_model
                        or (getattr(config, "gemini_model", None) if config else None)
                        or "gemini-3.6-flash"
                    ).strip(),
                    timeout_seconds=cloud_timeout,
                    num_predict=self.num_predict,
                )
            )
        self.last_provider: str | None = None

    @property
    def configured_providers(self) -> tuple[str, ...]:
        """Provider names in fallback order (never includes key material).

        This reports which providers have keys configured; whether cloud
        providers may actually be called is ``allow_cloud_fallback``.
        Ollama is omitted in Groq-primary mode because it is excluded.
        """
        cloud = tuple(adapter.provider for adapter in self._fallbacks)
        if self.provider_mode == PROVIDER_MODE_GROQ_PRIMARY:
            return cloud
        return ("ollama", *cloud)

    def generate(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        if self.provider_mode == PROVIDER_MODE_GROQ_PRIMARY:
            if not self.allow_cloud_fallback:
                if self.cloud_disabled_by_policy:
                    raise CloudPolicyDisabledError(
                        "Cloud providers are disabled by the server policy "
                        "(ALLOW_CLOUD_FALLBACK=false), and Ollama is excluded "
                        "in Groq-primary mode."
                    )
                raise LLMConnectionError(
                    "Cloud providers are disabled "
                    "(allow_cloud_fallback=False), and Ollama is excluded "
                    "in Groq-primary mode."
                )
            if not self._fallbacks:
                raise LLMConnectionError(
                    "No cloud provider is configured for Groq-primary mode; "
                    "set GROQ_API_KEY or GEMINI_API_KEY. Ollama is excluded "
                    "in this mode."
                )
            failures: list[str] = []
            content = self._try_fallbacks(messages, json_schema, failures)
            if content is not None:
                return content
            message = "All LLM providers failed — " + "; ".join(failures)
            if all(
                "timed out" in failure or "timeout" in failure.casefold()
                for failure in failures
            ):
                raise LLMTimeoutError(message)
            raise LLMConnectionError(message)
        cloud_allowed = self.allow_cloud_fallback and bool(self._fallbacks)
        if cloud_allowed and self.ollama_known_offline:
            # Health check already knows Ollama is down: don't burn the
            # full local timeout (180 s by default) before falling back.
            # Ollama still gets a last-resort attempt if every standby
            # fails, in case the health result was stale.
            failures: list[str] = []
            content = self._try_fallbacks(messages, json_schema, failures)
            if content is not None:
                return content
            try:
                content = self._generate_ollama(messages, json_schema)
                self.last_provider = "ollama"
                return content
            except LLMError as ollama_error:
                failures.append(f"ollama: {ollama_error}")
                raise LLMConnectionError(
                    "All LLM providers failed — " + "; ".join(failures)
                ) from ollama_error
        try:
            content = self._generate_ollama(messages, json_schema)
            self.last_provider = "ollama"
            return content
        except LLMError as ollama_error:
            if not cloud_allowed:
                # No standbys configured, or the user turned cloud fallback
                # off: surface the local error exactly as before.
                raise
            failures = [f"ollama: {ollama_error}"]
            content = self._try_fallbacks(messages, json_schema, failures)
            if content is not None:
                return content
            message = "All LLM providers failed — " + "; ".join(failures)
            if isinstance(ollama_error, LLMTimeoutError) and all(
                "timed out" in failure or "timeout" in failure.casefold()
                for failure in failures[1:]
            ):
                raise LLMTimeoutError(message) from ollama_error
            raise LLMConnectionError(message) from ollama_error

    def _try_fallbacks(
        self,
        messages: Sequence[dict[str, str]],
        json_schema: dict[str, Any] | None,
        failures: list[str],
    ) -> str | None:
        for fallback in self._fallbacks:
            logger.warning("Trying %s standby.", fallback.provider)
            try:
                content = fallback.generate(messages, json_schema=json_schema)
                self.last_provider = fallback.provider
                # Audit trail for data leaving the machine: provider,
                # model, timestamp, and which evidence chunks were sent.
                # Never the question/evidence content and never keys.
                logger.info(
                    "Cloud LLM fallback answered: provider=%s model=%s "
                    "timestamp=%s chunk_ids=%s",
                    fallback.provider,
                    fallback.model,
                    datetime.now(timezone.utc).isoformat(),
                    ",".join(_evidence_chunk_ids(messages)) or "-",
                )
                return content
            except _ProviderFailure as failure:
                failures.append(
                    f"{failure} (timeout)" if failure.timeout else str(failure)
                )
        return None

    def _generate_ollama(
        self,
        messages: Sequence[dict[str, str]],
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        # Structured output: pass the JSON schema as Ollama's ``format``
        # when the caller knows the expected shape — this cuts malformed
        # JSON (and repair calls) from small local models.  Older Ollama
        # versions that reject a schema object get one retry with plain
        # ``format: "json"``.
        request_payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "stream": False,
            "format": json_schema if json_schema is not None else "json",
            "options": {
                "temperature": 0.1,
                "num_predict": self.num_predict,
                # Without num_ctx Ollama defaults to a 4096-token window
                # and silently truncates the evidence prompt.
                "num_ctx": self.num_ctx,
            },
        }
        headers = {
            "Content-Type": "application/json",
            "User-Agent": HTTP_USER_AGENT,
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        def _build_request() -> urllib.request.Request:
            return urllib.request.Request(
                f"{self.base_url}/api/chat",
                data=json.dumps(request_payload, ensure_ascii=False).encode(
                    "utf-8"
                ),
                headers=headers,
                method="POST",
            )

        request = _build_request()

        attempt = 0
        while attempt <= self.max_retries:
            try:
                with urllib.request.urlopen(
                    request,
                    timeout=self.timeout_seconds,
                ) as response:
                    response_body = response.read().decode("utf-8", errors="replace")
                try:
                    response_payload = json.loads(response_body)
                    content = response_payload["message"]["content"]
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    raise LLMResponseError(
                        "Ollama returned a response in an unexpected format."
                    ) from exc
                if not isinstance(content, str) or not content.strip():
                    raise LLMResponseError("Ollama returned an empty answer.")
                return content
            except TimeoutError as exc:
                if attempt >= self.max_retries:
                    raise LLMTimeoutError(
                        f"Ollama timed out after {self.timeout_seconds:g} seconds "
                        f"and {attempt} retries."
                    ) from exc
                logger.warning("Ollama request timed out; retrying (%d/%d).", attempt + 1, self.max_retries)
                time.sleep(min(0.5 * (2**attempt), 2.0))
                attempt += 1
            except urllib.error.HTTPError as exc:
                detail = _read_http_error(exc)
                if exc.code == 400 and isinstance(
                    request_payload.get("format"), dict
                ):
                    # Older Ollama without structured-output support:
                    # retry once with plain JSON mode, without consuming
                    # a configured retry.
                    logger.warning(
                        "Ollama rejected the JSON schema format; "
                        "retrying with format=json."
                    )
                    request_payload["format"] = "json"
                    request = _build_request()
                    continue
                if exc.code == 404:
                    raise LLMConnectionError(
                        f"Ollama could not find model {self.model!r}. "
                        f"Run `ollama pull {self.model}` and retry. Details: {detail}"
                    ) from exc
                if (
                    exc.code in _FALLTHROUGH_STATUSES or exc.code >= 500
                ) and attempt < self.max_retries:
                    logger.warning(
                        "Ollama returned HTTP %d; retrying (%d/%d).",
                        exc.code,
                        attempt + 1,
                        self.max_retries,
                    )
                    time.sleep(min(0.5 * (2**attempt), 2.0))
                    attempt += 1
                    continue
                raise LLMConnectionError(
                    f"Ollama returned HTTP {exc.code}: {detail}"
                ) from exc
            except urllib.error.URLError as exc:
                reason = exc.reason
                if isinstance(reason, TimeoutError):
                    if attempt >= self.max_retries:
                        raise LLMTimeoutError(
                            f"Ollama timed out after {self.timeout_seconds:g} seconds "
                            f"and {attempt} retries."
                        ) from exc
                    logger.warning("Ollama request timed out; retrying (%d/%d).", attempt + 1, self.max_retries)
                    time.sleep(min(0.5 * (2**attempt), 2.0))
                    attempt += 1
                    continue
                if attempt >= self.max_retries:
                    raise LLMConnectionError(
                        f"Ollama is not reachable at {self.base_url}. "
                        f"Start Ollama and verify the configured model {self.model!r}. "
                        f"Details: {reason}"
                    ) from exc
                logger.warning("Ollama connection failed; retrying (%d/%d).", attempt + 1, self.max_retries)
                time.sleep(min(0.5 * (2**attempt), 2.0))
                attempt += 1
            except OSError as exc:
                if attempt >= self.max_retries:
                    raise LLMConnectionError(
                        f"Ollama request to {self.base_url} failed: {exc}"
                    ) from exc
                logger.warning("Ollama request failed; retrying (%d/%d).", attempt + 1, self.max_retries)
                time.sleep(min(0.5 * (2**attempt), 2.0))
                attempt += 1

        raise LLMConnectionError("Ollama request ended without a response.")


def build_llm_adapter(
    settings: Settings | None = None,
    *,
    allow_cloud_fallback: bool = True,
    ollama_known_offline: bool = False,
    provider_mode: str = PROVIDER_MODE_OLLAMA_PRIMARY,
) -> OllamaAdapter:
    """Build the selected provider chain from settings.

    Default ``provider_mode="ollama_primary"`` is Ollama → Groq → Gemini;
    ``"groq_primary"`` is Groq → Gemini with Ollama excluded.
    ``allow_cloud_fallback`` retains its existing caller-side semantics; a
    False ``settings.allow_cloud_fallback`` deployment policy overrides it
    inside the adapter, so cloud providers are never called when policy
    forbids it.
    """
    return OllamaAdapter(
        settings=settings,
        allow_cloud_fallback=allow_cloud_fallback,
        ollama_known_offline=ollama_known_offline,
        provider_mode=provider_mode,
    )


def _evidence_char_budget(adapter: LLMAdapter) -> int:
    """Characters of evidence that fit the context beside prompt + answer.

    Estimated at a conservative 2.5 chars/token (Arabic/mixed text), after
    reserving room for the system prompt, question/history and the answer.
    """
    num_ctx = getattr(adapter, "num_ctx", 8192)
    num_predict = getattr(adapter, "num_predict", 800)
    if not isinstance(num_ctx, int) or num_ctx <= 0:
        num_ctx = 8192
    if not isinstance(num_predict, int) or num_predict <= 0:
        num_predict = 800
    usable_tokens = max(512, num_ctx - num_predict - 900)
    return int(usable_tokens * 2.5)


_INLINE_CITATION_RE = re.compile(r"\[\s*[Cc](\d+)\s*\]")


def generate_answer(
    question: str,
    chunks: Sequence[RetrievedChunk],
    *,
    adapter: LLMAdapter | None = None,
    history: Sequence[dict[str, str]] | None = None,
    settings: Settings | None = None,
) -> AnswerResult:
    """Generate a JSON answer, repair invalid JSON once, then verify citations.

    Benign deviations (extra JSON keys, lowercase ``c1``, markdown fences)
    are normalized locally instead of costing a repair LLM call.  Recent
    conversation ``history`` (bounded in prompts.py) lets follow-ups like
    "explain more" reach the model with context; facts must still come
    from the evidence.

    ``settings`` (when given) carries the policy flags:
    ``allow_cloud_fallback=False`` forbids cloud calls in either provider
    mode, and ``verify_support_with_llm=True``
    enables one extra verification call through the same adapter chain.
    Without ``settings``, both flags are read from the adapter (the
    OllamaAdapter constructor copies them from its own settings), so
    existing callers that only pass an adapter still honour the policy.
    """
    if not question.strip():
        raise ValueError("Question cannot be empty.")
    if not chunks:
        raise ValueError("At least one retrieved chunk is required.")
    active_adapter = adapter or OllamaAdapter(settings=settings)
    if settings is not None:
        if not getattr(settings, "allow_cloud_fallback", True):
            # Deployment policy beats cloud permission baked into the adapter.
            # Only ever tighten, never loosen, a shared adapter.
            try:
                active_adapter.allow_cloud_fallback = False  # type: ignore[attr-defined]
                active_adapter.cloud_disabled_by_policy = True  # type: ignore[attr-defined]
            except AttributeError:
                pass
        verify_with_llm = bool(
            getattr(settings, "verify_support_with_llm", False)
        )
    else:
        verify_with_llm = bool(
            getattr(active_adapter, "verify_support_with_llm", False)
        )
    budget = _evidence_char_budget(active_adapter)
    if history:
        # Reserve room for the bounded history block (~2.5 chars/token).
        history_chars = sum(
            len(str(turn.get("question", ""))[:300])
            + len(str(turn.get("answer", ""))[:600])
            for turn in history[-3:]
            if isinstance(turn, dict)
        )
        budget = max(1024, budget - history_chars)
    response = _call_generate(
        active_adapter,
        build_messages(
            question, chunks, max_evidence_chars=budget, history=history
        ),
        ANSWER_JSON_SCHEMA,
    )
    parsed = _parse_answer(response)
    repaired = False
    if parsed is None:
        repaired = True
        if not isinstance(response, str):
            response = "" if response is None else str(response)
        repaired_response = _call_generate(
            active_adapter,
            build_repair_messages(
                question, chunks, response, max_evidence_chars=budget
            ),
            ANSWER_JSON_SCHEMA,
        )
        parsed = _parse_answer(repaired_response)
    if parsed is None:
        raise LLMResponseError(
            "The model did not return valid answer JSON after one repair attempt. "
            "Try again or use a different local model."
        )

    answer, requested_ids, answerable = parsed
    if not requested_ids:
        # Inline [C1] markers are a valid citation channel too: a model
        # that cited inline but left the list empty still cited.
        requested_ids = [
            f"C{int(match)}" for match in _INLINE_CITATION_RE.findall(answer)
        ]
    allowed_ids = {f"C{index}" for index in range(1, len(chunks) + 1)}
    valid_ids = tuple(dict.fromkeys(item for item in requested_ids if item in allowed_ids))
    invalid_ids = tuple(dict.fromkeys(item for item in requested_ids if item not in allowed_ids))
    support_score, unsupported = _assess_support(
        answer, valid_ids, chunks, answerable=answerable
    )
    if unsupported and not valid_ids and answerable is not False:
        # The model may simply have forgotten/typo'd citations.  If one
        # chunk lexically supports the answer strongly, cite it rather than
        # discarding a grounded answer (a common spurious refusal).
        rescued = _rescue_citation(answer, chunks)
        if rescued is not None:
            valid_ids = (rescued,)
            support_score, unsupported = _assess_support(
                answer, valid_ids, chunks, answerable=answerable
            )
    if verify_with_llm and not unsupported and valid_ids:
        # Opt-in second opinion through the same fallback chain.  Only an
        # explicit "unsupported" verdict downgrades the answer; any error,
        # timeout, or unparseable reply keeps the deterministic result.
        if _llm_verdict_unsupported(
            active_adapter, question, answer, chunks, valid_ids, budget=budget
        ):
            unsupported = True
    _warn_on_language_mismatch(question, answer)
    return AnswerResult(
        answer=answer,
        cited_chunk_ids=tuple(dict.fromkeys(requested_ids)),
        valid_chunk_ids=valid_ids,
        invalid_chunk_ids=invalid_ids,
        unsupported=unsupported,
        repaired_json=repaired,
        support_score=support_score,
        provider=getattr(active_adapter, "last_provider", None),
    )


def _llm_verdict_unsupported(
    adapter: LLMAdapter,
    question: str,
    answer: str,
    chunks: Sequence[RetrievedChunk],
    valid_ids: Sequence[str],
    *,
    budget: int,
) -> bool:
    """True only on an explicit LLM "unsupported" verdict.

    Fail-open by design: this is an opt-in extra check on top of the
    deterministic assessment, so a provider error/timeout or a reply that
    does not clearly say "unsupported" must never discard an answer the
    deterministic checks already accepted.
    """
    try:
        raw = _call_generate(
            adapter,
            build_verify_messages(
                question,
                answer,
                chunks,
                valid_ids,
                max_evidence_chars=max(1024, budget - len(answer)),
            ),
            VERIFY_JSON_SCHEMA,
        )
    except Exception:
        logger.warning(
            "LLM support verification failed; keeping deterministic result.",
            exc_info=True,
        )
        return False
    verdict = _extract_json_object(raw) if isinstance(raw, str) else None
    if verdict is None:
        logger.warning(
            "LLM support verification returned unparseable output; "
            "keeping deterministic result."
        )
        return False
    label = verdict.get("verdict")
    if isinstance(label, str) and label.strip().casefold() == "unsupported":
        return True
    return verdict.get("supported") is False


def _extract_json_object(raw_response: str) -> dict[str, Any] | None:
    if not isinstance(raw_response, str):
        return None
    text = raw_response.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        value = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            value = json.loads(text[start : end + 1])
        except (json.JSONDecodeError, TypeError):
            return None
    return value if isinstance(value, dict) else None


def _normalize_chunk_id(value: Any) -> str | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return f"C{value}"
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"[\[\(\s]*c\s*(\d+)[\]\)\.\s]*", value.strip(), re.IGNORECASE)
    if match:
        return f"C{int(match.group(1))}"
    return value.strip().upper() or None


def _parse_answer(
    raw_response: str,
) -> tuple[str, list[str], bool | None] | None:
    value = _extract_json_object(raw_response)
    if value is None:
        return None
    answer = value.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return None
    cited_ids = value.get("cited_chunk_ids", [])
    if isinstance(cited_ids, (str, int)):
        cited_ids = [cited_ids]
    if not isinstance(cited_ids, list):
        return None
    normalized = [
        chunk_id
        for chunk_id in (_normalize_chunk_id(item) for item in cited_ids)
        if chunk_id
    ]
    # Extra keys are tolerated.  "answerable" is the model's explicit
    # refusal signal; absent (older prompts/models) it stays None and the
    # position/length-gated marker heuristic decides instead.
    answerable = value.get("answerable")
    if not isinstance(answerable, bool):
        answerable = None
    return answer.strip(), normalized, answerable


_ANSWER_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on",
    "for", "and", "or", "with", "that", "this", "it", "its", "as", "at",
    "by", "from", "be", "been", "has", "have", "had", "will", "would",
    "can", "could", "should", "than", "then", "so", "such", "into", "over",
    "في", "من", "الى", "على", "عن", "ان", "هو", "هي", "ما", "لا", "لم",
    "لن", "مع", "او", "ثم", "بين", "عند", "بعد", "قبل", "كل", "اي",
}
_REFUSAL_MARKERS = (
    "not enough", "no support", "does not contain", "do not contain",
    "not mentioned", "no information", "insufficient",
    "لا توجد", "غير موجود", "لا يحتوي", "لا تحتوي", "غير مذكور",
    "لا توجد معلومات", "غير كاف",
)


def _looks_like_refusal(answer: str) -> bool:
    """True only for a short answer whose refusal marker comes early.

    The prompt explicitly asks the model to state what the sources do
    *not* cover, so a grounded answer may legitimately contain "does not
    contain" / "لا توجد" mid-text.  Matching those phrases anywhere used
    to delete correct answers and replace them with "not enough
    evidence".  A real refusal is short and leads with the marker; the
    explicit ``answerable`` flag, when present, overrides this heuristic.
    """
    lowered = answer.casefold()
    positions = [
        lowered.find(marker)
        for marker in _REFUSAL_MARKERS
        if marker in lowered
    ]
    if not positions:
        return False
    earliest = min(positions)
    return earliest <= 80 and len(answer) <= 300


def _content_terms(text: str) -> set[str]:
    return {
        token
        for token in tokenize_for_bm25(text)
        if token not in _ANSWER_STOPWORDS and len(token) >= 3
    }


def _arabic_ratio(text: str) -> float:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return 0.0
    arabic = sum(1 for char in letters if "\u0600" <= char <= "\u06ff")
    return arabic / len(letters)


# ---------------------------------------------------------------------------
# Deterministic numeric-claim verification.
#
# Numbers are the easiest facts for a model to invent and the easiest to
# check exactly, in either language: a significant number in the answer
# (value, percentage, date component, or number+unit pair) must appear in
# the cited evidence after normalization.  Normalization covers
# Arabic-Indic digits (٠١٢٣ and ۰۱۲۳), Arabic decimal/thousands/percent
# separators (٫ ٬ ٪), thousands separators (1,000 / 1 000), decimal commas
# (3,5), scientific notation, simple fractions, percent<->fraction
# equivalence (42% = 0.42), and rounding to the answer's stated precision
# (3.5 for evidence 3.48).  Near misses do NOT match: 42 != 420, 3.5 != 35.
#
# False-positive guards (a flag discards the answer, so this must not
# create refusal storms):
# * inline citation markers ([C1], [1]) and line-start list numbering
#   ("1. ...", "2) ...") are stripped before extraction;
# * label numbers (Figure 2, Table 3, section 4, شكل ٢, صفحة ٥, ...) and
#   parenthetical citation years ((Smith, 2020)) are ignored;
# * bare integers 0-10 with no unit/percent/decimal are ignored: they are
#   usually derived counts ("3 types"), enumeration, or sequencing, and
#   small counts are often spelled out in the evidence.  (Trade-off: a
#   wrong bare small count slips through; a wrong count with a unit, a
#   decimal, a percentage, or >10 is still caught.)
# * integers equal to the number of cited chunks or of list items in the
#   answer itself are treated as trivially derived counts, and the result
#   of explicit arithmetic over evidence numbers ("42 + 128 = 170") is a
#   derivation, not an invented fact (a wrong result is still flagged);
# * simple fractions with small parts (1/2, 3/4) are ignored -- evidence
#   often spells them out ("half", "النصف");
# * "about/approximately/حوالي N" allows a 5% tolerance;
# * a unit mismatch is flagged only when every evidence occurrence of the
#   value carries a different known unit; a bare evidence number (unit in
#   surrounding prose) or an answer without a unit never mismatches.
# Spelled-out numbers (five, خمسة) are not checked -- too ambiguous
# ("one" as pronoun) for a deterministic guard.
# ---------------------------------------------------------------------------

_NUMERIC_TRANSLATION = (
    {0x0660 + i: str(i) for i in range(10)}  # Arabic-Indic ٠-٩
    | {0x06F0 + i: str(i) for i in range(10)}  # Eastern Arabic-Indic ۰-۹
    | {
        0x066B: ".",  # Arabic decimal separator ٫
        0x066C: ",",  # Arabic thousands separator ٬
        0x066A: "%",  # Arabic percent sign ٪
        0x2212: "-",  # minus sign
        0x00A0: " ",  # no-break space
        0x202F: " ",  # narrow no-break space
    }
)

_NUMBER_RE = re.compile(
    r"""
    (?<![\w.,])                # not mid-token / decimal continuation
    (?P<sign>-)?
    (?P<body>
        \d{1,3}(?:,\d{3})+(?:\.\d+)?          # 1,000 / 1,000.5
      | \d{1,3}(?: \d{3})+(?:\.\d+)?          # 1 000
      | \d+/\d+(?![\d/])                      # fraction, not a date
      | \d+,\d{1,2}(?!\d)                     # decimal comma 3,5
      | \d+(?:\.\d+)?(?:[eE][+-]?\d+)?        # plain / decimal / scientific
    )
    """,
    re.VERBOSE,
)

_UNIT_ALIASES: dict[str, str] = {}


def _register_units(canonical: str, aliases: str) -> None:
    for alias in aliases.split():
        _UNIT_ALIASES[alias] = canonical


_register_units("km", "km kilometer kilometers kilometre kilometres كيلومتر كيلومترات كم")
_register_units("m", "m meter meters metre metres متر أمتار امتار")
_register_units("cm", "cm centimeter centimeters centimetre centimetres سنتيمتر سم")
_register_units("mm", "mm millimeter millimeters millimetre millimetres مليمتر مم")
_register_units("kg", "kg kilogram kilograms كيلوجرام كيلوغرام كجم")
_register_units("g", "g gram grams غرام جرام غرامات جرامات")
_register_units("mg", "mg milligram milligrams مليجرام مليغرام")
_register_units("l", "l liter liters litre litres لتر لترات")
_register_units("ml", "ml milliliter milliliters millilitre millilitres مليلتر مل")
_register_units("s", "s sec secs second seconds ثانية ثوان ثواني")
_register_units("min", "min mins minute minutes دقيقة دقائق")
_register_units("h", "h hr hrs hour hours ساعة ساعات")
_register_units("day", "day days يوم أيام ايام")
_register_units("week", "week weeks أسبوع اسبوع أسابيع اسابيع")
_register_units("month", "month months شهر أشهر اشهر شهور")
_register_units("year", "year years سنة سنوات عام أعوام اعوام")
_register_units("kb", "kb kilobyte kilobytes كيلوبايت")
_register_units("mb", "mb megabyte megabytes ميجابايت")
_register_units("gb", "gb gigabyte gigabytes جيجابايت")
_register_units("tb", "tb terabyte terabytes تيرابايت")
_register_units("hz", "hz hertz هرتز")
_register_units("khz", "khz kilohertz كيلوهرتز")
_register_units("mhz", "mhz megahertz ميجاهرتز")
_register_units("ghz", "ghz gigahertz جيجاهرتز")
_register_units("w", "w watt watts واط")
_register_units("kw", "kw kilowatt kilowatts كيلوواط")
_register_units("v", "v volt volts فولت")
_register_units("degc", "celsius مئوية")
_register_units("degf", "fahrenheit فهرنهايت")
_register_units("usd", "usd dollar dollars دولار دولارات")
_register_units("egp", "egp جنيه جنيها جنيهات")
_register_units("eur", "eur euro euros يورو")

_LABEL_WORDS = {
    "figure", "fig", "table", "section", "chapter", "page", "equation",
    "eq", "appendix", "step", "part", "unit", "question", "exercise",
    "شكل", "جدول", "فصل", "صفحة", "معادلة", "قسم", "خطوة", "وحدة",
    "باب", "جزء", "تمرين", "سؤال",
}
_APPROX_MARKERS = (
    "about", "approximately", "around", "nearly", "roughly", "approx",
    "حوالي", "تقريبا", "تقريبًا", "نحو", "قرابة",
)
_PERCENT_WORDS = {"percent", "بالمئة", "بالمائة"}

# Month names count as date components on the evidence side, so an answer
# date "2024-03-15" matches evidence "15 March 2024" (and vice versa for
# the numeric components).  Answer-side month *names* are not flagged --
# only numeric date components are checked, keeping this FP-safe.
_MONTH_NUMBERS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    # ("may" omitted: the modal verb would make month 5 always present.)
    "april": 4, "apr": 4, "june": 6, "jun": 6, "july": 7,
    "jul": 7, "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12,
    "dec": 12,
    "يناير": 1, "فبراير": 2, "مارس": 3, "أبريل": 4, "ابريل": 4, "مايو": 5,
    "يونيو": 6, "يوليو": 7, "أغسطس": 8, "اغسطس": 8, "سبتمبر": 9,
    "أكتوبر": 10, "اكتوبر": 10, "نوفمبر": 11, "ديسمبر": 12,
    "شباط": 2, "آذار": 3, "نيسان": 4, "أيار": 5, "حزيران": 6, "تموز": 7,
    "آب": 8, "أيلول": 9,
}


@dataclass(frozen=True)
class _NumericClaim:
    value: Decimal
    percent: bool
    unit: str | None
    decimals: int
    significant: bool
    approx: bool
    # "5 degrees below zero" / "٥ تحت الصفر": sign carried by words.
    negated_context: bool = False

    @property
    def effective_value(self) -> Decimal:
        if self.negated_context and self.value > 0:
            return -self.value
        return self.value


_SUPERSCRIPT_TRANSLATION = {
    ord(char): f"^{digit}"
    for char, digit in zip("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
} | {0x207B: "^-"}


def _normalize_numeric_text(text: str) -> str:
    # Superscripts first: NFKC would flatten 10³ to 103.
    normalized = unicodedata.normalize(
        "NFKC", text.translate(_SUPERSCRIPT_TRANSLATION)
    ).translate(_NUMERIC_TRANSLATION)
    # Arabic conjunctions/prepositions attach to digits (و١٢٨, العام٢٠٢٤);
    # separate them so the number is not hidden behind a word character.
    # Latin letter+digit (identifiers like x42) stays glued and unmatched.
    normalized = re.sub(r"(?<=[\u0600-\u06ff])(?=\d)", " ", normalized)
    # Scientific notation written out: 1.2×10^3 / 1.2 x 10^3 -> 1.2e3,
    # and a bare power of ten: 10^3 -> 1e3.
    normalized = re.sub(
        r"(\d+(?:\.\d+)?)\s*[×x]\s*10\^(-?\d+)", r"\1e\2", normalized
    )
    return re.sub(r"(?<![\d.])10\^(-?\d+)", r"1e\1", normalized)


def _following_word(text: str, end: int) -> tuple[str, int]:
    """First letter-word after ``end`` (unit/percent detection)."""
    match = re.match(r"\s*(°[CcFf]|[^\W\d_]+)", text[end:])
    if not match:
        return "", end
    return match.group(1), end + match.end(1)


def _numeric_claims(text: str, *, answer: bool = False) -> list[_NumericClaim]:
    """Extract numeric claims; ``answer=True`` applies the FP guards."""
    normalized = _normalize_numeric_text(text)
    if answer:
        # Citation markers and list numbering are not factual claims.
        normalized = re.sub(r"\[\s*[Cc]?\d+\s*\]", " ", normalized)
        normalized = re.sub(r"(?m)^\s*\d{1,3}\s*[.)]\s+", " ", normalized)
        normalized = re.sub(r"(?m)^\s*\d{1,3}\s*[-–]\s+", " ", normalized)
    claims: list[_NumericClaim] = []
    for match in _NUMBER_RE.finditer(normalized):
        body = match.group("body")
        start, end = match.start(), match.end()
        # A '-' glued to a preceding alphanumeric is a range/hyphen, not a
        # sign (the lookbehind already blocks most such matches).
        negative = bool(match.group("sign")) and not (
            start > 0 and normalized[start - 1].isalnum()
        )
        try:
            if "/" in body:
                numerator, denominator = body.split("/", 1)
                if int(denominator) == 0:
                    continue
                value = Decimal(numerator) / Decimal(denominator)
                decimals = 0
            elif re.fullmatch(r"\d{1,3}(?:[ ,]\d{3})+(?:\.\d+)?", body):
                cleaned = body.replace(",", "").replace(" ", "")
                value = Decimal(cleaned)
                decimals = len(cleaned.partition(".")[2])
            elif re.fullmatch(r"\d+,\d{1,2}", body):
                value = Decimal(body.replace(",", "."))
                decimals = len(body.partition(",")[2])
            else:
                value = Decimal(body)
                mantissa = re.split(r"[eE]", body, maxsplit=1)[0]
                decimals = len(mantissa.partition(".")[2])
        except InvalidOperation:
            continue
        if negative:
            value = -value

        before = normalized[max(0, start - 30) : start]
        after = normalized[end : end + 30]
        percent = after.lstrip().startswith("%") or before.rstrip().endswith("%")
        unit: str | None = None
        word, word_end = _following_word(normalized, end)
        lowered = word.casefold()
        if lowered in _PERCENT_WORDS or (
            lowered == "في" and _following_word(normalized, word_end)[0] == "المئة"
        ) or (
            lowered == "per"
            and _following_word(normalized, word_end)[0].casefold() == "cent"
        ):
            percent = True
        elif lowered in {"°c", "°f"}:
            unit = "degc" if lowered == "°c" else "degf"
        elif lowered in _UNIT_ALIASES:
            unit = _UNIT_ALIASES[lowered]
        elif lowered.startswith("ال") and lowered[2:] in _UNIT_ALIASES:
            unit = _UNIT_ALIASES[lowered[2:]]
        if unit is None and before.rstrip().endswith(("$", "€", "£")):
            unit = {"$": "usd", "€": "eur", "£": "gbp"}[before.rstrip()[-1]]

        # Date/time/range adjacency (2024-03-15, 15/01/2024, 3:30) makes
        # even small components significant.
        date_adjacent = bool(
            re.search(r"\d\s*[-/:]\s*$", before)
            or re.match(r"\s*[-/:]\s*\d", after)
        )
        significant = True
        if answer:
            preceding_words = re.findall(r"[^\W\d_]+", before.casefold())
            if preceding_words and preceding_words[-1] in _LABEL_WORDS:
                significant = False
            elif (
                value == value.to_integral_value()
                and 1000 <= value <= 2099
                and "(" in before
                and ")" not in before.rsplit("(", 1)[-1]
                and ")" in after
            ):
                significant = False  # parenthetical citation year
            elif "/" in body and not percent and not unit:
                numerator, denominator = (int(part) for part in body.split("/", 1))
                if numerator <= 10 and denominator <= 10:
                    significant = False  # simple fraction, often spelled out
            elif (
                not percent
                and not unit
                and decimals == 0
                and not date_adjacent
                and value == value.to_integral_value()
                and 0 <= abs(value) <= 10
            ):
                significant = False  # bare small count / enumeration
        claims.append(
            _NumericClaim(
                value=value,
                percent=percent,
                unit=unit,
                decimals=decimals,
                significant=significant,
                approx=any(marker in before.casefold() for marker in _APPROX_MARKERS),
                negated_context=any(
                    marker in (before + after).casefold()
                    for marker in (
                        "below zero",
                        "negative",
                        "تحت الصفر",
                        "سالب",
                    )
                ),
            )
        )
    if not answer:
        for word in re.findall(r"[^\W\d_]+", normalized.casefold()):
            month = _MONTH_NUMBERS.get(word)
            if month is not None:
                claims.append(
                    _NumericClaim(
                        value=Decimal(month),
                        percent=False,
                        unit=None,
                        decimals=0,
                        significant=False,
                        approx=False,
                    )
                )
    return claims


def _claim_matches(claim: _NumericClaim, evidence: _NumericClaim) -> bool:
    """Value equivalence: exact, percent<->fraction, rounding, approx."""
    claim_value = claim.effective_value
    evidence_value = evidence.effective_value
    # (answer value, evidence value, decimals to round evidence to)
    candidates: list[tuple[Decimal, Decimal, int]] = [
        (claim_value, evidence_value, claim.decimals)
    ]
    if claim.percent and not evidence.percent:
        candidates.append((claim_value, evidence_value * 100, claim.decimals))
    if evidence.percent and not claim.percent:
        candidates.append(
            (claim_value * 100, evidence_value, max(0, claim.decimals - 2))
        )
    for answer_value, evidence_value, decimals in candidates:
        if answer_value == evidence_value:
            return True
        if claim.decimals > 0:
            try:
                quantum = Decimal(1).scaleb(-decimals)
                if evidence_value.quantize(quantum, rounding=ROUND_HALF_UP) == answer_value:
                    return True
            except InvalidOperation:
                pass
        if claim.approx and evidence_value != 0:
            relative = abs(answer_value - evidence_value) / abs(evidence_value)
            if relative <= Decimal("0.05"):
                return True
    return False


_EXPRESSION_RE = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*([+\-*/×x^])\s*(-?\d+(?:\.\d+)?)"
    r"\s*=\s*(-?\d+(?:\.\d+)?)"
)


def _expression_derived_values(
    answer: str, evidence_claims: list[_NumericClaim]
) -> set[Decimal]:
    """Results of explicit arithmetic in the answer over evidence numbers.

    Only the precise pattern ``A op B = C`` counts, with A and B both
    present in the cited evidence and C the correct result -- so
    "42 + 128 = 170" is a derivation, while an invented 170 stated on its
    own (or a wrong result, "= 171") is still flagged.
    """
    evidence_values = {claim.effective_value for claim in evidence_claims}
    derived: set[Decimal] = set()
    for match in _EXPRESSION_RE.finditer(_normalize_numeric_text(answer)):
        left, operator, right, result = match.groups()
        try:
            a, b, c = Decimal(left), Decimal(right), Decimal(result)
            if a not in evidence_values or b not in evidence_values:
                continue
            if operator == "+":
                computed = a + b
            elif operator == "-":
                computed = a - b
            elif operator in {"*", "×", "x"}:
                computed = a * b
            elif operator == "/":
                if b == 0:
                    continue
                computed = a / b
            else:  # ^
                if b != b.to_integral_value() or not -10 <= b <= 30:
                    continue
                computed = a ** int(b)
        except InvalidOperation:
            continue
        decimals = len(result.partition(".")[2])
        try:
            rounded = computed.quantize(
                Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP
            )
        except InvalidOperation:
            continue
        if c == computed or c == rounded:
            derived.add(c)
    return derived


def _unsupported_numbers(
    answer: str, cited_text: str, *, derived_counts: set[int] | None = None
) -> list[Decimal]:
    """Significant answer numbers absent from (or unit-mismatched in) evidence."""
    evidence_claims = _numeric_claims(cited_text)
    derived = derived_counts or set()
    expression_results = _expression_derived_values(answer, evidence_claims)
    unsupported: list[Decimal] = []
    for claim in _numeric_claims(answer, answer=True):
        if not claim.significant:
            continue
        if (
            not claim.percent
            and not claim.unit
            and claim.decimals == 0
            and claim.value == claim.value.to_integral_value()
            and abs(claim.value) > 10
            and int(claim.value) in derived
        ):
            continue  # trivially derived count (cited chunks / list items)
        if claim.effective_value in expression_results:
            continue  # result of explicit arithmetic over evidence numbers
        matched = [
            evidence
            for evidence in evidence_claims
            if _claim_matches(claim, evidence)
        ]
        if not matched:
            unsupported.append(claim.value)
        elif claim.unit and all(
            evidence.unit is not None and evidence.unit != claim.unit
            for evidence in matched
        ):
            unsupported.append(claim.value)  # right value, wrong unit
    return unsupported


def _numbers_in(text: str) -> set[str]:
    return {
        format(claim.value.normalize(), "f")
        for claim in _numeric_claims(text)
    }


def _assess_support(
    answer: str,
    valid_ids: Sequence[str],
    chunks: Sequence[RetrievedChunk],
    *,
    answerable: bool | None = None,
) -> tuple[float | None, bool]:
    """Lightweight support check beyond "the cited ID exists".

    Deliberately conservative so it does not create new refusals: an answer
    is unsupported only when the model explicitly flags it unanswerable,
    it cites nothing, it reads as a short early-marker refusal (and the
    model did not flag it answerable), it shares *no* content terms with
    its cited chunks (same-script answers only — cross-language answers
    cannot be judged lexically), or it states a significant number (value,
    percentage, date component, number+unit) that does not appear in the
    cited evidence after normalization.  The numeric check applies across
    languages (digits are script-independent once Arabic-Indic digits are
    normalized); see the false-positive guards above ``_numeric_claims``.
    """
    if answerable is False:
        return 0.0, True
    if not valid_ids:
        return None, True
    if answerable is not True and _looks_like_refusal(answer):
        return 0.0, True
    cited_text = "\n".join(
        chunks[int(chunk_id[1:]) - 1].text
        for chunk_id in valid_ids
        if chunk_id[1:].isdigit() and 1 <= int(chunk_id[1:]) <= len(chunks)
    )
    answer_terms = _content_terms(answer)
    cited_terms = _content_terms(cited_text)
    support_score: float | None = None
    if answer_terms and cited_terms:
        support_score = len(answer_terms & cited_terms) / len(answer_terms)
    same_script = (_arabic_ratio(answer) > 0.3) == (_arabic_ratio(cited_text) > 0.3)
    if (
        same_script
        and support_score == 0.0
        and len(answer_terms) >= 4
    ):
        return support_score, True
    list_items = len(
        re.findall(r"(?m)^\s*(?:[-*•]|\d{1,3}\s*[.)])\s+", answer)
    )
    unsupported_numbers = _unsupported_numbers(
        answer,
        cited_text,
        derived_counts={len(valid_ids), list_items},
    )
    if unsupported_numbers:
        # Count only -- never log answer/evidence content.
        logger.warning(
            "Answer flagged unsupported: %d numeric claim(s) absent from "
            "cited evidence.",
            len(unsupported_numbers),
        )
        return support_score, True
    return support_score, False


def _rescue_citation(
    answer: str, chunks: Sequence[RetrievedChunk]
) -> str | None:
    """Cite the best-overlapping chunk when the model cited nothing valid."""
    answer_terms = _content_terms(answer)
    if len(answer_terms) < 3:
        return None
    if _looks_like_refusal(answer):
        return None
    best_id: str | None = None
    best_overlap = 0
    for index, chunk in enumerate(chunks, start=1):
        overlap = len(answer_terms & _content_terms(chunk.text))
        if overlap > best_overlap:
            best_overlap = overlap
            best_id = f"C{index}"
    if best_id and best_overlap >= 3 and best_overlap / len(answer_terms) >= 0.35:
        logger.warning(
            "Model cited no valid chunk; rescued citation %s by term overlap.",
            best_id,
        )
        return best_id
    return None


def _warn_on_language_mismatch(question: str, answer: str) -> None:
    """Log (never discard) answers in a different script than the question."""
    if len(answer) >= 40 and (
        (_arabic_ratio(question) > 0.3) != (_arabic_ratio(answer) > 0.3)
    ):
        logger.warning("Answer language may not match the question language.")


def generate_suggested_questions(
    chunks: Sequence[RetrievedChunk], *, adapter: LLMAdapter, language: str
) -> list[str]:
    """Generate five evidence-grounded starter questions with a silent fallback."""
    fallback = (
        ["Summarize this file", "What are the key concepts?", "Explain an important definition", "Create an exam-style question", "Compare two related concepts"]
        if language == "english"
        else ["لخص محتوى الملف", "ما أهم المفاهيم؟", "اشرح تعريفًا مهمًا", "اكتب سؤالًا بأسلوب الامتحان", "قارن بين مفهومين مرتبطين"]
    )
    if not chunks:
        return fallback
    try:
        raw = _call_generate(
            adapter,
            build_suggestion_messages(
                chunks, language, max_evidence_chars=_evidence_char_budget(adapter)
            ),
            QUESTIONS_JSON_SCHEMA,
        )
        questions = _parse_question_list(raw, limit=5)
        return questions if len(questions) >= 3 else fallback
    except Exception:
        logger.exception("Suggested-question generation failed; using localized fallback")
        return fallback


def generate_followup_questions(
    question: str,
    answer: str,
    chunks: Sequence[RetrievedChunk],
    *,
    adapter: LLMAdapter,
    language: str,
) -> list[str]:
    """Generate evidence-grounded follow-ups, silently falling back if unavailable."""
    fallback = (
        ["Can you explain one key detail further?", "What is another important point in the material?", "Can you make an exam-style question about this?"]
        if language == "english"
        else ["ممكن توضح نقطة مهمة أكتر؟", "ما نقطة مهمة أخرى في المادة؟", "اكتب سؤالًا امتحانيًا عن الموضوع"]
    )
    if not chunks:
        return fallback
    try:
        raw = _call_generate(
            adapter,
            build_suggestion_messages(
                chunks,
                language,
                followup=(question, answer),
                max_evidence_chars=_evidence_char_budget(adapter),
            ),
            QUESTIONS_JSON_SCHEMA,
        )
        questions = _parse_question_list(raw, limit=3)
        return questions if len(questions) >= 2 else fallback
    except Exception:
        logger.exception("Follow-up generation failed; using localized fallback")
        return fallback


def _parse_question_list(raw: str, *, limit: int) -> list[str]:
    value = _extract_json_object(raw)
    if value is None:
        return []
    raw_questions = value.get("questions")
    if not isinstance(raw_questions, list):
        return []
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_questions:
        if not isinstance(item, str):
            continue
        question = " ".join(item.split()).strip()
        key = question.casefold()
        if not question or len(question) > 160 or key in seen:
            continue
        seen.add(key)
        cleaned.append(question)
        if len(cleaned) >= limit:
            break
    return cleaned
