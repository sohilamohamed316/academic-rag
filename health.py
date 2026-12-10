"""Small, non-blocking health checks for the answer services.

``check_assistant_health`` keeps its original contract (Ollama only, returns
``ready`` / ``model_missing`` / ``offline``, never raises) so existing callers
keep working.  ``check_provider_health`` additionally reports the cloud
fallback providers.  API keys are only ever sent as auth headers; they are
never returned, logged, or included in status strings.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any

try:
    from config import HTTP_USER_AGENT
except Exception:  # noqa: BLE001 - health checks must never raise
    # Standalone use without the app config stack; keep in sync with
    # config.HTTP_USER_AGENT.  An explicit UA is required because
    # Cloudflare in front of api.groq.com blocks urllib's default
    # User-Agent (error 1010 -> HTTP 403).
    HTTP_USER_AGENT = "academic-rag/1.0"

GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
GEMINI_MODELS_URL = (
    "https://generativelanguage.googleapis.com/v1beta/openai/models"
)


def _normalize_model_tag(name: str) -> str:
    """``qwen2.5`` and ``qwen2.5:latest`` are the same Ollama tag."""
    cleaned = name.strip()
    return cleaned if ":" in cleaned else f"{cleaned}:latest"


def check_assistant_health(
    base_url: str,
    model_name: str,
    *,
    timeout: float = 1.5,
    api_key: str | None = None,
) -> str:
    """Return ``ready``, ``model_missing`` or ``offline`` without raising.

    The configured model must match an installed tag exactly (with only
    ``:latest`` equivalence): ``qwen2.5:72b`` being installed does *not*
    make a configured ``qwen2.5:7b-instruct`` ready.  Malformed payloads (including
    non-dict JSON) report ``offline`` instead of raising.
    """
    headers = {"User-Agent": HTTP_USER_AGENT}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/tags", headers=headers, method="GET"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read().decode("utf-8")
        data = json.loads(payload)
        if not isinstance(data, dict):
            return "offline"
        models = data.get("models", [])
        if not isinstance(models, list):
            return "offline"
        available = {
            _normalize_model_tag(str(item.get("name") or item.get("model") or ""))
            for item in models
            if isinstance(item, dict) and (item.get("name") or item.get("model"))
        }
        if _normalize_model_tag(model_name) in available:
            return "ready"
        return "model_missing"
    except Exception:  # noqa: BLE001 - must never raise
        # Deliberately broad: this runs on every UI rerun and must not raise.
        return "offline"


def _check_openai_compatible_provider(
    models_url: str, api_key: str | None, model_name: str, *, timeout: float
) -> str:
    """Status for one OpenAI-compatible cloud provider; never raises."""
    if not api_key:
        return "not_configured"
    request = urllib.request.Request(
        models_url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "User-Agent": HTTP_USER_AGENT,
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read().decode("utf-8")
        data = json.loads(payload)
        if not isinstance(data, dict):
            return "offline"
        models = data.get("data", [])
        if not isinstance(models, list):
            return "offline"
        available = {
            str(item.get("id", "")).removeprefix("models/")
            for item in models
            if isinstance(item, dict)
        }
        # An empty/unparseable model list still proves reachability + auth.
        if not available or model_name in available:
            return "ready"
        return "model_missing"
    except urllib.error.HTTPError as exc:
        if exc.code in {401, 403}:
            return "unauthorized"
        return "offline"
    except Exception:  # noqa: BLE001 - must never raise
        return "offline"


# Short TTL cache: the UI reruns often, and three sequential network
# probes (up to 1.5 s each) per rerun made the sidebar visibly lag.
# Checks now run in parallel and results are reused for a few seconds.
# Cache keys contain only a hash of each key, never key material.
_HEALTH_CACHE: dict[tuple[Any, ...], tuple[float, dict[str, str]]] = {}
_HEALTH_CACHE_LOCK = threading.Lock()
_HEALTH_CACHE_TTL_SECONDS = 30.0


def clear_health_cache() -> None:
    """Drop cached provider-health results (tests, settings changes)."""
    with _HEALTH_CACHE_LOCK:
        _HEALTH_CACHE.clear()


def _key_fingerprint(api_key: Any) -> str:
    if not api_key:
        return ""
    return hashlib.sha256(str(api_key).encode("utf-8")).hexdigest()[:12]


def check_provider_health(
    settings: Any | None = None,
    *,
    timeout: float = 1.5,
    probe_cloud: bool = True,
) -> dict[str, str]:
    """Report each fallback provider: ``ollama`` / ``groq`` / ``gemini``.

    Values are ``ready``, ``model_missing``, ``offline``, ``unauthorized``
    (cloud key rejected), ``configured`` (key present, ``probe_cloud=False``)
    or ``not_configured`` (no key; provider is skipped by the fallback
    chain).  Probes run in parallel and are cached for a few seconds.
    Never raises and never exposes key material.
    """
    if settings is None:
        try:
            from config import get_settings

            settings = get_settings()
        except Exception:  # noqa: BLE001 - must never raise
            return {"ollama": "offline", "groq": "offline", "gemini": "offline"}

    def _get(name: str, default: Any = None) -> Any:
        return getattr(settings, name, default)

    cache_key = (
        str(_get("ollama_base_url", "")),
        str(_get("ollama_model", "")),
        _key_fingerprint(_get("ollama_api_key")),
        _key_fingerprint(_get("groq_api_key")),
        str(_get("groq_model", "")),
        _key_fingerprint(_get("gemini_api_key")),
        str(_get("gemini_model", "")),
        probe_cloud,
    )
    now = time.monotonic()
    with _HEALTH_CACHE_LOCK:
        cached = _HEALTH_CACHE.get(cache_key)
        if cached is not None and now - cached[0] < _HEALTH_CACHE_TTL_SECONDS:
            return dict(cached[1])

    def _ollama() -> str:
        return check_assistant_health(
            str(_get("ollama_base_url", "http://localhost:11434")),
            str(_get("ollama_model", "")),
            timeout=timeout,
            api_key=_get("ollama_api_key"),
        )

    def _cloud(provider: str) -> str:
        url, key_name, model_name, default_model = {
            "groq": (
                GROQ_MODELS_URL,
                "groq_api_key",
                "groq_model",
                "openai/gpt-oss-120b",
            ),
            "gemini": (
                GEMINI_MODELS_URL,
                "gemini_api_key",
                "gemini_model",
                "gemini-3.6-flash",
            ),
        }[provider]
        api_key = _get(key_name)
        if not api_key:
            return "not_configured"
        if not probe_cloud:
            return "configured"
        return _check_openai_compatible_provider(
            url,
            str(api_key),
            str(_get(model_name, default_model) or default_model),
            timeout=timeout,
        )

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {
            "ollama": executor.submit(_ollama),
            "groq": executor.submit(_cloud, "groq"),
            "gemini": executor.submit(_cloud, "gemini"),
        }
        result = {name: future.result() for name, future in futures.items()}

    with _HEALTH_CACHE_LOCK:
        _HEALTH_CACHE[cache_key] = (now, dict(result))
        # Bound the cache; settings rarely change within a process.
        while len(_HEALTH_CACHE) > 8:
            _HEALTH_CACHE.pop(next(iter(_HEALTH_CACHE)))
    return result
