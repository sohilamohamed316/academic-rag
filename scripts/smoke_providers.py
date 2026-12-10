#!/usr/bin/env python3
"""Opt-in live smoke check for the Groq / Gemini fallback providers.

Sends one tiny fixed prompt to each provider that has an API key in the
environment and prints only provider, model, latency, and HTTP status.
The prompt is a fixed string defined below; neither it, nor the response
content, nor any API key is ever printed or logged.

Usage:
    GROQ_API_KEY=... GEMINI_API_KEY=... python scripts/smoke_providers.py

Model overrides: GROQ_MODEL / GEMINI_MODEL (same names and defaults as
config.py).  This script reads the process environment only; it does not
load .env, so running it is always an explicit opt-in.

Exit codes: 0 = every configured provider answered with HTTP 200,
1 = a configured provider failed, 2 = no provider keys configured.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

# Fixed prompt: the only content ever sent.  Never replace this with user
# or document content -- the point is a connectivity/auth check.
FIXED_PROMPT = "Reply with the single word: ok"

# Keep in sync with config.HTTP_USER_AGENT.  Duplicated (not imported) to
# stay stdlib-only.  Required: Cloudflare in front of api.groq.com blocks
# urllib's default User-Agent with error 1010 (HTTP 403).
HTTP_USER_AGENT = "academic-rag/1.0"

# OpenAI-compatible chat endpoints; keep in sync with llm.py
# (GROQ_CHAT_URL / GEMINI_CHAT_URL).  Duplicated instead of imported so
# this script stays stdlib-only and does not pull in the app stack.
PROVIDERS = (
    # (name, key env var, model env var, default model, endpoint)
    (
        "groq",
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "openai/gpt-oss-120b",
        "https://api.groq.com/openai/v1/chat/completions",
    ),
    (
        "gemini",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "gemini-3.6-flash",
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
    ),
)


@dataclass(frozen=True)
class SmokeResult:
    provider: str
    model: str
    ok: bool
    status: int | None  # HTTP status, or None on a transport error
    latency_ms: float
    error: str | None = None  # exception type name only, never a body/key


def check_provider(
    provider: str,
    api_key: str,
    model: str,
    endpoint: str,
    *,
    timeout: float = 30.0,
    opener: Callable[..., object] = urllib.request.urlopen,
) -> SmokeResult:
    """Send the fixed prompt once; report status/latency, discard content."""
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": FIXED_PROMPT}],
            "max_tokens": 64,
            # No sampling parameters: current Gemini models deprecate /
            # reject temperature/top_p/top_k, and a connectivity check
            # does not need them.
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": HTTP_USER_AGENT,
        },
        method="POST",
    )
    started = time.monotonic()
    try:
        with opener(request, timeout=timeout) as response:  # type: ignore[operator]
            status = int(getattr(response, "status", 200))
            response.read()  # drain and discard; content is never shown
    except urllib.error.HTTPError as exc:
        # Do not read/print the error body: status alone is the signal.
        return SmokeResult(
            provider,
            model,
            ok=False,
            status=int(exc.code),
            latency_ms=(time.monotonic() - started) * 1000,
            error="HTTPError",
        )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return SmokeResult(
            provider,
            model,
            ok=False,
            status=None,
            latency_ms=(time.monotonic() - started) * 1000,
            error=type(exc).__name__,
        )
    return SmokeResult(
        provider,
        model,
        ok=status == 200,
        status=status,
        latency_ms=(time.monotonic() - started) * 1000,
    )


def run(
    env: Mapping[str, str] | None = None,
    *,
    timeout: float = 30.0,
    opener: Callable[..., object] = urllib.request.urlopen,
    out: Callable[[str], None] = print,
) -> int:
    environ = os.environ if env is None else env
    configured = []
    for name, key_var, model_var, default_model, endpoint in PROVIDERS:
        api_key = (environ.get(key_var) or "").strip()
        if api_key:
            model = (environ.get(model_var) or "").strip() or default_model
            configured.append((name, api_key, model, endpoint))
    if not configured:
        out(
            "No provider keys configured: set GROQ_API_KEY and/or "
            "GEMINI_API_KEY in the environment to run the live smoke check."
        )
        return 2
    all_ok = True
    for name, api_key, model, endpoint in configured:
        result = check_provider(
            name, api_key, model, endpoint, timeout=timeout, opener=opener
        )
        status = result.status if result.status is not None else "no-response"
        line = (
            f"{result.provider}: model={result.model} status={status} "
            f"latency={result.latency_ms:.0f}ms "
            f"{'ok' if result.ok else 'FAILED'}"
        )
        if result.error:
            line += f" error={result.error}"
        out(line)
        all_ok = all_ok and result.ok
    return 0 if all_ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Live smoke check for Groq/Gemini fallback providers. "
            "Reads GROQ_API_KEY / GEMINI_API_KEY (and GROQ_MODEL / "
            "GEMINI_MODEL overrides) from the environment, sends one "
            "tiny fixed prompt per configured provider, and prints "
            "only provider/model/status/latency."
        )
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-provider request timeout in seconds (default 30).",
    )
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    return run(timeout=args.timeout)


if __name__ == "__main__":
    sys.exit(main())
