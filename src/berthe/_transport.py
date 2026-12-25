"""Configuration resolution and HTTP transport with retries."""

from __future__ import annotations

import asyncio
import os
import random
import time
from dataclasses import dataclass
from typing import Any

import httpx

from ._version import __version__
from .errors import (
    APIConnectionError,
    APITimeoutError,
    BertheError,
    error_from_response,
    parse_retry_after,
)

PREVIEW_KEY_PREFIX = "sk-berthe-preview-"
LIVE_KEY_PREFIX = "sk-berthe-live-"
RETRY_STATUSES = frozenset({408, 409, 429, 500, 502, 503, 504})
MAX_BACKOFF = 8.0
MAX_RETRY_AFTER = 60.0


@dataclass(frozen=True)
class Config:
    """Resolved client settings. ``mode`` is either ``"preview"`` or ``"live"``."""

    api_key: str | None
    base_url: str | None
    mode: str
    timeout: float
    max_retries: int

    def headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": f"berthe-python/{__version__}",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers


def mask_key(key: str | None) -> str:
    """Return a key safe to display, e.g. ``sk-berthe-live-…a1b2``."""
    if not key:
        return "None"
    for prefix in (PREVIEW_KEY_PREFIX, LIVE_KEY_PREFIX):
        if key.startswith(prefix):
            return f"{prefix}…{key[-4:]}" if len(key) > len(prefix) + 4 else f"{prefix}…"
    return f"…{key[-4:]}" if len(key) > 8 else "…"


def resolve_config(
    *,
    api_key: str | None,
    base_url: str | None,
    mode: str,
    timeout: float,
    max_retries: int,
) -> Config:
    """Apply environment defaults and decide between preview and live mode.

    ``auto`` (default) is live only when a base URL is configured and a key that is not a
    preview key is available; otherwise the client stays offline in preview mode.
    ``live`` needs a base URL; the key is optional so local servers without auth work.
    """
    if mode not in ("auto", "preview", "live"):
        raise ValueError(f"mode must be 'auto', 'preview' or 'live', got {mode!r}")
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    if max_retries < 0:
        raise ValueError("max_retries must be zero or positive")

    key = api_key if api_key is not None else (os.environ.get("BERTHE_API_KEY") or None)
    url = base_url if base_url is not None else (os.environ.get("BERTHE_API_URL") or None)
    url = url.strip().rstrip("/") if url else None

    if mode == "live":
        if not url:
            raise BertheError(
                "Live mode needs a base URL: pass base_url=... or set BERTHE_API_URL."
            )
        resolved = "live"
    elif mode == "preview":
        resolved = "preview"
    else:
        is_live = bool(url) and bool(key) and not str(key).startswith(PREVIEW_KEY_PREFIX)
        resolved = "live" if is_live else "preview"

    return Config(
        api_key=key, base_url=url, mode=resolved, timeout=timeout, max_retries=max_retries
    )


def _backoff(attempt: int, response: httpx.Response | None) -> float:
    if response is not None:
        retry_after = parse_retry_after(response.headers.get("retry-after"))
        if retry_after is not None:
            return min(retry_after, MAX_RETRY_AFTER)
    base = min(MAX_BACKOFF, 0.5 * (2**attempt))
    return base * (0.5 + random.random() / 2)


def _should_retry(response: httpx.Response) -> bool:
    return response.status_code in RETRY_STATUSES


def _wrap_transport_error(exc: httpx.TransportError) -> APIConnectionError:
    if isinstance(exc, httpx.TimeoutException):
        return APITimeoutError(f"Request timed out: {exc.__class__.__name__}")
    return APIConnectionError(f"Could not reach the Berthe API: {exc.__class__.__name__}")


class SyncTransport:
    """Sends requests with :mod:`httpx`, retrying on 408/409/429/5xx and network errors."""

    def __init__(self, config: Config, http_client: httpx.Client | None = None) -> None:
        self.config = config
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=config.timeout)

    def request(
        self, method: str, path: str, *, json: Any = None, stream: bool = False
    ) -> httpx.Response:
        """Send a request and return a successful response, or raise a typed error."""
        url = f"{self.config.base_url}{path}"
        attempt = 0
        while True:
            request = self._client.build_request(
                method, url, json=json, headers=self.config.headers(), timeout=self.config.timeout
            )
            try:
                response = self._client.send(request, stream=stream)
            except httpx.TransportError as exc:
                if attempt < self.config.max_retries:
                    time.sleep(_backoff(attempt, None))
                    attempt += 1
                    continue
                raise _wrap_transport_error(exc) from exc

            if response.is_success:
                return response
            if stream:
                response.read()
                response.close()
            if _should_retry(response) and attempt < self.config.max_retries:
                time.sleep(_backoff(attempt, response))
                attempt += 1
                continue
            raise error_from_response(response)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()


class AsyncTransport:
    """Asynchronous counterpart of :class:`SyncTransport`."""

    def __init__(self, config: Config, http_client: httpx.AsyncClient | None = None) -> None:
        self.config = config
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=config.timeout)

    async def request(
        self, method: str, path: str, *, json: Any = None, stream: bool = False
    ) -> httpx.Response:
        """Send a request and return a successful response, or raise a typed error."""
        url = f"{self.config.base_url}{path}"
        attempt = 0
        while True:
            request = self._client.build_request(
                method, url, json=json, headers=self.config.headers(), timeout=self.config.timeout
            )
            try:
                response = await self._client.send(request, stream=stream)
            except httpx.TransportError as exc:
                if attempt < self.config.max_retries:
                    await asyncio.sleep(_backoff(attempt, None))
                    attempt += 1
                    continue
                raise _wrap_transport_error(exc) from exc

            if response.is_success:
                return response
            if stream:
                await response.aread()
                await response.aclose()
            if _should_retry(response) and attempt < self.config.max_retries:
                await asyncio.sleep(_backoff(attempt, response))
                attempt += 1
                continue
            raise error_from_response(response)

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()
