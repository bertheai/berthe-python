"""Exceptions raised by the Berthe SDK.

Every error inherits from :class:`BertheError`, so ``except BertheError`` catches
everything the SDK raises on purpose. HTTP errors carry the status code and the
``error`` object returned by the API (``message``, ``type``, ``code``).
"""

from __future__ import annotations

from typing import Any

import httpx

__all__ = [
    "APIConnectionError",
    "APIError",
    "APITimeoutError",
    "AuthError",
    "BadRequestError",
    "BertheError",
    "NotFoundError",
    "RateLimitError",
]


class BertheError(Exception):
    """Base class for every error raised by the SDK."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        type: str | None = None,
        code: str | None = None,
        body: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.type = type
        self.code = code
        self.body = body

    def __str__(self) -> str:
        if self.status_code is None:
            return self.message
        return f"[{self.status_code}] {self.message}"


class BadRequestError(BertheError):
    """HTTP 400: the request is malformed or a parameter is invalid."""


class AuthError(BertheError):
    """HTTP 401 or 403: the API key is missing, invalid, revoked or not allowed."""


class NotFoundError(BertheError):
    """HTTP 404: the endpoint or the model does not exist."""


class RateLimitError(BertheError):
    """HTTP 429: too many requests or tokens. ``retry_after`` is in seconds, if known."""

    def __init__(self, message: str, *, retry_after: float | None = None, **kwargs: Any) -> None:
        super().__init__(message, **kwargs)
        self.retry_after = retry_after


class APIError(BertheError):
    """HTTP 5xx or any other unexpected status returned by the API."""


class APIConnectionError(BertheError):
    """The API could not be reached (DNS, TLS, refused connection, broken stream)."""


class APITimeoutError(APIConnectionError):
    """The request did not complete within the configured timeout."""


def parse_retry_after(value: str | None) -> float | None:
    """Return the ``Retry-After`` header as seconds, or ``None`` if absent or not numeric."""
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return max(seconds, 0.0)


def error_from_response(response: httpx.Response) -> BertheError:
    """Build the typed exception matching an unsuccessful HTTP response."""
    status = response.status_code
    body: Any
    try:
        body = response.json()
    except ValueError:
        body = response.text

    message = f"HTTP {status}"
    err_type: str | None = None
    code: str | None = None
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        err = body["error"]
        message = str(err.get("message") or message)
        err_type = err.get("type") if isinstance(err.get("type"), str) else None
        raw_code = err.get("code")
        code = str(raw_code) if raw_code is not None else None
    elif isinstance(body, str) and body.strip():
        message = body.strip()[:500]

    kwargs: dict[str, Any] = {"status_code": status, "type": err_type, "code": code, "body": body}
    if status == 400:
        return BadRequestError(message, **kwargs)
    if status in (401, 403):
        return AuthError(message, **kwargs)
    if status == 404:
        return NotFoundError(message, **kwargs)
    if status == 429:
        retry_after = parse_retry_after(response.headers.get("retry-after"))
        return RateLimitError(message, retry_after=retry_after, **kwargs)
    return APIError(message, **kwargs)
