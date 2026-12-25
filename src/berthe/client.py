"""The :class:`Berthe` and :class:`AsyncBerthe` clients."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Iterator, Sequence
from types import TracebackType
from typing import Any, Literal, overload

import httpx
from typing_extensions import Self

from . import _preview
from ._transport import (
    AsyncTransport,
    Config,
    SyncTransport,
    _wrap_transport_error,
    mask_key,
    resolve_config,
)
from .streaming import AsyncChatStream, ChatStream, aiter_sse, iter_sse
from .types import LANGUAGES, ChatChunk, ChatResponse, Message, Mode, Model

__all__ = ["DEFAULT_MODEL", "AsyncBerthe", "Berthe"]

DEFAULT_MODEL = "berthe-mikro-1.0-instruct"
_ROLES = frozenset({"system", "user", "assistant"})


def build_chat_request(
    *,
    model: str,
    messages: Sequence[Message] | Sequence[dict[str, Any]],
    stream: bool,
    temperature: float | None,
    top_p: float | None,
    max_tokens: int | None,
    stop: str | Sequence[str] | None,
    lang: str | None,
    tools: Sequence[str] | None,
    rags: Sequence[str] | None,
    extra_body: dict[str, Any] | None,
) -> dict[str, Any]:
    """Validate arguments and build the JSON body of ``POST /chat/completions``.

    Standard OpenAI fields are sent as is. ``lang``, ``tools`` and ``rags`` are Berthe
    extensions, sent at the root of the body only when set, so the request stays valid for
    any OpenAI-compatible server.
    """
    if not model:
        raise ValueError("model is required")
    if not messages:
        raise ValueError("messages must contain at least one message")
    clean: list[dict[str, Any]] = []
    for i, message in enumerate(messages):
        role = message.get("role")
        content = message.get("content")
        if role not in _ROLES:
            raise ValueError(f"messages[{i}].role must be system, user or assistant, got {role!r}")
        if not isinstance(content, str):
            raise ValueError(f"messages[{i}].content must be a string")
        clean.append(dict(message))
    if lang is not None and lang not in LANGUAGES:
        raise ValueError(f"lang must be one of {', '.join(LANGUAGES)} or None, got {lang!r}")
    if temperature is not None and not 0 <= temperature <= 2:
        raise ValueError("temperature must be between 0 and 2")
    if top_p is not None and not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if max_tokens is not None and max_tokens < 1:
        raise ValueError("max_tokens must be at least 1")

    body: dict[str, Any] = {"model": model, "messages": clean, "stream": stream}
    if temperature is not None:
        body["temperature"] = temperature
    if top_p is not None:
        body["top_p"] = top_p
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if stop is not None:
        body["stop"] = [stop] if isinstance(stop, str) else list(stop)
    if lang is not None:
        body["lang"] = lang
    if tools:
        body["tools"] = list(tools)
    if rags:
        body["rags"] = list(rags)
    if stream:
        body["stream_options"] = {"include_usage": True}
    if extra_body:
        body.update(extra_body)
    return body


class _BaseClient:
    _config: Config

    @property
    def mode(self) -> Literal["preview", "live"]:
        """``"preview"`` (offline, simulated answers) or ``"live"`` (real API)."""
        return "live" if self._config.mode == "live" else "preview"

    @property
    def is_preview(self) -> bool:
        """``True`` when the client answers locally without calling any server."""
        return self._config.mode == "preview"

    @property
    def base_url(self) -> str | None:
        """Base URL of the API, including ``/v1``, or ``None`` in preview mode."""
        return self._config.base_url

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(mode={self.mode!r}, base_url={self.base_url!r}, "
            f"api_key={mask_key(self._config.api_key)!r})"
        )


class Berthe(_BaseClient):
    """Synchronous client for the Berthe API.

    Args:
        api_key: API key. Defaults to ``BERTHE_API_KEY``.
        base_url: API base URL including ``/v1``. Defaults to ``BERTHE_API_URL``.
        mode: ``"auto"`` (default), ``"preview"`` or ``"live"``. ``auto`` is live only when a
            base URL and a non-preview key are configured; otherwise it answers offline.
        timeout: Seconds before a request times out.
        max_retries: Retries on 408/409/429/5xx and network errors, with exponential backoff.
        http_client: A custom :class:`httpx.Client` (proxies, transports, tests).
        preview_latency: Min and max delay in seconds between preview stream chunks.

    Example:
        >>> from berthe import Berthe
        >>> client = Berthe()  # preview mode, no network
        >>> client.chat(messages=[{"role": "user", "content": "Mbote"}]).preview
        True
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        *,
        mode: Mode = "auto",
        timeout: float = 30.0,
        max_retries: int = 3,
        http_client: httpx.Client | None = None,
        preview_latency: tuple[float, float] = (0.02, 0.04),
    ) -> None:
        self._config = resolve_config(
            api_key=api_key, base_url=base_url, mode=mode, timeout=timeout, max_retries=max_retries
        )
        self._preview_latency = preview_latency
        self._transport = (
            SyncTransport(self._config, http_client) if self._config.mode == "live" else None
        )

    @overload
    def chat(
        self,
        *,
        messages: Sequence[Message] | Sequence[dict[str, Any]],
        model: str = ...,
        stream: Literal[False] = ...,
        temperature: float | None = ...,
        top_p: float | None = ...,
        max_tokens: int | None = ...,
        stop: str | Sequence[str] | None = ...,
        lang: str | None = ...,
        tools: Sequence[str] | None = ...,
        rags: Sequence[str] | None = ...,
        extra_body: dict[str, Any] | None = ...,
    ) -> ChatResponse: ...

    @overload
    def chat(
        self,
        *,
        messages: Sequence[Message] | Sequence[dict[str, Any]],
        model: str = ...,
        stream: Literal[True],
        temperature: float | None = ...,
        top_p: float | None = ...,
        max_tokens: int | None = ...,
        stop: str | Sequence[str] | None = ...,
        lang: str | None = ...,
        tools: Sequence[str] | None = ...,
        rags: Sequence[str] | None = ...,
        extra_body: dict[str, Any] | None = ...,
    ) -> ChatStream: ...

    def chat(
        self,
        *,
        messages: Sequence[Message] | Sequence[dict[str, Any]],
        model: str = DEFAULT_MODEL,
        stream: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        stop: str | Sequence[str] | None = None,
        lang: str | None = None,
        tools: Sequence[str] | None = None,
        rags: Sequence[str] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ChatResponse | ChatStream:
        """Create a chat completion.

        Args:
            messages: The conversation, oldest first.
            model: Model id, e.g. ``"berthe-mikro-1.0-instruct"``.
            stream: Return a :class:`~berthe.streaming.ChatStream` of chunks instead of a
                complete response.
            temperature: Sampling temperature, 0 to 2.
            top_p: Nucleus sampling, in (0, 1].
            max_tokens: Maximum number of tokens to generate.
            stop: One or more sequences that end the generation.
            lang: Berthe extension. Preferred answer language: ``ln``, ``sw``, ``kg``, ``lu``,
                ``fr`` or ``en``.
            tools: Berthe extension. Server-side tools the model may call, e.g.
                ``["web_search"]``.
            rags: Berthe extension. Knowledge bases to search, e.g. ``["global"]``.
            extra_body: Extra JSON fields merged into the request body.

        Raises:
            ValueError: An argument is invalid (checked before any request).
            BertheError: The API returned an error; see :mod:`berthe.errors`.
        """
        body = build_chat_request(
            model=model,
            messages=messages,
            stream=stream,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stop=stop,
            lang=lang,
            tools=tools,
            rags=rags,
            extra_body=extra_body,
        )
        if self._transport is None:
            if stream:
                return ChatStream(self._preview_chunks(body), lambda: None)
            return ChatResponse.from_dict(_preview.completion(body), preview=True)

        if not stream:
            response = self._transport.request("POST", "/chat/completions", json=body)
            return ChatResponse.from_dict(response.json())

        response = self._transport.request("POST", "/chat/completions", json=body, stream=True)
        return ChatStream(self._live_chunks(response), response.close)

    def models(self) -> list[Model]:
        """List the models available to this key (``GET /models``)."""
        if self._transport is None:
            return [Model.from_dict(dict(m), preview=True) for m in _preview.PREVIEW_MODELS]
        data = self._transport.request("GET", "/models").json()
        return [Model.from_dict(m) for m in data.get("data", []) if isinstance(m, dict)]

    def _preview_chunks(self, body: dict[str, Any]) -> Iterator[ChatChunk]:
        low, high = self._preview_latency
        delays = _preview.chunk_delays(body, low, high)
        for i, data in enumerate(_preview.completion_chunks(body)):
            if i and high > 0:
                time.sleep(next(delays))
            yield ChatChunk.from_dict(data, preview=True)

    @staticmethod
    def _live_chunks(response: httpx.Response) -> Iterator[ChatChunk]:
        try:
            for data in iter_sse(response.iter_lines()):
                yield ChatChunk.from_dict(data)
        except httpx.TransportError as exc:
            raise _wrap_transport_error(exc) from exc

    def close(self) -> None:
        """Release the HTTP connections (no-op in preview mode)."""
        if self._transport is not None:
            self._transport.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class AsyncBerthe(_BaseClient):
    """Asynchronous client for the Berthe API. Same arguments as :class:`Berthe`.

    Example:
        >>> import asyncio
        >>> from berthe import AsyncBerthe
        >>> async def main() -> None:
        ...     async with AsyncBerthe() as client:
        ...         stream = await client.chat(messages=[{"role": "user", "content": "Habari"}],
        ...                                    stream=True)
        ...         async for chunk in stream:
        ...             print(chunk.delta, end="")
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        *,
        mode: Mode = "auto",
        timeout: float = 30.0,
        max_retries: int = 3,
        http_client: httpx.AsyncClient | None = None,
        preview_latency: tuple[float, float] = (0.02, 0.04),
    ) -> None:
        self._config = resolve_config(
            api_key=api_key, base_url=base_url, mode=mode, timeout=timeout, max_retries=max_retries
        )
        self._preview_latency = preview_latency
        self._transport = (
            AsyncTransport(self._config, http_client) if self._config.mode == "live" else None
        )

    @overload
    async def chat(
        self,
        *,
        messages: Sequence[Message] | Sequence[dict[str, Any]],
        model: str = ...,
        stream: Literal[False] = ...,
        temperature: float | None = ...,
        top_p: float | None = ...,
        max_tokens: int | None = ...,
        stop: str | Sequence[str] | None = ...,
        lang: str | None = ...,
        tools: Sequence[str] | None = ...,
        rags: Sequence[str] | None = ...,
        extra_body: dict[str, Any] | None = ...,
    ) -> ChatResponse: ...

    @overload
    async def chat(
        self,
        *,
        messages: Sequence[Message] | Sequence[dict[str, Any]],
        model: str = ...,
        stream: Literal[True],
        temperature: float | None = ...,
        top_p: float | None = ...,
        max_tokens: int | None = ...,
        stop: str | Sequence[str] | None = ...,
        lang: str | None = ...,
        tools: Sequence[str] | None = ...,
        rags: Sequence[str] | None = ...,
        extra_body: dict[str, Any] | None = ...,
    ) -> AsyncChatStream: ...

    async def chat(
        self,
        *,
        messages: Sequence[Message] | Sequence[dict[str, Any]],
        model: str = DEFAULT_MODEL,
        stream: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        stop: str | Sequence[str] | None = None,
        lang: str | None = None,
        tools: Sequence[str] | None = None,
        rags: Sequence[str] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ChatResponse | AsyncChatStream:
        """Create a chat completion. See :meth:`Berthe.chat` for the arguments."""
        body = build_chat_request(
            model=model,
            messages=messages,
            stream=stream,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stop=stop,
            lang=lang,
            tools=tools,
            rags=rags,
            extra_body=extra_body,
        )
        if self._transport is None:
            if stream:
                return AsyncChatStream(self._preview_chunks(body), lambda: None)
            return ChatResponse.from_dict(_preview.completion(body), preview=True)

        if not stream:
            response = await self._transport.request("POST", "/chat/completions", json=body)
            return ChatResponse.from_dict(response.json())

        response = await self._transport.request(
            "POST", "/chat/completions", json=body, stream=True
        )
        return AsyncChatStream(self._live_chunks(response), response.aclose)

    async def models(self) -> list[Model]:
        """List the models available to this key (``GET /models``)."""
        if self._transport is None:
            return [Model.from_dict(dict(m), preview=True) for m in _preview.PREVIEW_MODELS]
        data = (await self._transport.request("GET", "/models")).json()
        return [Model.from_dict(m) for m in data.get("data", []) if isinstance(m, dict)]

    async def _preview_chunks(self, body: dict[str, Any]) -> AsyncIterator[ChatChunk]:
        low, high = self._preview_latency
        delays = _preview.chunk_delays(body, low, high)
        for i, data in enumerate(_preview.completion_chunks(body)):
            if i and high > 0:
                await asyncio.sleep(next(delays))
            yield ChatChunk.from_dict(data, preview=True)

    @staticmethod
    async def _live_chunks(response: httpx.Response) -> AsyncIterator[ChatChunk]:
        try:
            async for data in aiter_sse(response.aiter_lines()):
                yield ChatChunk.from_dict(data)
        except httpx.TransportError as exc:
            raise _wrap_transport_error(exc) from exc

    async def close(self) -> None:
        """Release the HTTP connections (no-op in preview mode)."""
        if self._transport is not None:
            await self._transport.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()
