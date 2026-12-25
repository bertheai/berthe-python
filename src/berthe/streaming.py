"""Server-Sent Events (SSE) parsing and streamed chat completions.

The Berthe API streams exactly like OpenAI: each event is a ``data: {json}`` line
followed by a blank line, and the stream ends with ``data: [DONE]``.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from types import TracebackType
from typing import Any

from .errors import APIConnectionError, BertheError
from .types import ChatChunk

__all__ = ["AsyncChatStream", "ChatStream", "aiter_sse", "iter_sse"]

_DONE = "[DONE]"


class _SSEDecoder:
    """Incremental decoder: feed it lines, it returns complete ``data`` payloads."""

    def __init__(self) -> None:
        self._data: list[str] = []

    def feed(self, line: str) -> str | None:
        line = line.rstrip("\r\n")
        if line == "":
            if not self._data:
                return None
            payload = "\n".join(self._data)
            self._data = []
            return payload
        if line.startswith(":"):
            return None  # comment / keep-alive
        field, _, value = line.partition(":")
        if field == "data":
            self._data.append(value[1:] if value.startswith(" ") else value)
        return None

    def flush(self) -> str | None:
        if not self._data:
            return None
        payload = "\n".join(self._data)
        self._data = []
        return payload


def _decode(payload: str) -> dict[str, Any]:
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise APIConnectionError(f"Invalid JSON in stream event: {payload[:200]!r}") from exc
    if not isinstance(data, dict):
        raise APIConnectionError("Stream event is not a JSON object")
    if isinstance(data.get("error"), dict):
        err = data["error"]
        raise BertheError(
            str(err.get("message") or "Error in stream"),
            type=err.get("type"),
            code=str(err["code"]) if err.get("code") is not None else None,
            body=data,
        )
    return data


def iter_sse(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    """Yield the JSON object of each SSE event, stopping at ``[DONE]``."""
    decoder = _SSEDecoder()
    for line in lines:
        payload = decoder.feed(line)
        if payload is None:
            continue
        if payload.strip() == _DONE:
            return
        yield _decode(payload)
    tail = decoder.flush()
    if tail is not None and tail.strip() != _DONE:
        yield _decode(tail)


async def aiter_sse(lines: AsyncIterator[str]) -> AsyncIterator[dict[str, Any]]:
    """Asynchronous version of :func:`iter_sse`."""
    decoder = _SSEDecoder()
    async for line in lines:
        payload = decoder.feed(line)
        if payload is None:
            continue
        if payload.strip() == _DONE:
            return
        yield _decode(payload)
    tail = decoder.flush()
    if tail is not None and tail.strip() != _DONE:
        yield _decode(tail)


class ChatStream:
    """Iterator of :class:`~berthe.types.ChatChunk` returned by ``chat(..., stream=True)``.

    Use it in a ``for`` loop; the connection is released at the end of the stream, on
    ``close()``, or when leaving a ``with`` block. ``text`` holds everything received so far.
    """

    def __init__(self, chunks: Iterator[ChatChunk], on_close: Callable[[], None]) -> None:
        self._chunks = chunks
        self._on_close = on_close
        self._closed = False
        self.text = ""

    def __iter__(self) -> ChatStream:
        return self

    def __next__(self) -> ChatChunk:
        if self._closed:
            raise StopIteration
        try:
            chunk = next(self._chunks)
        except StopIteration:
            self.close()
            raise
        except BaseException:
            self.close()
            raise
        self.text += chunk.delta
        return chunk

    def close(self) -> None:
        """Stop the stream and release the connection."""
        if not self._closed:
            self._closed = True
            self._on_close()

    def __enter__(self) -> ChatStream:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class AsyncChatStream:
    """Asynchronous iterator of :class:`~berthe.types.ChatChunk` (see :class:`ChatStream`)."""

    def __init__(
        self,
        chunks: AsyncIterator[ChatChunk],
        on_close: Callable[[], Any],
    ) -> None:
        self._chunks = chunks
        self._on_close = on_close
        self._closed = False
        self.text = ""

    def __aiter__(self) -> AsyncChatStream:
        return self

    async def __anext__(self) -> ChatChunk:
        if self._closed:
            raise StopAsyncIteration
        try:
            chunk = await self._chunks.__anext__()
        except BaseException:
            await self.aclose()
            raise
        self.text += chunk.delta
        return chunk

    async def aclose(self) -> None:
        """Stop the stream and release the connection."""
        if not self._closed:
            self._closed = True
            result = self._on_close()
            if hasattr(result, "__await__"):
                await result

    async def __aenter__(self) -> AsyncChatStream:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()
