from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest

import berthe._transport as transport

BASE_URL = "https://api.example.test/v1"
LIVE_KEY = "sk-berthe-live-" + "x" * 24  # placeholder, not a real key


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never depend on the developer's environment."""
    monkeypatch.delenv("BERTHE_API_KEY", raising=False)
    monkeypatch.delenv("BERTHE_API_URL", raising=False)


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retries back off instantly in tests."""
    monkeypatch.setattr(transport.time, "sleep", lambda _s: None)

    async def _fast(_s: float) -> None:
        return None

    monkeypatch.setattr(transport.asyncio, "sleep", _fast)


def completion_body(
    text: str = "Mbote!", model: str = "berthe-mikro-1.0-instruct"
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }


def sse(events: list[dict[str, Any]], done: bool = True) -> bytes:
    lines = [f"data: {json.dumps(e)}\n\n" for e in events]
    if done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


def chunk(content: str | None = None, finish: str | None = None) -> dict[str, Any]:
    delta = {"content": content} if content is not None else {}
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "model": "berthe-mikro-1.0-instruct",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture
def recorder() -> Iterator[list[httpx.Request]]:
    yield []


def mock_client(handler: Handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))
