from __future__ import annotations

import httpx
import pytest

from berthe import APIConnectionError, Berthe, BertheError
from berthe.streaming import iter_sse
from conftest import BASE_URL, LIVE_KEY, chunk, mock_client, sse

USER = [{"role": "user", "content": "Mbote"}]


def test_iter_sse_parses_events_comments_and_done() -> None:
    lines = [": keep-alive", 'data: {"a": 1}', "", "data: [DONE]", "", 'data: {"b": 2}', ""]
    assert list(iter_sse(lines)) == [{"a": 1}]


def test_iter_sse_joins_multiline_data_and_flushes_tail() -> None:
    lines = ['data: {"a":', "data: 1}", "", 'data: {"b": 2}']
    assert list(iter_sse(lines)) == [{"a": 1}, {"b": 2}]


def test_iter_sse_raises_on_error_event() -> None:
    with pytest.raises(BertheError, match="overloaded"):
        list(iter_sse(['data: {"error": {"message": "overloaded", "type": "server_error"}}', ""]))


def test_iter_sse_raises_on_invalid_json() -> None:
    with pytest.raises(APIConnectionError):
        list(iter_sse(["data: not-json", ""]))


def test_live_stream_yields_deltas_and_accumulates_text() -> None:
    events = [chunk("Mbo"), chunk("te"), chunk("!"), chunk(None, "stop")]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=sse(events), headers={"content-type": "text/event-stream"}
        )

    client = Berthe(api_key=LIVE_KEY, base_url=BASE_URL, http_client=mock_client(handler))
    with client.chat(messages=USER, stream=True) as stream:
        deltas = [c.delta for c in stream]
    assert deltas == ["Mbo", "te", "!", ""]
    assert stream.text == "Mbote!"


def test_stream_request_asks_for_usage() -> None:
    import json

    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, content=sse([chunk("x")]))

    client = Berthe(api_key=LIVE_KEY, base_url=BASE_URL, http_client=mock_client(handler))
    list(client.chat(messages=USER, stream=True))
    assert bodies[0]["stream"] is True
    assert bodies[0]["stream_options"] == {"include_usage": True}


def test_stream_can_be_closed_early() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse([chunk("a"), chunk("b"), chunk("c")]))

    client = Berthe(api_key=LIVE_KEY, base_url=BASE_URL, http_client=mock_client(handler))
    stream = client.chat(messages=USER, stream=True)
    assert next(stream).delta == "a"
    stream.close()
    assert list(stream) == []
