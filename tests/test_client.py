from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from berthe import AsyncBerthe, Berthe, BertheError
from conftest import BASE_URL, LIVE_KEY, chunk, completion_body, mock_client, sse

USER = [{"role": "user", "content": "Mbote"}]


def test_auto_mode_is_preview_without_configuration() -> None:
    client = Berthe()
    assert client.mode == "preview"
    assert client.is_preview
    assert client.base_url is None


def test_auto_mode_is_live_with_url_and_live_key() -> None:
    client = Berthe(api_key=LIVE_KEY, base_url=BASE_URL + "/")
    assert client.mode == "live"
    assert client.base_url == BASE_URL


def test_preview_key_keeps_preview_mode_even_with_url() -> None:
    client = Berthe(api_key="sk-berthe-preview-abc", base_url=BASE_URL)
    assert client.mode == "preview"


def test_environment_variables_are_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BERTHE_API_KEY", LIVE_KEY)
    monkeypatch.setenv("BERTHE_API_URL", BASE_URL)
    assert Berthe().mode == "live"


def test_live_mode_requires_base_url() -> None:
    with pytest.raises(BertheError, match="base URL"):
        Berthe(mode="live")


def test_explicit_preview_mode_wins() -> None:
    assert Berthe(api_key=LIVE_KEY, base_url=BASE_URL, mode="preview").is_preview


def test_repr_never_shows_the_key() -> None:
    text = repr(Berthe(api_key=LIVE_KEY, base_url=BASE_URL))
    assert LIVE_KEY not in text
    assert "sk-berthe-live-…xxxx" in text


def test_chat_sends_openai_body_and_berthe_extensions() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=completion_body())

    client = Berthe(api_key=LIVE_KEY, base_url=BASE_URL, http_client=mock_client(handler))
    resp = client.chat(
        messages=USER,
        lang="ln",
        tools=["web_search"],
        rags=["global"],
        temperature=0.7,
        max_tokens=64,
        stop="\n\n",
    )

    assert resp.text == "Mbote!"
    assert resp.usage.total_tokens == 8
    assert resp.preview is False
    request = seen[0]
    assert request.url == httpx.URL(BASE_URL + "/chat/completions")
    assert request.headers["authorization"] == f"Bearer {LIVE_KEY}"
    assert request.headers["user-agent"].startswith("berthe-python/")
    body = json.loads(request.content)
    assert body == {
        "model": "berthe-mikro-1.0-instruct",
        "messages": USER,
        "stream": False,
        "temperature": 0.7,
        "max_tokens": 64,
        "stop": ["\n\n"],
        "lang": "ln",
        "tools": ["web_search"],
        "rags": ["global"],
    }


def test_optional_fields_are_omitted() -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=completion_body())

    Berthe(api_key=LIVE_KEY, base_url=BASE_URL, http_client=mock_client(handler)).chat(
        messages=USER
    )
    assert set(bodies[0]) == {"model", "messages", "stream"}


def test_models_live() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        return httpx.Response(
            200, json={"data": [{"id": "berthe-mikro-1.0-base", "owned_by": "x"}]}
        )

    models = Berthe(api_key=LIVE_KEY, base_url=BASE_URL, http_client=mock_client(handler)).models()
    assert [m.id for m in models] == ["berthe-mikro-1.0-base"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"messages": []}, "at least one"),
        ({"messages": [{"role": "robot", "content": "x"}]}, "role"),
        ({"messages": [{"role": "user", "content": 3}]}, "content"),
        ({"messages": USER, "lang": "xx"}, "lang"),
        ({"messages": USER, "temperature": 3}, "temperature"),
        ({"messages": USER, "top_p": 0}, "top_p"),
        ({"messages": USER, "max_tokens": 0}, "max_tokens"),
    ],
)
def test_invalid_arguments_fail_before_any_request(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Berthe().chat(**kwargs)


def test_context_manager_closes_owned_client() -> None:
    with Berthe(api_key=LIVE_KEY, base_url=BASE_URL) as client:
        assert client.mode == "live"


def test_async_chat_and_stream() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["stream"]:
            return httpx.Response(
                200, content=sse([chunk("Ha"), chunk("bari"), chunk(None, "stop")])
            )
        return httpx.Response(200, json=completion_body("Habari"))

    async def main() -> tuple[str, str]:
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        async with AsyncBerthe(api_key=LIVE_KEY, base_url=BASE_URL, http_client=http) as client:
            full = await client.chat(messages=USER)
            stream = await client.chat(messages=USER, stream=True)
            async for _ in stream:
                pass
            await http.aclose()
            return full.text, stream.text

    assert asyncio.run(main()) == ("Habari", "Habari")
