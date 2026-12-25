from __future__ import annotations

import asyncio

from berthe import AsyncBerthe, Berthe
from berthe._preview import detect_language

USER = [{"role": "user", "content": "Mbote, sango nini?"}]


def fast() -> Berthe:
    return Berthe(preview_latency=(0, 0))


def test_preview_answer_is_deterministic_and_flagged() -> None:
    a = fast().chat(messages=USER, lang="ln")
    b = fast().chat(messages=USER, lang="ln")
    assert a.text == b.text
    assert a.preview is True
    assert a.text.startswith("Mbote!")
    assert a.usage.completion_tokens > 0
    assert a.id.startswith("chatcmpl-preview-")


def test_preview_answer_depends_on_language() -> None:
    assert fast().chat(messages=USER, lang="sw").text.startswith("Habari!")
    assert fast().chat(messages=USER, lang="fr").text.startswith("Bonjour !")


def test_preview_mentions_requested_tools_and_rags() -> None:
    text = fast().chat(messages=USER, tools=["web_search"], rags=["global"]).text
    assert "web_search" in text
    assert "global" in text


def test_preview_respects_max_tokens_and_stop() -> None:
    short = fast().chat(messages=USER, max_tokens=3)
    assert short.finish_reason == "length"
    assert len(short.text) <= 12
    stopped = fast().chat(messages=USER, lang="en", stop="simulated")
    assert "simulated" not in stopped.text


def test_preview_stream_matches_full_answer() -> None:
    full = fast().chat(messages=USER, lang="ln").text
    stream = fast().chat(messages=USER, lang="ln", stream=True)
    chunks = list(stream)
    assert all(c.preview for c in chunks)
    assert stream.text == full
    assert chunks[-1].finish_reason == "stop"
    assert chunks[-1].usage is not None


def test_preview_models_are_static() -> None:
    ids = [m.id for m in fast().models()]
    assert ids == ["berthe-mikro-1.0-instruct", "berthe-mikro-1.0-base"]


def test_language_detection() -> None:
    assert detect_language("Mbote na yo") == "ln"
    assert detect_language("Habari yako") == "sw"
    assert detect_language("Bonjour Berthe") == "fr"
    assert detect_language("Hi there") == "en"


def test_async_preview_stream() -> None:
    async def main() -> str:
        client = AsyncBerthe(preview_latency=(0, 0))
        stream = await client.chat(messages=USER, lang="ln", stream=True)
        async for _ in stream:
            pass
        return stream.text

    assert asyncio.run(main()) == fast().chat(messages=USER, lang="ln").text
