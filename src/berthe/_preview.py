"""Deterministic offline responses used by the preview mode.

Nothing here touches the network. The same request always produces the same text, so
demos, notebooks and tests are reproducible.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Iterator, Sequence
from typing import Any

PREVIEW_MODELS: tuple[dict[str, Any], ...] = (
    {
        "id": "berthe-mikro-1.0-instruct",
        "object": "model",
        "owned_by": "fomadev",
        "created": 0,
        "preview": True,
        "description": "Chat-tuned Berthe-Mikro 1.0 (planned, after supervised fine-tuning).",
        "context_length": 2048,
    },
    {
        "id": "berthe-mikro-1.0-base",
        "object": "model",
        "owned_by": "fomadev",
        "created": 0,
        "preview": True,
        "description": "Berthe-Mikro 1.0 base model, 134.1M parameters.",
        "context_length": 2048,
    },
)

_GREETINGS = {
    "ln": "Mbote",
    "sw": "Habari",
    "kg": "Mbote",
    "lu": "Moyo",
    "fr": "Bonjour",
    "en": "Hello",
}

_DETECT = (
    (re.compile(r"\b(habari|jambo|asante|karibu)\b", re.I), "sw"),
    (re.compile(r"\b(moyo|wetu)\b", re.I), "lu"),
    (re.compile(r"\b(mbote|malamu|sango|matondo)\b", re.I), "ln"),
    (re.compile(r"\b(bonjour|salut|merci|comment|pourquoi|quelle?s?)\b", re.I), "fr"),
)

_FACTS_EN = (
    "Berthe-Mikro 1.0 is a 134.1M-parameter decoder with RoPE, RMSNorm and SwiGLU.",
    "Berthe is trained on Lingala, Swahili, Kikongo, Tshiluba, French and English.",
    "The context window of Berthe-Mikro 1.0 is 2,048 tokens.",
    "In 4-bit, the weights of Berthe-Mikro 1.0 take about 67 MB.",
    "The Berthe API follows the OpenAI Chat Completions format.",
)

_FACTS_FR = (
    "Berthe-Mikro 1.0 est un décodeur de 134,1 M de paramètres (RoPE, RMSNorm, SwiGLU).",
    "Berthe apprend le lingala, le swahili, le kikongo, le tshiluba, le français et l'anglais.",
    "La fenêtre de contexte de Berthe-Mikro 1.0 est de 2 048 jetons.",
    "En 4 bits, les poids de Berthe-Mikro 1.0 pèsent environ 67 Mo.",
    "L'API Berthe suit le format Chat Completions d'OpenAI.",
)


def detect_language(text: str) -> str:
    """Guess a language code from a few common words; defaults to English."""
    for pattern, code in _DETECT:
        if pattern.search(text):
            return code
    return "en"


def estimate_tokens(text: str) -> int:
    """Rough token count (about four characters per token)."""
    return max(1, round(len(text) / 4)) if text else 0


def _digest(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def _last_user_message(messages: Sequence[Any]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return str(message.get("content") or "")
    return ""


def compose_answer(
    messages: Sequence[Any],
    *,
    lang: str | None = None,
    tools: Sequence[str] | None = None,
    rags: Sequence[str] | None = None,
) -> str:
    """Return the deterministic preview answer for a conversation."""
    question = _last_user_message(messages).strip()
    code = lang or detect_language(question)
    digest = _digest(question, code, ",".join(tools or ()), ",".join(rags or ()))
    index = int(digest[:8], 16)
    greeting = _GREETINGS.get(code, "Hello")

    if code == "fr":
        quoted = (question[:80] + "…") if len(question) > 80 else question
        lines = [
            f"{greeting} ! Ceci est une réponse simulée du mode aperçu du SDK Berthe.",
            f"Votre message : « {quoted} »." if quoted else "Votre message est vide.",
            _FACTS_FR[index % len(_FACTS_FR)],
        ]
        if tools:
            lines.append(f"Outils demandés : {', '.join(tools)} (non exécutés en aperçu).")
        if rags:
            lines.append(f"Bases de connaissances : {', '.join(rags)} (non interrogées en aperçu).")
        lines.append("Définissez BERTHE_API_URL et une clé live pour joindre le vrai modèle.")
    else:
        quoted = (question[:80] + "...") if len(question) > 80 else question
        lines = [
            f"{greeting}! This is a simulated reply from the Berthe SDK preview mode.",
            f'You wrote: "{quoted}".' if quoted else "Your message is empty.",
            _FACTS_EN[index % len(_FACTS_EN)],
        ]
        if tools:
            lines.append(f"Requested tools: {', '.join(tools)} (not executed in preview).")
        if rags:
            lines.append(f"Knowledge bases: {', '.join(rags)} (not queried in preview).")
        lines.append("Set BERTHE_API_URL and a live API key to reach the real model.")
    return " ".join(lines)


def _prompt_tokens(messages: Sequence[Any]) -> int:
    return sum(estimate_tokens(str(m.get("content") or "")) + 4 for m in messages)


def _apply_limits(text: str, max_tokens: int | None, stop: Sequence[str] | None) -> tuple[str, str]:
    finish = "stop"
    for sequence in stop or ():
        if sequence and sequence in text:
            text = text[: text.index(sequence)]
    if max_tokens is not None and estimate_tokens(text) > max_tokens:
        text = text[: max(0, max_tokens * 4)].rstrip()
        finish = "length"
    return text, finish


def completion(
    request: dict[str, Any],
) -> dict[str, Any]:
    """Build an OpenAI-compatible ``chat.completion`` object for a request."""
    messages = request["messages"]
    text = compose_answer(
        messages, lang=request.get("lang"), tools=request.get("tools"), rags=request.get("rags")
    )
    text, finish = _apply_limits(text, request.get("max_tokens"), _as_list(request.get("stop")))
    digest = _digest(text)
    return {
        "id": f"chatcmpl-preview-{digest[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request["model"],
        "preview": True,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish,
            }
        ],
        "usage": {
            "prompt_tokens": _prompt_tokens(messages),
            "completion_tokens": estimate_tokens(text),
            "total_tokens": _prompt_tokens(messages) + estimate_tokens(text),
        },
    }


def completion_chunks(request: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Split the preview completion into ``chat.completion.chunk`` objects."""
    full = completion(request)
    text: str = full["choices"][0]["message"]["content"]
    base = {
        "id": full["id"],
        "object": "chat.completion.chunk",
        "created": full["created"],
        "model": full["model"],
        "preview": True,
    }
    yield {**base, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
    for piece in re.findall(r"\S+\s*", text):
        yield {
            **base,
            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
        }
    yield {
        **base,
        "choices": [
            {"index": 0, "delta": {}, "finish_reason": full["choices"][0]["finish_reason"]}
        ],
        "usage": full["usage"],
    }


def chunk_delays(request: dict[str, Any], low: float, high: float) -> Iterator[float]:
    """Stable pseudo-random delays (seconds) between preview chunks."""
    seed = int(_digest(str(request.get("messages")))[:8], 16)
    while True:
        seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
        yield low + (high - low) * (seed / 0x7FFFFFFF)


def _as_list(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]
