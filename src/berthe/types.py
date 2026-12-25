"""Public data types of the Berthe SDK."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from typing_extensions import NotRequired, TypedDict

__all__ = [
    "LANGUAGES",
    "ChatChunk",
    "ChatResponse",
    "Language",
    "Message",
    "Mode",
    "Model",
    "Role",
    "Usage",
]

Role = Literal["system", "user", "assistant"]
"""Author of a message, as in the OpenAI Chat Completions format."""

Mode = Literal["auto", "preview", "live"]
"""How the client reaches the model. See :class:`berthe.Berthe`."""

Language = Literal["ln", "sw", "kg", "lu", "fr", "en"]
"""Language hint (Berthe extension).

``ln`` Lingala · ``sw`` Swahili · ``kg`` Kikongo (as spoken in Kinshasa, Kongo Central and
Bandundu) · ``lu`` Tshiluba · ``fr`` French · ``en`` English.
"""

LANGUAGES: dict[str, str] = {
    "ln": "Lingala",
    "sw": "Swahili",
    "kg": "Kikongo",
    "lu": "Tshiluba",
    "fr": "Français",
    "en": "English",
}


class Message(TypedDict):
    """A chat message. Plain dicts such as ``{"role": "user", "content": "Mbote"}`` work."""

    role: Role
    content: str
    name: NotRequired[str]


@dataclass(frozen=True)
class Usage:
    """Token accounting for one completion."""

    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        """Prompt and completion tokens together."""
        return self.prompt_tokens + self.completion_tokens

    @classmethod
    def from_dict(cls, data: Any) -> Usage:
        """Build a :class:`Usage` from the ``usage`` object of an API response."""
        if not isinstance(data, dict):
            return cls()
        return cls(
            prompt_tokens=int(data.get("prompt_tokens") or 0),
            completion_tokens=int(data.get("completion_tokens") or 0),
        )


@dataclass(frozen=True)
class ChatResponse:
    """A complete (non-streamed) chat completion."""

    id: str
    model: str
    text: str
    finish_reason: str | None
    usage: Usage
    created: int = 0
    preview: bool = False
    raw: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, preview: bool = False) -> ChatResponse:
        """Build a response from an OpenAI-compatible ``chat.completion`` object."""
        choices = data.get("choices") or [{}]
        first = choices[0] if isinstance(choices[0], dict) else {}
        message = first.get("message") or {}
        return cls(
            id=str(data.get("id", "")),
            model=str(data.get("model", "")),
            text=str(message.get("content") or ""),
            finish_reason=first.get("finish_reason"),
            usage=Usage.from_dict(data.get("usage")),
            created=int(data.get("created") or 0),
            preview=bool(data.get("preview", preview)),
            raw=data,
        )


@dataclass(frozen=True)
class ChatChunk:
    """One piece of a streamed chat completion. ``delta`` is the new text."""

    id: str
    model: str
    delta: str
    finish_reason: str | None = None
    usage: Usage | None = None
    preview: bool = False
    raw: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, preview: bool = False) -> ChatChunk:
        """Build a chunk from an OpenAI-compatible ``chat.completion.chunk`` object."""
        choices = data.get("choices") or []
        first = choices[0] if choices and isinstance(choices[0], dict) else {}
        delta = first.get("delta") or {}
        usage = data.get("usage")
        return cls(
            id=str(data.get("id", "")),
            model=str(data.get("model", "")),
            delta=str(delta.get("content") or ""),
            finish_reason=first.get("finish_reason"),
            usage=Usage.from_dict(usage) if usage else None,
            preview=bool(data.get("preview", preview)),
            raw=data,
        )


@dataclass(frozen=True)
class Model:
    """A model listed by ``GET /v1/models``."""

    id: str
    owned_by: str = ""
    created: int = 0
    preview: bool = False
    raw: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, preview: bool = False) -> Model:
        """Build a model from one entry of the ``data`` list."""
        return cls(
            id=str(data.get("id", "")),
            owned_by=str(data.get("owned_by", "")),
            created=int(data.get("created") or 0),
            preview=bool(data.get("preview", preview)),
            raw=data,
        )
