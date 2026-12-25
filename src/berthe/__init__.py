"""Official Python SDK for the Berthe API.

>>> from berthe import Berthe
>>> client = Berthe()  # preview mode until BERTHE_API_URL and a live key are set
>>> print(client.chat(messages=[{"role": "user", "content": "Mbote"}], lang="ln").text)
"""

from ._version import __version__
from .client import DEFAULT_MODEL, AsyncBerthe, Berthe
from .errors import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthError,
    BadRequestError,
    BertheError,
    NotFoundError,
    RateLimitError,
)
from .streaming import AsyncChatStream, ChatStream
from .types import LANGUAGES, ChatChunk, ChatResponse, Language, Message, Mode, Model, Usage

__all__ = [
    "DEFAULT_MODEL",
    "LANGUAGES",
    "APIConnectionError",
    "APIError",
    "APITimeoutError",
    "AsyncBerthe",
    "AsyncChatStream",
    "AuthError",
    "BadRequestError",
    "Berthe",
    "BertheError",
    "ChatChunk",
    "ChatResponse",
    "ChatStream",
    "Language",
    "Message",
    "Mode",
    "Model",
    "NotFoundError",
    "RateLimitError",
    "Usage",
    "__version__",
]
