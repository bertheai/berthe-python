# berthe — Python SDK

Official Python client for the **Berthe API**, the assistant built on Berthe-Mikro, a small
language model for Lingala, Swahili, Kikongo, Tshiluba, French and English.

[![CI](https://github.com/bertheai/berthe-python/actions/workflows/ci.yml/badge.svg)](https://github.com/bertheai/berthe-python/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> **Status: alpha (`0.1.0a1`), not yet published on PyPI.** The public API is not online yet,
> so the client runs in **preview mode** by default: it answers locally with deterministic,
> clearly flagged sample responses (`preview=True`). Your code will work unchanged once the
> API opens.

- Sync (`Berthe`) and async (`AsyncBerthe`) clients
- Streaming (Server-Sent Events) with a simple iterator
- Typed errors, automatic retries with exponential backoff
- Fully typed (`py.typed`, mypy strict), one runtime dependency: `httpx`
- OpenAI-compatible wire format (`/v1/chat/completions`, `/v1/models`)

Full documentation: [berthe-docs](https://github.com/bertheai/berthe-docs).

## Install

From source until the first PyPI release:

```bash
pip install "git+https://github.com/bertheai/berthe-python.git"
```

After the release: `pip install berthe`.

## Quickstart

```python
from berthe import Berthe

client = Berthe()  # reads BERTHE_API_KEY and BERTHE_API_URL

response = client.chat(
    model="berthe-mikro-1.0-instruct",
    messages=[{"role": "user", "content": "Mbote! Olobaka minoko nini?"}],
    lang="ln",
)
print(response.text)
print(response.usage.total_tokens, response.preview)
```

### Streaming

```python
with client.chat(
    messages=[{"role": "user", "content": "Habari!"}], lang="sw", stream=True
) as stream:
    for chunk in stream:
        print(chunk.delta, end="", flush=True)
print(stream.text)  # the full answer
```

### Async

```python
import asyncio
from berthe import AsyncBerthe


async def main() -> None:
    async with AsyncBerthe() as client:
        response = await client.chat(messages=[{"role": "user", "content": "Bonjour"}])
        print(response.text)


asyncio.run(main())
```

### Models

```python
for model in client.models():
    print(model.id)
```

## Configuration

| Argument      | Environment variable | Default  | Notes                                             |
|---------------|----------------------|----------|---------------------------------------------------|
| `api_key`     | `BERTHE_API_KEY`     | —        | `sk-berthe-live-…`; preview keys never go live    |
| `base_url`    | `BERTHE_API_URL`     | —        | Includes `/v1`, e.g. `https://api.example.com/v1` |
| `mode`        | —                    | `"auto"` | `"auto"`, `"preview"` or `"live"`                 |
| `timeout`     | —                    | `30.0`   | Seconds                                           |
| `max_retries` | —                    | `3`      | On 408, 409, 429, 5xx and network errors          |
| `http_client` | —                    | —        | Your own `httpx.Client` / `httpx.AsyncClient`     |

Copy `.env.example` to `.env` and fill it in. Never commit your key.

### Modes

- **`auto`** (default): live when a base URL **and** a key that does not start with
  `sk-berthe-preview-` are set; preview otherwise.
- **`preview`**: always offline. Answers are deterministic, carry `preview=True`, and streaming
  chunks arrive every 20–40 ms to feel real. `models()` returns
  `berthe-mikro-1.0-instruct` (planned) and `berthe-mikro-1.0-base`.
- **`live`**: always calls `base_url` (required); the key is optional, so you can target a
  local OpenAI-compatible server.

## Languages

`lang` sets the preferred answer language:

| Code | Language                                                        |
|------|-----------------------------------------------------------------|
| `ln` | Lingala                                                         |
| `sw` | Swahili                                                         |
| `kg` | Kikongo, as spoken in Kinshasa, Kongo Central and Bandundu (Kituba) |
| `lu` | Tshiluba                                                        |
| `fr` | French                                                          |
| `en` | English                                                         |

## Berthe extensions

The request body is OpenAI-compatible. Berthe adds three optional fields at the root of the
body; they are sent only when you set them, so any OpenAI-compatible server still accepts the
request:

| Field   | Type        | Example            | Meaning                              |
|---------|-------------|--------------------|--------------------------------------|
| `lang`  | `str`       | `"ln"`             | Preferred answer language            |
| `tools` | `list[str]` | `["web_search"]`   | Server-side tools the model may call |
| `rags`  | `list[str]` | `["global"]`       | Knowledge bases to search            |

In preview mode, tools and knowledge bases are acknowledged in the answer but not executed.
Use `extra_body={...}` to send any other field.

## Errors

Every error inherits from `berthe.BertheError` and carries `status_code`, `message`, `type`,
`code` and the raw `body`. The API returns errors as
`{"error": {"message": "...", "type": "...", "code": "..."}}`.

| Exception            | When                                      |
|----------------------|-------------------------------------------|
| `BadRequestError`    | 400: invalid request                      |
| `AuthError`          | 401 / 403: missing, invalid or revoked key |
| `NotFoundError`      | 404: unknown model or route               |
| `RateLimitError`     | 429; `retry_after` holds the delay in s   |
| `APIError`           | 5xx and other unexpected statuses         |
| `APIConnectionError` | Network failure, invalid stream           |
| `APITimeoutError`    | The request timed out                     |

```python
from berthe import Berthe, RateLimitError, BertheError

try:
    Berthe().chat(messages=[{"role": "user", "content": "Mbote"}])
except RateLimitError as exc:
    print("retry in", exc.retry_after)
except BertheError as exc:
    print(exc.status_code, exc.message)
```

Invalid arguments (empty messages, unknown role or language) raise `ValueError` before any
request. Keys are never logged or included in error messages; `repr(client)` masks them.

## Development

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
ruff check . && ruff format --check .
mypy
pytest
```

Tests never touch the network: they use `httpx.MockTransport` and preview mode.

## License

[MIT](LICENSE) © FomaDev. The Berthe-Mikro model itself is developed in
[fomadev/berthe](https://github.com/fomadev/berthe) under its own licence.

---

## Résumé en français

`berthe` est le SDK Python officiel de l'API Berthe (Lingala, Swahili, Kikongo, Tshiluba,
français, anglais). Installez-le, puis appelez `Berthe().chat(messages=[...], lang="ln")`.
Tant que l'API publique n'est pas en ligne, le client fonctionne en **mode aperçu** : réponses
locales, déterministes et marquées `preview=True`. Définissez `BERTHE_API_URL` et une clé
`sk-berthe-live-…` dans `BERTHE_API_KEY` pour passer en mode réel. Le format est compatible
OpenAI ; `lang`, `tools` et `rags` sont des extensions Berthe, rétrocompatibles OpenAI.
Documentation complète : [berthe-docs](https://github.com/bertheai/berthe-docs).
