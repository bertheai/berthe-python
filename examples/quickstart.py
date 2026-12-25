"""Quickstart: one chat completion.

Runs offline in preview mode until BERTHE_API_URL and a live BERTHE_API_KEY are set.

    python examples/quickstart.py
"""

from berthe import Berthe, BertheError


def main() -> None:
    client = Berthe()
    print(f"mode: {client.mode}")
    try:
        response = client.chat(
            messages=[
                {"role": "system", "content": "Tu es Berthe, une assistante utile."},
                {"role": "user", "content": "Mbote! Olobaka minoko nini?"},
            ],
            lang="ln",
        )
    except BertheError as exc:
        raise SystemExit(f"error: {exc}") from exc
    print(response.text)
    print(f"tokens: {response.usage.total_tokens} | preview: {response.preview}")


if __name__ == "__main__":
    main()
