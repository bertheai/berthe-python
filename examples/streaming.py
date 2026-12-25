"""Streaming: print the answer as it is generated.

python examples/streaming.py
"""

from berthe import Berthe


def main() -> None:
    with (
        Berthe() as client,
        client.chat(
            messages=[{"role": "user", "content": "Habari! Niambie kuhusu Kinshasa."}],
            lang="sw",
            stream=True,
        ) as stream,
    ):
        for chunk in stream:
            print(chunk.delta, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
