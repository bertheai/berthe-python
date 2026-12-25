from __future__ import annotations

import httpx
import pytest

from berthe import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthError,
    BadRequestError,
    Berthe,
    BertheError,
    NotFoundError,
    RateLimitError,
)
from conftest import BASE_URL, LIVE_KEY, completion_body, mock_client

USER = [{"role": "user", "content": "Mbote"}]


def error(status: int, message: str = "boom", **headers: str) -> httpx.Response:
    body = {"error": {"message": message, "type": "test_error", "code": "E1"}}
    return httpx.Response(status, json=body, headers=headers)


def client_for(handler, retries: int = 0) -> Berthe:  # type: ignore[no-untyped-def]
    return Berthe(
        api_key=LIVE_KEY, base_url=BASE_URL, max_retries=retries, http_client=mock_client(handler)
    )


@pytest.mark.parametrize(
    ("status", "exc"),
    [
        (400, BadRequestError),
        (401, AuthError),
        (403, AuthError),
        (404, NotFoundError),
        (429, RateLimitError),
        (500, APIError),
        (503, APIError),
        (418, APIError),
    ],
)
def test_status_codes_map_to_typed_errors(status: int, exc: type[BertheError]) -> None:
    client = client_for(lambda _r: error(status, "nope"))
    with pytest.raises(exc) as info:
        client.chat(messages=USER)
    err = info.value
    assert isinstance(err, BertheError)
    assert err.status_code == status
    assert err.message == "nope"
    assert err.type == "test_error"
    assert err.code == "E1"


def test_rate_limit_exposes_retry_after() -> None:
    client = client_for(lambda _r: error(429, **{"retry-after": "7"}))
    with pytest.raises(RateLimitError) as info:
        client.chat(messages=USER)
    assert info.value.retry_after == 7.0


def test_non_json_error_body() -> None:
    client = client_for(lambda _r: httpx.Response(502, text="Bad gateway"))
    with pytest.raises(APIError, match="Bad gateway"):
        client.chat(messages=USER)


def test_retries_then_succeeds_on_429_and_5xx() -> None:
    responses = iter([error(429), error(503), httpx.Response(200, json=completion_body())])
    calls: list[int] = []

    def handler(_r: httpx.Request) -> httpx.Response:
        calls.append(1)
        return next(responses)

    assert client_for(handler, retries=3).chat(messages=USER).text == "Mbote!"
    assert len(calls) == 3


def test_does_not_retry_client_errors() -> None:
    calls: list[int] = []

    def handler(_r: httpx.Request) -> httpx.Response:
        calls.append(1)
        return error(400)

    with pytest.raises(BadRequestError):
        client_for(handler, retries=3).chat(messages=USER)
    assert len(calls) == 1


def test_gives_up_after_max_retries() -> None:
    calls: list[int] = []

    def handler(_r: httpx.Request) -> httpx.Response:
        calls.append(1)
        return error(500)

    with pytest.raises(APIError):
        client_for(handler, retries=2).chat(messages=USER)
    assert len(calls) == 3


def test_network_errors_become_connection_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(APIConnectionError):
        client_for(handler, retries=1).chat(messages=USER)


def test_timeouts_become_timeout_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(APITimeoutError):
        client_for(handler).chat(messages=USER)


def test_error_message_never_contains_the_key() -> None:
    client = client_for(lambda _r: error(401, "invalid key"))
    with pytest.raises(AuthError) as info:
        client.chat(messages=USER)
    assert LIVE_KEY not in str(info.value)
