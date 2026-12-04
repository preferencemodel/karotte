import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from pytest_httpx import HTTPXMock

from karotte import federated_token
from karotte.federated_token import REFRESH_MARGIN_SECONDS, RETRY_SECONDS

BACKEND = "https://backend.example"
STARTED_WITH = "sk-ant-oat01-started-with"
URL = f"{BACKEND}/api/internal/model_token?run_id=run-1&purpose=model"


@pytest.fixture(autouse=True)
def _leases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    token_file = tmp_path / "token"
    _ = token_file.write_text("backend-bearer\n")
    monkeypatch.setenv("KAROTTE_BACKEND_TOKEN_PATH", str(token_file))
    federated_token.reset()
    yield
    federated_token.reset()


def _register(value: str = STARTED_WITH) -> None:
    federated_token.register(value, "model", backend_uri=BACKEND, run_id="run-1")


def test_a_registered_token_is_replaced_by_the_backends(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url=URL,
        match_headers={"Authorization": "Bearer backend-bearer"},
        json={"token": "sk-ant-oat01-new", "expires_at": time.time() + 3600},
    )
    _register()

    assert federated_token.current(STARTED_WITH) == "sk-ant-oat01-new"


def test_the_backend_is_asked_again_only_near_expiry(httpx_mock: HTTPXMock) -> None:
    """One request per token: the next one goes out within the margin."""
    httpx_mock.add_response(
        url=URL, json={"token": "sk-ant-oat01-a", "expires_at": time.time() + 3600}
    )
    _register()

    assert federated_token.current(STARTED_WITH) == "sk-ant-oat01-a"
    assert federated_token.current(STARTED_WITH) == "sk-ant-oat01-a"
    assert len(httpx_mock.get_requests()) == 1


def test_a_token_inside_the_margin_is_replaced(httpx_mock: HTTPXMock) -> None:
    now = time.time()
    httpx_mock.add_response(
        url=URL,
        json={"token": "sk-ant-oat01-a", "expires_at": now + REFRESH_MARGIN_SECONDS},
    )
    httpx_mock.add_response(
        url=URL, json={"token": "sk-ant-oat01-b", "expires_at": now + 3600}
    )
    _register()

    assert federated_token.current(STARTED_WITH) == "sk-ant-oat01-a"
    # The clock reaches the refresh time.
    federated_token._leases[STARTED_WITH].refresh_at = 0  # pyright: ignore[reportPrivateUsage]
    assert federated_token.current(STARTED_WITH) == "sk-ant-oat01-b"


def test_a_backend_without_the_endpoint_keeps_the_starting_token(
    httpx_mock: HTTPXMock,
) -> None:
    """An older backend answers 404: the run goes on as before, asking once."""
    httpx_mock.add_response(url=URL, status_code=404)
    _register()

    assert federated_token.current(STARTED_WITH) == STARTED_WITH
    assert federated_token.current(STARTED_WITH) == STARTED_WITH
    assert len(httpx_mock.get_requests()) == 1


def test_a_failed_request_keeps_the_token_and_retries_later(
    httpx_mock: HTTPXMock,
) -> None:
    httpx_mock.add_response(url=URL, status_code=503)
    _register()

    before = time.time()
    assert federated_token.current(STARTED_WITH) == STARTED_WITH
    assert federated_token._leases[STARTED_WITH].refresh_at >= before + RETRY_SECONDS  # pyright: ignore[reportPrivateUsage]


def test_without_a_backend_token_nothing_is_asked(
    httpx_mock: HTTPXMock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("KAROTTE_BACKEND_TOKEN_PATH", str(tmp_path / "missing"))
    _register()

    assert federated_token.current(STARTED_WITH) == STARTED_WITH
    assert httpx_mock.get_requests() == []


@pytest.mark.parametrize(
    ("value", "backend_uri"),
    [
        ("sk-ant-api03-a-regular-key", BACKEND),
        (STARTED_WITH, None),
    ],
)
def test_only_federated_tokens_with_a_backend_are_kept_fresh(
    httpx_mock: HTTPXMock, value: str, backend_uri: str | None
) -> None:
    federated_token.register(value, "model", backend_uri=backend_uri, run_id="run-1")

    assert federated_token.current(value) == value
    assert httpx_mock.get_requests() == []


@pytest.mark.asyncio
async def test_acurrent_returns_the_cached_token_without_asking(
    httpx_mock: HTTPXMock,
) -> None:
    httpx_mock.add_response(
        url=URL, json={"token": "sk-ant-oat01-a", "expires_at": time.time() + 3600}
    )
    _register()

    assert await federated_token.acurrent(STARTED_WITH) == "sk-ant-oat01-a"
    assert await federated_token.acurrent(STARTED_WITH) == "sk-ant-oat01-a"
    assert len(httpx_mock.get_requests()) == 1
