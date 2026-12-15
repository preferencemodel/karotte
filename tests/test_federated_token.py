import threading
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import litellm
import litellm.exceptions
import pytest
from pytest_httpx import HTTPXMock

from karotte import federated_token
from karotte.agents.builtin_source import BuiltinSource
from karotte.federated_token import (
    NOTHING_TO_RENEW_RETRY_SECONDS,
    REFRESH_MARGIN_SECONDS,
    RETRY_SECONDS,
)
from karotte.judges.rubric_judge import RubricJudge
from karotte.schemas.chat import Message
from karotte.schemas.evaluation_run_config import EvaluationRunConfig
from karotte.schemas.http_mcp_server_config import HttpMcpServerConfig
from karotte.schemas.transcript import AnswersSubmittedEvent, Transcript

BACKEND = "https://backend.example"
STARTED_WITH = "sk-ant-oat01-started-with"
URL = f"{BACKEND}/api/internal/model_token?run_id=run-1&purpose=model"
NOW = 1_800_000_000.0


class Clock:
    def __init__(self) -> None:
        self.now: float = NOW

    def time(self) -> float:
        return self.now


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(federated_token, "time", types.SimpleNamespace(time=clock.time))
    return clock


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


def _lease() -> Any:
    return federated_token._leases[STARTED_WITH]  # pyright: ignore[reportPrivateUsage]


def _token(name: str, expires_at: float) -> dict[str, object]:
    return {"token": f"sk-ant-oat01-{name}", "expires_at": expires_at}


def test_a_registered_token_is_replaced_by_the_backends(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url=URL,
        match_headers={"Authorization": "Bearer backend-bearer"},
        json=_token("new", NOW + 3600),
    )
    _register()

    assert federated_token.current(STARTED_WITH) == "sk-ant-oat01-new"
    assert _lease().refresh_at == NOW + 3600 - REFRESH_MARGIN_SECONDS


def test_the_backend_is_asked_again_only_near_expiry(
    httpx_mock: HTTPXMock, clock: Clock
) -> None:
    httpx_mock.add_response(url=URL, json=_token("a", NOW + 3600))
    httpx_mock.add_response(url=URL, json=_token("b", NOW + 7200))
    _register()

    assert federated_token.current(STARTED_WITH) == "sk-ant-oat01-a"
    clock.now = NOW + 3600 - REFRESH_MARGIN_SECONDS - 1
    assert federated_token.current(STARTED_WITH) == "sk-ant-oat01-a"
    assert len(httpx_mock.get_requests()) == 1
    clock.now += 1
    assert federated_token.current(STARTED_WITH) == "sk-ant-oat01-b"


def test_a_token_inside_the_margin_is_used_and_asked_for_again_soon(
    httpx_mock: HTTPXMock,
) -> None:
    httpx_mock.add_response(url=URL, json=_token("a", NOW + 120))
    _register()

    assert federated_token.current(STARTED_WITH) == "sk-ant-oat01-a"
    assert _lease().refresh_at == NOW + RETRY_SECONDS


@pytest.mark.parametrize(
    "status_code", [404, 503], ids=["nothing to renew", "backend down"]
)
def test_the_run_keeps_its_token_when_the_backend_has_none(
    httpx_mock: HTTPXMock, status_code: int
) -> None:
    """A 404 (an older backend, or a key it cannot renew) waits longer than a
    failed request before asking again; neither drops the token."""
    httpx_mock.add_response(url=URL, status_code=status_code)
    _register()

    assert federated_token.current(STARTED_WITH) == STARTED_WITH
    assert federated_token.current(STARTED_WITH) == STARTED_WITH
    assert len(httpx_mock.get_requests()) == 1
    wait = NOTHING_TO_RENEW_RETRY_SECONDS if status_code == 404 else RETRY_SECONDS
    assert _lease().refresh_at == NOW + wait


def test_a_404_is_asked_about_again_later(httpx_mock: HTTPXMock, clock: Clock) -> None:
    httpx_mock.add_response(url=URL, status_code=404)
    httpx_mock.add_response(url=URL, json=_token("a", NOW + 2 * 3600))
    _register()

    assert federated_token.current(STARTED_WITH) == STARTED_WITH
    clock.now += NOTHING_TO_RENEW_RETRY_SECONDS
    assert federated_token.current(STARTED_WITH) == "sk-ant-oat01-a"


@pytest.mark.parametrize(
    "body",
    [
        ["not", "an", "object"],
        {"expires_at": NOW + 3600},
        {"token": "", "expires_at": NOW + 3600},
        {"token": "sk-ant-api03-a-regular-key", "expires_at": NOW + 3600},
        {"token": 7, "expires_at": NOW + 3600},
        {"token": "sk-ant-oat01-a"},
        {"token": "sk-ant-oat01-a", "expires_at": "soon"},
        {"token": "sk-ant-oat01-a", "expires_at": True},
        {"token": "sk-ant-oat01-a", "expires_at": NOW - 1},
        {"token": "sk-ant-oat01-a", "expires_at": NOW},
        {"token": "sk-ant-oat01-a", "expires_at": NOW + 3 * 24 * 3600},
    ],
)
def test_an_answer_that_is_not_a_live_token_is_ignored(
    httpx_mock: HTTPXMock, body: object
) -> None:
    httpx_mock.add_response(url=URL, json=body)
    _register()

    assert federated_token.current(STARTED_WITH) == STARTED_WITH
    assert _lease().refresh_at == NOW + RETRY_SECONDS


def test_an_answer_that_is_not_json_is_ignored(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url=URL, text="<html>")
    _register()

    assert federated_token.current(STARTED_WITH) == STARTED_WITH
    assert _lease().refresh_at == NOW + RETRY_SECONDS


def test_an_unreachable_backend_keeps_the_token(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_exception(httpx.ConnectError("refused"), url=URL)
    _register()

    assert federated_token.current(STARTED_WITH) == STARTED_WITH
    assert _lease().refresh_at == NOW + RETRY_SECONDS


def test_a_hung_backend_gives_up_at_the_deadline(
    httpx_mock: HTTPXMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()

    def hang(request: httpx.Request) -> httpx.Response:
        del request
        _ = release.wait(10)
        return httpx.Response(404)

    httpx_mock.add_callback(hang, url=URL)
    monkeypatch.setattr(federated_token, "_REQUEST_DEADLINE_SECONDS", 0.1)
    _register()

    try:
        assert federated_token.current(STARTED_WITH) == STARTED_WITH
        assert not _lease().lock.locked()
    finally:
        release.set()


@pytest.mark.parametrize("token_file", ["missing", "a-directory"])
def test_without_a_readable_backend_token_nothing_is_asked(
    httpx_mock: HTTPXMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    token_file: str,
) -> None:
    if token_file == "a-directory":
        (tmp_path / token_file).mkdir()
    monkeypatch.setenv("KAROTTE_BACKEND_TOKEN_PATH", str(tmp_path / token_file))
    _register()

    assert federated_token.current(STARTED_WITH) == STARTED_WITH
    assert httpx_mock.get_requests() == []
    assert _lease().refresh_at == NOW + NOTHING_TO_RENEW_RETRY_SECONDS


def test_a_malformed_backend_uri_keeps_the_token() -> None:
    federated_token.register(
        STARTED_WITH, "model", backend_uri="http://[::1", run_id="run-1"
    )

    assert federated_token.current(STARTED_WITH) == STARTED_WITH
    assert _lease().refresh_at == NOW + RETRY_SECONDS


def test_concurrent_callers_share_one_request(httpx_mock: HTTPXMock) -> None:
    started, release = threading.Event(), threading.Event()

    def slow(request: httpx.Request) -> httpx.Response:
        del request
        started.set()
        _ = release.wait(10)
        return httpx.Response(200, json=_token("a", NOW + 3600))

    httpx_mock.add_callback(slow, url=URL)
    _register()
    seen: list[str | None] = []
    threads = [
        threading.Thread(
            target=lambda: seen.append(federated_token.current(STARTED_WITH))
        )
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    assert started.wait(10)
    release.set()
    for thread in threads:
        thread.join(10)

    assert seen == ["sk-ant-oat01-a"] * 4
    assert len(httpx_mock.get_requests()) == 1


def test_a_refused_token_is_renewed_at_once(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url=URL, json=_token("a", NOW + 3600))
    httpx_mock.add_response(url=URL, json=_token("b", NOW + 3600))
    _register()
    assert federated_token.current(STARTED_WITH) == "sk-ant-oat01-a"

    assert federated_token.renew_now(STARTED_WITH, "sk-ant-oat01-a")
    assert federated_token.current(STARTED_WITH) == "sk-ant-oat01-b"


def test_a_refusal_of_an_older_token_asks_nothing(httpx_mock: HTTPXMock) -> None:
    """Another caller already replaced the refused token."""
    httpx_mock.add_response(url=URL, json=_token("a", NOW + 3600))
    _register()
    assert federated_token.current(STARTED_WITH) == "sk-ant-oat01-a"

    assert not federated_token.renew_now(STARTED_WITH, STARTED_WITH)
    assert not federated_token.renew_now("sk-ant-api03-unregistered", "x")
    assert federated_token.current(STARTED_WITH) == "sk-ant-oat01-a"
    assert len(httpx_mock.get_requests()) == 1


def test_a_trailing_slash_on_the_backend_uri_is_ignored(
    httpx_mock: HTTPXMock,
) -> None:
    httpx_mock.add_response(url=URL, json=_token("new", NOW + 3600))
    federated_token.register(
        STARTED_WITH, "model", backend_uri=f"{BACKEND}/", run_id="run-1"
    )

    assert federated_token.current(STARTED_WITH) == "sk-ant-oat01-new"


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
    httpx_mock.add_response(url=URL, json=_token("a", NOW + 3600))
    _register()

    assert await federated_token.acurrent(STARTED_WITH) == "sk-ant-oat01-a"
    assert await federated_token.acurrent(STARTED_WITH) == "sk-ant-oat01-a"
    assert len(httpx_mock.get_requests()) == 1


def _auth_error() -> litellm.exceptions.AuthenticationError:
    return litellm.exceptions.AuthenticationError(
        message="invalid token", model="claude-haiku-5-5", llm_provider="anthropic"
    )


@pytest.mark.asyncio
async def test_the_builtin_agent_retries_a_refused_token_with_a_new_one(
    httpx_mock: HTTPXMock,
) -> None:
    httpx_mock.add_response(url=URL, json=_token("a", NOW + 3600))
    httpx_mock.add_response(url=URL, json=_token("b", NOW + 3600))
    _register()
    config = EvaluationRunConfig(
        run_id="run-1",
        task_id="task",
        model="claude-haiku-5-5",
        model_api_key=STARTED_WITH,
        mcp_server_config=HttpMcpServerConfig(host="0.0.0.0", port=8080),
        transcript_file="",
    )
    sent: list[str] = []

    async def acompletion(**kwargs: Any) -> Any:
        sent.append(kwargs["api_key"])
        if len(sent) == 1:
            raise _auth_error()
        raise litellm.exceptions.BadRequestError(
            message="stop here", model="m", llm_provider="anthropic"
        )

    with (
        patch("litellm.acompletion", side_effect=acompletion),
        patch("karotte.agents.builtin_source._retry_wait", return_value=0),
        pytest.raises(litellm.exceptions.BadRequestError),
    ):
        async for _ in BuiltinSource(config).collect(
            [Message(role="user", content="Hello")], []
        ):
            pass

    assert sent == ["sk-ant-oat01-a", "sk-ant-oat01-b"]


def test_the_rubric_judge_retries_a_refused_token_with_a_new_one(
    httpx_mock: HTTPXMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    httpx_mock.add_response(url=URL, json=_token("a", NOW + 3600))
    httpx_mock.add_response(url=URL, json=_token("b", NOW + 3600))
    _register()
    sleeps: list[float] = []
    monkeypatch.setattr("karotte.judges.rubric_judge.time.sleep", sleeps.append)
    reply = litellm.ModelResponse(
        choices=[{"message": {"role": "assistant", "content": "YES\nmet"}}]
    )
    sent: list[str] = []

    def completion(**kwargs: Any) -> Any:
        sent.append(kwargs["api_key"])
        if len(sent) == 1:
            raise _auth_error()
        return reply

    judge = RubricJudge(
        rubric=[{"criterion": "c", "weight": 1.0}],
        model="claude-haiku-5-5",
        api_key=STARTED_WITH,
    )
    transcript = Transcript(run_id="run-1")
    transcript.events.append(AnswersSubmittedEvent(answers={"response": "Hello"}))
    with patch("litellm.completion", side_effect=completion):
        _ = judge.evaluate(transcript)

    assert sent == ["sk-ant-oat01-a", "sk-ant-oat01-b"]


def test_secondary_rubric_judge_in_default_api_keys_renews_federated_token(
    httpx_mock: HTTPXMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge_url = URL.replace("purpose=model", "purpose=judge")
    httpx_mock.add_response(url=judge_url, json=_token("a", NOW + 3600))
    httpx_mock.add_response(url=judge_url, json=_token("b", NOW + 3600))
    monkeypatch.setattr(RubricJudge, "default_model", "openai/gpt-5.5")
    monkeypatch.setattr(
        RubricJudge, "default_models", ("openai/gpt-5.5", "claude-haiku-5-5")
    )
    monkeypatch.setattr(RubricJudge, "default_api_key", "sk-oai")
    monkeypatch.setattr(
        RubricJudge,
        "default_api_keys",
        {"openai/gpt-5.5": "sk-oai", "claude-haiku-5-5": STARTED_WITH},
    )
    federated_token.register(STARTED_WITH, "judge", backend_uri=BACKEND, run_id="run-1")
    sleeps: list[float] = []
    monkeypatch.setattr("karotte.judges.rubric_judge.time.sleep", sleeps.append)
    reply = litellm.ModelResponse(
        choices=[{"message": {"role": "assistant", "content": "YES\nmet"}}]
    )
    sent: list[str] = []

    def completion(**kwargs: Any) -> Any:
        sent.append(kwargs["api_key"])
        if len(sent) == 1:
            raise _auth_error()
        return reply

    judge = RubricJudge(
        rubric=[{"criterion": "c", "weight": 1.0}],
        model="claude-haiku-5-5",
    )
    transcript = Transcript(run_id="run-1")
    transcript.events.append(AnswersSubmittedEvent(answers={"response": "Hello"}))
    with patch("litellm.completion", side_effect=completion):
        _ = judge.evaluate(transcript)

    assert sent == ["sk-ant-oat01-a", "sk-ant-oat01-b"]
