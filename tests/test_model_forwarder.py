"""The loopback forwarder a CLI agent reaches its model provider through."""

import asyncio
import gzip
import json
import logging
import math
import socket
import zlib
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import patch

import aiohttp
import pytest
import pytest_asyncio
from aiohttp import web
from loguru import logger
from yarl import URL

if TYPE_CHECKING:
    from google.auth.credentials import Credentials

from karotte import federated_token
from karotte.model_forwarder import (
    GeminiForwarder,
    ModelForwarder,
    MuseForwarder,
    VertexForwarder,
    _error_text,  # pyright: ignore[reportPrivateUsage]
    vertex_forwarder,
)

_KEY = "sk-real"


async def _echo(request: web.Request) -> web.Response:
    return web.json_response(
        {
            "method": request.method,
            "path_qs": request.rel_url.path_qs,
            "authorization": request.headers.get("Authorization"),
            "x_api_key": request.headers.get("x-api-key"),
            "goog_api_key": request.headers.get("x-goog-api-key"),
            "user_project": request.headers.get("x-goog-user-project"),
            "custom": request.headers.get("x-custom"),
            "body": (await request.read()).decode(),
        },
        status=201,
    )


async def _echo_request(request: web.Request) -> web.Response:
    """As ``_echo``, with every header the upstream was sent."""
    return web.json_response(
        {
            "path_qs": request.rel_url.path_qs,
            "authorization": request.headers.get("Authorization"),
            "goog_api_key": request.headers.get("x-goog-api-key"),
            "user_project": request.headers.get("x-goog-user-project"),
            "headers": {k.lower(): v for k, v in request.headers.items()},
            "body": (await request.read()).decode(),
        },
        status=201,
    )


async def _method_override(request: web.Request) -> web.Response:
    return web.json_response(request.headers.get("X-HTTP-Method-Override"))


async def _accept_encoding(request: web.Request) -> web.Response:
    return web.json_response(request.headers.get("Accept-Encoding"))


async def _echo_body(request: web.Request) -> web.Response:
    headers = {}
    if encoding := request.headers.get("Content-Encoding"):
        headers["Content-Encoding"] = encoding
    return web.Response(body=await request.read(), headers=headers)


async def _rate_limited(request: web.Request) -> web.Response:
    del request
    return web.json_response({"error": "slow down"}, status=429)


async def _rate_limited_gzip(request: web.Request) -> web.Response:
    del request
    return web.Response(
        body=gzip.compress(b'{"error": "slow down"}'),
        status=429,
        headers={"Content-Encoding": "gzip", "Content-Type": "application/json"},
    )


async def _endless(request: web.Request) -> web.StreamResponse:
    response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await response.prepare(request)
    try:
        while True:
            await response.write(b"data: x\n\n")
            await asyncio.sleep(0.01)
    except ConnectionResetError:
        # The forwarder hung up after its agent did.
        return response


async def _stream(request: web.Request) -> web.StreamResponse:
    response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await response.prepare(request)
    for i in range(3):
        await response.write(f"data: {i}\n\n".encode())
    await response.write_eof()
    return response


@pytest_asyncio.fixture
async def upstream() -> AsyncIterator[str]:
    app = web.Application()
    app.router.add_route("*", "/v1/echo", _echo)
    app.router.add_post("/v1/echo-body", _echo_body)
    app.router.add_get("/v1/accept-encoding", _accept_encoding)
    app.router.add_post("/v1/method-override", _method_override)
    app.router.add_post("/v1/limited", _rate_limited)
    app.router.add_post("/v1/limited-gzip", _rate_limited_gzip)
    app.router.add_route("*", "/v1beta/{tail:.*}", _echo)
    app.router.add_route("*", "/v1/projects/{tail:.*}", _echo_request)
    app.router.add_get("/v1/stream", _stream)
    app.router.add_get("/v1/endless", _endless)
    runner = web.AppRunner(app, auto_decompress=False)
    await runner.setup()
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    await web.SockSite(runner, sock).start()
    yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    await runner.cleanup()


@pytest_asyncio.fixture
async def forwarder(upstream: str) -> AsyncIterator[ModelForwarder]:
    forwarder = ModelForwarder(upstream, _KEY)
    _ = await forwarder.start()
    yield forwarder
    await forwarder.stop()


async def _post_through(
    handler: Callable[[web.Request], Awaitable[web.Response]], api_key: str
) -> int:
    """POST ``{}`` through a forwarder with ``api_key`` to an upstream that
    answers with ``handler``; the status the agent gets."""
    app = web.Application()
    app.router.add_post("/v1/messages", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    await web.SockSite(runner, sock).start()
    forwarder = ModelForwarder(f"http://127.0.0.1:{sock.getsockname()[1]}", api_key)
    _ = await forwarder.start()
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{forwarder.url}/v1/messages", data=b"{}"
            ) as response:
                return response.status
    finally:
        await forwarder.stop()
        await runner.cleanup()


class TestModelForwarder:
    @pytest.mark.asyncio
    async def test_listens_on_loopback(self, forwarder: ModelForwarder):
        assert forwarder.url.startswith("http://127.0.0.1:")

    @pytest.mark.asyncio
    async def test_relays_the_newest_federated_token(self, upstream: str):
        """A federated token the backend issued again goes upstream in place of
        the one the forwarder was made with."""
        federated_token.reset()
        federated_token.register(
            "sk-ant-oat01-old", "model", backend_uri="https://b.example", run_id="r"
        )
        lease = federated_token._leases["sk-ant-oat01-old"]  # pyright: ignore[reportPrivateUsage]
        lease.value, lease.refresh_at = "sk-ant-oat01-new", math.inf
        forwarder = ModelForwarder(upstream, "sk-ant-oat01-old")
        _ = await forwarder.start()
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{forwarder.url}/v1/echo") as response:
                    seen = await response.json()
        finally:
            await forwarder.stop()
            federated_token.reset()
        assert seen["authorization"] == "Bearer sk-ant-oat01-new"

    @pytest.mark.asyncio
    async def test_a_refused_federated_token_is_renewed_and_sent_again(self):
        """A 401 for the newest token asks for another and repeats the request,
        body included; the agent sees only the second answer."""
        seen: list[tuple[str | None, str]] = []

        async def refuse_first(request: web.Request) -> web.Response:
            seen.append((request.headers.get("Authorization"), await request.text()))
            return web.json_response({}, status=401 if len(seen) == 1 else 200)

        federated_token.reset()
        federated_token.register(
            "sk-ant-oat01-old", "model", backend_uri="https://b.example", run_id="r"
        )
        lease = federated_token._leases["sk-ant-oat01-old"]  # pyright: ignore[reportPrivateUsage]
        lease.value, lease.refresh_at = "sk-ant-oat01-a", math.inf

        def renew(_lease: object) -> None:
            lease.value, lease.refresh_at = "sk-ant-oat01-b", math.inf

        try:
            with patch("karotte.federated_token._refresh", renew):
                status = await _post_through(refuse_first, "sk-ant-oat01-old")
        finally:
            federated_token.reset()
        assert status == 200
        assert seen == [
            ("Bearer sk-ant-oat01-a", "{}"),
            ("Bearer sk-ant-oat01-b", "{}"),
        ]

    @pytest.mark.asyncio
    async def test_a_401_for_a_plain_key_is_passed_on(self):
        calls: list[str | None] = []

        async def refuse(request: web.Request) -> web.Response:
            calls.append(request.headers.get("Authorization"))
            return web.json_response({}, status=401)

        assert await _post_through(refuse, _KEY) == 401
        assert calls == [f"Bearer {_KEY}"]

    @pytest.mark.asyncio
    async def test_relays_with_the_real_key(self, forwarder: ModelForwarder):
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{forwarder.url}/v1/echo?a=1",
                data=b'{"model": "m"}',
                headers={
                    "Authorization": "Bearer model_api_key",
                    "x-api-key": "model_api_key",
                    "x-custom": "kept",
                },
            ) as response:
                assert response.status == 201
                seen = await response.json()
        assert seen == {
            "method": "POST",
            "path_qs": "/v1/echo?a=1",
            "authorization": f"Bearer {_KEY}",
            "x_api_key": None,
            "goog_api_key": None,
            "user_project": None,
            "custom": "kept",
            "body": '{"model": "m"}',
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("encoding", "compress"),
        [(None, bytes), ("gzip", gzip.compress), ("deflate", zlib.compress)],
        ids=["plain", "gzip", "deflate"],
    )
    @pytest.mark.parametrize("chunked", [False, True])
    async def test_preserves_request_body_and_encoding(
        self,
        forwarder: ModelForwarder,
        encoding: str | None,
        compress: Callable[[bytes], bytes],
        chunked: bool,
    ):
        body = compress(b'{"model": "m", "messages": []}')
        headers = {"Content-Type": "application/json"}
        if encoding is not None:
            headers["Content-Encoding"] = encoding

        async def chunks() -> AsyncIterator[bytes]:
            for i in range(0, len(body), 3):
                yield body[i : i + 3]

        async with aiohttp.ClientSession(auto_decompress=False) as session:
            async with session.post(
                f"{forwarder.url}/v1/echo-body",
                data=chunks() if chunked else body,
                headers=headers,
            ) as response:
                assert response.status == 200
                assert response.headers.get("Content-Encoding") == encoding
                assert await response.read() == body

    @pytest.mark.asyncio
    async def test_streams_server_sent_events(self, forwarder: ModelForwarder):
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{forwarder.url}/v1/stream") as response:
                assert response.headers["Content-Type"] == "text/event-stream"
                body = await response.text()
        assert body == "data: 0\n\ndata: 1\n\ndata: 2\n\n"

    @pytest.mark.asyncio
    async def test_agent_hanging_up_mid_stream_is_not_an_error(
        self, forwarder: ModelForwarder, caplog: pytest.LogCaptureFixture
    ):
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{forwarder.url}/v1/endless") as response:
                _ = await response.content.readany()
            await asyncio.sleep(0.2)
            async with session.get(f"{forwarder.url}/v1/stream") as response:
                assert response.status == 200
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("sent", [None, "br"])
    async def test_asks_upstream_only_for_the_agents_encodings(
        self, forwarder: ModelForwarder, sent: str | None
    ):
        headers = {} if sent is None else {"Accept-Encoding": sent}
        async with aiohttp.ClientSession(
            skip_auto_headers=("Accept-Encoding",)
        ) as session:
            async with session.get(
                f"{forwarder.url}/v1/accept-encoding", headers=headers
            ) as response:
                assert await response.json() == sent

    @pytest.mark.asyncio
    async def test_passes_upstream_errors_through(self, forwarder: ModelForwarder):
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{forwarder.url}/v1/missing") as response:
                assert response.status == 404

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["/v1/limited", "/v1/limited-gzip"])
    async def test_logs_why_upstream_refused(
        self, forwarder: ModelForwarder, path: str
    ):
        warnings: list[str] = []
        handler = logger.add(warnings.append, level="WARNING", format="{message}")
        try:
            async with aiohttp.ClientSession(auto_decompress=False) as session:
                async with session.post(f"{forwarder.url}{path}") as response:
                    assert response.status == 429
                async with session.post(f"{forwarder.url}/v1/echo") as response:
                    assert response.status == 201
        finally:
            logger.remove(handler)
        reason = '{"error": "slow down"}'
        assert warnings == [
            f"Model forwarder: POST {path} got 429 Too Many Requests: {reason}\n"
        ]

    @pytest.mark.asyncio
    async def test_unreachable_upstream_is_a_502(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]
        sock.close()
        forwarder = ModelForwarder(f"http://127.0.0.1:{closed_port}", _KEY)
        url = await forwarder.start()
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{url}/v1/models") as response:
                    assert response.status == 502
                    assert _KEY not in await response.text()
        finally:
            await forwarder.stop()


@pytest.mark.parametrize(
    ("body", "encoding", "text"),
    [
        (b"plain", None, "plain"),
        # Without the gzip trailer, as when the log takes only the start.
        (gzip.compress(b"cut short")[:-8], "gzip", "cut short"),
        (b"not gzip", "gzip", "<8 bytes of gzip>"),
        (b"\x8b\x00", "br", "<2 bytes of br>"),
    ],
    ids=["plain", "gzip-cut-short", "not-gzip", "br"],
)
def test_error_text(body: bytes, encoding: str | None, text: str):
    assert _error_text(body, encoding) == text


class _Credentials:
    """Stands in for google-auth credentials: each refresh mints a new token."""

    def __init__(self) -> None:
        self.token: str | None = None
        self.refreshes: int = 0
        self.quota_project_id: str = "quota-project"

    @property
    def valid(self) -> bool:
        return self.token is not None

    def refresh(self, request: object) -> None:
        del request
        self.refreshes += 1
        self.token = f"token-{self.refreshes}"

    def apply(self, headers: dict[str, str]) -> None:
        headers["authorization"] = f"Bearer {self.token}"
        headers["x-goog-user-project"] = self.quota_project_id


def _as_credentials(credentials: _Credentials) -> "Credentials":
    return cast("Credentials", cast(object, credentials))


def _default(
    credentials: _Credentials, project: str | None
) -> Callable[..., tuple["Credentials", str | None]]:
    def default(scopes: list[str]) -> tuple["Credentials", str | None]:
        del scopes
        return _as_credentials(credentials), project

    return default


async def _post(url: str) -> dict[str, object]:
    async with aiohttp.ClientSession() as session:
        async with session.post(
            url,
            data=b"{}",
            headers={"x-goog-api-key": "placeholder", "Authorization": "Bearer x"},
        ) as response:
            assert response.status == 201
            return await response.json()


class TestPaths:
    """A forwarder told which paths its agent calls the model at."""

    @staticmethod
    async def _status(upstream: str, method: str, path: str) -> int:
        forwarder = ModelForwarder(upstream, _KEY, ["/v1/echo"])
        url = await forwarder.start()
        try:
            async with aiohttp.ClientSession() as session:
                async with session.request(method, f"{url}{path}") as response:
                    return response.status
        finally:
            await forwarder.stop()

    @pytest.mark.asyncio
    async def test_passes_on_a_post_to_a_path_it_was_given(self, upstream: str):
        assert await self._status(upstream, "POST", "/v1/echo?beta=true") == 201

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("method", "path"),
        [
            # The rest of the provider's API, which the key reaches too.
            ("GET", "/v1/files"),
            ("POST", "/v1/batches"),
            ("DELETE", "/v1/files/file-1"),
            # A model path, but not a call to the model.
            ("GET", "/v1/echo"),
            ("POST", "/v1/echo/123/cancel"),
            ("POST", "/v1/echo/"),
        ],
    )
    async def test_refuses_any_other_request(
        self, upstream: str, method: str, path: str
    ):
        assert await self._status(upstream, method, path) == 403

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "path", ["/v1/echo%2F..%2Ffiles", "/v1/echo/../files", "/v1//echo"]
    )
    async def test_refuses_a_path_written_to_look_like_one_it_was_given(
        self, upstream: str, path: str
    ):
        forwarder = ModelForwarder(upstream, _KEY, ["/v1/echo"])
        url = await forwarder.start()
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(URL(f"{url}{path}", encoded=True)) as response:
                    assert response.status in (403, 404)
        finally:
            await forwarder.stop()

    @pytest.mark.asyncio
    async def test_drops_a_header_that_would_have_the_post_read_as_another_method(
        self, upstream: str
    ):
        forwarder = ModelForwarder(upstream, _KEY, ["/v1/method-override"])
        url = await forwarder.start()
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{url}/v1/method-override",
                    headers={"X-HTTP-Method-Override": "DELETE"},
                ) as response:
                    assert await response.json() is None
        finally:
            await forwarder.stop()


class TestGeminiForwarder:
    @pytest.mark.asyncio
    async def test_sends_the_real_key_as_a_gemini_api_key(self, upstream: str):
        forwarder = GeminiForwarder(upstream, _KEY)
        url = await forwarder.start()
        try:
            seen = await _post(
                f"{url}/v1beta/models/gemini-3.8-flash:streamGenerateContent?alt=sse"
            )
        finally:
            await forwarder.stop()
        assert seen["goog_api_key"] == _KEY
        assert seen["authorization"] is None
        assert seen["path_qs"] == (
            "/v1beta/models/gemini-3.8-flash:streamGenerateContent?alt=sse"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("path", "body"),
        [
            # Files and cached content other runs on the key left behind.
            ("/v1beta/files", b"{}"),
            ("/v1beta/cachedContents", b"{}"),
            (
                "/v1beta/models/gemini-3.8-flash:generateContent",
                b'{"contents": [{"parts": [{"fileData": {"fileUri": "files/1"}}]}]}',
            ),
            (
                "/v1beta/models/gemini-3.8-flash:generateContent",
                b'{"cachedContent": "cachedContents/1"}',
            ),
            (
                "/v1beta/models/gemini-3.8-flash:generateContent",
                b'{"tools": [{"fileSearch": {"fileSearchStoreNames": ["s/1"]}}]}',
            ),
        ],
        ids=[
            "files",
            "cached-contents",
            "names-a-file",
            "names-cached-content",
            "names-a-file-search-store",
        ],
    )
    async def test_refuses_what_reaches_past_the_model(
        self, upstream: str, path: str, body: bytes
    ):
        """The same checks as the Vertex AI forwarder's, which the tests of
        that one cover in full."""
        forwarder = GeminiForwarder(upstream, _KEY)
        url = await forwarder.start()
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(f"{url}{path}", data=body) as response:
                    assert response.status == 403
        finally:
            await forwarder.stop()

    @pytest.mark.asyncio
    async def test_sends_a_request_of_its_own_making(self, upstream: str):
        forwarder = GeminiForwarder(upstream, _KEY)
        url = await forwarder.start()
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{url}/v1beta/models/gemini-3.8-flash:generateContent",
                    params={"alt": "json", "key": "abc", "$ct": "application/x"},
                    data=b'{ "contents" : [ ] }',
                    headers={"x-custom": "dropped", "x-goog-api-key": "placeholder"},
                ) as response:
                    seen = await response.json()
        finally:
            await forwarder.stop()
        assert seen["path_qs"] == (
            "/v1beta/models/gemini-3.8-flash:generateContent?alt=json"
        )
        assert seen["body"] == '{"contents": []}'
        assert seen["custom"] is None
        assert seen["goog_api_key"] == _KEY


class TestMuseForwarder:
    @pytest.mark.asyncio
    async def test_lists_the_runs_model_itself(self, upstream: str):
        forwarder = MuseForwarder(upstream, _KEY, "muse-spark-1.3", 128000)
        url = await forwarder.start()
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{url}/muse-code/models") as response:
                    assert response.status == 200
                    listed = await response.json()
        finally:
            await forwarder.stop()
        assert listed == {
            "object": "list",
            "data": [
                {
                    "id": "muse-spark-1.3",
                    "object": "model",
                    "metadata": {"muse-code": {"limit": {"output": 128000}}},
                }
            ],
        }

    @pytest.mark.asyncio
    async def test_relays_everything_else_with_the_real_key(self, upstream: str):
        forwarder = MuseForwarder(upstream, _KEY, "muse-spark-1.3", 128000)
        url = await forwarder.start()
        try:
            seen = await _post(f"{url}/v1/echo")
        finally:
            await forwarder.stop()
        assert seen["authorization"] == f"Bearer {_KEY}"
        assert seen["path_qs"] == "/v1/echo"

    @pytest.mark.asyncio
    async def test_given_its_agents_paths_it_still_lists_the_model_and_refuses_the_rest(
        self, upstream: str
    ):
        forwarder = MuseForwarder(
            upstream, _KEY, "muse-spark-1.3", 128000, ["/v1/echo"]
        )
        url = await forwarder.start()
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{url}/muse-code/models") as listed:
                    assert listed.status == 200
                async with session.post(f"{url}/v1/echo", data=b"{}") as passed:
                    assert passed.status == 201
                async with session.get(f"{url}/v1/files") as refused:
                    assert refused.status == 403
        finally:
            await forwarder.stop()


class TestVertexForwarder:
    @pytest.mark.asyncio
    async def test_turns_gemini_api_calls_into_vertex_calls(self, upstream: str):
        credentials = _Credentials()
        forwarder = VertexForwarder(
            "proj",
            "global",
            _as_credentials(credentials),
            upstream=upstream,
        )
        url = await forwarder.start()
        try:
            seen = await _post(
                f"{url}/v1beta/models/gemini-4-argon:streamGenerateContent?alt=sse"
            )
            _ = await _post(f"{url}/v1beta/models/gemini-4-argon:generateContent")
        finally:
            await forwarder.stop()
        assert seen["path_qs"] == (
            "/v1/projects/proj/locations/global/publishers/google/models/"
            "gemini-4-argon:streamGenerateContent?alt=sse"
        )
        assert seen["authorization"] == "Bearer token-1"
        assert seen["user_project"] == "quota-project"
        assert seen["goog_api_key"] is None
        assert credentials.refreshes == 1

    @pytest.mark.asyncio
    async def test_calls_a_substitute_for_a_model_the_agent_asks_for(
        self, upstream: str
    ):
        forwarder = VertexForwarder(
            "proj",
            "global",
            _as_credentials(_Credentials()),
            upstream=upstream,
            substitutes={"gemini-lite-preview": "gemini-3.8-flash"},
        )
        url = await forwarder.start()
        try:
            swapped = await _post(
                f"{url}/v1beta/models/gemini-lite-preview:generateContent"
            )
            kept = await _post(f"{url}/v1beta/models/gemini-4-argon:generateContent")
        finally:
            await forwarder.stop()
        models = "/v1/projects/proj/locations/global/publishers/google/models"
        assert swapped["path_qs"] == f"{models}/gemini-3.8-flash:generateContent"
        assert kept["path_qs"] == f"{models}/gemini-4-argon:generateContent"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("DELETE", "/v1/projects/other/locations/global/endpoints/1"),
            ("POST", "/v1/projects/other/locations/global/customJobs"),
            ("GET", "/v1beta/models"),
            ("GET", "/v1beta/models/gemini-4-argon:generateContent"),
            ("POST", "/v1beta/models/gemini-4-argon:predict"),
            ("POST", "/v1beta/models/a/b:generateContent"),
            ("POST", "/v1beta/models/..:generateContent"),
            ("POST", "/v1beta/models/..%2F..%2Fendpoints%2F1:generateContent"),
        ],
    )
    async def test_refuses_anything_but_generating_content(
        self, upstream: str, method: str, path: str
    ):
        credentials = _Credentials()
        forwarder = VertexForwarder(
            "proj", "global", _as_credentials(credentials), upstream=upstream
        )
        url = await forwarder.start()
        try:
            async with aiohttp.ClientSession() as session:
                async with session.request(
                    method, URL(f"{url}{path}", encoded=True)
                ) as response:
                    assert response.status == 403
        finally:
            await forwarder.stop()
        assert credentials.refreshes == 0

    @staticmethod
    async def _send(
        upstream: str,
        body: bytes,
        *,
        query: str = "",
        headers: Mapping[str, str] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Post ``body`` through a forwarder; the status and, when it was
        passed on, what the upstream was sent."""
        forwarder = VertexForwarder(
            "proj", "global", _as_credentials(_Credentials()), upstream=upstream
        )
        url = await forwarder.start()
        try:
            async with aiohttp.ClientSession(auto_decompress=False) as session:
                async with session.post(
                    f"{url}/v1beta/models/gemini-4-argon:generateContent{query}",
                    data=body,
                    headers=headers,
                ) as response:
                    sent = await response.json() if response.status == 201 else {}
                    return response.status, sent
        finally:
            await forwarder.stop()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "request_body",
        [
            {"contents": [{"parts": [{"fileData": {"fileUri": "gs://bucket/o"}}]}]},
            {"contents": [{"parts": [{"file_data": {"file_uri": "gs://bucket/o"}}]}]},
            {"contents": [{"parts": [{"FILE_DATA": {"fileUri": "gs://bucket/o"}}]}]},
            {"contents": [{"parts": [{"fileData": {"fileUri": "https://storage/o"}}]}]},
            {"systemInstruction": {"parts": [{"fileData": {"fileUri": "gs://b/o"}}]}},
            {
                "contents": [
                    {
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": "f",
                                    "parts": [{"fileData": {"fileUri": "gs://b/o"}}],
                                }
                            }
                        ]
                    }
                ]
            },
            {"cachedContent": "projects/proj/locations/global/cachedContents/1"},
            {"tools": [{"retrieval": {"vertexAiSearch": {"datastore": "d"}}}]},
            {"tools": [{"fileSearch": {"fileSearchStoreNames": ["stores/1"]}}]},
            {"tools": [{"googleSearch": {}, "file_search": {}}]},
            {"modelArmorConfig": {"promptTemplateName": "projects/p/templates/t"}},
            {"labels": {"team": "other"}},
        ],
        ids=[
            "file-uri",
            "file-uri-snake-case",
            "another-spelling",
            "web-uri",
            "in-the-system-instruction",
            "in-a-tools-result",
            "cached-content",
            "retrieval",
            "file-search",
            "a-second-tool-beside-an-allowed-one",
            "a-project-template",
            "a-field-it-does-not-know",
        ],
    )
    async def test_refuses_a_request_that_names_something_in_the_project(
        self, upstream: str, request_body: dict[str, object]
    ):
        """Google would read it with the forwarder's credentials and hand the
        agent what it says. Fields and tools the forwarder does not know are
        refused with them."""
        status, _ = await self._send(upstream, json.dumps(request_body).encode())

        assert status == 403

    @pytest.mark.asyncio
    async def test_passes_on_a_tool_whose_own_data_uses_those_names(
        self, upstream: str
    ):
        """A tool's parameters, a call's arguments and a tool's result are the
        task's data: a parameter named ``retrieval`` names nothing in the
        project."""
        request_body = {
            "tools": [
                {
                    "functionDeclarations": [
                        {
                            "name": "search",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "retrieval": {"type": "string"},
                                    "file_uri": {"type": "string"},
                                },
                            },
                        }
                    ]
                }
            ],
            "contents": [
                {
                    "role": "model",
                    "parts": [
                        {
                            "functionCall": {
                                "name": "search",
                                "args": {"fileUri": "notes.txt", "fileData": {}},
                            }
                        }
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": "search",
                                "response": {"cached_content": "yes", "tools": []},
                            }
                        }
                    ],
                },
            ],
            "toolConfig": {"retrievalConfig": {"languageCode": "en"}},
        }

        status, sent = await self._send(upstream, json.dumps(request_body).encode())

        assert status == 201
        assert json.loads(sent["body"]) == request_body

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("body", "content_type"),
        [
            (b'{"contents": [], "contents": []}', "application/json"),
            (b'{"contents": [{"parts": [], "parts": []}]}', None),
            # Fields by position: no keys to check.
            (b'[[null, ["text/plain", "gs://b/o"]]]', "application/json+protobuf"),
            (b"not json", "application/json"),
            # Not JSON, and written out again as it came.
            (b'{"generationConfig": {"temperature": NaN}}', "application/json"),
            (b'{"contents":' + b"[" * 100_000 + b"]" * 100_000 + b"}", None),
        ],
        ids=[
            "key-twice",
            "nested-key-twice",
            "positional",
            "not-json",
            "not-a-number",
            "nested-too-deep",
        ],
    )
    async def test_refuses_a_body_it_cannot_check_as_the_upstream_would_read_it(
        self, upstream: str, body: bytes, content_type: str | None
    ):
        headers = {"Content-Type": content_type} if content_type else None

        status, _ = await self._send(upstream, body, headers=headers)

        assert status == 403

    @pytest.mark.asyncio
    async def test_passes_on_inline_data_and_web_search(self, upstream: str):
        request_body = {
            "contents": [
                {
                    "parts": [
                        {"inlineData": {"mimeType": "image/png", "data": "aGk="}},
                        {"text": "what is this?"},
                    ]
                }
            ],
            "tools": [{"googleSearch": {}}],
        }

        status, sent = await self._send(upstream, json.dumps(request_body).encode())

        assert status == 201
        assert json.loads(sent["body"]) == request_body

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("encoding", "compress"),
        [("gzip", gzip.compress), ("deflate", zlib.compress)],
    )
    async def test_sends_what_it_checked_not_the_agents_own_bytes(
        self, upstream: str, encoding: str, compress: Callable[[bytes], bytes]
    ):
        """A compressed body is read, checked and sent on plain; an escaped key
        is sent as the key it spells."""
        body = compress(b'{ "c\\u006fntents" : [ ] }')

        status, sent = await self._send(
            upstream, body, headers={"Content-Encoding": encoding}
        )

        assert status == 201
        assert sent["body"] == '{"contents": []}'
        assert "content-encoding" not in sent["headers"]

    @pytest.mark.asyncio
    async def test_reads_a_deflate_body_with_no_zlib_header(self, upstream: str):
        raw = zlib.compressobj(wbits=-15)
        body = raw.compress(b'{"contents": []}') + raw.flush()

        status, sent = await self._send(
            upstream, body, headers={"Content-Encoding": "deflate"}
        )

        assert status == 201
        assert sent["body"] == '{"contents": []}'

    @pytest.mark.asyncio
    async def test_refuses_a_small_body_that_expands_past_what_the_api_takes(
        self, upstream: str
    ):
        """It is read whole in the harness's own process."""
        body = gzip.compress(b'{"contents": "' + b"a" * (80 * 1024 * 1024) + b'"}')
        assert len(body) < 1024 * 1024

        status, _ = await self._send(
            upstream, body, headers={"Content-Encoding": "gzip"}
        )

        assert status == 403

    @pytest.mark.asyncio
    async def test_refuses_a_body_in_an_encoding_it_cannot_read(self, upstream: str):
        status, _ = await self._send(
            upstream, b"{}", headers={"Content-Encoding": "br"}
        )

        assert status == 403

    @pytest.mark.asyncio
    async def test_only_what_it_names_of_the_agents_request_reaches_vertex(
        self, upstream: str
    ):
        """A content type, header or query option of the agent's could change
        how Vertex AI reads the body that was checked."""
        status, sent = await self._send(
            upstream,
            b"{}",
            query="?alt=sse&%24ct=application/json%2Bprotobuf&key=abc&alt=proto",
            headers={
                "Content-Type": "application/json+protobuf",
                "X-HTTP-Method-Override": "GET",
                "x-goog-user-project": "another-project",
                "X-Goog-Api-Client": "agent/1.0",
            },
        )

        assert status == 201
        assert sent["path_qs"].endswith(":generateContent?alt=sse")
        assert sent["headers"]["content-type"] == "application/json"
        assert sent["headers"]["x-goog-api-client"] == "agent/1.0"
        assert "x-http-method-override" not in sent["headers"]
        # The credentials' own, not the agent's.
        assert sent["headers"]["x-goog-user-project"] == "quota-project"

    @pytest.mark.parametrize(
        ("location", "host"),
        [
            ("global", "https://aiplatform.googleapis.com"),
            ("us-central1", "https://us-central1-aiplatform.googleapis.com"),
        ],
    )
    def test_calls_the_locations_endpoint(self, location: str, host: str):
        forwarder = VertexForwarder("proj", location, _as_credentials(_Credentials()))
        assert forwarder.upstream == host


class TestVertexForwarderFromEnv:
    @pytest.fixture(autouse=True)
    def no_vertex_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in (
            "VERTEXAI_PROJECT",
            "VERTEXAI_LOCATION",
            "VERTEX_LOCATION",
            "VERTEXAI_CREDENTIALS",
        ):
            monkeypatch.delenv(name, raising=False)

    def test_uses_default_credentials_and_their_project(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        credentials = _Credentials()
        monkeypatch.setattr("google.auth.default", _default(credentials, "adc-project"))
        forwarder = vertex_forwarder()
        assert (forwarder.project, forwarder.location) == ("adc-project", "global")

    def test_env_overrides_project_and_location(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            "google.auth.default", _default(_Credentials(), "adc-project")
        )
        monkeypatch.setenv("VERTEXAI_PROJECT", "env-project")
        monkeypatch.setenv("VERTEX_LOCATION", "europe-west4")
        forwarder = vertex_forwarder()
        assert (forwarder.project, forwarder.location) == (
            "env-project",
            "europe-west4",
        )

    @pytest.mark.parametrize("as_file", [False, True])
    def test_reads_credentials_from_vertexai_credentials(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, as_file: bool
    ):
        info = {"type": "service_account", "project_id": "sa-project"}
        loaded: list[dict[str, str]] = []

        def load(info: dict[str, str], scopes: list[str]) -> tuple[object, str]:
            del scopes
            loaded.append(info)
            return _Credentials(), info["project_id"]

        monkeypatch.setattr("google.auth.load_credentials_from_dict", load)
        value = json.dumps(info)
        if as_file:
            (tmp_path / "sa.json").write_text(value)
            value = str(tmp_path / "sa.json")
        monkeypatch.setenv("VERTEXAI_CREDENTIALS", value)
        assert vertex_forwarder().project == "sa-project"
        assert loaded == [info]

    def test_without_a_project_says_how_to_set_one(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr("google.auth.default", _default(_Credentials(), None))
        with pytest.raises(ValueError, match="VERTEXAI_PROJECT"):
            _ = vertex_forwarder()
