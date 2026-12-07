"""A loopback HTTP forwarder from a CLI agent to its model provider.

The student firewall lets a CLI agent reach only localhost, the sandbox's own
addresses and the model proxy. Without a proxy, the harness runs this
forwarder in its own (root) process, which the firewall doesn't restrict: the
agent talks to it on loopback, and it relays each request to the provider with
the real API key. The agent is handed a placeholder key, so the key never
reaches the student. An agent with ``proxy_via_forwarder`` reaches a proxy this
way too when the run has a key.
"""

import asyncio
import json
import os
import re
import socket
import zlib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Final
from urllib.parse import urlencode

import aiohttp
from aiohttp import web
from loguru import logger

from karotte.federated_token import acurrent, renew_now

if TYPE_CHECKING:
    from google.auth.credentials import Credentials

_HOP_BY_HOP: Final = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)

_DROPPED_REQUEST_HEADERS: Final = _HOP_BY_HOP | {
    "host",
    "content-length",
    "authorization",
    "x-api-key",
    "x-goog-api-key",
    # An upstream that honors these would read a POST as another method.
    "x-http-method-override",
    "x-http-method",
    "x-method-override",
}

_DROPPED_RESPONSE_HEADERS: Final = _HOP_BY_HOP | {"content-length"}

_LOGGED_ERROR_BYTES: Final = 2000
"""How much of an error response's body the forwarder logs."""


class _Refused(Exception):
    """A request the forwarder does not pass on; the message says why."""


class ModelForwarder:
    """Relays every request under its URL to ``upstream`` with ``api_key``.

    ``upstream`` is the provider's API root without ``/v1``, e.g.
    ``https://api.mistral.ai``, like a ``--proxy`` URL; a request for
    ``<url>/v1/chat/completions`` goes to ``<upstream>/v1/chat/completions``.
    Responses stream back as they arrive, so server-sent events pass through.

    ``paths`` are the only paths passed on, and only as POST: the calls the
    agent makes to the model. The key reaches the rest of the provider's API
    too, which no agent needs: listing, uploading and deleting files, batches
    and other stored objects. None passes everything.

    The body of a passed call is not read, so a call to the model that names a
    stored object by an id the agent already knows still goes through.
    """

    def __init__(
        self, upstream: str, api_key: str, paths: Iterable[str] | None = None
    ) -> None:
        self.upstream: str = upstream.rstrip("/")
        self._api_key: str = api_key
        self._paths: frozenset[str] | None = None if paths is None else frozenset(paths)
        self._session: aiohttp.ClientSession | None = None
        self._runner: web.AppRunner | None = None
        self.url: str = ""

    async def start(self) -> str:
        """Listen on an unused loopback port; returns the forwarder's URL."""
        # Bodies pass through byte for byte, compressed or not, so the agent
        # alone says which encodings it accepts. aiohttp would otherwise ask
        # for gzip itself, and an agent that never asked can't decode it.
        self._session = aiohttp.ClientSession(
            auto_decompress=False,
            skip_auto_headers=("Accept-Encoding",),
            timeout=aiohttp.ClientTimeout(total=None),
        )
        app = web.Application(client_max_size=0)
        app.router.add_route("*", "/{tail:.*}", self._forward)
        # Preserve encoded request bodies to match their Content-Encoding header.
        self._runner = web.AppRunner(app, access_log=None, auto_decompress=False)
        await self._runner.setup()
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        await web.SockSite(self._runner, sock).start()
        port: int = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        logger.info(
            "Forwarding model calls from {} to {}; the agent gets a placeholder key",
            self.url,
            self.upstream,
        )
        return self.url

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        if self._session is not None:
            await self._session.close()
            self._session = None

    def _target(self, request: web.Request) -> str | None:
        """Where ``request`` goes upstream, or None to refuse it."""
        if self._paths is not None and (
            request.method != "POST" or request.rel_url.path not in self._paths
        ):
            return None
        return self.upstream + request.rel_url.path_qs

    def _request_headers(self, request: web.Request) -> dict[str, str]:
        """The agent's headers that go upstream: all but its credentials and
        the ones that belong to this hop."""
        return {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in _DROPPED_REQUEST_HEADERS
        }

    def _request_body(self, request: web.Request, body: bytes | None) -> bytes | None:
        """The body that goes upstream: the agent's, byte for byte. Raises
        ``_Refused`` for one that must not go."""
        del request
        return body

    async def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {await acurrent(self._api_key)}"}

    def _renew(self, sent: Mapping[str, str]) -> bool:
        """After a 401 to a request with ``sent`` headers: whether its key is a
        renewed token that is now due again, so the request may be retried."""
        token = sent.get("Authorization", "").removeprefix("Bearer ")
        return renew_now(self._api_key, token)

    async def _forward(self, request: web.Request) -> web.StreamResponse:
        assert self._session is not None
        target = self._target(request)
        if target is None:
            logger.warning(
                "Model forwarder refused {} {}", request.method, request.rel_url.path
            )
            return web.Response(status=403, text="karotte model forwarder: refused")
        headers = self._request_headers(request)
        # Read whole, so that a request refused for a stale token can be sent
        # again.
        body = await request.read() if request.body_exists else None
        try:
            body = self._request_body(request, body)
        except _Refused as refused:
            logger.warning(
                "Model forwarder refused {} {}: {}",
                request.method,
                request.rel_url.path,
                refused,
            )
            return web.Response(
                status=403, text=f"karotte model forwarder: refused {refused}"
            )
        renewed = False
        while True:
            headers.update(await self._auth_headers())
            try:
                upstream = await self._session.request(
                    request.method,
                    target,
                    headers=headers,
                    data=body,
                    allow_redirects=False,
                )
            except aiohttp.ClientError as e:
                logger.warning(
                    "Model forwarder could not reach {}: {}", self.upstream, e
                )
                return web.Response(status=502, text=f"karotte model forwarder: {e}")
            if upstream.status != 401 or renewed or not self._renew(headers):
                break
            upstream.release()
            renewed = True

        async with upstream:
            response = web.StreamResponse(
                status=upstream.status, reason=upstream.reason
            )
            for k, v in upstream.headers.items():
                if k.lower() not in _DROPPED_RESPONSE_HEADERS:
                    response.headers.add(k, v)
            await response.prepare(request)
            # Only the agent sees an error response, and it may not show why
            # the call failed, so the start of the body is logged as well.
            error_body = bytearray()
            try:
                async for chunk in upstream.content.iter_any():
                    if upstream.status >= 400:
                        error_body += chunk[: _LOGGED_ERROR_BYTES - len(error_body)]
                    await response.write(chunk)
                await response.write_eof()
            except ConnectionResetError:
                # The agent hung up, e.g. once it had read the end of a stream
                # it cares about; drop the rest of the upstream response.
                pass
            if upstream.status >= 400:
                logger.warning(
                    "Model forwarder: {} {} got {} {}: {}",
                    request.method,
                    request.rel_url.path,
                    upstream.status,
                    upstream.reason,
                    _error_text(
                        bytes(error_body), upstream.headers.get("Content-Encoding")
                    ),
                )
        return response


def _error_text(body: bytes, encoding: str | None) -> str:
    """The start of an error response's body, for the log.

    ``body`` is the start of the body as the provider sent it, so a gzip or
    deflate stream is cut short; decompress what is there. Any other encoding
    is reported by name.
    """
    if encoding in ("gzip", "deflate"):
        try:
            # wbits 47 reads either a gzip or a zlib header.
            body = zlib.decompressobj(wbits=47).decompress(body)
        except zlib.error:
            return f"<{len(body)} bytes of {encoding}>"
    elif encoding not in (None, "identity"):
        return f"<{len(body)} bytes of {encoding}>"
    return body[:_LOGGED_ERROR_BYTES].decode(errors="replace")


class MuseForwarder(ModelForwarder):
    """Answers Muse Code's model list itself, which only Meta's API serves, so
    Muse Code can run through a proxy too."""

    def __init__(
        self,
        upstream: str,
        api_key: str,
        model: str,
        max_output_tokens: int,
        paths: Iterable[str] | None = None,
    ) -> None:
        super().__init__(upstream, api_key, paths)
        self._models: dict[str, object] = {
            "object": "list",
            "data": [
                {
                    "id": model,
                    "object": "model",
                    "metadata": {"muse-code": {"limit": {"output": max_output_tokens}}},
                }
            ],
        }

    async def _forward(self, request: web.Request) -> web.StreamResponse:
        if request.method == "GET" and request.rel_url.path == "/muse-code/models":
            return web.json_response(self._models)
        return await super()._forward(request)


_GEMINI_API_GENERATE: Final = re.compile(
    r"/v1beta/models/(\w[\w.-]*):(generateContent|streamGenerateContent)", re.ASCII
)

# What of the agent's request reaches Google. Anything else of it could
# change how the body is read: another content type, a method override, a
# query option the API front end honors.
_GEMINI_PASSED_HEADERS: Final = frozenset(
    {"accept", "accept-encoding", "user-agent", "x-goog-api-client"}
)
_GEMINI_PASSED_QUERY: Final[Mapping[str, frozenset[str]]] = {
    "alt": frozenset({"sse", "json"})
}

# What a request to generate content may carry. Google reads what a request
# names with the forwarder's credentials and hands it to the agent: cached
# content, a file by reference, a retrieval or file search store. So only the
# fields and tools named here pass, by where they stand in the request: a tool's
# own parameters, a call's arguments and a tool's result are the task's data and
# may use any name. Names are compared without case or underscores, as a lenient
# parser might read them.
_GEMINI_REQUEST_FIELDS: Final = frozenset(
    {
        "contents",
        "systeminstruction",
        "tools",
        "toolconfig",
        "generationconfig",
        "safetysettings",
    }
)
_GEMINI_TOOLS: Final = frozenset(
    {
        "functiondeclarations",
        "googlesearch",
        "googlesearchretrieval",
        "codeexecution",
        "urlcontext",
    }
)
_GEMINI_FILE_BY_REFERENCE: Final = "filedata"

_GEMINI_MAX_BODY_BYTES: Final = 64 * 1024 * 1024
"""The most a compressed request body may expand to: well above the 20 MB the
API takes, well below what would exhaust the harness."""


def _field(key: object) -> str:
    return str(key).replace("_", "").lower()


def _dicts(value: object) -> list[dict[object, object]]:
    """``value`` as the objects it holds: itself, or a list's items."""
    items: list[object] = value if isinstance(value, list) else [value]
    return [item for item in items if isinstance(item, dict)]


def _refuse_parts(content: object) -> None:
    """Refuse a file by reference among ``content``'s parts, or among the
    parts of a tool's result there."""
    for holder in _dicts(content):
        for key, parts in holder.items():
            if _field(key) != "parts":
                continue
            for part in _dicts(parts):
                for name, value in part.items():
                    if _field(name) == _GEMINI_FILE_BY_REFERENCE:
                        msg = "a request that names a file by reference"
                        raise _Refused(msg)
                    if _field(name) == "functionresponse":
                        _refuse_parts(value)


def _refuse_project_resources(request: dict[object, object]) -> None:
    """Refuse a request to generate content that carries anything but the
    fields and tools named above, or a file by reference."""
    for key, value in request.items():
        field = _field(key)
        if field not in _GEMINI_REQUEST_FIELDS:
            raise _Refused(f"a request with the field {key!r}")
        if field in ("contents", "systeminstruction"):
            _refuse_parts(value)
        elif field == "tools":
            for tool in _dicts(value):
                for kind in tool:
                    if _field(kind) not in _GEMINI_TOOLS:
                        raise _Refused(f"a request with the tool {kind!r}")


def _inflate(body: bytes, *, raw: bool = False) -> bytes:
    """``body`` decompressed, gzip or zlib (or ``raw`` deflate), refusing one
    that expands past the limit."""
    inflater = zlib.decompressobj(wbits=-15 if raw else 47)
    plain = inflater.decompress(body, _GEMINI_MAX_BODY_BYTES)
    if inflater.unconsumed_tail:
        msg = "a body that expands past the limit"
        raise _Refused(msg)
    return plain


def _no_constant(name: str) -> object:
    """``NaN`` and ``Infinity`` are not JSON, and would be written out again
    as they came."""
    msg = f"{name} is not JSON"
    raise ValueError(msg)


def _each_key_once(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """A JSON object, refusing a key given twice: it would be checked as its
    last value and might be read upstream as its first."""
    parsed = dict(pairs)
    if len(parsed) != len(pairs):
        msg = "a key is given twice"
        raise ValueError(msg)
    return parsed


class _GeminiApiForwarder(ModelForwarder):
    """Passes on only Gemini API calls that generate content, as a request of
    the forwarder's own making.

    The credentials reach more than the model, and Google reads what a request
    names with them. So the request it gets is a JSON object of known fields
    and tools that names no file by reference, parsed and written out again as
    ``application/json``, with a few named headers and ``alt`` of the agent's
    and nothing else. Web search and URL fetching by the model still pass.
    """

    def _generate(self, request: web.Request) -> tuple[str, str, str] | None:
        """The model, method and query of a call that generates content, or
        None for any other request."""
        match = _GEMINI_API_GENERATE.fullmatch(request.rel_url.path)
        if request.method != "POST" or match is None:
            return None
        model, method = match.groups()
        query = urlencode(
            [
                (key, value)
                for key, value in request.rel_url.query.items()
                if value in _GEMINI_PASSED_QUERY.get(key, ())
            ]
        )
        return model, method, f"?{query}" if query else ""

    def _request_headers(self, request: web.Request) -> dict[str, str]:
        headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() in _GEMINI_PASSED_HEADERS
        }
        headers["Content-Type"] = "application/json"
        return headers

    def _request_body(self, request: web.Request, body: bytes | None) -> bytes | None:
        """What was checked, written out again; never the agent's own bytes."""
        encoding = request.headers.get("Content-Encoding", "identity").lower()
        body = body or b""
        try:
            if encoding == "gzip":
                body = _inflate(body)
            elif encoding == "deflate":
                try:
                    body = _inflate(body)
                except zlib.error:
                    body = _inflate(body, raw=True)
            elif encoding != "identity":
                raise _Refused(f"a body encoded as {encoding}")
            parsed: object = json.loads(
                body or b"{}",
                object_pairs_hook=_each_key_once,
                parse_constant=_no_constant,
            )
            if not isinstance(parsed, dict):
                # Fields by position have no keys to check.
                msg = "a body that is not a JSON object"
                raise _Refused(msg)
            _refuse_project_resources(parsed)
            return json.dumps(parsed).encode()
        except (OSError, EOFError, ValueError, zlib.error, RecursionError) as e:
            msg = "a body that is not JSON with each key once"
            raise _Refused(msg) from e


class GeminiForwarder(_GeminiApiForwarder):
    """Sends the key the way the Gemini API expects it."""

    def _target(self, request: web.Request) -> str | None:
        generate = self._generate(request)
        if generate is None:
            return None
        model, method, query = generate
        return f"{self.upstream}/v1beta/models/{model}:{method}{query}"

    async def _auth_headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self._api_key}


class VertexForwarder(_GeminiApiForwarder):
    """Turns Gemini API calls into Vertex AI calls, authorized with the
    harness's own Google credentials.

    ``substitutes`` maps a model the agent asks for to the model to call in its
    place, for an agent that calls a fixed model the project may not have.
    """

    def __init__(
        self,
        project: str,
        location: str,
        credentials: "Credentials",
        *,
        upstream: str | None = None,
        substitutes: Mapping[str, str] | None = None,
    ) -> None:
        host = (
            "https://aiplatform.googleapis.com"
            if location == "global"
            else f"https://{location}-aiplatform.googleapis.com"
        )
        super().__init__(upstream or host, "")
        self.project: str = project
        self.location: str = location
        self._credentials: Credentials = credentials
        self.substitutes: dict[str, str] = dict(substitutes or {})
        self._refreshing: asyncio.Lock = asyncio.Lock()

    def _target(self, request: web.Request) -> str | None:
        """Only content generation: the credentials reach all of Vertex AI."""
        generate = self._generate(request)
        if generate is None:
            return None
        model, method, query = generate
        model = self.substitutes.get(model, model)
        location = f"/v1/projects/{self.project}/locations/{self.location}"
        target = f"{self.upstream}{location}/publishers/google/models/{model}:{method}"
        return target + query

    async def _auth_headers(self) -> dict[str, str]:
        async with self._refreshing:
            if not self._credentials.valid:
                from google.auth.transport.requests import Request

                await asyncio.to_thread(self._credentials.refresh, Request())
        headers: dict[str, str] = {}
        self._credentials.apply(headers)
        return headers


def vertex_forwarder(substitutes: Mapping[str, str] | None = None) -> VertexForwarder:
    """A forwarder with the credentials, project and location litellm would use
    for Vertex AI, except that the location defaults to ``global``.
    ``substitutes`` is :class:`VertexForwarder`'s."""
    try:
        import google.auth
    except ImportError as e:
        msg = "Vertex AI models need google-auth; install karotte[gcs]."
        raise RuntimeError(msg) from e

    scopes = ["https://www.googleapis.com/auth/cloud-platform"]
    if raw := os.environ.get("VERTEXAI_CREDENTIALS"):
        info = json.loads(Path(raw).read_text() if os.path.exists(raw) else raw)
        credentials, project = google.auth.load_credentials_from_dict(
            info, scopes=scopes
        )
    else:
        credentials, project = google.auth.default(scopes=scopes)
    project = os.environ.get("VERTEXAI_PROJECT") or project
    if not project:
        msg = "No Google Cloud project for Vertex AI; set VERTEXAI_PROJECT."
        raise ValueError(msg)
    location = (
        os.environ.get("VERTEXAI_LOCATION")
        or os.environ.get("VERTEX_LOCATION")
        or "global"
    )
    return VertexForwarder(project, location, credentials, substitutes=substitutes)
