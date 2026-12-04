"""Short-lived model tokens that the run backend issues again during a run.

A federated token (``sk-ant-oat…``) can expire before a long run ends, and the
run cannot mint one itself. When the run config names a backend, karotte asks
it for a fresh token shortly before the current one expires: :func:`current`
returns the token to send now in place of the one the run started with, and
:func:`renew_now` asks again at once after the provider refused a token.

Only the run config's ``model_api_key`` and ``rubric_judge_api_key`` are
renewed, through karotte's own model calls (the builtin agent, CLI agents
behind the model forwarder, the rubric judge with the run's key). A copy of
the token read from elsewhere, such as an environment variable read by
litellm or by a plugin agent, is not.

The run keeps the token it has, and asks again later, when the backend has
nothing to renew (404), cannot be reached, or answers with something that is
not a token. Nothing here raises.
"""

import asyncio
import concurrent.futures
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Final, Literal

import httpx
from loguru import logger

from karotte.backend_client import read_token

FEDERATED_TOKEN_PREFIX: Final = "sk-ant-oat"

TOKEN_PATH: Final = "/api/internal/model_token"

REFRESH_MARGIN_SECONDS: Final = 10 * 60
"""Ask for a new token this long before the current one expires."""

RETRY_SECONDS: Final = 60
"""After a failed request, wait this long before asking again."""

NOTHING_TO_RENEW_RETRY_SECONDS: Final = 10 * 60
"""After a 404, or with no backend token to ask with, wait this long: the
endpoint or the token may only be missing for a while (a deploy, a rotation)."""

MAX_LIFETIME_SECONDS: Final = 2 * 24 * 3600
"""A token said to live longer than this is taken as a malformed answer."""

_REQUEST_TIMEOUT_SECONDS: Final = 10.0
_REQUEST_DEADLINE_SECONDS: Final = 30.0
"""The whole request, whatever httpx's per-phase timeouts do; a lease's lock is
held for no longer than this."""

Purpose = Literal["model", "judge"]


@dataclass
class _Lease:
    backend_uri: str
    run_id: str
    purpose: Purpose
    value: str
    refresh_at: float
    """Epoch seconds; 0 asks on the next use."""
    lock: threading.Lock = field(default_factory=threading.Lock)


_leases: dict[str, _Lease] = {}
_registry_lock = threading.Lock()
# Requests run here so that a hung one cannot hold a lease's lock past the
# deadline; a worker stuck on one is left to httpx's own timeouts.
_requests = concurrent.futures.ThreadPoolExecutor(
    max_workers=4, thread_name_prefix="federated-token"
)


def register(
    value: str | None,
    purpose: Purpose,
    *,
    backend_uri: str | None,
    run_id: str,
) -> None:
    """Keep ``value`` fresh for the rest of the run, if it is a federated token
    and there is a backend to ask. The first use asks for a new one.

    Leases are keyed by the starting token: a judge that uses the run's own key
    (the default) shares the model's lease and is renewed as ``model``, which
    asks for the same key.
    """
    if not value or not value.startswith(FEDERATED_TOKEN_PREFIX) or not backend_uri:
        return
    with _registry_lock:
        _ = _leases.setdefault(
            value,
            _Lease(backend_uri.rstrip("/"), run_id, purpose, value, refresh_at=0),
        )


def reset() -> None:
    """Forget every registered token (tests)."""
    with _registry_lock:
        _leases.clear()


def current(value: str | None) -> str | None:
    """The token to send now for ``value``: ``value`` itself unless it was
    registered, else the newest token the backend issued for it.

    Blocks on a request to the backend (at most ``_REQUEST_DEADLINE_SECONDS``)
    only when the token is due; async callers use :func:`acurrent`.
    """
    if value is None or (lease := _leases.get(value)) is None:
        return value
    if time.time() < lease.refresh_at:
        return lease.value
    with lease.lock:
        if time.time() >= lease.refresh_at:
            _refresh(lease)
        return lease.value


async def acurrent(value: str | None) -> str | None:
    """:func:`current`, with the request to the backend off the event loop."""
    if value is None or (lease := _leases.get(value)) is None:
        return value
    if time.time() < lease.refresh_at:
        return lease.value
    return await asyncio.to_thread(current, value)


def renew_now(value: str | None, refused: str | None) -> bool:
    """After the provider refused ``refused`` (a 401), make the next
    :func:`current` for ``value`` ask the backend at once. True when ``value``
    is registered and ``refused`` is its newest token, so a retry may succeed."""
    if value is None or (lease := _leases.get(value)) is None:
        return False
    if refused != lease.value:
        return False
    logger.warning(
        "The provider refused the {} model token; asking for a new one",
        lease.purpose,
    )
    lease.refresh_at = 0
    return True


def _refresh(lease: _Lease) -> None:
    """Ask the backend for a new token, with ``lease.lock`` held."""
    now = time.time()
    try:
        bearer = read_token()
    except OSError as e:
        logger.warning("Cannot read the backend token: {}", e)
        bearer = None
    if bearer is None:
        logger.info(
            "No backend token; keeping the {} model token for now", lease.purpose
        )
        lease.refresh_at = now + NOTHING_TO_RENEW_RETRY_SECONDS
        return
    try:
        response = _requests.submit(_get, lease, bearer).result(
            timeout=_REQUEST_DEADLINE_SECONDS
        )
        if response.status_code == 404:
            logger.info(
                "The backend has no new {} model token; keeping the current one",
                lease.purpose,
            )
            lease.refresh_at = now + NOTHING_TO_RENEW_RETRY_SECONDS
            return
        _ = response.raise_for_status()
        token, expires_at = _parse(response.json(), now)
    except (
        httpx.HTTPError,
        httpx.InvalidURL,
        concurrent.futures.TimeoutError,
        KeyError,
        TypeError,
        ValueError,
    ) as e:
        logger.warning(
            "Could not get a new {} model token, retrying in {}s: {}",
            lease.purpose,
            RETRY_SECONDS,
            e or type(e).__name__,
        )
        lease.refresh_at = now + RETRY_SECONDS
        return
    lease.value = token
    lease.refresh_at = max(now + RETRY_SECONDS, expires_at - REFRESH_MARGIN_SECONDS)
    logger.info(
        "New {} model token, valid for {}s", lease.purpose, int(expires_at - now)
    )


def _get(lease: _Lease, bearer: str) -> httpx.Response:
    return httpx.get(
        lease.backend_uri + TOKEN_PATH,
        params={"run_id": lease.run_id, "purpose": lease.purpose},
        headers={"Authorization": f"Bearer {bearer}"},
        timeout=_REQUEST_TIMEOUT_SECONDS,
    )


def _parse(body: object, now: float) -> tuple[str, float]:
    """The token and its expiry (epoch seconds) from the backend's answer.

    Raises:
        ValueError: the answer is not a federated token with a plausible expiry.
    """
    if not isinstance(body, dict):
        raise ValueError(f"expected an object, got {type(body).__name__}")
    token, expires_at = body.get("token"), body.get("expires_at")
    if not isinstance(token, str) or not token.startswith(FEDERATED_TOKEN_PREFIX):
        raise ValueError("the answer holds no federated token")
    if (
        isinstance(expires_at, bool)
        or not isinstance(expires_at, int | float)
        or not math.isfinite(expires_at)
    ):
        raise ValueError(f"expires_at is not a time: {expires_at!r}")
    if not now < expires_at <= now + MAX_LIFETIME_SECONDS:
        raise ValueError(
            f"expires_at is {int(expires_at - now)}s from now, outside (0, {MAX_LIFETIME_SECONDS}]"
        )
    return token, float(expires_at)
