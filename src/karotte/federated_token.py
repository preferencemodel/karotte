"""Short-lived model tokens that the run backend issues again during a run.

A federated token (``sk-ant-oat…``) can expire before a long run ends, and the
run cannot mint one itself. When the run config names a backend, karotte asks
it for a fresh token shortly before the current one expires: :func:`current`
returns the token to send now in place of the one the run started with.

A backend without the endpoint (404), or a run without a backend token, keeps
the token the run started with, as before.
"""

import asyncio
import math
import threading
import time
from dataclasses import dataclass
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

_REQUEST_TIMEOUT_SECONDS: Final = 15.0

Purpose = Literal["model", "judge"]


@dataclass
class _Lease:
    backend_uri: str
    run_id: str
    purpose: Purpose
    value: str
    refresh_at: float
    """Epoch seconds; 0 asks on first use, ``inf`` never asks again."""


_leases: dict[str, _Lease] = {}
_lock = threading.Lock()


def register(
    value: str | None,
    purpose: Purpose,
    *,
    backend_uri: str | None,
    run_id: str,
) -> None:
    """Keep ``value`` fresh for the rest of the run, if it is a federated token
    and there is a backend to ask. The first use asks for a new one."""
    if not value or not value.startswith(FEDERATED_TOKEN_PREFIX) or not backend_uri:
        return
    with _lock:
        _ = _leases.setdefault(
            value,
            _Lease(backend_uri.rstrip("/"), run_id, purpose, value, refresh_at=0),
        )


def reset() -> None:
    """Forget every registered token (tests)."""
    with _lock:
        _leases.clear()


def current(value: str | None) -> str | None:
    """The token to send now for ``value``: ``value`` itself unless it was
    registered, else the newest token the backend issued for it.

    May block on a request to the backend when the token is due; async callers
    use :func:`acurrent`.
    """
    if value is None or (lease := _leases.get(value)) is None:
        return value
    with _lock:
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


def _refresh(lease: _Lease) -> None:
    """Ask the backend for a new token. Never raises: on failure the run keeps
    the token it has."""
    now = time.time()
    if (bearer := read_token()) is None:
        logger.info("No backend token; keeping the {} model token", lease.purpose)
        lease.refresh_at = math.inf
        return
    try:
        response = httpx.get(
            lease.backend_uri + TOKEN_PATH,
            params={"run_id": lease.run_id, "purpose": lease.purpose},
            headers={"Authorization": f"Bearer {bearer}"},
            timeout=_REQUEST_TIMEOUT_SECONDS,
        )
        if response.status_code == httpx.codes.NOT_FOUND:
            logger.info(
                "The backend issues no new {} model tokens; keeping the one the run started with",
                lease.purpose,
            )
            lease.refresh_at = math.inf
            return
        _ = response.raise_for_status()
        body = response.json()
        token = str(body["token"])
        expires_at = float(body["expires_at"])
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as e:
        logger.warning(
            "Could not get a new {} model token, retrying in {}s: {}",
            lease.purpose,
            RETRY_SECONDS,
            e,
        )
        lease.refresh_at = now + RETRY_SECONDS
        return
    lease.value = token
    lease.refresh_at = max(now + RETRY_SECONDS, expires_at - REFRESH_MARGIN_SECONDS)
    logger.info(
        "New {} model token, valid for {}s", lease.purpose, int(expires_at - now)
    )
