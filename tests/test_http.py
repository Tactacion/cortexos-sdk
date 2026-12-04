"""Unit tests for cortexos/_http.py: status-to-exception mapping and the retry loop.

Uses httpx.MockTransport (part of httpx) rather than respx, and asyncio.run
rather than pytest-asyncio, so these run with only the runtime dependencies.
Backoff sleeps are patched out and recorded.
"""
from __future__ import annotations

import asyncio

import httpx
import pytest

from cortexos import _http
from cortexos.errors import (
    AuthError,
    CortexError,
    MemoryNotFoundError,
    RateLimitError,
    ServerError,
    ValidationError,
)

BASE = "https://api.test"


def _scripted(statuses, calls, headers=None):
    """Transport that answers each request with the next status in ``statuses``."""
    it = iter(statuses)

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        item = next(it)
        if isinstance(item, Exception):
            raise item
        return httpx.Response(item, text=f"status {item}", headers=headers or {})
    return httpx.MockTransport(handler)


@pytest.fixture
def sleeps(monkeypatch):
    rec: list[float] = []
    monkeypatch.setattr(_http.time, "sleep", rec.append)

    async def fake_sleep(s):
        rec.append(s)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    return rec


def _sync(statuses, calls, retries=3, headers=None, api_key="k"):
    h = _http.SyncHTTP(BASE, api_key, timeout=1.0, max_retries=retries)
    h._client = httpx.Client(base_url=BASE, headers=_http._build_headers(api_key),
                             transport=_scripted(statuses, calls, headers))
    return h


def _async(statuses, calls, retries=3):
    h = _http.AsyncHTTP(BASE, "k", timeout=1.0, max_retries=retries)
    h._client = httpx.AsyncClient(base_url=BASE, headers=_http._build_headers("k"),
                                  transport=_scripted(statuses, calls))
    return h


# --- headers -------------------------------------------------------------------------

def test_headers_include_bearer_only_when_key_given():
    assert _http._build_headers("abc") == {"Content-Type": "application/json", "Authorization": "Bearer abc"}
    assert _http._build_headers(None) == {"Content-Type": "application/json"}
    assert "Authorization" not in _http._build_headers("")


def test_auth_header_is_sent_on_requests(sleeps):
    calls = []
    _sync([200], calls, api_key="secret").get("/x")
    assert calls[0].headers["Authorization"] == "Bearer secret"


# --- _raise_for_status mapping ------------------------------------------------------

def _resp(status, headers=None):
    return httpx.Response(status, text="body", headers=headers or {})


@pytest.mark.parametrize("status, exc", [
    (401, AuthError), (403, AuthError), (422, ValidationError), (429, RateLimitError),
    (500, ServerError), (503, ServerError), (404, CortexError), (400, CortexError),
])
def test_status_maps_to_exception(status, exc):
    with pytest.raises(exc) as info:
        _http._raise_for_status(_resp(status))
    assert type(info.value) is exc
    assert info.value.status_code == status


def test_success_statuses_do_not_raise():
    for status in (200, 201, 204, 302):
        _http._raise_for_status(_resp(status))


def test_404_with_memory_id_is_memory_not_found():
    with pytest.raises(MemoryNotFoundError) as info:
        _http._raise_for_status(_resp(404), memory_id="m-1")
    assert info.value.memory_id == "m-1"


@pytest.mark.parametrize("header, expected", [("2.5", 2.5), ("soon", None), (None, None)])
def test_rate_limit_parses_retry_after(header, expected):
    headers = {"Retry-After": header} if header else {}
    with pytest.raises(RateLimitError) as info:
        _http._raise_for_status(_resp(429, headers))
    assert info.value.retry_after == expected


def test_error_keeps_response_body():
    with pytest.raises(ServerError) as info:
        _http._raise_for_status(_resp(500))
    assert info.value.response_body == "body"


# --- sync retry loop ---------------------------------------------------------------

def test_retries_transient_status_then_succeeds_with_exponential_backoff(sleeps):
    calls = []
    resp = _sync([503, 502, 200], calls).get("/x")
    assert resp.status_code == 200 and len(calls) == 3
    assert sleeps == [0.5, 1.0]


def test_gives_up_after_max_retries_with_last_error(sleeps):
    calls = []
    with pytest.raises(ServerError):
        _sync([503, 503, 503], calls).get("/x")
    assert len(calls) == 3 and sleeps == [0.5, 1.0]


def test_final_429_raises_rate_limit_with_retry_after(sleeps):
    calls = []
    with pytest.raises(RateLimitError) as info:
        _sync([429], calls, retries=1, headers={"Retry-After": "7"}).get("/x")
    assert info.value.retry_after == 7.0


@pytest.mark.parametrize("status, exc", [(401, AuthError), (422, ValidationError)])
def test_auth_and_validation_errors_are_never_retried(sleeps, status, exc):
    calls = []
    with pytest.raises(exc):
        _sync([status, 200, 200], calls).get("/x")
    assert len(calls) == 1 and sleeps == []


def test_memory_not_found_is_never_retried(sleeps):
    calls = []
    with pytest.raises(MemoryNotFoundError):
        _sync([404, 200], calls).get("/memories/m-1", memory_id="m-1")
    assert len(calls) == 1


@pytest.mark.xfail(strict=True, reason="BUG: client errors that map to plain CortexError (400, "
                   "404 without memory_id, other 4xx) hit the `except CortexError` retry branch, "
                   "so a bad request is sent max_retries times with backoff")
@pytest.mark.parametrize("status", [400, 404])
def test_plain_client_errors_are_not_retried(sleeps, status):
    calls = []
    with pytest.raises(CortexError):
        _sync([status, status, status], calls).get("/x")
    assert len(calls) == 1


def test_connection_error_is_retried_and_wrapped(sleeps):
    calls = []
    boom = httpx.ConnectError("refused")
    resp = _sync([boom, 200], calls).get("/x")
    assert resp.status_code == 200 and len(calls) == 2

    calls = []
    with pytest.raises(CortexError, match="Connection error"):
        _sync([boom, boom, boom], calls).get("/x")


def test_timeout_is_wrapped(sleeps):
    calls = []
    with pytest.raises(CortexError, match="timed out"):
        _sync([httpx.ReadTimeout("slow")], calls, retries=1).get("/x")


def test_zero_retries_makes_no_request(sleeps):
    """max_retries=0 skips the loop entirely and raises the generic error."""
    calls = []
    with pytest.raises(CortexError, match="failed after retries"):
        _sync([200], calls, retries=0).get("/x")
    assert calls == []


def test_verbs_use_matching_http_methods(sleeps):
    calls = []
    h = _sync([200] * 4, calls)
    h.get("/a"); h.post("/a"); h.patch("/a"); h.delete("/a")
    assert [c.method for c in calls] == ["GET", "POST", "PATCH", "DELETE"]


# --- async retry loop (same contract) ------------------------------------------------

def test_async_retries_then_succeeds(sleeps):
    calls = []

    async def go():
        async with _async([504, 200], calls) as h:
            return await h.get("/x")
    assert asyncio.run(go()).status_code == 200
    assert len(calls) == 2 and sleeps == [0.5]


def test_async_auth_error_not_retried(sleeps):
    calls = []

    async def go():
        async with _async([403, 200], calls) as h:
            await h.get("/x")
    with pytest.raises(AuthError):
        asyncio.run(go())
    assert len(calls) == 1


# --- errors module -------------------------------------------------------------------

def test_error_hierarchy_and_repr():
    for cls in (AuthError, RateLimitError, ValidationError, ServerError):
        assert issubclass(cls, CortexError)
    assert repr(ServerError("x", status_code=500)) == "ServerError(message='x', status_code=500)"
    assert MemoryNotFoundError("m").status_code == 404
