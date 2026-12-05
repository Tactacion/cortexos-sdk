"""Internal HTTP layer — sync and async httpx clients with retry and auth."""

from __future__ import annotations

import math
import time
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from cortexos.errors import (
    AuthError,
    CortexError,
    MemoryNotFoundError,
    RateLimitError,
    ServerError,
    ValidationError,
)

_DEFAULT_RETRIES = 3
_RETRY_STATUSES = {429, 500, 502, 503, 504}
_REPLAYABLE_METHODS = {"GET", "HEAD", "OPTIONS"}
_MAX_BACKOFF = 60.0
_BACKOFF_BASE = 0.5  # seconds



def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if not value:
        return None
    try:
        delay = float(value)
        return delay if math.isfinite(delay) and delay >= 0 else None
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
            if when.tzinfo is None:
                return None
            return max(0.0, when.timestamp() - time.time())
        except (ValueError, TypeError, OverflowError, OSError):
            return None


def _backoff(attempt: int) -> float:
    return min(_MAX_BACKOFF, _BACKOFF_BASE * (2 ** min(attempt, 7)))


def _retry_delay(response: httpx.Response, attempt: int) -> float | None:
    if response.status_code not in _RETRY_STATUSES:
        return None
    delay = max(_backoff(attempt), _retry_after(response) or 0.0)
    # Do not retry earlier than the server requested. Return the HTTP error
    # instead of sleeping indefinitely when Retry-After exceeds our budget.
    return delay if delay <= _MAX_BACKOFF else None


def _build_headers(api_key: str | None) -> dict[str, str]:
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _raise_for_status(resp: httpx.Response, memory_id: str | None = None) -> None:
    if resp.status_code < 400:
        return
    body = resp.text

    if resp.status_code == 401 or resp.status_code == 403:
        raise AuthError("Invalid or missing API key", status_code=resp.status_code, response_body=body)

    if resp.status_code == 404:
        if memory_id:
            raise MemoryNotFoundError(memory_id)
        raise CortexError("Resource not found", status_code=404, response_body=body)

    if resp.status_code == 422:
        raise ValidationError(f"Validation error: {body[:300]}", status_code=422, response_body=body)

    if resp.status_code == 429:
        retry_after = _retry_after(resp)
        raise RateLimitError(retry_after=retry_after, status_code=429, response_body=body)

    if resp.status_code >= 500:
        raise ServerError(f"Server error {resp.status_code}: {body[:300]}", status_code=resp.status_code, response_body=body)

    raise CortexError(f"Unexpected HTTP {resp.status_code}: {body[:300]}", status_code=resp.status_code, response_body=body)


# ── Sync HTTP client ───────────────────────────────────────────────────────


class SyncHTTP:
    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        timeout: float,
        max_retries: int,
    ):
        self._client = httpx.Client(
            base_url=base_url,
            headers=_build_headers(api_key),
            timeout=timeout,
        )
        self._max_retries = max_retries

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "SyncHTTP":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def request(
        self,
        method: str,
        path: str,
        *,
        memory_id: str | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        attempts = self._max_retries
        if method.upper() not in _REPLAYABLE_METHODS:
            attempts = min(attempts, 1)
        for attempt in range(attempts):
            try:
                resp = self._client.request(method, path, **kwargs)
            except httpx.RequestError as exc:
                if attempt < attempts - 1:
                    time.sleep(_backoff(attempt))
                    continue
                label = "Request timed out" if isinstance(exc, httpx.TimeoutException) else "Connection error"
                raise CortexError(f"{label}: {exc}") from exc
            if attempt < attempts - 1:
                delay = _retry_delay(resp, attempt)
                if delay is not None:
                    time.sleep(delay)
                    continue
            _raise_for_status(resp, memory_id=memory_id)
            return resp
        raise CortexError("Request failed after retries")

    def get(self, path: str, **kwargs: Any) -> httpx.Response:
        return self.request("GET", path, **kwargs)

    def post(self, path: str, **kwargs: Any) -> httpx.Response:
        return self.request("POST", path, **kwargs)

    def patch(self, path: str, **kwargs: Any) -> httpx.Response:
        return self.request("PATCH", path, **kwargs)

    def delete(self, path: str, **kwargs: Any) -> httpx.Response:
        return self.request("DELETE", path, **kwargs)


# ── Async HTTP client ──────────────────────────────────────────────────────


class AsyncHTTP:
    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        timeout: float,
        max_retries: int,
    ):
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers=_build_headers(api_key),
            timeout=timeout,
        )
        self._max_retries = max_retries

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "AsyncHTTP":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()

    async def request(
        self,
        method: str,
        path: str,
        *,
        memory_id: str | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        import asyncio

        attempts = self._max_retries
        if method.upper() not in _REPLAYABLE_METHODS:
            attempts = min(attempts, 1)
        for attempt in range(attempts):
            try:
                resp = await self._client.request(method, path, **kwargs)
            except httpx.RequestError as exc:
                if attempt < attempts - 1:
                    await asyncio.sleep(_backoff(attempt))
                    continue
                label = "Request timed out" if isinstance(exc, httpx.TimeoutException) else "Connection error"
                raise CortexError(f"{label}: {exc}") from exc
            if attempt < attempts - 1:
                delay = _retry_delay(resp, attempt)
                if delay is not None:
                    await asyncio.sleep(delay)
                    continue
            _raise_for_status(resp, memory_id=memory_id)
            return resp
        raise CortexError("Request failed after retries")

    async def get(self, path: str, **kwargs: Any) -> httpx.Response:
        return await self.request("GET", path, **kwargs)

    async def post(self, path: str, **kwargs: Any) -> httpx.Response:
        return await self.request("POST", path, **kwargs)

    async def patch(self, path: str, **kwargs: Any) -> httpx.Response:
        return await self.request("PATCH", path, **kwargs)

    async def delete(self, path: str, **kwargs: Any) -> httpx.Response:
        return await self.request("DELETE", path, **kwargs)
