"""Offline fault injection for the sync and async retry contract."""
import asyncio
from email.utils import formatdate

import httpx
import pytest

from cortexos import _http
from cortexos.errors import CortexError, RateLimitError, ServerError


@pytest.fixture(params=['sync', 'async'])
def run(request, monkeypatch):
    sleeps = []
    monkeypatch.setattr(_http.time, 'sleep', sleeps.append)

    async def sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, 'sleep', sleep)

    def execute(method, responses, attempts=3):
        calls = []
        iterator = iter(responses)

        def handler(req):
            calls.append(req.method)
            item = next(iterator)
            if isinstance(item, Exception):
                raise item
            status, headers = item if isinstance(item, tuple) else (item, {})
            return httpx.Response(status, headers=headers, text='test')

        transport = httpx.MockTransport(handler)
        error = None
        result = None
        if request.param == 'sync':
            h = _http.SyncHTTP('https://test.invalid', None, 1, attempts)
            h.close()
            h._client = httpx.Client(base_url='https://test.invalid', transport=transport)
            with h:
                try:
                    result = h.request(method, '/x')
                except CortexError as exc:
                    error = exc
        else:
            async def go():
                h = _http.AsyncHTTP('https://test.invalid', None, 1, attempts)
                await h.aclose()
                h._client = httpx.AsyncClient(base_url='https://test.invalid', transport=transport)
                async with h:
                    try:
                        return await h.request(method, '/x'), None
                    except CortexError as exc:
                        return None, exc
            result, error = asyncio.run(go())
        return result, error, calls, sleeps

    return execute


@pytest.mark.parametrize('method', ['POST', 'PATCH', 'DELETE'])
@pytest.mark.parametrize('failure', [503, 429, httpx.ReadTimeout('lost response')])
def test_mutations_never_replayed(run, method, failure):
    result, error, calls, sleeps = run(method, [failure, 200, 200])
    assert result is None and isinstance(error, CortexError)
    assert calls == [method] and sleeps == []


@pytest.mark.parametrize('status', [400, 404, 501])
def test_permanent_errors_not_retried(run, status):
    result, error, calls, sleeps = run('GET', [status, 200])
    assert result is None and error.status_code == status
    assert calls == ['GET'] and sleeps == []


def test_read_backoff(run):
    result, error, calls, sleeps = run('GET', [503, httpx.ConnectError('offline'), 200])
    assert result.status_code == 200 and error is None
    assert len(calls) == 3 and sleeps == [0.5, 1.0]


def test_retry_after_seconds(run):
    result, error, calls, sleeps = run('GET', [(429, {'Retry-After': '7'}), 200])
    assert result.status_code == 200 and sleeps == [7.0]


def test_retry_after_http_date(run, monkeypatch):
    monkeypatch.setattr(_http.time, 'time', lambda: 1700000000.0)
    result, error, calls, sleeps = run('GET', [(503, {'Retry-After': formatdate(1700000010, usegmt=True)}), 200])
    assert result.status_code == 200 and sleeps == [10.0]


def test_long_retry_after_returned_without_early_retry(run):
    result, error, calls, sleeps = run('GET', [(429, {'Retry-After': '120'}), 200])
    assert isinstance(error, RateLimitError) and error.retry_after == 120
    assert calls == ['GET'] and sleeps == []


@pytest.mark.parametrize('header', ['nan', 'inf', '-2', 'invalid'])
def test_invalid_retry_after_uses_backoff(run, header):
    result, error, calls, sleeps = run('GET', [(429, {'Retry-After': header}), 200])
    assert result.status_code == 200 and sleeps == [0.5]


def test_exhaustion_preserves_last_error(run):
    result, error, calls, sleeps = run('GET', [503, 503, (429, {'Retry-After': '3'})])
    assert isinstance(error, RateLimitError) and error.retry_after == 3
    assert len(calls) == 3 and sleeps == [0.5, 1.0]


def test_zero_attempts_legacy_contract(run):
    result, error, calls, sleeps = run('GET', [200], attempts=0)
    assert isinstance(error, CortexError) and calls == []
