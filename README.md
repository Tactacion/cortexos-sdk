# CortexOS Python SDK

Python client for [CortexOS](https://cortexos.ai) - persistent memory and attribution for LLM agents. It stores and searches an agent's memories, scores how much each memory contributed to a response (EAS attribution), and runs a claim-by-claim hallucination check on a response (CAMA). All of that runs in the CortexOS engine (`cortex-engine`, not in this repo). The SDK builds the HTTP requests with httpx, retries them, and turns the JSON that comes back into pydantic models.

![Overview: agent code calls Cortex or AsyncCortex, which send requests through SyncHTTP or AsyncHTTP to the external cortex-engine API and turn the JSON into models](docs/figures/overview.svg)

*Figure 1 - the sync and async clients are two copies of the same path to one engine API. Both build the models in `types.py`, and both HTTP layers raise the exceptions in `errors.py`.*

## Setup & Run

Needs Python 3.11+ and a running CortexOS engine. Without `base_url` the client talks to `http://localhost:8000`.

```bash
pip install cortexos        # the package name in pyproject.toml
pip install -e .            # or from a clone - pulls in httpx and pydantic
pip install -e ".[dev]"     # plus pytest, pytest-asyncio and respx for the tests
```

The commands in this section come from `pyproject.toml`, the earlier README and the scripts' docstrings, and were not re-run for this write-up.

### Quick start

```python
from cortexos import Cortex

cx = Cortex(api_key="sk-...", agent_id="support-bot")

# store a memory
mem = cx.remember(
    "User prefers email over Slack for all communications",
    importance=0.85,
    tags=["preferences", "communication"],
    metadata={"source": "conversation_123"},
)

# semantic recall
results = cx.recall("how does the user want to be contacted?", top_k=5)
for r in results:
    print(f"[{r.score:.2f}] {r.memory.content}")

# EAS attribution - score which memories contributed to your LLM response
attr = cx.attribute(
    query="How should I contact the user?",
    response="Based on their preferences, contact them via email.",
    memory_ids=[mem.id],
)
print(attr.scores)  # {memory_id: score}

# recall + attribution in one call
result = cx.recall_and_attribute(
    query="How should I reach the user?",
    response="Contact via email.",
    top_k=10,
)

# CAMA hallucination check on a response
cama = cx.check(
    query="How should I contact the user?",
    response="Contact them via email.",
    memory_ids=[mem.id],
)
print(cama.hallucination_index)
for c in cama.claims:
    print(c.is_hallucination, c.claim)
```

### Async usage

```python
import asyncio
from cortexos import AsyncCortex

async def main():
    async with AsyncCortex(api_key="sk-...", agent_id="my-agent") as cx:
        mem = await cx.remember("User lives in Tokyo", importance=0.7)
        results = await cx.recall("where does the user live?")
        await cx.forget(mem.id)

asyncio.run(main())
```

### Configuration

```python
cx = Cortex(
    agent_id="my-agent",                # default namespace for every call
    api_key="sk-...",                   # sent as "Authorization: Bearer <key>", None if the engine has no auth
    base_url="http://localhost:8000",   # default
    timeout=30.0,                       # per-request timeout in seconds (default)
    max_retries=3,                      # attempts per request, the first one included (default)
)
```

`Cortex` also works as a context manager (`with Cortex(...) as cx:`), and `close()` / `aclose()` shut the connection pool.

### Tests and scripts

```bash
pytest tests/test_client.py -v        # 26 unit tests, httpx mocked with respx, no server needed
pytest tests/test_integration.py -v   # 15 tests against a running cortex-engine
python scripts/sdk_demo.py            # end-to-end demo against a local engine
python scripts/test_errors.py         # checks the exception types against a local engine
```

The integration tests read `CORTEX_BASE_URL` (default `http://localhost:8000`) and `CORTEX_ADMIN_SECRET`, and skip themselves when nothing is listening at that address or `/healthz` does not return 200.

## How It Works

![Request sequence for one agent turn: remember() is one POST, recall() is one GET, the LLM call is the caller's own code, check() is two POSTs chained by the transaction id](docs/figures/how-it-works.svg)

*Figure 2 - one agent turn. The SDK never calls an LLM itself. `check()` is `attribute()` followed by `cama_attribute()` on the transaction id the first call returns.*

`Cortex` and `AsyncCortex` have the same methods. Each one owns a single httpx client (`SyncHTTP` / `AsyncHTTP` in `cortexos/_http.py`) set up with the base URL, `Content-Type: application/json` and the bearer token (only when `api_key` is set). Every route the clients call sits under `/api/v1`.

A few fields change name or place on the way to the engine:

- `importance` is sent as `criticality` - `Memory.importance` reads it back from the same field
- `tags` and `ttl` are stored inside `metadata` as `_tags` and `_ttl_seconds` - `Memory._from_api()` moves `_tags` back out into `Memory.tags`
- `tier` is `"hot"`, `"warm"` (default) or `"cold"`
- `recall()` sends only `q`, `agent_id` and `top_k`. `min_score` and `tags` are applied in the client to what comes back
- `Page.has_more` is computed in the client as `offset + len(items) < total`

Attribution happens in the engine. `attribute()` creates a transaction and gets back one score per memory id (the integration tests expect these to sum to about 1.0). For CAMA (Claim-Aware Memory Attribution) the `cama_attribute()` docstring says the engine splits the response into claims, runs NLI entailment, computes Shapley values and flags hallucinations. The SDK returns that as a `CAMAAttribution`.

### Retries and errors

Every request goes through one loop in `_http.py`. `max_retries` is the number of attempts in total, with sleeps of 0.5s, 1s, 2s ... between them (`0.5 * 2**attempt`). These raise straight away:

- 401 / 403 -> `AuthError`
- 422 -> `ValidationError`
- 404 on a call that names a memory id (`get`, `update`, `forget`) -> `MemoryNotFoundError`

Anything else that fails is tried again: 429, any 5xx, other 4xx, timeouts and connection errors. After the last attempt the last error is raised, with timeouts and connection errors wrapped in a plain `CortexError`.

## API Reference

### `Cortex` / `AsyncCortex`

Methods marked with `*` also take `agent_id=` to override the client's default for that call.

| Method | Description | Request |
|--------|-------------|---------|
| `remember(content, *, importance, tags, metadata, tier, ttl)` * | store a new memory | `POST /memories` |
| `get(memory_id)` | fetch a memory by id | `GET /memories/{id}` |
| `update(memory_id, *, importance, tags, metadata, tier)` | update memory fields | `PATCH /memories/{id}`, plus a `GET` first when `tags` or `metadata` is given |
| `forget(memory_id)` | soft-delete a memory | `DELETE /memories/{id}` |
| `list(*, limit, offset, tier, sort_by, order)` * | paginated listing (default 50 per page) | `GET /memories` |
| `recall(query, *, top_k, min_score, tags)` * | semantic search | `GET /memories/search` |
| `attribute(query, response, memory_ids)` * | EAS attribution | `POST /transactions` |
| `cama_attribute(transaction_id)` | CAMA on an existing transaction | `POST /attribution/{id}/cama` |
| `check(query, response, memory_ids)` * | `attribute()` then `cama_attribute()` | both of the above |
| `recall_and_attribute(query, response, *, top_k, min_score)` * | `recall()` then `attribute()` on the recalled ids | `GET` then `POST` |
| `forget_all()` * | delete every memory of the agent, returns the count | `GET /memories` 50 at a time, one `DELETE` per memory |

### Types

- **`Memory`** - `id`, `content`, `agent_id`, `tier`, `importance`, `tags`, `metadata`, `retrieval_count`, `created_at`, `last_accessed`
- **`RecallResult`** - `memory: Memory`, `score: float` (the engine's `similarity`)
- **`Attribution`** - `transaction_id`, `query`, `response`, `scores: dict[str, float]`
- **`RecallAndAttributeResult`** - `memories: list[RecallResult]`, `attribution: Attribution`
- **`Page`** - `items: list[Memory]`, `total`, `offset`, `limit`, `has_more`
- **`CAMAAttribution`** - `transaction_id`, `scores`, `claims: list[CAMAClaim]`, `unsupported_claims`, `hallucination_index`, `dead_memories`, `method`, `num_claims`, `num_nli_calls`, `latency_ms`
- **`CAMAClaim`** - `claim`, `claim_type` (`factual` / `synthesis` / `opinion`), `support_type` (`essential` / `redundant` / `unsupported`), `sources: list[CAMAClaimSource]`, `best_entailment`, `is_hallucination`, `hallucination_reason`
- **`CAMAClaimSource`** - `memory_id`, `shapley_value`, `entailment`

`EASScore` (`memory_id`, `score`) is exported as well, but no client method returns it.

### Errors

| Exception | When |
|-----------|------|
| `CortexError` | base class for all SDK errors, also timeouts, connection errors and unexpected 4xx. Has `.status_code` and `.response_body` |
| `AuthError` | invalid or missing API key (401/403) |
| `RateLimitError` | too many requests (429), has `.retry_after` from the `Retry-After` header |
| `MemoryNotFoundError` | memory id does not exist (404), has `.memory_id` |
| `ValidationError` | invalid request payload (422) |
| `ServerError` | 5xx from the engine |

## What's In The Repo

- `cortexos/client.py` - `Cortex`, the sync client, and `_memory_payload()` which both clients use to build `POST /memories`
- `cortexos/async_client.py` - `AsyncCortex`, the same methods with `await`
- `cortexos/_http.py` - `SyncHTTP` / `AsyncHTTP`: auth header, retry loop, status code -> exception
- `cortexos/types.py` - the pydantic models above
- `cortexos/errors.py` - the exception classes
- `tests/test_client.py` - unit tests for both clients, the retry path and the models, with respx mocks
- `tests/test_integration.py` - tests against a live engine. Each test gets its own `sdk-integ-<hex>` agent and deletes its memories afterwards
- `scripts/sdk_demo.py` - stores 5 memories about a solar site, recalls, runs `check()` on a grounded and on a mixed response with invented numbers, and asserts the mixed one gets the higher `hallucination_index`
- `scripts/test_errors.py` - plain script (not pytest) for `MemoryNotFoundError`, an unreachable host and deleting a missing memory

## Optimizations Implemented (marked in code with opt: comments)

- `cortexos/client.py`, `cortexos/async_client.py` `recall()` - tag filter uses `tag_set.isdisjoint(...)` instead of `tag_set.intersection(...)` - no temporary set per result and it stops at the first shared tag (small next to the HTTP round trip, same results)

## Optimizations Worth Doing Next (not done here)

- `_http.py` `SyncHTTP.request()` / `AsyncHTTP.request()` - the `except (RateLimitError, ServerError, CortexError)` clause also catches the plain `CortexError` for a 400 or a 404 without a memory id, so a request that cannot succeed is sent `max_retries` times with 0.5s + 1s of sleeps (defaults). Catching only `RateLimitError` and `ServerError` there would fail those at once. The catch is that callers see different errors at different times, and anything that relies on a later 404 -> 200 would change.
- same loop, 429 - the sleep is the fixed 0.5s / 1s schedule even when the engine sends `Retry-After`. Sleeping `retry_after` when it is there would match what the engine asks for. Needs a cap, since a large header value would block the caller that long.
- `AsyncCortex.forget_all()` - awaits each `DELETE` one after the other, so a page of 50 is 50 round trips in a row. `asyncio.gather` over the page would overlap them (about one round trip per page). The catch: 50 requests at once can run into the engine's rate limit, and one failure no longer stops the rest.
- `Cortex.update()` / `AsyncCortex.update()` - one `GET` before every `PATCH` that touches tags or metadata, so the metadata can be merged in the client. If the engine merged metadata keys on `PATCH`, that `GET` could go (two round trips -> one). The engine's `PATCH` semantics are not in this repo, so this needs checking there first.
- `recall()` with `tags` - the filter runs after the engine has already cut to `top_k`, so the engine does work for results that get dropped and the caller can get fewer than `top_k`. Passing the tags to `/memories/search` would fix both, if the engine supports it.

## Issues & Special Notes

- needs a running CortexOS engine, which is not in this repo - embedding, search, EAS and CAMA all run there
- `max_retries` counts attempts, not retries (`max_retries=1` is a single try, which is what the unit tests use)
- `recall()` applies `min_score` and `tags` after the engine returns `top_k`, so a filter can leave fewer than `top_k` results
- `update()` with `tags` or `metadata` is two requests: a `GET` for the current metadata, then a `PATCH` with the merged dict
- `ttl` is only written into metadata as `_ttl_seconds` - the SDK does nothing else with it, so expiry is up to the engine
- `RateLimitError.retry_after` is parsed from the header, but the retry loop does not use it
- `scripts/sdk_demo.py` calls `forget_all()` at the start and at the end, which deletes every memory of agent `sdk-demo-agent`. Both scripts have `API_KEY` and `BASE_URL` set at the top for a local engine
- the integration tests create API keys through the engine's `POST /api-keys` endpoint using `CORTEX_ADMIN_SECRET` (the file has a default value for it)

## Requirements

- Python 3.11+
- `httpx>=0.27,<1`, `pydantic>=2.7,<3`
- for the tests: `pytest>=8,<9`, `pytest-asyncio>=0.23,<1`, `respx>=0.21,<1` (the `dev` extra)
- a CortexOS engine reachable over HTTP

MIT licence, see `LICENSE`.

Version 0.1.0, marked Alpha in `pyproject.toml`. The SDK stores nothing locally - every memory, transaction and score lives in the engine.
