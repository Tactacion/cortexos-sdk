# CortexOS Python SDK

The official Python SDK for [CortexOS](https://cortexos.ai) — persistent memory and EAS attribution for LLM agents.

## Installation

```bash
pip install cortexos
```

## Quick start

```python
from cortexos import Cortex

cx = Cortex(api_key="sk-...", agent_id="support-bot")

# Store a memory
mem = cx.remember(
    "User prefers email over Slack for all communications",
    importance=0.85,
    tags=["preferences", "communication"],
    metadata={"source": "conversation_123"},
)

# Semantic recall
results = cx.recall("how does the user want to be contacted?", top_k=5)
for r in results:
    print(f"[{r.score:.2f}] {r.memory.content}")

# EAS attribution — score which memories contributed to your LLM response
attr = cx.attribute(
    query="How should I contact the user?",
    response="Based on their preferences, contact them via email.",
    memory_ids=[mem.id],
)
print(attr.scores)  # {"mem_xxx": 0.91}

# Combined recall + attribution in one call
result = cx.recall_and_attribute(
    query="How should I reach the user?",
    response="Contact via email.",
    top_k=10,
)
```

## Async usage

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

## API reference

### `Cortex` / `AsyncCortex`

| Method | Description |
|--------|-------------|
| `remember(content, *, importance, tags, metadata, tier, ttl)` | Store a new memory |
| `get(memory_id)` | Fetch a memory by ID |
| `update(memory_id, *, importance, tags, metadata, tier)` | Update memory fields |
| `forget(memory_id)` | Soft-delete a memory |
| `list(*, limit, offset, tier, sort_by, order)` | Paginated memory listing |
| `recall(query, *, top_k, min_score, tags)` | Semantic search |
| `attribute(query, response, memory_ids)` | Run EAS attribution |
| `recall_and_attribute(query, response, *, top_k, min_score)` | Recall + attribute |

### Types

- **`Memory`** — `id`, `content`, `agent_id`, `tier`, `importance`, `tags`, `metadata`, `retrieval_count`, `created_at`
- **`RecallResult`** — `memory: Memory`, `score: float`
- **`Attribution`** — `transaction_id`, `query`, `response`, `scores: dict[str, float]`
- **`RecallAndAttributeResult`** — `memories: list[RecallResult]`, `attribution: Attribution`
- **`Page`** — `items: list[Memory]`, `total`, `offset`, `limit`, `has_more`

### Errors

| Exception | When |
|-----------|------|
| `CortexError` | Base class for all SDK errors |
| `AuthError` | Invalid or missing API key (401/403) |
| `RateLimitError` | Too many requests (429); has `.retry_after` |
| `MemoryNotFoundError` | Memory ID does not exist (404) |
| `ValidationError` | Invalid request payload (422) |
| `ServerError` | Unexpected 5xx from the server |

## Configuration

```python
cx = Cortex(
    agent_id="my-agent",
    api_key="sk-...",           # Optional if server has no auth
    base_url="http://localhost:8000",
    timeout=30.0,               # Per-request timeout (seconds)
    max_retries=3,              # Total attempts for replayable reads
)
```

### Retry safety

`max_retries` counts total attempts (the existing SDK convention); zero
continues to disable requests. Automatic retries apply only to GET, HEAD and
OPTIONS, on transport failures or HTTP 429/500/502/503/504. POST, PATCH and
DELETE are sent at most once per SDK call, because a lost response does not
prove that the server failed to commit a mutation. This is an intentional
behavior change: callers must reconcile ambiguous write outcomes before
retrying. The SDK does not claim server-side idempotency or exactly-once
execution, and replayable reads may still have server-side effects such as
retrieval counters.

Read retries use exponential backoff (0.5 seconds initially, capped at 60
seconds) and honor valid `Retry-After` delays in seconds or HTTP-date format.
If the requested delay exceeds 60 seconds, the response error is surfaced
without retrying early. This is a per-delay cap, not an overall request deadline.
`RateLimitError.retry_after` exposes the parsed delay even on the final attempt.

## Running tests

```bash
# Unit tests (no server required)
pip install "cortexos[dev]"
pytest tests/test_client.py tests/test_retry_safety.py -v

# Integration tests (requires a running cortex-engine)
pytest tests/test_integration.py -v
```
