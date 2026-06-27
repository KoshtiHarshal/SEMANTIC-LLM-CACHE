# Semantic LLM Cache

A caching proxy that sits in front of any LLM API and returns stored answers for semantically equivalent questions — not just byte-identical ones. When a user asks "What's France's capital city?" and the cache already holds an answer to "What is the capital of France?", it serves the stored response in ~713 ms instead of spending 4–7 seconds and API credits on a redundant LLM call. The business case is simple: LLM inference is expensive and slow; most production traffic contains heavy prompt repetition. This service measures and exploits that repetition.

---

## Architecture

```
Client
  │
  ▼
FastAPI proxy  (/v1/chat/completions)
  │
  ├─ Cacheability gate ──── time/randomness words? ──► skip cache, call LLM directly
  │
  ├─ Embed prompt (MiniLM, 384-dim, local, ~5 ms)
  │
  ├─ Vector search (pgvector cosine, Supabase)
  │       └─ similarity ≥ threshold? ──► HIT: return stored answer (~713 ms total)
  │
  └─ MISS path
        │
        ├─ Single-flight coalescer (asyncio lock per prompt hash)
        │       └─ already inflight? ──► wait, re-check cache (waiter path)
        │
        ├─ Call upstream LLM (Ollama / any OpenAI-compatible endpoint)
        │
        ├─ Store embedding + response in Supabase (with TTL + LRU eviction)
        │
        └─ Return response (~4–7 s for Ollama llama3.2)
```

### Components

**Embedder** (`app/core/embedder.py`) — `sentence-transformers` with `all-MiniLM-L6-v2` (384 dimensions). Loaded once at startup via FastAPI lifespan; never reloaded per-request. Embedding takes ~5 ms on CPU.

**Vector store** (`app/core/vector_store.py`) — Abstract `VectorStore` base with a single `PgVectorStore` implementation backed by Supabase + pgvector. Uses sync `psycopg` calls wrapped in `asyncio.to_thread()` (avoids Windows ProactorEventLoop incompatibility with psycopg async). Search uses cosine distance (`<=>` operator); HNSW index on `embedding` for sub-linear retrieval at scale.

**Cache logic** (`app/core/cache.py`) — Embeds the incoming prompt, queries the nearest neighbour within the same `namespace` + `model` scope. Returns a hit only if `similarity ≥ SIMILARITY_THRESHOLD`. On miss: stores the upstream response with a TTL timestamp. On hit: bumps `last_accessed` and `access_count` for LRU tracking.

**Cacheability gate** — Skips the cache entirely for prompts containing time-sensitive words (`today`, `now`, `current`, `latest`, `breaking`, `real-time`, …) or explicit creativity requests (`random`, `surprise me`, …). These would return stale or nonsensical answers. Flagged in the response as `"cacheable": false`.

**TTL + LRU eviction** — Every insert sets `expires_at = now() + CACHE_TTL_SECONDS`. Expired entries are excluded from vector search. When `COUNT(*)` exceeds `CACHE_MAX_ENTRIES`, the least-recently-accessed rows are deleted in the same insert transaction.

**Single-flight coalescer** (`app/core/coalescer.py`) — Solves the **cache stampede** problem:

> Without coalescing: 10 concurrent identical requests all find an empty cache, all call the LLM simultaneously → 10× cost, 10 duplicate DB writes.
>
> With coalescing: the first request (the **leader**) acquires an `asyncio.Lock` keyed on `SHA-256(messages + namespace + model)`. The other 9 (the **waiters**) block on the same lock. When the leader finishes and releases — having stored the result — the waiters re-check the cache, find the stored answer, and return it. **One upstream call, one DB write, regardless of concurrency.**

The coalescer operates at the exact-prompt-hash level. Near-paraphrases each get their own key but will still hit the cache via similarity search on subsequent requests.

**Metrics** (`app/core/metrics.py`) — In-memory counters (resets on restart). Exposed at `/stats`:
```json
{
  "total_requests": 5906,
  "cache_hits": 5887,
  "cache_misses": 19,
  "skipped_uncacheable": ...,
  "hit_rate": 0.997,
  "avg_hit_latency_ms": 712.6,
  "avg_miss_latency_ms": 5437.0,
  "calls_avoided": 5887,
  "speedup_factor": 7.6
}
```
*(Values from a real session; `skipped_uncacheable` varies with traffic mix.)*

---

## Threshold Tuning

The core engineering problem: the similarity threshold is a precision–recall tradeoff knob.

- **Too high (e.g. 0.99):** behaves like an exact-match cache. Almost nothing hits. No value.
- **Too low (e.g. 0.70):** false hits — the cache serves the wrong answer. Worse than a miss.

`eval/tune_threshold.py` sweeps 0.70 → 0.99 across 40 hand-labeled prompt pairs (22 paraphrase pairs that should hit, 18 different-intent pairs that should not) and plots precision, recall, and F1:

![Threshold curve](eval/threshold_curve.png)

**Key findings from the sweep:**

| Threshold | Precision | Recall | F1 | Notes |
|---|---|---|---|---|
| 0.73 | 0.913 | 0.955 | **0.933** | F1 peak — 2 false positives |
| 0.85 | 0.938 | 0.682 | 0.790 | Config default — 1 false positive (WWII/WWI pair) |
| 0.89 | 1.000 | 0.545 | 0.706 | Zero false positives |

The F1-maximizing threshold is **0.73**, but this dataset reveals a hard edge case: "What year did World War II end?" vs "What year did World War I end?" scores **0.882** — high enough to pass at 0.73, 0.85, and even 0.88, returning the wrong year. It is excluded only at **0.89** (first threshold where 0.882 < t). Serving the wrong answer is worse than a miss.

**Chosen threshold: 0.85** — a deliberate conservative choice. At 0.85, the WWII/WWI pair is the one known false positive; it is an accepted risk for the throughput gain over 0.89. For use cases where incorrect cached answers are acceptable (e.g., code formatting, stylistic rewriting), 0.73 would give better throughput.

This tradeoff — and the concrete WWII/WWI example — is the reason threshold selection requires empirical measurement, not a guess.

Dataset breakdown: 40 pairs, 22 should-hit (paraphrases), 18 should-not-hit (different intent/topic).

---

## Performance Numbers

Measured locally: Ollama `llama3.2`, Supabase hosted pgvector, `all-MiniLM-L6-v2` on CPU.

| Metric | Value |
|---|---|
| Total requests | 5,906 |
| LLM calls avoided | **5,887** |
| Hit rate | **99.7%** |
| Avg hit latency | 712.6 ms |
| Avg miss latency | 5,437 ms |
| Speedup on hit | **7.6×** |

> Cumulative session metrics sourced from the live `/stats` endpoint. Reproducible: hit `/stats` after traffic to see the same counters.

---

## Running Locally

```bash
# 1. Install dependencies
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # Windows
# source .venv/bin/activate && pip install -r requirements.txt  # Unix

# 2. Configure
cp .env.example .env   # fill in SUPABASE_DB_URL; set UPSTREAM_MODE=stub to skip Ollama

# 3. Run the schema in Supabase SQL editor (see schema below)

# 4. Start
uvicorn app.main:app --port 8000

# 5. Test
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "What is the capital of France?"}]}'

# Second call with paraphrase → cache hit
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "What'\''s France'\''s capital city?"}]}'
```

## Docker

```bash
docker compose up --build
```

---

## Supabase Schema

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE cache_entries (
  id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  namespace     TEXT NOT NULL DEFAULT 'default',
  prompt_text   TEXT NOT NULL,
  embedding     VECTOR(384) NOT NULL,
  response_text TEXT NOT NULL,
  model         TEXT NOT NULL,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
  last_accessed TIMESTAMPTZ NOT NULL DEFAULT now(),
  access_count  INT NOT NULL DEFAULT 0,
  expires_at    TIMESTAMPTZ,
  tokens_saved  INT
);

CREATE INDEX ON cache_entries USING hnsw (embedding vector_cosine_ops);
```

---

## Namespace Isolation

Every request includes an optional `namespace` field (default: `"default"`). Cache lookups are scoped to `(namespace, model)` — different users, tenants, or applications cannot pollute each other's caches.

```bash
# List active namespaces
curl http://localhost:8000/namespaces
```

---

## Known Improvements

**HNSW at scale** — The schema already uses an HNSW index (`vector_cosine_ops`). At small table sizes, brute-force and HNSW are equivalent. At 100k+ entries, HNSW's sub-linear retrieval (~O(log n)) becomes critical. Tunable via `m` (graph connectivity) and `ef_construction` (build-time quality) parameters on the index.

**Embedder versioning** — `all-MiniLM-L6-v2` produces a fixed 384-dimensional vector space. Swapping to a different model (e.g. `text-embedding-3-small`) produces an incompatible space — every stored vector becomes meaningless. The fix: namespace cache entries by `EMBEDDER_VERSION` or flush on model change. Currently marked with `EMBEDDER_VERSION = "all-MiniLM-L6-v2"` in `embedder.py` as a reminder.

**Persistent metrics** — `/stats` counters reset on restart. Production fix: write hit/miss events to a `metrics` table or push to Prometheus.

**Streaming (SSE)** — The proxy currently buffers the full LLM response before returning. True streaming would require forwarding SSE chunks and still storing the assembled response on miss.

**Connection pooling** — Each DB operation opens and closes a `psycopg` connection. A `psycopg_pool.ConnectionPool` would reduce per-request overhead under high concurrency.
