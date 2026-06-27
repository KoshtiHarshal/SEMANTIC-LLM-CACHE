# Semantic LLM Cache — Vector-Based Response Caching Proxy

A backend service that caches LLM responses by **meaning**, not exact text — cutting redundant API calls and latency. Built with Python, FastAPI, and Supabase pgvector as a portfolio project.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688?logo=fastapi&logoColor=white)
![Supabase](https://img.shields.io/badge/Supabase-pgvector-3ECF8E?logo=supabase&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-3FB950)

---

## 🧠 About

**Semantic LLM Cache** is a caching proxy that sits in front of any LLM API and returns stored answers for semantically equivalent questions — not just byte-identical ones.

When a user asks *"What's France's capital city?"* and the cache already holds an answer to *"What is the capital of France?"*, it serves the stored response in **~713 ms** instead of spending 4–7 seconds and API credits on a redundant LLM call.

The business case is simple: LLM inference is expensive and slow, and most production traffic contains heavy prompt repetition. This service measures and exploits that repetition.

---

## ✨ Core Capabilities

### ✅ Implemented
- **Semantic Caching** — Matches prompts by embedding similarity (cosine), so paraphrases hit the cache instead of triggering a new LLM call
- **OpenAI-Compatible API** — Exposes `/v1/chat/completions`; drop-in in front of any existing LLM client
- **Cacheability Gate** — Skips caching for time-sensitive (`today`, `latest`, …) or creative (`random`, `surprise me`, …) prompts that shouldn't be reused
- **TTL + LRU Eviction** — Entries expire after a configurable window; least-recently-used rows are evicted past a capacity cap
- **Single-Flight Coalescing** — Solves the cache-stampede problem: concurrent identical misses trigger exactly one upstream call
- **Namespace + Model Isolation** — Cache lookups are scoped to `(namespace, model)` so tenants and models can't pollute each other
- **Empirical Threshold Tuning** — A reproducible harness that sweeps the similarity threshold and reports precision/recall/F1 to justify the chosen value
- **Metrics Endpoint** — Live `/stats` with hit rate, latency, calls avoided, and speedup factor
- **Pluggable Vector Store** — Abstract `VectorStore` interface with a `PgVectorStore` implementation
- **Dockerized** — `docker compose up --build` to run

---

## 🏗 Architecture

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

---

## ⚙️ Components

| Module | Responsibility |
|---|---|
| `app/core/embedder.py` | Wraps `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dim). Loaded once at startup via FastAPI lifespan; ~5 ms/embed on CPU |
| `app/core/vector_store.py` | Abstract `VectorStore` + `PgVectorStore` (Supabase + pgvector). Sync `psycopg` wrapped in `asyncio.to_thread()`; cosine `<=>` search over an HNSW index |
| `app/core/cache.py` | Hit/miss brain: embed → nearest-neighbour search within `(namespace, model)` → hit only if `similarity ≥ SIMILARITY_THRESHOLD`; stores responses with TTL on miss, bumps LRU fields on hit |
| `app/core/coalescer.py` | Single-flight lock keyed on `SHA-256(messages + namespace + model)` — stampede protection |
| `app/core/metrics.py` | In-memory counters exposed at `/stats` |

**Cacheability gate** — Skips the cache entirely for prompts containing time-sensitive words (`today`, `now`, `current`, `latest`, `breaking`, `real-time`, …) or explicit creativity requests (`random`, `surprise me`, …). Flagged in the response as `"cacheable": false`.

**Single-flight coalescer** — Solves the **cache stampede** problem:

> Without coalescing: 10 concurrent identical requests all find an empty cache, all call the LLM simultaneously → 10× cost, 10 duplicate DB writes.
>
> With coalescing: the first request (the **leader**) acquires an `asyncio.Lock` keyed on the prompt hash. The other 9 (the **waiters**) block on the same lock. When the leader finishes and releases — having stored the result — the waiters re-check the cache, find the stored answer, and return it. **One upstream call, one DB write, regardless of concurrency.**

**`/stats` shape** (values from a real session):
```json
{
  "total_requests": 5906,
  "cache_hits": 5887,
  "cache_misses": 19,
  "hit_rate": 0.997,
  "avg_hit_latency_ms": 712.6,
  "avg_miss_latency_ms": 5437.0,
  "calls_avoided": 5887,
  "speedup_factor": 7.6
}
```

---

## 🎯 Threshold Tuning

The core engineering problem: the similarity threshold is a **precision–recall tradeoff knob**.

- **Too high (e.g. 0.99):** behaves like an exact-match cache. Almost nothing hits. No value.
- **Too low (e.g. 0.70):** false hits — the cache serves the *wrong* answer. Worse than a miss.

`eval/tune_threshold.py` sweeps 0.70 → 0.99 across 40 hand-labeled prompt pairs (22 paraphrase pairs that should hit, 18 different-intent pairs that should not) and plots precision, recall, and F1:

![Threshold curve](eval/threshold_curve.png)

**Key findings from the sweep:**

| Threshold | Precision | Recall | F1 | Notes |
|---|---|---|---|---|
| 0.73 | 0.913 | 0.955 | **0.933** | F1 peak — 2 false positives |
| 0.85 | 0.938 | 0.682 | 0.790 | Config default — 1 false positive (WWII/WWI pair) |
| 0.89 | 1.000 | 0.545 | 0.706 | Zero false positives |

The F1-maximizing threshold is **0.73**, but the dataset reveals a hard edge case: *"What year did World War II end?"* vs *"What year did World War I end?"* scores **0.882** — high enough to pass at 0.73, 0.85, and even 0.88, returning the wrong year. It is excluded only at **0.89** (first threshold where 0.882 < t).

**Chosen threshold: 0.85** — a deliberate conservative choice. At 0.85, the WWII/WWI pair is the one known false positive; it is an accepted risk for the throughput gain over 0.89. For use cases where incorrect cached answers are acceptable (e.g. code formatting, stylistic rewriting), 0.73 would give better throughput.

This tradeoff — and the concrete WWII/WWI example — is why threshold selection requires empirical measurement, not a guess.

---

## 📈 Performance

Measured locally: Ollama `llama3.2`, Supabase hosted pgvector, `all-MiniLM-L6-v2` on CPU.

| Metric | Value |
|---|---|
| Total requests | 5,906 |
| LLM calls avoided | **5,887** |
| Hit rate | **99.7%** |
| Avg hit latency | 712.6 ms |
| Avg miss latency | 5,437 ms |
| Speedup on hit | **7.6×** |

> Cumulative session metrics sourced from the live `/stats` endpoint — reproducible by hitting `/stats` after traffic.
>
> **Note:** the 99.7% hit rate reflects highly repetitive test traffic. Real-world hit rates depend entirely on how much actual prompt repetition exists in production traffic.

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| Web Framework | FastAPI (async) |
| Embeddings | `sentence-transformers` — `all-MiniLM-L6-v2` (384-dim, local) |
| Vector Store | Supabase (PostgreSQL + pgvector) |
| Vector Index | HNSW (`vector_cosine_ops`) |
| Upstream LLM | Ollama (`llama3.2`) / any OpenAI-compatible endpoint |
| DB Driver | `psycopg` (sync, via `asyncio.to_thread`) |
| Load Testing | Locust |
| Containerization | Docker + docker-compose |

---

## 🗄 Database Schema

### `cache_entries`
| Column | Type | Description |
|---|---|---|
| id | uuid | Primary key |
| namespace | text | Tenant/app isolation (default `default`) |
| prompt_text | text | Original prompt |
| embedding | vector(384) | MiniLM embedding |
| response_text | text | Stored LLM response |
| model | text | Upstream model that produced the response |
| created_at | timestamptz | Insert time |
| last_accessed | timestamptz | For LRU eviction |
| access_count | int | Hit counter |
| expires_at | timestamptz | TTL expiry |
| tokens_saved | int | Cost-tracking metadata |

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

## 📁 Project Structure
```
semantic-llm-cache/
│
├── app/
│   ├── main.py                # FastAPI app + lifespan (loads embedder once)
│   ├── config.py              # threshold, TTL, capacity, DB + upstream config
│   ├── api/
│   │   └── routes.py          # /v1/chat/completions, /stats, /health, /namespaces
│   ├── core/
│   │   ├── embedder.py        # sentence-transformers wrapper
│   │   ├── cache.py           # hit/miss decision logic
│   │   ├── vector_store.py    # abstract base + PgVectorStore
│   │   ├── coalescer.py       # single-flight stampede protection
│   │   └── metrics.py         # hit rate / latency / speedup counters
│   └── models/
│       └── schemas.py         # pydantic request/response models
│
├── eval/
│   ├── dataset.jsonl          # 40 labeled prompt pairs
│   ├── tune_threshold.py      # threshold sweep → precision/recall/F1 → PNG
│   └── threshold_curve.png    # generated plot
│
├── tests/
│   └── locustfile.py          # load-test scenarios
│
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── requirements.txt
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.11+
- A Supabase project (with the `vector` extension)
- (Optional) Ollama with a pulled model — or use `UPSTREAM_MODE=stub`

### Setup

1. **Clone the repo**
   ```bash
   git clone https://github.com/KoshtiHarshal/semantic-llm-cache.git
   cd semantic-llm-cache
   ```

2. **Install dependencies**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate            # Windows
   # source .venv/bin/activate       # Unix
   pip install -r requirements.txt
   ```

3. **Configure**
   ```bash
   cp .env.example .env              # fill in SUPABASE_DB_URL; set UPSTREAM_MODE=stub to skip Ollama
   ```

4. **Run the schema** in the Supabase SQL editor (see [Database Schema](#-database-schema)).

5. **Start the server**
   ```bash
   uvicorn app.main:app --port 8000
   ```

6. **Test it**

   First call → cache **miss**:
   ```bash
   curl -X POST http://localhost:8000/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"messages": [{"role": "user", "content": "What is the capital of France?"}]}'
   ```

   Paraphrase → cache **hit**:
   ```bash
   curl -X POST http://localhost:8000/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"messages": [{"role": "user", "content": "What is France'\''s capital city?"}]}'
   ```

   > **Windows / PowerShell:** the built-in `curl` mangles JSON. Use `Invoke-RestMethod` instead:
   > ```powershell
   > Invoke-RestMethod -Uri http://localhost:8000/v1/chat/completions -Method Post `
   >   -ContentType "application/json" `
   >   -Body '{"messages":[{"role":"user","content":"What is the capital of France?"}]}'
   > ```

### 🐳 Docker
```bash
docker compose up --build
```

---

## 🧩 Namespace Isolation

Every request includes an optional `namespace` field (default `"default"`). Cache lookups are scoped to `(namespace, model)`, so different users, tenants, or applications cannot pollute each other's caches.

```bash
# List active namespaces
curl http://localhost:8000/namespaces
```

---

## 🔮 Known Improvements

- **HNSW at scale** — The schema already uses an HNSW index. At small table sizes brute-force and HNSW are equivalent; at 100k+ entries HNSW's sub-linear retrieval (~O(log n)) becomes critical. Tunable via `m` and `ef_construction`.
- **Embedder versioning** — `all-MiniLM-L6-v2` produces a fixed 384-dim space. Swapping models produces an incompatible space — every stored vector becomes meaningless. Fix: namespace entries by `EMBEDDER_VERSION` or flush on model change. Currently flagged via an `EMBEDDER_VERSION` constant in `embedder.py`.
- **Persistent metrics** — `/stats` counters reset on restart. Production fix: persist hit/miss events to a table or push to Prometheus.
- **Streaming (SSE)** — The proxy buffers the full LLM response before returning. True streaming would forward SSE chunks while still assembling the response for storage on miss.
- **Connection pooling** — Each DB operation opens/closes a `psycopg` connection. A `psycopg_pool.ConnectionPool` would cut per-request overhead under high concurrency.

---

## 👨‍💻 Developer

**Harshal Koshti**
- 4th Year Computer Engineering (Software Engineering) Student
- 📍 Surat, Gujarat, India
- 🔗 [LinkedIn](https://linkedin.com/in/harshalkoshti01)
- 🐙 [GitHub](https://github.com/KoshtiHarshal)

---

## 📌 Project Status

> ✅ Complete — a finished, self-contained portfolio project.

Built to demonstrate backend engineering depth: vector search, caching strategy, concurrency handling, and empirical evaluation — beyond a typical LLM API wrapper.

---

## 📄 License

Copyright © 2026 Harshal Koshti. All rights reserved.

This project is currently closed source. The code is shared publicly
for portfolio and demonstration purposes only. Copying, distributing,
or building upon this project without explicit written permission
from the author is not permitted.