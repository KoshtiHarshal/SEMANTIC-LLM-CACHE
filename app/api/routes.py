import time
import uuid
from fastapi import APIRouter, Request
from app.models.schemas import ChatRequest
from app.core.upstream import call_upstream
from app.core import cache
from app.core.metrics import metrics
from app.core.coalescer import coalescer, prompt_key

router = APIRouter()


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/stats")
async def stats():
    return metrics.summary()


@router.get("/namespaces")
async def namespaces(req: Request):
    store = req.app.state.store
    ns_list = await store.list_namespaces()
    return {"namespaces": ns_list}


@router.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest, req: Request):
    store = req.app.state.store
    messages = [m.model_dump() for m in request.messages]

    # Cacheability gate — skip cache for time-sensitive or randomness requests
    if not cache.is_cacheable(messages):
        metrics.record_skip()
        t0 = time.perf_counter()
        upstream = await call_upstream(messages, request.model)
        upstream["cache_hit"] = False
        upstream["cacheable"] = False
        upstream["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return upstream

    t0 = time.perf_counter()

    # Cache lookup
    hit = await cache.lookup(messages, request.namespace, request.model, store)
    if hit:
        entry_id, response_text, similarity = hit
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        metrics.record_hit(latency_ms)
        await store.bump_accessed(entry_id)
        return _hit_response(request.model, response_text, similarity, latency_ms)

    # Miss — use single-flight coalescer to prevent stampedes
    key = prompt_key(messages, request.namespace, request.model)

    async def do_miss():
        up = await call_upstream(messages, request.model)
        text = up["choices"][0]["message"]["content"]
        await cache.store(messages, request.namespace, request.model, text, store)
        return up

    is_leader, upstream = await coalescer.run(key, do_miss)

    if not is_leader:
        # We were a waiter — leader already stored the result, re-check cache
        hit = await cache.lookup(messages, request.namespace, request.model, store)
        if hit:
            entry_id, response_text, similarity = hit
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            metrics.record_hit(latency_ms)
            await store.bump_accessed(entry_id)
            return _hit_response(request.model, response_text, similarity, latency_ms)
        # Rare: leader failed to store — call upstream ourselves
        upstream = await do_miss()

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    metrics.record_miss(latency_ms)
    upstream["cache_hit"] = False
    upstream["cacheable"] = True
    upstream["latency_ms"] = latency_ms
    return upstream


def _hit_response(model: str, response_text: str, similarity: float, latency_ms: float) -> dict:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": response_text},
                "finish_reason": "stop",
            }
        ],
        "cache_hit": True,
        "cacheable": True,
        "similarity": round(similarity, 4),
        "latency_ms": latency_ms,
    }
