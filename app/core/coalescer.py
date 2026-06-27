"""
Single-flight coalescer — prevents cache stampedes.

Problem: 10 concurrent requests for the same prompt all find an empty cache
and all call the upstream LLM simultaneously. That's 10× the cost and latency
for one answer.

Solution: the first request ("leader") acquires a per-key lock and calls
upstream. The remaining 9 ("waiters") block on the same lock. When the leader
finishes and releases, waiters re-check the cache — they find the stored result
and return it without ever touching the LLM.

Key is SHA-256 of (formatted messages + namespace + model) — exact-match
deduplication. Near-paraphrases each get their own key but will still hit the
cache on their next round via similarity search.
"""

import asyncio
import hashlib


def prompt_key(messages: list[dict], namespace: str, model: str) -> str:
    raw = "".join(f"{m['role']}:{m['content']}" for m in messages) + namespace + model
    return hashlib.sha256(raw.encode()).hexdigest()


class SingleFlightCoalescer:
    def __init__(self) -> None:
        self._inflight: dict[str, asyncio.Lock] = {}

    async def run(self, key: str, fn) -> tuple[bool, object]:
        """
        Returns (is_leader, result).

        Leader: calls fn(), returns (True, result).
        Waiter: blocks until leader finishes, returns (False, None) — caller
                must re-check the cache.

        If the leader raises, the exception propagates to the leader only;
        waiters unblock and fall back to their own upstream call.
        """
        if key in self._inflight:
            async with self._inflight[key]:
                pass
            return False, None

        lock = asyncio.Lock()
        self._inflight[key] = lock
        await lock.acquire()
        try:
            result = await fn()
            return True, result
        finally:
            lock.release()
            self._inflight.pop(key, None)


coalescer = SingleFlightCoalescer()
