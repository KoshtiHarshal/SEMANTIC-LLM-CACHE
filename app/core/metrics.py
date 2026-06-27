from dataclasses import dataclass, field


@dataclass
class Metrics:
    total_requests: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    skipped_uncacheable: int = 0
    hit_latencies: list[float] = field(default_factory=list)
    miss_latencies: list[float] = field(default_factory=list)

    def record_hit(self, latency_ms: float) -> None:
        self.total_requests += 1
        self.cache_hits += 1
        self.hit_latencies.append(latency_ms)

    def record_miss(self, latency_ms: float) -> None:
        self.total_requests += 1
        self.cache_misses += 1
        self.miss_latencies.append(latency_ms)

    def record_skip(self) -> None:
        self.total_requests += 1
        self.skipped_uncacheable += 1

    def summary(self) -> dict:
        cacheable = self.cache_hits + self.cache_misses
        hit_rate = self.cache_hits / cacheable if cacheable else 0.0
        avg_hit = (
            sum(self.hit_latencies) / len(self.hit_latencies)
            if self.hit_latencies else 0.0
        )
        avg_miss = (
            sum(self.miss_latencies) / len(self.miss_latencies)
            if self.miss_latencies else 0.0
        )
        return {
            "total_requests": self.total_requests,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "skipped_uncacheable": self.skipped_uncacheable,
            "hit_rate": round(hit_rate, 4),
            "avg_hit_latency_ms": round(avg_hit, 2),
            "avg_miss_latency_ms": round(avg_miss, 2),
            "calls_avoided": self.cache_hits,
            "speedup_factor": round(avg_miss / avg_hit, 1) if avg_hit else None,
        }


metrics = Metrics()
