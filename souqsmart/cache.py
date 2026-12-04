"""TTL cache (in-memory, optional Redis) + metrics (hits/misses/latency/popular searches)."""
import hashlib
import json
import os
import threading
import time
from collections import Counter

from .nlu import normalize_text


def make_key(query: str, filters: dict) -> str:
    """Cache key = normalised query + normalised filters (order-insensitive)."""
    f = {k: (sorted(v) if isinstance(v, list) else v) for k, v in sorted((filters or {}).items()) if v not in (None, [], "")}
    raw = normalize_text(query) + "|" + json.dumps(f, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


class TTLCache:
    def __init__(self, ttl_seconds: float = 3600, max_items: int = 1000):
        self.ttl, self.max_items = ttl_seconds, max_items
        self._d, self._lock = {}, threading.Lock()
        self.hits = self.misses = 0

    def get(self, key):
        with self._lock:
            item = self._d.get(key)
            if item and item[0] > time.time():
                self.hits += 1
                return item[1]
            if item:
                del self._d[key]  # expired
            self.misses += 1
            return None

    def set(self, key, value):
        with self._lock:
            if len(self._d) >= self.max_items:
                self._d.pop(min(self._d, key=lambda k: self._d[k][0]))
            self._d[key] = (time.time() + self.ttl, value)

    def clear(self):
        with self._lock:
            self._d.clear()


class RedisCache:
    """Drop-in replacement when REDIS_URL is set (requires `pip install redis`). Not exercised in the demo."""
    def __init__(self, url, ttl_seconds=3600):
        import redis
        self.r, self.ttl, self.hits, self.misses = redis.Redis.from_url(url), ttl_seconds, 0, 0

    def get(self, key):
        v = self.r.get("souq:" + key)
        if v is None:
            self.misses += 1; return None
        self.hits += 1
        return json.loads(v)

    def set(self, key, value):
        self.r.setex("souq:" + key, int(self.ttl), json.dumps(value, ensure_ascii=False))

    def clear(self):
        for k in self.r.scan_iter("souq:*"): self.r.delete(k)


def make_cache(ttl_seconds=None):
    ttl = float(ttl_seconds if ttl_seconds is not None else os.environ.get("SOUQ_CACHE_TTL", 3600))
    url = os.environ.get("REDIS_URL")
    return RedisCache(url, ttl) if url else TTLCache(ttl)


class Metrics:
    def __init__(self):
        self.events = []  # dicts: ts, query, key, category, hit, latency_ms, compared
        self._lock = threading.Lock()
        self.api_latencies = []

    def record(self, query, key, category, hit, latency_ms, compared=None):
        with self._lock:
            self.events.append({"ts": time.time(), "query": normalize_text(query), "key": key, "category": category,
                                "hit": bool(hit), "latency_ms": latency_ms, "compared": sorted(compared or [])})

    def stats(self) -> dict:
        ev = self.events
        hits = [e for e in ev if e["hit"]]; miss = [e for e in ev if not e["hit"]]
        avg = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
        ah, am = avg([e["latency_ms"] for e in hits]), avg([e["latency_ms"] for e in miss])
        lat = sorted(e["latency_ms"] for e in ev)
        trios = Counter(tuple(e["compared"]) for e in ev if len(e["compared"]) >= 2)
        return {
            "requests": len(ev), "cache_hits": len(hits), "cache_misses": len(miss),
            "hit_rate": round(len(hits) / len(ev), 3) if ev else 0.0,
            "avg_latency_ms_hit": ah, "avg_latency_ms_miss": am,
            "speedup_x": round(am / ah, 1) if ah and am else None,
            "p95_latency_ms": lat[int(0.95 * (len(lat) - 1))] if lat else None,
            "popular_searches": Counter(e["query"] for e in ev if e["query"]).most_common(10),
            "popular_categories": Counter(e["category"] for e in ev if e["category"]).most_common(),
            "comparison_patterns": [{"products": list(k), "count": c} for k, c in trios.most_common(10)],
        }
