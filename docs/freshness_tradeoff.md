### Freshness vs. caching trade-off (short note)

**What is cached:** the full retrieve → score → compare result for a normalised *(query, filters)* key. A hit skips embedding, vector search, scoring and comparison, so it answers in well under a millisecond-to-few-ms in-process (target: < 1 s).

**The cost:** a cached answer is only as fresh as the price data it was built from. Egyptian electronics prices move often (FX swings, store promos, stock-outs), so a stale hit can show a price that no longer exists - exactly the "wrong price claim" the project must avoid.

| TTL | Benefit | Risk |
|---|---|---|
| 5-15 min | prices almost always fresh | low hit rate on a quiet catalog |
| **1 h (default, `SOUQ_CACHE_TTL`)** | good hit rate for repeated popular searches; prices rarely move within an hour in a daily-refreshed catalog | can miss a flash sale or stock-out |
| 24 h | highest hit rate | stale prices; unacceptable for a price-comparison product |

**Decision:** Two-tier TTL — **1-hour TTL** (`SOUQ_CACHE_TTL=3600`) for the local catalog RAG pipeline (since `data/catalog.json` is refreshed at most daily), and a shorter **15-minute TTL** (`SOUQ_LIVE_TTL=900`) for live online-store lookups via SerpApi Google Shopping (`souqsmart/live.py`) so live prices stay current without burning API quota on repeated queries. Production recommendations:
1. **Event-based invalidation** - when the price-refresh job updates a product, call `cache.clear()` (or delete only keys for that category) instead of waiting for the TTL.
2. **Shorter TTL for volatile categories** (phones during sales) than for stable ones.
3. **Never cache failures** and always recompute `unavailable` prices (out-of-stock products are excluded from the best-price calculation at build time of each entry).
4. Show `last_updated` in the UI so shoppers see how old a price is.

The measured hit rate and speedup are produced by the benchmark cell above (§8) and by `GET /v1/stats`.
