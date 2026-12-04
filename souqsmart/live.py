"""Live online-store prices via SerpApi Google Shopping (Egypt).

Why an API and not scraping: Jumia's robots.txt disallows site search (`/*q=`, `*/catalog/`), Amazon.eg disallows
generic crawlers (`Disallow: /`), and Noon blocks non-browser clients. SerpApi returns Google Shopping results
(Jumia, Noon, Amazon.eg, B.TECH, 2B, ...) as structured JSON, so it's the sanctioned route.

Setup:   set SERPAPI_KEY=<your key>       (https://serpapi.com - free tier ~100 searches/month)
Knobs:   SOUQ_LIVE_TTL (default 900 s)    live results are cached much shorter than catalog results
         SOUQ_LIVE_TIMEOUT (default 15 s)
Without a key the tool returns status="disabled" and the agent falls back to catalog data only.
"""
import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from .nlu import normalize_text

SERPAPI_URL = "https://serpapi.com/search.json"
KNOWN_STORES = {  # normalised source substring -> display name
    "jumia": "Jumia", "noon": "Noon", "amazon": "Amazon.eg", "b.tech": "B.TECH", "btech": "B.TECH",
    "2b": "2B", "raya": "Raya Shop", "dubai phone": "Dubai Phone", "select": "Select", "carrefour": "Carrefour",
}
_ACCESSORY = re.compile(r"\b(case|cover|screen protector|protector|glass|charger|cable|strap|skin|holder|stand|bag|sleeve|"
                        r"جراب|سكرينة|اسكرينه|شاحن|كابل|حافظه)\b", re.I)


def _now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _store_name(source: str) -> str:
    s = (source or "").lower()
    for k, v in KNOWN_STORES.items():
        if k in s:
            return v
    return source or "unknown"


def _egp_price(item: dict):
    """Return price in EGP or None. Only trusts results whose price string is in EGP (or has no currency, gl=eg)."""
    raw = str(item.get("price") or "")
    if raw and not re.search(r"egp|e£|ج\.?م|جنيه|le\b", raw, re.I) and re.search(r"[$€£]|usd|aed|sar", raw, re.I):
        return None
    v = item.get("extracted_price")
    if v is None:
        m = re.search(r"(\d[\d,]*(?:\.\d+)?)", raw.replace("٬", ","))
        v = float(m.group(1).replace(",", "")) if m else None
    try:
        v = float(v) if v is not None else None
    except (TypeError, ValueError):
        return None
    return v if v and v > 0 else None


def parse_serpapi(payload: dict) -> list[dict]:
    """SerpApi google_shopping JSON -> list of normalised offers."""
    items = (payload.get("shopping_results") or []) + (payload.get("inline_shopping_results") or [])
    out, seen = [], set()
    for it in items:
        price = _egp_price(it)
        title = (it.get("title") or "").strip()
        if not title or price is None:
            continue
        store = _store_name(it.get("source"))
        key = (normalize_text(title), store, price)
        if key in seen:
            continue
        seen.add(key)
        out.append({"title": title, "store": store, "price_egp": round(price, 2),
                    "price_text": f"{int(round(price)):,} EGP", "url": it.get("product_link") or it.get("link"),
                    "rating": it.get("rating"), "reviews": it.get("reviews"), "thumbnail": it.get("thumbnail"),
                    "is_accessory": bool(_ACCESSORY.search(title))})
    return out


# ------------------------------------------------------------------ providers
class SerpApiProvider:
    name = "serpapi-google-shopping"

    def __init__(self, api_key=None, timeout=None, client=None):
        self.api_key = api_key or os.environ.get("SERPAPI_KEY")
        self.timeout = float(timeout or os.environ.get("SOUQ_LIVE_TIMEOUT", 15))
        self._client = client  # injectable httpx.Client (tests)

    @property
    def enabled(self):
        return bool(self.api_key and not str(self.api_key).startswith("your_"))

    def search(self, query: str, lang: str = "en") -> list[dict]:
        import httpx
        params = {"engine": "google_shopping", "q": query, "gl": "eg", "hl": "ar" if lang == "ar" else "en",
                  "google_domain": "google.com.eg", "location": "Egypt", "api_key": self.api_key}
        client = self._client or httpx.Client(timeout=self.timeout)
        try:
            r = client.get(SERPAPI_URL, params=params)
            data = r.json()
        finally:
            if self._client is None:
                client.close()
        if r.status_code != 200 or data.get("error"):
            raise RuntimeError(data.get("error") or f"HTTP {r.status_code}")
        return parse_serpapi(data)


class FixtureProvider:
    """Offline provider for tests/demos: replays saved SerpApi-format JSON files from a folder.
    The bundled fixture is a hand-made SAMPLE in SerpApi's format, not real captured results."""
    name = "fixture"

    def __init__(self, folder=None):
        self.folder = Path(folder or Path(__file__).resolve().parent.parent / "data" / "live_fixtures")
        self.enabled = self.folder.exists()

    def search(self, query: str, lang: str = "en") -> list[dict]:
        q = set(normalize_text(query).split())
        best, best_overlap = None, 0
        for f in sorted(self.folder.glob("*.json")):
            data = json.loads(f.read_text(encoding="utf-8"))
            overlap = len(q & set(normalize_text(data.get("search_parameters", {}).get("q", "")).split()))
            if overlap > best_overlap:
                best, best_overlap = data, overlap
        return parse_serpapi(best) if best else []


class DuckDuckGoProvider:
    """Free, keyless online store search via DuckDuckGo (`ddgs`) targeting Egyptian e-commerce listings."""
    name = "duckduckgo-eg"

    def __init__(self, backend=None):
        self._backend = backend  # injectable callable(query, max_results) for tests

    @property
    def enabled(self):
        if self._backend is not None:
            return True
        import importlib.util
        return bool(importlib.util.find_spec("ddgs"))

    def _raw_search(self, query: str, max_results: int = 8) -> list[dict]:
        if self._backend is not None:
            return self._backend(query, max_results)
        from ddgs import DDGS
        with DDGS() as ddgs:
            return list(ddgs.text(query, region="eg-en", max_results=max_results) or [])

    def search(self, query: str, lang: str = "en") -> list[dict]:
        q = f"{query} price EGP Egypt (jumia OR noon OR amazon.eg OR btech OR 2b)"
        raw = self._raw_search(q, max_results=10)
        out, seen = [], set()
        for it in raw:
            title = (it.get("title") or "").strip()
            body = (it.get("body") or it.get("snippet") or "").strip()
            href = it.get("href") or it.get("link") or ""
            blob = f"{title} {body}"
            m = re.search(r"(?:EGP|E£|LE|جنيه|ج\.م)\s*([0-9][0-9,]*(?:\.\d+)?)|([0-9][0-9,]*(?:\.\d+)?)\s*(?:EGP|E£|LE|جنيه|ج\.م)", blob, re.I)
            if not m:
                continue
            num = (m.group(1) or m.group(2)).replace(",", "")
            try:
                price = float(num)
            except ValueError:
                continue
            if price < 200 or price > 500000:
                continue
            store = _store_name(href or title)
            if store == (href or title):
                store = re.sub(r"^https?://(?:www\.)?([^/]+).*$", r"\1", href) if href else "Web"
            key = (normalize_text(title), store, price)
            if key in seen:
                continue
            seen.add(key)
            out.append({"title": title, "store": store, "price_egp": round(price, 2),
                        "price_text": f"{int(round(price)):,} EGP", "url": href,
                        "rating": None, "reviews": None, "thumbnail": None,
                        "is_accessory": bool(_ACCESSORY.search(title))})
        return out


class WebSearch:
    """General online web search tool (specs, reviews, Egyptian store pages) via DuckDuckGo (`ddgs`) with TTL cache."""
    def __init__(self, backend=None, ttl=None):
        self._backend = backend
        self.ttl = float(ttl if ttl is not None else os.environ.get("SOUQ_LIVE_TTL", 900))
        self._cache, self._lock = {}, threading.Lock()
        self.calls = self.cache_hits = self.errors = 0

    @property
    def enabled(self):
        if self._backend is not None:
            return True
        import importlib.util
        return bool(importlib.util.find_spec("ddgs"))

    def search(self, query: str, region: str = "eg-en", max_results: int = 5) -> dict:
        base = {"query": query, "provider": "duckduckgo-web", "results": []}
        if not self.enabled:
            return {**base, "status": "disabled", "message": "Install `ddgs` to enable online web search."}
        key = (normalize_text(query), region, int(max_results))
        with self._lock:
            hit = self._cache.get(key)
        if hit and hit[0] > time.time():
            self.cache_hits += 1
            return {**base, "status": "ok", "cached": True, "fetched_at": hit[2], "results": hit[1]}
        try:
            t0 = time.perf_counter()
            if self._backend is not None:
                raw = self._backend(query, max_results)
            else:
                from ddgs import DDGS
                with DDGS() as ddgs:
                    raw = list(ddgs.text(query, region=region, max_results=max_results) or [])
            self.calls += 1
            res = [{"title": (r.get("title") or "").strip(),
                    "snippet": (r.get("body") or r.get("snippet") or "").strip()[:320],
                    "url": r.get("href") or r.get("link") or "",
                    "store": _store_name(r.get("href") or r.get("title") or "")} for r in raw if r.get("title")]
            fetched_at = _now_iso()
            with self._lock:
                self._cache[key] = (time.time() + self.ttl, res, fetched_at)
            return {**base, "status": "ok", "cached": False, "fetched_at": fetched_at,
                    "fetch_ms": round((time.perf_counter() - t0) * 1000, 1), "results": res}
        except Exception as e:
            self.errors += 1
            return {**base, "status": "error", "message": f"Online web search failed ({type(e).__name__})."}


def get_provider():
    mode = os.environ.get("SOUQ_LIVE_PROVIDER", "serpapi").lower()
    if mode == "fixture":
        return FixtureProvider()
    if mode == "ddg":
        return DuckDuckGoProvider()
    if mode == "auto":
        serp = SerpApiProvider()
        return serp if serp.enabled else DuckDuckGoProvider()
    return SerpApiProvider()


# ------------------------------------------------------------------ matching
_STOP = {"5g", "4g", "gb", "ram", "rom", "dual", "sim", "the", "with", "and", "new", "smartphone", "mobile", "phone",
         "laptop", "wireless", "headphones", "bluetooth", "-", "|"}


def _tokens(s):
    return {t for t in re.findall(r"[a-z0-9]+", normalize_text(s)) if t not in _STOP}


def match_score(catalog_name: str, live_title: str) -> float:
    """Share of the catalog product's model tokens found in the live listing title (0-1)."""
    a, b = _tokens(catalog_name), _tokens(live_title)
    return len(a & b) / len(a) if a else 0.0


# ------------------------------------------------------------------ the tool
class LiveSearch:
    def __init__(self, provider=None, ttl=None):
        self.provider = provider or get_provider()
        self.ttl = float(ttl if ttl is not None else os.environ.get("SOUQ_LIVE_TTL", 900))
        self._cache, self._lock = {}, threading.Lock()
        self.calls = self.cache_hits = self.errors = 0
        self.last_error = None

    @property
    def enabled(self):
        return bool(getattr(self.provider, "enabled", False))

    def search(self, query: str, max_price=None, min_price=None, lang="en", include_accessories=False, k=10) -> dict:
        """live_search tool: current online offers for `query`. Never raises; failures come back as status."""
        base = {"query": query, "provider": self.provider.name, "results": []}
        if not self.enabled:
            return {**base, "status": "disabled", "message": "Live search off (set SERPAPI_KEY)."}
        key = (normalize_text(query), lang)
        with self._lock:
            hit = self._cache.get(key)
        if hit and hit[0] > time.time():
            self.cache_hits += 1
            offers, fetched_at, cached = hit[1], hit[2], True
        else:
            try:
                t0 = time.perf_counter()
                offers = self.provider.search(query, lang)
                self.calls += 1
                fetched_at, cached = _now_iso(), False
                with self._lock:
                    self._cache[key] = (time.time() + self.ttl, offers, fetched_at)
                base["fetch_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            except Exception as e:  # network / quota / bad key
                self.errors += 1
                self.last_error = f"{type(e).__name__}: {e}"
                return {**base, "status": "error", "message": f"Live prices unavailable right now ({type(e).__name__})."}
        res = [o for o in offers if (include_accessories or not o["is_accessory"])
               and (max_price is None or o["price_egp"] <= max_price)
               and (min_price is None or o["price_egp"] >= min_price)]
        res.sort(key=lambda o: o["price_egp"])
        return {**base, "status": "ok", "cached": cached, "fetched_at": fetched_at, "results": res[:k]}

    def live_prices_for(self, product: dict, lang="en", min_match=0.75) -> dict:
        """Live offers that match a catalog product (by model tokens), with obvious accessories/outliers removed."""
        from .catalog import min_price
        ref = min_price(product)
        r = self.search(product["name"], lang=lang, min_price=(0.4 * ref) if ref else None)
        if r["status"] != "ok":
            return r
        r["results"] = [{**o, "match": round(match_score(product["name"], o["title"]), 2)} for o in r["results"]]
        r["results"] = [o for o in r["results"] if o["match"] >= min_match and (ref is None or o["price_egp"] <= 2.0 * ref)]
        r["product_id"] = product["id"]
        r["best"] = r["results"][0] if r["results"] else None
        return r

    def stats(self):
        return {"enabled": self.enabled, "provider": self.provider.name, "live_api_calls": self.calls,
                "live_cache_hits": self.cache_hits, "live_errors": self.errors, "live_ttl_seconds": self.ttl,
                "last_error": self.last_error}
