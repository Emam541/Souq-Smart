"""The agent tools (RAG catalog tools + live online search tools). Everything numeric is computed in plain code."""
import statistics

from .catalog import Catalog, ProductNotFound, best_offer, fmt_price, min_price, UNAVAILABLE
from .live import LiveSearch, WebSearch
from .vectorstore import VectorIndex

# ---- value-score configuration -------------------------------------------------------------
# spec_norm in [0,1] = weighted sum of features, each divided by a fixed benchmark cap.
SPEC_WEIGHTS = {
    "phone": {"benchmark_tier": (0.40, 5), "ram_gb": (0.15, 16), "storage_gb": (0.10, 512),
              "battery_mah": (0.15, 6000), "camera_mp": (0.10, 200), "refresh_hz": (0.10, 144)},
    "laptop": {"benchmark_tier": (0.35, 5), "ram_gb": (0.20, 32), "storage_gb": (0.10, 1024),
               "gpu_tier": (0.20, 3), "battery_wh": (0.05, 80), "oled": (0.05, 1), "portability": (0.05, 1)},
    "headphones": {"anc": (0.25, 1), "battery_hours": (0.20, 70), "driver_mm": (0.10, 40),
                   "bluetooth": (0.10, 5.4), "multipoint": (0.10, 1), "audio_tier": (0.25, 5)},
}
W_SPEC, W_RATING, W_PRICE = 0.45, 0.20, 0.35  # final score weights


def spec_score(p: dict) -> float:
    s = dict(p["specs"])
    if p["category"] == "laptop":
        s["portability"] = max(0.0, min(1.0, 1 - (s["weight_kg"] - 1.0) / 1.6))
    total = 0.0
    for feat, (w, cap) in SPEC_WEIGHTS[p["category"]].items():
        total += w * min(1.0, float(s.get(feat, 0)) / cap)
    return total


class ToolBox:
    def __init__(self, catalog: Catalog, index: VectorIndex, live: LiveSearch | None = None, web: WebSearch | None = None):
        self.catalog, self.index = catalog, index
        self.live = live or LiveSearch()
        self.web = web or WebSearch()
        self.median_price = {}
        for cat in {p["category"] for p in catalog.items}:
            prices = [min_price(p) for p in catalog.items if p["category"] == cat and min_price(p) is not None]
            self.median_price[cat] = statistics.median(prices)

    # 1) ------------------------------------------------------------------------------------
    def search_catalog(self, query: str, filters: dict | None = None, k: int = 8) -> list[dict]:
        """RAG retrieval: semantic search + metadata filters (category, brand, max_price, min_price, store, must_haves)."""
        f = dict(filters or {})
        must, store = f.pop("must_haves", None) or [], f.pop("store", None)
        results = []
        for pid, sim, types in self.index.search_products(query, f, k=len(self.catalog.items)):
            p = self.catalog.get(pid)
            if any(m not in p["tags"] for m in must): continue
            if store and not any(o["store"].lower() == store.lower() and o["in_stock"] for o in p["offers"]): continue
            row = self.catalog.summary(p)
            row.update(similarity=round(sim, 4), matched_chunks=types, tags=p["tags"])
            results.append(row)
            if len(results) >= k: break
        return results

    # 3) ------------------------------------------------------------------------------------
    def value_score(self, product, budget: float | None = None) -> dict:
        """Deterministic price-to-spec score (0-100). Over-budget or unpriced products score None."""
        p = self.catalog.get(product) if isinstance(product, str) else product
        price = min_price(p)
        base = {"product_id": p["id"], "name": p["name"], "price_egp": price, "price_text": fmt_price(price),
                "budget_egp": budget}
        if price is None:
            return {**base, "score": None, "reason": "price unavailable"}
        spec = spec_score(p)
        ratio = price / self.median_price[p["category"]]
        price_eff = min(1.0, (spec / ratio) / 1.5)
        rating_n = max(0.0, min(1.0, (p["rating"] - 3.0) / 2.0))
        score = round(100 * (W_SPEC * spec + W_RATING * rating_n + W_PRICE * price_eff), 2)
        over = budget is not None and price > budget
        return {**base, "score": None if over else score, "raw_score": score, "over_budget": over,
                "spec_score": round(spec, 3), "price_to_spec": round(spec / ratio, 3),
                "budget_used_pct": round(100 * price / budget, 1) if budget else None,
                "reason": "over budget" if over else "ok"}

    # 2) ------------------------------------------------------------------------------------
    def compare_products(self, ids: list[str], budget: float | None = None) -> dict:
        """Side-by-side table (>=3 products recommended). Unknown ids raise ProductNotFound."""
        products = [self.catalog.get(i) for i in ids]
        rows = []
        for p in products:
            vs = self.value_score(p, budget)
            o = best_offer(p)
            rows.append({
                "id": p["id"], "name": p["name"], "brand": p["brand"],
                "best_price": fmt_price(vs["price_egp"]), "best_store": o["store"] if o else UNAVAILABLE,
                "all_store_prices": {x["store"]: (fmt_price(x["price_egp"]) if x["in_stock"] else "out of stock") for x in p["offers"]},
                "value_score": vs["score"] if vs["score"] is not None else vs.get("raw_score"),
                "over_budget": vs.get("over_budget", False),
                "rating": p["rating"], "key_specs": p["specs"],
            })
        spec_keys = list(dict.fromkeys(k for r in rows for k in r["key_specs"]))
        md = ["| Spec | " + " | ".join(r["name"] for r in rows) + " |", "|---|" + "---|" * len(rows)]
        md.append("| Best price | " + " | ".join(f"{r['best_price']} ({r['best_store']})" for r in rows) + " |")
        md.append("| Value score | " + " | ".join(str(r["value_score"]) for r in rows) + " |")
        md.append("| Rating | " + " | ".join(f"{r['rating']}/5" for r in rows) + " |")
        for k in spec_keys:
            md.append(f"| {k} | " + " | ".join(str(r["key_specs"].get(k, "-")) for r in rows) + " |")
        return {"products": rows, "markdown": "\n".join(md), "meets_minimum": len(rows) >= 3,
                "note": None if len(rows) >= 3 else "fewer than 3 products matched"}

    # 4) ------------------------------------------------------------------------------------
    def get_reviews(self, product_id: str, limit: int = 3) -> dict:
        p = self.catalog.get(product_id)
        rev = p["reviews"][:limit]
        return {"product_id": p["id"], "name": p["name"], "avg_rating": p["rating"],
                "excerpts": rev, "pros_hint": [r["text"] for r in rev if r["rating"] >= 4],
                "cons_hint": [r["text"] for r in rev if r["rating"] < 4]}

    # 5) ------------------------------------------------------------------------------------
    def search_online_stores(self, query: str, max_price: float | None = None, min_price: float | None = None,
                             lang: str = "en", k: int = 6) -> dict:
        """Live online-store search (SerpApi Google Shopping Egypt / configured provider)."""
        return self.live.search(query, max_price=max_price, min_price=min_price, lang=lang, k=k)

    def live_prices_for(self, product_id: str, lang: str = "en") -> dict:
        """Fetch live online offers matching a specific catalog product."""
        p = self.catalog.get(product_id)
        return self.live.live_prices_for(p, lang=lang)

    # 6) ------------------------------------------------------------------------------------
    def search_web_online(self, query: str, region: str = "eg-en", max_results: int = 5) -> dict:
        """Free live web search across Egyptian online stores, specs, and reviews (DuckDuckGo)."""
        return self.web.search(query, region=region, max_results=max_results)

    # ---- OpenAI / Groq function-calling tool schemas & dispatcher -------------------------
    @staticmethod
    def tool_schemas() -> list[dict]:
        """Standard OpenAI/Groq JSON tool definitions combining RAG catalog tools + online search tools."""
        return [
            {"type": "function", "function": {
                "name": "search_catalog",
                "description": "Search the local SouqSmart RAG product catalog (phones, laptops, headphones in Egypt) with semantic search and optional metadata filters.",
                "parameters": {"type": "object", "properties": {
                    "query": {"type": "string", "description": "Search query in English or Arabic"},
                    "category": {"type": "string", "enum": ["phone", "laptop", "headphones"]},
                    "brand": {"type": "string"},
                    "max_price": {"type": "number", "description": "Maximum budget in EGP"},
                    "must_haves": {"type": "array", "items": {"type": "string"}},
                    "k": {"type": "integer", "default": 6},
                }, "required": ["query"]}}},
            {"type": "function", "function": {
                "name": "value_score",
                "description": "Compute the deterministic 0-100 price-to-spec value score for a catalog product ID within an optional EGP budget.",
                "parameters": {"type": "object", "properties": {
                    "product_id": {"type": "string", "description": "Catalog ID like PH-003, LP-002, HP-001"},
                    "budget": {"type": "number", "description": "Budget in EGP"},
                }, "required": ["product_id"]}}},
            {"type": "function", "function": {
                "name": "compare_products",
                "description": "Generate a side-by-side comparison table (prices across Jumia/Noon/Amazon.eg, specs, value scores) for 3 or more catalog product IDs.",
                "parameters": {"type": "object", "properties": {
                    "ids": {"type": "array", "items": {"type": "string"}, "minItems": 2},
                    "budget": {"type": "number"},
                }, "required": ["ids"]}}},
            {"type": "function", "function": {
                "name": "get_reviews",
                "description": "Fetch Arabic and English customer review excerpts and rating for a catalog product ID.",
                "parameters": {"type": "object", "properties": {
                    "product_id": {"type": "string"},
                    "limit": {"type": "integer", "default": 3},
                }, "required": ["product_id"]}}},
            {"type": "function", "function": {
                "name": "search_online_stores",
                "description": "Search live Egyptian online stores (Jumia, Noon, Amazon.eg, B.TECH, 2B) for current EGP prices via SerpApi or DuckDuckGo.",
                "parameters": {"type": "object", "properties": {
                    "query": {"type": "string", "description": "Product name or search query"},
                    "max_price": {"type": "number", "description": "Maximum price in EGP"},
                    "lang": {"type": "string", "enum": ["en", "ar"], "default": "en"},
                    "k": {"type": "integer", "default": 6},
                }, "required": ["query"]}}},
            {"type": "function", "function": {
                "name": "live_prices_for",
                "description": "Fetch live online-store prices matched to a specific catalog product ID.",
                "parameters": {"type": "object", "properties": {
                    "product_id": {"type": "string"},
                    "lang": {"type": "string", "enum": ["en", "ar"], "default": "en"},
                }, "required": ["product_id"]}}},
            {"type": "function", "function": {
                "name": "search_web_online",
                "description": "Search the live web (DuckDuckGo Egypt) for up-to-date product prices, specs, availability, or reviews not in the local dataset.",
                "parameters": {"type": "object", "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 5},
                }, "required": ["query"]}}},
        ]

    def dispatch(self, name: str, args: dict | None = None):
        """Execute a tool by name from an LLM tool_call."""
        a = dict(args or {})
        try:
            if name == "search_catalog":
                filters = {k: a[k] for k in ("category", "brand", "max_price", "min_price", "store", "must_haves") if k in a and a[k] is not None}
                return self.search_catalog(a.get("query", ""), filters, k=int(a.get("k", 6)))
            if name == "value_score":
                return self.value_score(a["product_id"], a.get("budget"))
            if name == "compare_products":
                return self.compare_products(a["ids"], a.get("budget"))
            if name == "get_reviews":
                return self.get_reviews(a["product_id"], int(a.get("limit", 3)))
            if name == "search_online_stores":
                return self.search_online_stores(a["query"], max_price=a.get("max_price"), lang=a.get("lang", "en"), k=int(a.get("k", 6)))
            if name == "live_prices_for":
                return self.live_prices_for(a["product_id"], lang=a.get("lang", "en"))
            if name == "search_web_online":
                return self.search_web_online(a["query"], max_results=int(a.get("max_results", 5)))
            return {"error": f"Unknown tool: {name}"}
        except ProductNotFound as e:
            return {"error": f"Product not found: {e.args[0]}"}
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}
