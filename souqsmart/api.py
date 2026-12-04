"""FastAPI service. Run:  uvicorn souqsmart.api:app --port 8000"""
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .agent import ShopperAgent
from .catalog import ProductNotFound, UNAVAILABLE

_state = {}


def get_agent() -> ShopperAgent:
    if "agent" not in _state:
        _state["agent"] = ShopperAgent()
    return _state["agent"]


@asynccontextmanager
async def lifespan(app):
    get_agent()
    yield


app = FastAPI(title="SouqSmart API", version="1.0.0", lifespan=lifespan)
_api_latency = []


class ChatRequest(BaseModel):
    session_id: str = Field("default", description="Shopper/session id (memory is keyed on this)")
    message: str = Field(..., min_length=1, max_length=1000)


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    resp = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    _api_latency.append(ms)
    resp.headers["X-Latency-ms"] = f"{ms:.2f}"
    return resp


@app.exception_handler(ProductNotFound)
async def product_missing(request, exc):
    return JSONResponse(status_code=404, content={"error": "product_not_found", "detail": f"No product with id {exc.args[0]!r}"})


@app.get("/v1/health")
def health():
    a = get_agent()
    return {"status": "ok", "products": len(a.catalog.items), "embedder": a.embedder.name,
            "vector_store": a.index.backend, "live_provider": a.tools.live.provider.name,
            "live_enabled": a.tools.live.enabled, "web_search_enabled": a.tools.web.enabled,
            "llm_tool_calling": a.tool_llm is not None,
            "tools": [t["function"]["name"] for t in a.tools.tool_schemas()]}


@app.post("/v1/chat")
def chat(req: ChatRequest):
    return get_agent().chat(req.session_id, req.message)


@app.get("/v1/products")
def products(category: str | None = None, brand: str | None = None, max_price: float | None = Query(None, ge=0),
             min_price: float | None = Query(None, ge=0), store: str | None = None, q: str | None = None,
             limit: int = Query(50, ge=1, le=200)):
    a = get_agent()
    items = a.catalog.filter(category, brand, max_price, min_price, store, q)[:limit]
    return {"count": len(items), "items": [a.catalog.summary(p) for p in items]}


@app.get("/v1/products/{product_id}")
def product(product_id: str):
    a = get_agent()
    p = a.catalog.get(product_id)  # raises ProductNotFound -> 404
    out = {**a.catalog.summary(p), "specs": p["specs"], "tags": p["tags"], "description": p["description"],
           "offers": p["offers"], "reviews": p["reviews"]}
    if out["price_egp"] is None:
        out["warning"] = f"Price {UNAVAILABLE}: no in-stock offer"
    return out


@app.get("/v1/live")
def live_search(q: str | None = None, product_id: str | None = None,
                max_price: float | None = Query(None, ge=0), lang: str = "en"):
    a = get_agent()
    if product_id:
        return a.tools.live_prices_for(product_id, lang=lang)
    if not q:
        raise HTTPException(status_code=400, detail="Provide either 'q' or 'product_id'")
    return a.tools.search_online_stores(q, max_price=max_price, lang=lang)


@app.get("/v1/web_search")
def web_search(q: str = Query(..., min_length=1), max_results: int = Query(5, ge=1, le=10)):
    return get_agent().tools.search_web_online(q, max_results=max_results)


@app.get("/v1/stats")
def stats():
    a = get_agent()
    s = a.metrics.stats()
    s["api_avg_latency_ms"] = round(sum(_api_latency) / len(_api_latency), 3) if _api_latency else None
    s["cache_ttl_seconds"] = a.cache.ttl if hasattr(a.cache, "ttl") else None
    s["live_search"] = a.tools.live.stats()
    return s
