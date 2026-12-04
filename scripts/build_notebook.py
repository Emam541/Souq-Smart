"""Generate notebooks/SouqSmart.ipynb from the source files so the notebook is the reviewable "main code".
Every code module appears in a `%%writefile` cell; running the notebook (re)creates the package and runs demos.
Usage: python scripts/build_notebook.py [--execute]
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
nb = nbf.v4.new_notebook()
cells = nb.cells
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))


def writefile(rel):
    src = (ROOT / rel).read_text(encoding="utf-8").rstrip("\n")
    code(f"%%writefile {rel}\n{src}")


md("""
# 🛒 SouqSmart - Egyptian shopping assistant (RAG + tools + cache + API + UI)

This notebook is the **reviewable main code** of the project. Each `%%writefile` cell contains one module of the
`souqsmart/` package (running the cell writes the file), and the cells after it demo/verify that module.
`api.py`, `app.py` (Streamlit) and `tests/` use the same package.

| Step | Where |
|---|---|
| 1 Catalog (54 products, 3 categories) | §1 |
| 2 RAG: chunking, multilingual embeddings, Chroma, metadata filters | §3-4 |
| 3 Tools: `search_catalog`, `compare_products`, `value_score`, `get_reviews`, `search_online_stores` | §5, §5b |
| 4 Agent: slots + session memory + price guardrail + shopping-list planner + live store lookup | §7 |
| 5 Caching + hit/miss metrics + freshness note | §6, §8 |
| 6 FastAPI `/v1/chat`, `/v1/products`, `/v1/live`, `/v1/stats` | §9 |
| 7 Streamlit UI + dashboard | §10 |
| 8 Evaluation (10 cases) | §11 |

> **Honesty notes** - (1) The catalog is a *representative sample*: prices/stores/reviews are illustrative, **not scraped
> live**; replace `data/catalog.json` with real data and nothing else changes. (2) With no internet/model download the
> embedder falls back to an offline bilingual hashing embedder; set `SOUQ_EMBEDDER=e5` to use `multilingual-e5-small`.
> (3) The agent is a deterministic tool-calling pipeline (no LLM required); an optional LLM can rephrase the reply and is
> still guarded by the price verifier.
""")

code("""
import os, sys
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())
os.makedirs("souqsmart", exist_ok=True); os.makedirs("scripts", exist_ok=True); os.makedirs("tests", exist_ok=True)
print("project root:", os.getcwd())
""")

md("## 1. Catalog (Step 1)\nFields per product: name, brand, category, store offers (price EGP, stock, last_checked), specs, tags, description, 3 reviews (EN/AR), rating, `last_updated`. One product (Galaxy Buds3 Pro) is out of stock everywhere to exercise the *price unavailable* path.")
writefile("scripts/build_catalog.py")
code("""
!python scripts/build_catalog.py
import pandas as pd
from souqsmart.catalog import Catalog, min_price
cat = Catalog()
df = pd.DataFrame([{"id": p["id"], "name": p["name"], "category": p["category"], "best_price_egp": min_price(p),
                    "stores": len(p["offers"]), "rating": p["rating"], "last_updated": p["last_updated"]} for p in cat.items])
print(df.groupby("category").agg(n=("id", "count"), min_price=("best_price_egp", "min"), max_price=("best_price_egp", "max")))
df.head(8)
""")
md("`souqsmart/catalog.py` - catalog access and the *only* place prices are formatted (`unavailable` when no in-stock offer).")
writefile("souqsmart/__init__.py")
writefile("souqsmart/catalog.py")

md("## 2. Query understanding\nNormalises Arabic (digits `١٥`, alef/ya/ta-marbuta, tashkeel) and extracts **budget** (`15k`, `15,000`, `حدود 15 ألف`), **brand**, **category**, **must-haves** and intents. Arabic words use substring matching because Arabic attaches prefixes (e.g. `للجيمنج`).")
writefile("souqsmart/nlu.py")
code("""
from souqsmart.nlu import parse_query
for q in ["laptop under 25k", "عايز موبايل سامسونج في حدود ١٥ ألف جنيه", "noise cancelling headphones Sony 8GB", "لابتوب ديل للجيمنج 40,000"]:
    p = parse_query(q); print(q, "->", {k: p[k] for k in ("categories", "budget", "brand", "must_haves")})
""")

md("## 3. Embeddings (Step 2)\n`multilingual-e5-small` when available locally (or `SOUQ_EMBEDDER=e5` to download), otherwise an offline hashed word+char-ngram embedder with an Arabic→English concept map so both languages share one vector space.")
writefile("souqsmart/embeddings.py")

md("## 4. Chunking, vector store and metadata-filtered retrieval (Step 2)\n**3 chunks per product** (specs / description / reviews), each carrying `product_id`, `price` (-1 = unavailable), `category`, `brand`, `store`. Chroma with cosine space and a `where` filter (`price ≤ budget`, brand, category); a NumPy backend with identical semantics is the fallback.")
writefile("souqsmart/vectorstore.py")
code("""
from souqsmart.embeddings import get_embedder
from souqsmart.vectorstore import VectorIndex
emb = get_embedder(); index = VectorIndex(cat, emb)
print("embedder:", emb.name, "| store:", index.backend, "| chunks:", len(index.chunks), "(", len(cat.items), "products x 3 )")
for pid, score, types in index.search_products("headphones with noise cancelling", {"category": "headphones", "max_price": 3000}, k=3):
    print(pid, cat.get(pid)["name"], round(score, 3), types)
print("Arabic query:", [cat.get(p)["name"] for p, _, _ in index.search_products("سماعات بعزل ضوضاء", {"category": "headphones", "max_price": 3000}, k=3)])
""")

md("## 5. The five tools + live online-store search (Step 3)\nAll numbers (prices, scores) come from plain code. `value_score = 100 × (0.45·spec + 0.20·rating + 0.35·price_efficiency)` where `spec` is a weighted, cap-normalised spec index (per category) and `price_efficiency = min(1, (spec / (price / category_median)) / 1.5)`. Over-budget or unpriced products get `score=None`.\n\n**Tool 5 (`search_online_stores` / `live_prices_for` in `souqsmart/live.py`)** queries live Egyptian online stores via **SerpApi Google Shopping (`gl=eg`)** when `SERPAPI_KEY` is set, or replays saved SerpApi-format fixtures (`FixtureProvider`) for offline demos/tests. It filters out non-EGP currencies, phone cases/accessories, and mismatched models, and caches live lookups with a 15-minute TTL.")
writefile("souqsmart/live.py")
writefile("souqsmart/tools.py")
code("""
from souqsmart.live import FixtureProvider, LiveSearch
from souqsmart.tools import ToolBox
tb = ToolBox(cat, index, live=LiveSearch(provider=FixtureProvider()))
print("search_catalog:", [(r["name"], r["price_text"]) for r in tb.search_catalog("gaming laptop", {"category": "laptop", "max_price": 45000, "must_haves": ["gaming"]}, k=3)])
print("value_score   :", {k: tb.value_score("PH-003", 12000)[k] for k in ("name", "price_text", "score", "spec_score", "budget_used_pct")})
print("over budget   :", tb.value_score("PH-005", 12000)["reason"], "| unpriced:", tb.value_score("HP-013", 12000)["price_text"])
c = tb.compare_products(["PH-002", "PH-003", "PH-004"], 20000); print(c["markdown"][:900])
print("get_reviews   :", [r["text"] for r in tb.get_reviews("PH-003")["excerpts"]])
print("live_prices_for(PH-003):", [(o["store"], o["price_text"], o["match"]) for o in tb.live_prices_for("PH-003")["results"]])
""")

md("## 6. Cache + metrics (Step 5)\nKey = SHA1 of *normalised query + sorted filters*, so `laptop under 25k` and `عايز لابتوب في حدود 25000 جنيه` share an entry. In-memory TTL cache (Redis when `REDIS_URL` is set), plus a `Metrics` collector (hit rate, latency hit/miss, popular searches, comparison patterns).")
writefile("souqsmart/cache.py")

md("## 7. Agent (Step 4)\nFlow: **understand → extract slots (budget/brand/must-haves, kept in session memory) → search → score → compare → recommend.** Multi-category requests become a **shopping-list planner** that splits a total budget (laptop 50% / phone 35% / headphones 15%, leftovers roll forward). `verify_prices` rewrites any `<n> EGP` in the final text that is not traceable to tool output as `unavailable`.")
writefile("souqsmart/agent.py")
code("""
from souqsmart.agent import ShopperAgent
from souqsmart.live import LiveSearch, SerpApiProvider
agent = ShopperAgent(catalog=cat, embedder=emb, live=LiveSearch(provider=SerpApiProvider(api_key="")), llm=False)
print("Registered LLM tools (RAG + Online):", [t["function"]["name"] for t in agent.tools.tool_schemas()])
for m in ["laptop under 25k", "only Dell", "show reviews", "add it", "عايز موبايل سامسونج في حدود ١٥ ألف", "phone, laptop and headphones, total 60k", "show my list"]:
    r = agent.chat("demo", m)
    print(f"\\n>>> {m}   [hit={r['cache_hit']}, {r['latency_ms']} ms, tools={r['tools_used']}]"); print(r["reply"])
""")
code("""
# Graceful handling: nothing in budget, unavailable price, price-claim guardrail, and dataset + live online search together
print(agent.chat("edge", "laptop under 5000")["reply"])
print(agent.chat("edge2", "Samsung headphones under 20000 earbuds anc")["reply"])
from souqsmart.agent import verify_prices
print(verify_prices("Great deal at 999 EGP or 18,000 EGP", {18000.0}))

# Agent with live online-store search enabled (SerpApi if SERPAPI_KEY is set, otherwise sample SerpApi fixture):
import os
from souqsmart.live import FixtureProvider, LiveSearch, SerpApiProvider
live_prov = SerpApiProvider() if os.environ.get("SERPAPI_KEY") else FixtureProvider()
live_agent = ShopperAgent(catalog=cat, embedder=emb, live=LiveSearch(provider=live_prov))
r_live = live_agent.chat("live-demo", "عايز موبايل سامسونج في حدود ١٥ ألف جنيه")
print("\\n--- Dataset + Live Online Stores ---")
print(r_live["reply"])
print("Live results count:", len(r_live["live"]["results"]), "| Price violations:", r_live["price_violations"])
""")

md("## 8. Cache benchmark + freshness vs caching trade-off (Step 5)")
code("""
import time, statistics
queries = ["phone under 8000", "laptop under 30k", "gaming laptop under 45000", "noise cancelling headphones under 3000", "Samsung phone under 30000", "laptop under 22k"]
agent.cache.clear(); agent.metrics.events.clear()
cold = []
for q in queries:
    t = time.perf_counter(); agent.chat("bench", q); cold.append((time.perf_counter() - t) * 1000)
warm = []
for _ in range(50):
    for q in queries:
        t = time.perf_counter(); agent.chat("bench", q); warm.append((time.perf_counter() - t) * 1000)
s = agent.metrics.stats()
print(f"requests={s['requests']}  hit_rate={s['hit_rate']:.1%}  hits={s['cache_hits']} misses={s['cache_misses']}")
print(f"avg cold (miss) = {statistics.mean(cold):.2f} ms | avg warm (hit) = {statistics.mean(warm):.3f} ms | p95 warm = {sorted(warm)[int(.95*len(warm))]:.3f} ms")
print(f"end-to-end speedup of a hit vs a miss: {statistics.mean(cold)/statistics.mean(warm):.1f}x  (all hits < 1000 ms: {max(warm) < 1000})")
""")
md((ROOT / "docs" / "freshness_tradeoff.md").read_text(encoding="utf-8") if (ROOT / "docs" / "freshness_tradeoff.md").exists() else "_see docs/freshness_tradeoff.md_")

md("## 9. FastAPI service (Step 6)\n`/v1/chat`, `/v1/products` (+ `/{id}`), `/v1/stats`, `/v1/health`. Missing product → 404 JSON; missing price → `price_text: \"unavailable\"` + warning. Every response carries `X-Latency-ms`.\nRun: `uvicorn souqsmart.api:app --port 8000`")
writefile("souqsmart/api.py")
code("""
from fastapi.testclient import TestClient
from souqsmart import api
api._state["agent"] = agent
c = TestClient(api.app)
print(c.get("/v1/products", params={"category": "phone", "max_price": 6000}).json()["count"], "phones <= 6000 EGP")
r = c.get("/v1/products/NOPE"); print(r.status_code, r.json())
r = c.get("/v1/products/HP-013"); print(r.status_code, r.json()["price_text"], "|", r.json().get("warning"))
r = c.post("/v1/chat", json={"session_id": "api", "message": "phone under 12k"}); print(r.status_code, r.headers["X-Latency-ms"], "ms ->", r.json()["reply"].splitlines()[0])
print({k: v for k, v in c.get("/v1/stats").json().items() if k in ("requests", "hit_rate", "speedup_x", "api_avg_latency_ms")})
""")

md("## 10. Streamlit UI + dashboard (Step 7)\nChat with comparison cards (name, price, score, store), session memory + shopping list in the sidebar, session history restored per shopper name, and a dashboard (popular searches, comparison patterns, hit rate, latency).\nRun: `streamlit run app.py`")
writefile("app.py")

md("## 11. Evaluation (Step 8)\n10 budget+need cases with hand-labelled expected best-value pick (set *before* running; near-equal alternatives are listed as `acceptable`). Also audits every price in every reply against the catalog and checks cached latency.")
writefile("souqsmart/evaluation.py")
code("""
import pandas as pd
from souqsmart.evaluation import run
from souqsmart.live import LiveSearch, SerpApiProvider
rows, summary = run(ShopperAgent(catalog=cat, embedder=emb, live=LiveSearch(provider=SerpApiProvider(api_key="")), llm=False), verbose=False)
pd.set_option("display.width", 200, "display.max_colwidth", 55)
display(pd.DataFrame(rows)[["case", "query", "expected", "got", "strict", "acceptable", "cold_ms", "warm_ms", "warm_hit"]])
summary
""")
md("## 12. Unit tests\nRun with `python -m pytest tests -q` (budget parsing, Arabic NLU, memory, cache, unavailable price, guardrail, API errors).")
writefile("tests/test_souqsmart.py")
code("!python -m pytest tests -q -p no:cacheprovider")

out = ROOT / "notebooks" / "SouqSmart.ipynb"
out.parent.mkdir(exist_ok=True)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, out)
print("wrote", out)
if "--execute" in sys.argv:
    from nbclient import NotebookClient
    nb2 = nbf.read(out, as_version=4)
    NotebookClient(nb2, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    nbf.write(nb2, out)
    print("executed ok")
