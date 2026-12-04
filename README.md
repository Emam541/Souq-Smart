# SouqSmart

Egyptian shopping assistant: RAG catalog search + deterministic value scoring + cached agent + FastAPI + Streamlit.

**Start here:** `notebooks/SouqSmart.ipynb` (all code, with demos and results). Its `%%writefile` cells generate the `souqsmart/` package.

```bash
pip install -r requirements.txt
python scripts/build_catalog.py          # (re)generate data/catalog.json (sample data)
python -m pytest tests -q                # unit tests
uvicorn souqsmart.api:app --port 8000    # API: /v1/chat /v1/products /v1/stats
streamlit run app.py                     # UI (SOUQ_API_URL=http://localhost:8000 to use the API)
python scripts/build_notebook.py         # rebuild the notebook from the sources
```

Env:
- `SERPAPI_KEY=<your_key>`: enable live Egyptian online-store search via SerpApi Google Shopping (`gl=eg` — Jumia, Noon, Amazon.eg, B.TECH, 2B, etc.). Or set `SOUQ_LIVE_PROVIDER=fixture` to demo with the bundled SerpApi-format sample fixtures offline.
- `SOUQ_LIVE_TTL=900`: TTL in seconds for cached live online store prices (default 15 min).
- `SOUQ_EMBEDDER=auto|e5|hash`, `SOUQ_CACHE_TTL=3600`, `REDIS_URL` (optional), `OPENAI_API_KEY` (optional reply rewriting; still price-guarded).

Catalog prices/reviews are illustrative samples, not live scraped data.
