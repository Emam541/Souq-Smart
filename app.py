"""Streamlit UI.  Run:  streamlit run app.py
Uses the agent in-process by default; set SOUQ_API_URL=http://localhost:8000 to talk to the FastAPI service instead.
"""
import os

import pandas as pd
import streamlit as st

st.set_page_config(page_title="SouqSmart", page_icon="🛒", layout="wide")
API = os.environ.get("SOUQ_API_URL")


def _code_version() -> float:
    """Newest modification time of the package, so the cached agent is rebuilt after code changes."""
    from pathlib import Path
    return max(p.stat().st_mtime for p in (Path(__file__).parent / "souqsmart").glob("*.py"))


@st.cache_resource
def local_agent(live_mode: str = "auto", serpapi_key: str = "", code_version: float = 0.0):
    import importlib
    import souqsmart.nlu, souqsmart.catalog, souqsmart.embeddings, souqsmart.vectorstore, souqsmart.live, \
        souqsmart.cache, souqsmart.tools, souqsmart.agent
    for m in (souqsmart.nlu, souqsmart.catalog, souqsmart.embeddings, souqsmart.vectorstore, souqsmart.live,
              souqsmart.cache, souqsmart.tools, souqsmart.agent):
        importlib.reload(m)  # pick up edited code without restarting Streamlit
    from souqsmart.agent import ShopperAgent
    from souqsmart.live import DuckDuckGoProvider, FixtureProvider, LiveSearch, SerpApiProvider
    if live_mode == "fixture":
        live = LiveSearch(provider=FixtureProvider())
    elif live_mode == "ddg":
        live = LiveSearch(provider=DuckDuckGoProvider())
    elif live_mode == "off":
        live = LiveSearch(provider=SerpApiProvider(api_key=""))
    elif live_mode == "serpapi" or serpapi_key:
        live = LiveSearch(provider=SerpApiProvider(api_key=serpapi_key or os.environ.get("SERPAPI_KEY")))
    else:
        serp = SerpApiProvider()
        live = LiveSearch(provider=serp if serp.enabled else DuckDuckGoProvider())
    return ShopperAgent(live=live)


def active_agent():
    return local_agent(st.session_state.get("live_mode", "auto"), st.session_state.get("serpapi_key", ""), _code_version())


def chat(sid, msg):
    if API:
        import httpx
        return httpx.post(f"{API}/v1/chat", json={"session_id": sid, "message": msg}, timeout=60).json()
    return active_agent().chat(sid, msg)


def stats():
    if API:
        import httpx
        return httpx.get(f"{API}/v1/stats", timeout=30).json()
    a = active_agent()
    s = a.metrics.stats()
    s["live_search"] = a.tools.live.stats()
    return s


def history(sid):
    if API:
        return []
    return active_agent().sessions.load(sid)


st.title("🛒 SouqSmart - Egyptian shopping assistant")
shopper = st.sidebar.text_input("Shopper name (returning shoppers get their history back)", "guest")
with st.sidebar.expander("🌐 Online Search + RAG Tools", expanded=True):
    mode_choice = st.radio(
        "Live online search source",
        [
            "Auto (SerpApi if key set, else free DuckDuckGo)",
            "DuckDuckGo Online Search (free, no key)",
            "SerpApi (live Google Shopping EG)",
            "Offline sample fixture (demo)",
            "Disabled (dataset RAG only)",
        ],
        index=0,
    )
    if mode_choice.startswith("Auto"):
        st.session_state["live_mode"] = "auto"
        st.session_state["serpapi_key"] = ""
    elif mode_choice.startswith("DuckDuckGo"):
        st.session_state["live_mode"] = "ddg"
        st.session_state["serpapi_key"] = ""
    elif mode_choice.startswith("SerpApi"):
        st.session_state["live_mode"] = "serpapi"
        st.session_state["serpapi_key"] = st.text_input("SERPAPI_KEY", os.environ.get("SERPAPI_KEY", ""), type="password")
    elif mode_choice.startswith("Offline"):
        st.session_state["live_mode"] = "fixture"
        st.session_state["serpapi_key"] = ""
    else:
        st.session_state["live_mode"] = "off"
        st.session_state["serpapi_key"] = ""
if st.session_state.get("shopper") != shopper:
    st.session_state["shopper"] = shopper
    st.session_state["msgs"] = [{"role": m["role"], "content": m["content"], "cards": []} for m in history(shopper).get("history", [])]
    st.session_state["state"] = history(shopper) if not API else {}

tab_chat, tab_dash = st.tabs(["💬 Assistant", "📊 Dashboard"])

with tab_chat:
    with st.sidebar:
        s = st.session_state.get("state", {})
        st.subheader("Session memory")
        st.write({"budget": s.get("budget"), "brand": s.get("brand"), "category": s.get("category"), "must_haves": s.get("must_haves")})
        lst = s.get("shopping_list", [])
        if lst:
            st.subheader("Shopping list")
            for x in lst:
                st.write(f"- {x['name']}: {x['price_egp']:,} EGP")
            st.write(f"**Total: {sum(x['price_egp'] for x in lst):,} EGP**")
        st.caption("Try: 'laptop under 25k' · 'only Dell' · 'show reviews' · 'add it' · 'عايز موبايل سامسونج في حدود ١٥ ألف' · 'phone, laptop and headphones, total 60k'")

    for m in st.session_state.get("msgs", []):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    def render_cards(cards):
        cols = st.columns(max(1, min(4, len(cards))))
        for col, c in zip(cols, cards):
            with col.container(border=True):
                st.markdown(f"**{c['name']}**")
                st.metric("Price", c["price_text"])
                st.write(f"Store: {c['store']}  \nValue score: **{c['value_score']}**/100  \nRating: {c['rating']}/5")

    if prompt := st.chat_input("Ask in English or Arabic..."):
        st.session_state["msgs"].append({"role": "user", "content": prompt, "cards": []})
        with st.chat_message("user"):
            st.markdown(prompt)
        res = chat(shopper, prompt)
        st.session_state["state"] = {**st.session_state.get("state", {}), **res["state"]}
        with st.chat_message("assistant"):
            st.markdown(res["reply"])
            if res["cards"]:
                render_cards(res["cards"])
            live_info = res.get("live") or {}
            if live_info.get("results"):
                with st.expander(f"🌐 Live online store offers ({live_info.get('provider')})", expanded=True):
                    for o in live_info["results"][:4]:
                        link = f" — [open store]({o['url']})" if o.get("url") else ""
                        st.markdown(f"- **{o['title']}** · **{o['price_text']}** at `{o['store']}`{link}")
            web_info = res.get("web_results") or {}
            if web_info.get("results"):
                with st.expander("🔎 Online web search results (DuckDuckGo Egypt)", expanded=False):
                    for w in web_info["results"][:4]:
                        link = f" — [link]({w['url']})" if w.get("url") else ""
                        st.markdown(f"- **{w['title']}** (`{w['store']}`){link}  \n  {w['snippet']}")
            if res.get("comparison_markdown"):
                with st.expander("Side-by-side comparison"):
                    st.markdown(res["comparison_markdown"])
            hit = {True: "cache HIT", False: "cache MISS"}.get(res["cache_hit"], "no cache")
            used = (", ".join(dict.fromkeys(res.get("tools_used") or []))) or "none"
            st.caption(f"{res['latency_ms']:.1f} ms · {hit} · tools: {used}")
        st.session_state["msgs"].append({"role": "assistant", "content": res["reply"], "cards": res["cards"]})
        st.rerun() if False else None

with tab_dash:
    d = stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Requests", d["requests"])
    c2.metric("Cache hit rate", f"{d['hit_rate'] * 100:.0f}%")
    c3.metric("Avg latency (hit)", f"{d['avg_latency_ms_hit']} ms" if d["avg_latency_ms_hit"] is not None else "-")
    c4.metric("Avg latency (miss)", f"{d['avg_latency_ms_miss']} ms" if d["avg_latency_ms_miss"] is not None else "-")
    if d.get("speedup_x"):
        st.success(f"Cache speedup: {d['speedup_x']}x")
    if d.get("live_search"):
        ls = d["live_search"]
        st.caption(f"Live search ({ls['provider']}, enabled={ls['enabled']}): "
                   f"API calls={ls['live_api_calls']} · cache hits={ls['live_cache_hits']} · TTL={ls['live_ttl_seconds']}s")
    a, b = st.columns(2)
    with a:
        st.subheader("Popular searches")
        if d["popular_searches"]:
            st.bar_chart(pd.DataFrame(d["popular_searches"], columns=["query", "count"]).set_index("query"))
        st.subheader("Popular categories")
        if d["popular_categories"]:
            st.bar_chart(pd.DataFrame(d["popular_categories"], columns=["category", "count"]).set_index("category"))
    with b:
        st.subheader("Comparison patterns (products compared together)")
        if d["comparison_patterns"]:
            st.dataframe(pd.DataFrame(d["comparison_patterns"]))
        else:
            st.info("No comparisons yet - ask for a recommendation.")
