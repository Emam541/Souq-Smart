"""Streamlit UI.  Run:  streamlit run app.py
Uses the agent in-process by default; set SOUQ_API_URL=http://localhost:8000 to talk to the FastAPI service instead.
"""
import html
import os

import pandas as pd
import streamlit as st

st.set_page_config(page_title="SouqSmart", layout="wide", initial_sidebar_state="expanded")
API = os.environ.get("SOUQ_API_URL")

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700&display=swap');

:root {
    --bg-navy: #04091a;
    --bg-royal: #0c2461;
    --surface-glass: rgba(9, 20, 52, 0.72);
    --surface-elevated: rgba(13, 29, 72, 0.78);
    --border-subtle: rgba(59, 130, 246, 0.24);
    --border-cyan: rgba(0, 240, 255, 0.36);
    --cyan: #00f0ff;
    --electric: #3b82f6;
    --electric-bright: #60a5fa;
    --text-primary: #f8fafc;
    --text-secondary: #94a3b8;
    --text-muted: #64748b;
}

/* Global canvas: deep royal blue to dark navy with cinematic volumetric lighting */
html, body, [data-testid="stAppViewContainer"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: var(--text-primary);
    background-color: var(--bg-navy);
    background-image:
        radial-gradient(ellipse 65% 45% at 18% 8%, rgba(37, 99, 235, 0.28) 0%, transparent 65%),
        radial-gradient(ellipse 50% 40% at 82% 14%, rgba(0, 240, 255, 0.14) 0%, transparent 60%),
        radial-gradient(ellipse 60% 50% at 50% 95%, rgba(12, 36, 97, 0.42) 0%, transparent 70%),
        linear-gradient(155deg, #0b225c 0%, #071438 42%, #030712 100%);
    background-attachment: fixed;
}

[data-testid="stHeader"] {
    background: rgba(4, 9, 26, 0.45);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid rgba(59, 130, 246, 0.12);
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1180px;
}

/* Sidebar glass panel */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(8, 20, 54, 0.92) 0%, rgba(4, 9, 26, 0.96) 100%);
    border-right: 1px solid rgba(0, 240, 255, 0.14);
    backdrop-filter: blur(20px);
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: var(--text-secondary);
}

/* Hero banner */
.souq-hero {
    position: relative;
    padding: 1.5rem 1.85rem;
    margin-bottom: 1.35rem;
    border-radius: 18px;
    background: linear-gradient(135deg, rgba(14, 34, 88, 0.72) 0%, rgba(7, 15, 42, 0.82) 100%);
    border: 1px solid rgba(0, 240, 255, 0.22);
    box-shadow:
        0 0 36px rgba(0, 240, 255, 0.08),
        0 18px 42px rgba(2, 6, 23, 0.55),
        inset 0 1px 0 rgba(255, 255, 255, 0.09);
    overflow: hidden;
}

.souq-hero::before {
    content: "";
    position: absolute;
    top: -40%;
    right: -10%;
    width: 340px;
    height: 340px;
    background: radial-gradient(circle, rgba(0, 240, 255, 0.16) 0%, transparent 70%);
    pointer-events: none;
}

.souq-hero-kicker {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--cyan);
    margin-bottom: 0.45rem;
    text-shadow: 0 0 12px rgba(0, 240, 255, 0.45);
}

.souq-hero-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 2.05rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    line-height: 1.15;
    margin: 0 0 0.45rem 0;
    background: linear-gradient(90deg, #ffffff 0%, #bae6fd 55%, #00f0ff 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.souq-hero-sub {
    font-size: 0.96rem;
    color: var(--text-secondary);
    margin: 0;
    max-width: 660px;
    line-height: 1.5;
}

/* Tabs */
[data-testid="stTabs"] [role="tablist"] {
    gap: 0.5rem;
    border-bottom: 1px solid rgba(59, 130, 246, 0.2);
    padding-bottom: 0.25rem;
}

[data-testid="stTabs"] button[role="tab"] {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-weight: 600;
    font-size: 0.92rem;
    color: var(--text-secondary);
    background: transparent;
    border-radius: 10px;
    padding: 0.5rem 1.1rem;
    border: 1px solid transparent;
    transition: all 0.2s ease;
}

[data-testid="stTabs"] button[role="tab"]:hover {
    color: var(--text-primary);
    background: rgba(59, 130, 246, 0.12);
}

[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: var(--cyan);
    background: rgba(0, 240, 255, 0.08);
    border: 1px solid rgba(0, 240, 255, 0.32);
    box-shadow: 0 0 18px rgba(0, 240, 255, 0.14);
}

[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    display: none;
}

/* Welcome empty state */
.souq-welcome {
    padding: 1.5rem 1.65rem;
    border-radius: 16px;
    background: var(--surface-glass);
    border: 1px solid var(--border-subtle);
    box-shadow: 0 12px 32px rgba(2, 6, 23, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    margin-bottom: 1rem;
}

.souq-welcome h3 {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.12rem;
    font-weight: 600;
    color: var(--text-primary);
    margin: 0 0 0.4rem 0;
}

.souq-welcome p {
    color: var(--text-secondary);
    font-size: 0.92rem;
    margin: 0;
    line-height: 1.55;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: var(--surface-glass);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.85rem;
    backdrop-filter: blur(16px);
    box-shadow: 0 10px 28px rgba(2, 6, 23, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.05);
}

/* Product cards */
.souq-card {
    height: 100%;
    padding: 1.15rem 1.15rem 1rem 1.15rem;
    border-radius: 15px;
    background: linear-gradient(160deg, rgba(13, 31, 78, 0.82) 0%, rgba(6, 14, 38, 0.9) 100%);
    border: 1px solid rgba(59, 130, 246, 0.28);
    box-shadow:
        0 10px 26px rgba(2, 6, 23, 0.48),
        inset 0 1px 0 rgba(255, 255, 255, 0.07);
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}

.souq-card:hover {
    transform: translateY(-2px);
    border-color: rgba(0, 240, 255, 0.55);
    box-shadow:
        0 0 24px rgba(0, 240, 255, 0.16),
        0 14px 32px rgba(2, 6, 23, 0.6);
}

.souq-card-store {
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--cyan);
    background: rgba(0, 240, 255, 0.1);
    border: 1px solid rgba(0, 240, 255, 0.25);
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    margin-bottom: 0.6rem;
}

.souq-card-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 0.98rem;
    font-weight: 600;
    color: var(--text-primary);
    line-height: 1.35;
    margin-bottom: 0.65rem;
}

.souq-card-price {
    font-size: 1.28rem;
    font-weight: 700;
    color: #ffffff;
    text-shadow: 0 0 18px rgba(0, 240, 255, 0.28);
    margin-bottom: 0.7rem;
}

.souq-card-meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.8rem;
    color: var(--text-secondary);
    padding-top: 0.55rem;
    border-top: 1px solid rgba(148, 163, 184, 0.14);
}

.souq-score-pill {
    color: var(--electric-bright);
    font-weight: 600;
}

/* Sidebar preference pills */
.souq-pref-grid {
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
    margin-top: 0.4rem;
    margin-bottom: 0.9rem;
}

.souq-pref-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.45rem 0.7rem;
    border-radius: 10px;
    background: rgba(13, 29, 72, 0.65);
    border: 1px solid rgba(59, 130, 246, 0.2);
    font-size: 0.83rem;
}

.souq-pref-label {
    color: var(--text-secondary);
}

.souq-pref-val {
    color: var(--cyan);
    font-weight: 600;
    text-align: right;
}

.souq-list-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.45rem 0.7rem;
    border-radius: 10px;
    background: rgba(13, 29, 72, 0.55);
    border: 1px solid rgba(59, 130, 246, 0.18);
    margin-bottom: 0.4rem;
    font-size: 0.83rem;
}

.souq-list-total {
    display: flex;
    justify-content: space-between;
    padding: 0.55rem 0.75rem;
    border-radius: 10px;
    background: rgba(0, 240, 255, 0.08);
    border: 1px solid rgba(0, 240, 255, 0.28);
    color: var(--text-primary);
    font-weight: 600;
    font-size: 0.88rem;
    margin-top: 0.35rem;
}

/* Buttons */
.stButton > button {
    border-radius: 11px;
    background: rgba(13, 31, 78, 0.78);
    color: var(--text-primary);
    border: 1px solid rgba(59, 130, 246, 0.35);
    font-size: 0.84rem;
    font-weight: 500;
    padding: 0.45rem 0.85rem;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    border-color: var(--cyan);
    color: var(--cyan);
    background: rgba(0, 240, 255, 0.09);
    box-shadow: 0 0 18px rgba(0, 240, 255, 0.2);
}

/* Inputs & expanders */
[data-testid="stTextInput"] input,
[data-testid="stChatInput"] textarea {
    background: rgba(8, 19, 50, 0.85) !important;
    border: 1px solid rgba(59, 130, 246, 0.32) !important;
    border-radius: 12px !important;
    color: var(--text-primary) !important;
}

[data-testid="stTextInput"] input:focus,
[data-testid="stChatInput"] textarea:focus {
    border-color: var(--cyan) !important;
    box-shadow: 0 0 16px rgba(0, 240, 255, 0.22) !important;
}

/* Chat bar pinned to the bottom of the window */
[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {
    background: linear-gradient(180deg, rgba(5, 11, 30, 0) 0%, #050b1e 38%) !important;
}

[data-testid="stBottomBlockContainer"] {
    padding-top: 1.1rem !important;
    padding-bottom: 1.25rem !important;
}

[data-testid="stChatInput"] {
    border-radius: 16px !important;
    box-shadow: 0 10px 34px rgba(2, 6, 23, 0.6), 0 0 0 1px rgba(0, 240, 255, 0.12);
}

[data-testid="stChatInput"] button {
    color: var(--cyan) !important;
}

[data-testid="stExpander"] {
    background: rgba(8, 19, 50, 0.65);
    border: 1px solid rgba(59, 130, 246, 0.22);
    border-radius: 13px;
}

/* Metrics on Dashboard */
[data-testid="stMetric"] {
    background: var(--surface-elevated);
    border: 1px solid rgba(59, 130, 246, 0.24);
    border-radius: 14px;
    padding: 0.95rem 1.1rem;
    box-shadow: 0 8px 24px rgba(2, 6, 23, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.06);
}

[data-testid="stMetricLabel"] {
    color: var(--text-secondary);
    font-size: 0.82rem;
}

[data-testid="stMetricValue"] {
    color: var(--cyan);
    text-shadow: 0 0 16px rgba(0, 240, 255, 0.22);
}

/* Subtle gradient divider */
.souq-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0, 240, 255, 0.4), rgba(59, 130, 246, 0.4), transparent);
    margin: 0.9rem 0;
}

/* Scrollbar */
::-webkit-scrollbar {
    width: 7px;
    height: 7px;
}
::-webkit-scrollbar-track {
    background: #04091a;
}
::-webkit-scrollbar-thumb {
    background: rgba(59, 130, 246, 0.4);
    border-radius: 999px;
}
::-webkit-scrollbar-thumb:hover {
    background: rgba(0, 240, 255, 0.55);
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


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
    from souqsmart.live import CombinedProvider, DuckDuckGoProvider, FixtureProvider, LiveSearch, SerpApiProvider
    if live_mode == "fixture":
        live = LiveSearch(provider=FixtureProvider())
    elif live_mode == "ddg":
        live = LiveSearch(provider=DuckDuckGoProvider())
    elif live_mode == "off":
        live = LiveSearch(provider=SerpApiProvider(api_key=""))
    elif live_mode == "serpapi" or serpapi_key:
        # SerpApi for Noon/Amazon.eg coverage, prices checked on Jumia/2B/B.TECH pages
        live = LiveSearch(provider=CombinedProvider(serp=SerpApiProvider(api_key=serpapi_key or os.environ.get("SERPAPI_KEY"))))
    else:
        serp = SerpApiProvider()
        live = LiveSearch(provider=CombinedProvider(serp=serp) if serp.enabled else DuckDuckGoProvider())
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


def render_cards(cards):
    cols = st.columns(max(1, min(4, len(cards))))
    for col, c in zip(cols, cards):
        name = html.escape(str(c.get("name", "")))
        price = html.escape(str(c.get("price_text", "")))
        store = html.escape(str(c.get("store", "")))
        score = html.escape(str(c.get("value_score", "")))
        rating = html.escape(str(c.get("rating", "")))
        col.markdown(
            f"""
            <div class="souq-card">
                <div class="souq-card-store">{store}</div>
                <div class="souq-card-title">{name}</div>
                <div class="souq-card-price">{price}</div>
                <div class="souq-card-meta">
                    <span class="souq-score-pill">Value {score}/100</span>
                    <span>Rating {rating}/5</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_preferences(state: dict):
    items = []
    if state.get("budget"):
        items.append(("Budget", f"{state['budget']:,} EGP" if isinstance(state["budget"], (int, float)) else str(state["budget"])))
    if state.get("brand"):
        items.append(("Brand", str(state["brand"])))
    if state.get("category"):
        items.append(("Category", str(state["category"]).title()))
    if state.get("must_haves"):
        items.append(("Must-haves", ", ".join(str(x) for x in state["must_haves"])))

    if not items:
        st.caption("No preferences saved yet. Tell me your budget, brand, or what you need.")
        return

    rows = "".join(
        f'<div class="souq-pref-row"><span class="souq-pref-label">{html.escape(k)}</span>'
        f'<span class="souq-pref-val">{html.escape(v)}</span></div>'
        for k, v in items
    )
    st.markdown(f'<div class="souq-pref-grid">{rows}</div>', unsafe_allow_html=True)


st.markdown(
    """
    <div class="souq-hero">
        <div class="souq-hero-kicker">Egypt Shopping Intelligence</div>
        <h1 class="souq-hero-title">SouqSmart</h1>
        <p class="souq-hero-sub">
            Your personal shopping assistant for Egypt. Compare local prices, check value scores, and build a smart shortlist in English or Egyptian Arabic.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

shopper = st.sidebar.text_input(
    "Your name",
    "guest",
    help="Returning shoppers automatically get their conversation history and preferences back.",
)

with st.sidebar.expander("Search sources", expanded=True):
    mode_choice = st.radio(
        "Where should I look for prices?",
        [
            "Automatic (best available)",
            "Web search (Serper / DuckDuckGo)",
            "Google Shopping Egypt (SerpApi)",
            "Sample catalog demo (offline)",
            "Local catalog only",
        ],
        index=0,
    )
    if mode_choice.startswith("Automatic"):
        st.session_state["live_mode"] = "auto"
        st.session_state["serpapi_key"] = ""
    elif mode_choice.startswith("Web search"):
        st.session_state["live_mode"] = "ddg"
        st.session_state["serpapi_key"] = ""
    elif mode_choice.startswith("Google Shopping"):
        st.session_state["live_mode"] = "serpapi"
        st.session_state["serpapi_key"] = st.text_input("SerpApi key", os.environ.get("SERPAPI_KEY", ""), type="password")
    elif mode_choice.startswith("Sample catalog"):
        st.session_state["live_mode"] = "fixture"
        st.session_state["serpapi_key"] = ""
    else:
        st.session_state["live_mode"] = "off"
        st.session_state["serpapi_key"] = ""

if st.session_state.get("shopper") != shopper:
    st.session_state["shopper"] = shopper
    st.session_state["msgs"] = [{"role": m["role"], "content": m["content"], "cards": []} for m in history(shopper).get("history", [])]
    st.session_state["state"] = history(shopper) if not API else {}

# Called on the page itself (not inside a tab) so Streamlit pins it to the bottom of the window like a chat app.
typed_prompt = st.chat_input("Ask me anything about phones, laptops, or headphones...")

tab_chat, tab_dash = st.tabs(["Assistant", "Dashboard"])

with tab_chat:
    with st.sidebar:
        s = st.session_state.get("state", {})
        st.markdown('<div class="souq-divider"></div>', unsafe_allow_html=True)
        st.subheader("Your preferences")
        render_preferences(s)

        lst = s.get("shopping_list", [])
        if lst:
            st.markdown('<div class="souq-divider"></div>', unsafe_allow_html=True)
            st.subheader("Shopping list")
            list_html = "".join(
                f'<div class="souq-list-item"><span>{html.escape(str(x["name"]))}</span>'
                f'<span>{x["price_egp"]:,} EGP</span></div>'
                for x in lst
            )
            total_egp = sum(x["price_egp"] for x in lst)
            list_html += f'<div class="souq-list-total"><span>Total</span><span>{total_egp:,} EGP</span></div>'
            st.markdown(list_html, unsafe_allow_html=True)

        st.markdown('<div class="souq-divider"></div>', unsafe_allow_html=True)
        st.caption(
            "You can ask naturally, filter by brand, check reviews, add items to your list, or plan a multi-item budget in English or Arabic."
        )

    msgs = st.session_state.get("msgs", [])
    if not msgs:
        st.markdown(
            """
            <div class="souq-welcome">
                <h3>What are you shopping for today?</h3>
                <p>
                    Tell me your budget, preferred brand, or must-have features. Pick a quick prompt below or type your own question in English or Egyptian Arabic.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        suggestions = [
            "Laptop under 25k",
            "Only Dell, show reviews",
            "Phone, laptop and headphones, total 60k",
            "عايز موبايل سامسونج في حدود ١٥ ألف",
        ]
        q_cols = st.columns(len(suggestions))
        for q_col, suggestion in zip(q_cols, suggestions):
            if q_col.button(suggestion, use_container_width=True):
                st.session_state["pending_prompt"] = suggestion
                st.rerun()

    for m in msgs:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("cards"):
                render_cards(m["cards"])

    prompt = typed_prompt or st.session_state.pop("pending_prompt", None)

    if prompt:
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
                provider_label = live_info.get("provider") or "online"
                with st.expander(f"Live offers from Egyptian stores ({provider_label})", expanded=True):
                    for o in live_info["results"][:4]:
                        link = f" — [View store]({o['url']})" if o.get("url") else ""
                        checked = " ✓ checked on the store's page" if o.get("price_source") == "store page" else ""
                        st.markdown(f"- **{o['title']}** · **{o['price_text']}** at `{o['store']}`{checked}{link}")
            web_info = res.get("web_results") or {}
            if web_info.get("results"):
                with st.expander("More results from the web", expanded=False):
                    for w in web_info["results"][:4]:
                        link = f" — [Open link]({w['url']})" if w.get("url") else ""
                        st.markdown(f"- **{w['title']}** (`{w['store']}`){link}  \n  {w['snippet']}")
            if res.get("comparison_markdown"):
                with st.expander("Side-by-side comparison"):
                    st.markdown(res["comparison_markdown"])
            hit = {True: "instant cache", False: "live lookup"}.get(res["cache_hit"], "direct")
            used = (", ".join(dict.fromkeys(res.get("tools_used") or []))) or "none"
            engine = {"ai": "AI agent", "rules": "rules (no AI)"}.get(res.get("engine"), "rules (no AI)")
            st.caption(f"Answered by {engine} in {res['latency_ms']:.1f} ms · {hit} · sources: {used}")
        st.session_state["msgs"].append({"role": "assistant", "content": res["reply"], "cards": res["cards"]})

with tab_dash:
    d = stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Questions answered", d["requests"])
    c2.metric("Cache hit rate", f"{d['hit_rate'] * 100:.0f}%")
    c3.metric("Avg speed (cached)", f"{d['avg_latency_ms_hit']} ms" if d["avg_latency_ms_hit"] is not None else "-")
    c4.metric("Avg speed (live)", f"{d['avg_latency_ms_miss']} ms" if d["avg_latency_ms_miss"] is not None else "-")
    if d.get("speedup_x"):
        st.success(f"Cached answers are {d['speedup_x']}x faster than live lookups.")
    if d.get("live_search"):
        ls = d["live_search"]
        st.caption(
            f"Live search ({ls['provider']}, active={ls['enabled']}): "
            f"{ls['live_api_calls']} live calls · {ls['live_cache_hits']} cached · {ls['live_ttl_seconds']}s TTL"
        )
    a, b = st.columns(2)
    with a:
        st.subheader("Popular searches")
        if d["popular_searches"]:
            st.bar_chart(pd.DataFrame(d["popular_searches"], columns=["query", "count"]).set_index("query"))
        else:
            st.info("No searches recorded yet.")
        st.subheader("Top categories")
        if d["popular_categories"]:
            st.bar_chart(pd.DataFrame(d["popular_categories"], columns=["category", "count"]).set_index("category"))
        else:
            st.info("No category data yet.")
    with b:
        st.subheader("Frequently compared products")
        if d["comparison_patterns"]:
            st.dataframe(pd.DataFrame(d["comparison_patterns"]), use_container_width=True)
        else:
            st.info("No comparisons yet — ask for a recommendation in the Assistant tab.")
