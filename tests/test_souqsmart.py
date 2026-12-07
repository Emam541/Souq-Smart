import os
import pytest

# keep tests offline: a real key in a local .env must not make tests call Groq ("your_" values mean "no key")
os.environ["GROQ_API_KEY"] = "your_key_disabled_in_tests"
os.environ.pop("OPENAI_API_KEY", None)
os.environ["SERPAPI_KEY"] = "your_key_disabled_in_tests"  # don't spend the real SerpApi quota
os.environ["SERPER_API_KEY"] = "your_key_disabled_in_tests"  # nor the Serper.dev credits
os.environ["SOUQ_LIVE_PROVIDER"] = "fixture"  # default live provider: bundled sample data, no network
os.environ["SOUQ_READ_STORE_PAGES"] = "0"

from souqsmart.agent import ShopperAgent, verify_prices
from souqsmart.catalog import ProductNotFound
from souqsmart.embeddings import HashEmbedder
from souqsmart.nlu import extract_budget, normalize_text, parse_query


@pytest.fixture(scope="module")
def agent(tmp_path_factory):
    from souqsmart.agent import SessionStore
    from souqsmart.live import LiveSearch, SerpApiProvider, WebSearch
    return ShopperAgent(embedder=HashEmbedder(), sessions=SessionStore(tmp_path_factory.mktemp("s") / "s.json"),
                        live=LiveSearch(provider=SerpApiProvider(api_key="")),
                        web=WebSearch(backend=lambda q, n: []), llm=False)


def test_unknown_question_does_not_repeat_previous_answer(agent):
    first = agent.chat("rep", "laptop under 25k")
    second = agent.chat("rep", "how long is the warranty for broken items?")
    assert second["reply"] != first["reply"]
    assert second["cards"] == [] and "don't know" in second["reply"].lower()
    assert "25,000 EGP" in second["reply"]  # remembered budget is shown, not rewritten to 'unavailable'
    assert second["state"]["category"] == "laptop" and second["state"]["budget"] == 25000  # memory kept
    third = agent.chat("rep", "tell me a joke")
    assert third["reply"] != second["reply"]
    fourth = agent.chat("rep", "only Dell")  # a real follow-up still uses memory
    assert fourth["state"]["brand"] == "Dell" and fourth["cards"]


@pytest.mark.parametrize("text", ["ايه البديل الأحسن؟", "عايز موديل أحدث", "هل في مقابل أرخص؟", "what about 2024 models?"])
def test_no_false_brand_or_budget(text):
    p = parse_query(text)
    assert p["brand"] is None and p["budget"] is None


def test_followup_questions_use_current_picks(agent):
    first = agent.chat("fu", "phone under 15000")
    picks = {c["id"] for c in first["cards"]}
    for q in ["is the camera good?", "which one has the best battery?", "what is the difference between them?", "is it worth it?"]:
        r = agent.chat("fu", q)
        assert r["reply"] != first["reply"], q
        assert {c["id"] for c in r["cards"]} <= picks, q
        assert r["state"]["budget"] == 15000 and r["price_violations"] == [], q
    assert "battery" in agent.chat("fu", "which one has the best battery?")["reply"].lower()


def test_unknown_question_uses_web_search(tmp_path):
    from souqsmart.agent import SessionStore
    from souqsmart.live import LiveSearch, SerpApiProvider, WebSearch
    web = WebSearch(backend=lambda q, n: [{"title": "Jumia return policy", "body": "Return within 14 days.", "href": "https://www.jumia.com.eg/sp-returns"}])
    ag = ShopperAgent(embedder=HashEmbedder(), sessions=SessionStore(tmp_path / "s.json"),
                      live=LiveSearch(provider=SerpApiProvider(api_key="")), web=web, llm=False)
    ag.chat("w", "phone under 10000")
    r = ag.chat("w", "what is jumia's return policy?")
    assert "search_web_online" in r["tools_used"] and "Jumia return policy" in r["reply"]


def test_named_product_question(agent):
    agent.chat("np", "laptop under 25k")
    r = agent.chat("np", "is the Poco X7 Pro good?")
    assert r["cards"] and r["cards"][0]["id"] == "PH-009"
    assert "Poco X7 Pro" in r["reply"] and r["price_violations"] == []


def test_llm_echo_falls_back(tmp_path):
    import httpx
    from souqsmart.agent import SessionStore, ToolCallingLLM
    from souqsmart.live import LiveSearch, SerpApiProvider, WebSearch
    import json
    canned = "Best value: Samsung Galaxy A26 5G."

    def handler(req):
        msgs = json.loads(req.content)["messages"]
        if msgs[-1]["role"] == "user":  # first round: look the product up, as the system prompt requires
            call = {"id": "c1", "type": "function", "function": {"name": "search_catalog",
                                                                 "arguments": json.dumps({"query": "phone", "max_price": 15000})}}
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [call]}}]})
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": canned}}]})

    llm = ToolCallingLLM(api_key="k", client=httpx.Client(transport=httpx.MockTransport(handler)))
    ag = ShopperAgent(embedder=HashEmbedder(), sessions=SessionStore(tmp_path / "s.json"),
                      live=LiveSearch(provider=SerpApiProvider(api_key="")), web=WebSearch(backend=lambda q, n: []), tool_llm=llm)
    first = ag.chat("e", "phone under 15000")
    assert first["reply"] == canned and first["engine"] == "ai"
    r = ag.chat("e", "what's the weather tomorrow?")
    assert r["reply"] != canned and "don't know" in r["reply"].lower()


@pytest.mark.parametrize("text,expected", [
    ("laptop under 25k", 25000), ("phone 15000 EGP", 15000), ("عايز موبايل في حدود ١٥ ألف", 15000),
    ("budget 12,500", 12500), ("8GB RAM 256GB phone", None), ("5000mAh battery", None)])
def test_budget(text, expected):
    assert extract_budget(normalize_text(text)) == expected


def test_arabic_parse():
    p = parse_query("عايز لابتوب ديل للجيمنج في حدود 40 ألف")
    assert p["categories"] == ["laptop"] and p["brand"] == "Dell" and "gaming" in p["must_haves"] and p["budget"] == 40000


def test_budget_respected(agent):
    r = agent.chat("a", "phone under 8000")
    assert r["cards"] and all(c["price_egp"] <= 8000 for c in r["cards"])


def test_multi_turn_memory(agent):
    agent.chat("m", "laptop under 40k")
    r = agent.chat("m", "only Dell")
    assert r["state"]["budget"] == 40000 and r["state"]["brand"] == "Dell" and r["state"]["category"] == "laptop"


def test_cache_hit_fast(agent):
    agent.cache.clear()
    agent.chat("c1", "phone under 9000")
    r = agent.chat("c2", "phone under 9000")
    assert r["cache_hit"] is True and r["latency_ms"] < 1000
    r = agent.chat("c3", "موبايل في حدود ٩٠٠٠ جنيه")  # Arabic phrasing -> same normalised key
    assert r["cache_hit"] is True


def test_unavailable_price(agent):
    p = agent.tools.value_score("HP-013", 20000)
    assert p["price_text"] == "unavailable" and p["score"] is None
    assert agent.catalog.summary(agent.catalog.get("HP-013"))["price_text"] == "unavailable"


def test_missing_product(agent):
    with pytest.raises(ProductNotFound):
        agent.tools.get_reviews("NOPE-1")


def test_guardrail_rewrites_unknown_price():
    out, bad = verify_prices("Cheap at 999 EGP, or 18,000 EGP", {18000.0})
    assert "999" not in out and "unavailable" in out and "18,000 EGP" in out and len(bad) == 1


def test_compare_has_three(agent):
    c = agent.tools.compare_products(["PH-001", "PH-002", "PH-003"])
    assert c["meets_minimum"] and "| Best price |" in c["markdown"]


def test_api_errors():
    from fastapi.testclient import TestClient
    from souqsmart import api
    from souqsmart.live import FixtureProvider, LiveSearch
    api._state["agent"] = ShopperAgent(embedder=HashEmbedder(), live=LiveSearch(provider=FixtureProvider()))
    c = TestClient(api.app)
    assert c.get("/v1/products/XX").status_code == 404
    assert c.get("/v1/products/HP-013").json()["warning"]
    assert c.post("/v1/chat", json={"session_id": "api", "message": "laptop under 30k"}).status_code == 200
    assert c.get("/v1/stats").json()["requests"] >= 1
    assert c.get("/v1/products", params={"category": "phone", "max_price": 6000}).json()["count"] >= 1
    live_r = c.get("/v1/live", params={"product_id": "PH-003"}).json()
    assert live_r["status"] == "ok" and live_r["best"]["price_egp"] == 11199.0
    assert c.get("/v1/live").status_code == 400


def test_live_search_fixture_and_agent_integration(tmp_path):
    from souqsmart.agent import SessionStore
    from souqsmart.live import FixtureProvider, LiveSearch
    live = LiveSearch(provider=FixtureProvider())
    ag = ShopperAgent(embedder=HashEmbedder(), sessions=SessionStore(tmp_path / "s.json"), live=live)
    # 1) Direct live_prices_for filters out non-EGP ($199), accessories (149 EGP case), and other models (Galaxy A56)
    lp = ag.tools.live_prices_for("PH-003")
    assert lp["status"] == "ok"
    prices = [o["price_egp"] for o in lp["results"]]
    assert prices == [11199.0, 11349.0, 11499.0]
    # 2) Second call hits the live TTL cache
    lp2 = ag.tools.live_prices_for("PH-003")
    assert lp2["cached"] is True and live.cache_hits >= 1
    # 3) Agent searches BOTH the dataset and live online stores, and verifies all prices
    res = ag.chat("live-sess", "Samsung phone under 15000 EGP")
    assert res["cards"][0]["id"] == "PH-003"
    assert res["live"]["status"] == "ok" and len(res["live"]["results"]) == 3
    assert "11,199 EGP" in res["reply"] and res["price_violations"] == []


def test_serpapi_provider_mock_transport():
    import httpx
    from souqsmart.live import LiveSearch, SerpApiProvider

    seen = []

    def handler(request: httpx.Request):
        p = request.url.params
        seen.append(p["engine"])
        if p["engine"] == "google":  # Google Shopping rejects gl=eg, so the web engine is used for Egypt
            assert p["gl"] == "eg" and p["google_domain"] == "google.com.eg"
            return httpx.Response(200, json={"organic_results": [
                {"title": "Anker Soundcore Q20i ANC Headphones - B.TECH", "link": "https://btech.com/en/p/q20i",
                 "source": "B.TECH", "rich_snippet": {"bottom": {"detected_extensions": {"price": 2250.0, "currency": "EGP"},
                                                                 "extensions": ["EGP 2,250.00", "In stock"]}}},
                {"title": "Anker Q20i review", "link": "https://example.com/review"},  # no price -> ignored
                {"title": "Anker Soundcore Q20i", "link": "https://x.com/q20i", "source": "X",
                 "rich_snippet": {"bottom": {"detected_extensions": {"price": 59.0, "currency": "USD"}}}}]})  # not EGP
        assert p["engine"] == "amazon" and p["amazon_domain"] == "amazon.eg"
        return httpx.Response(200, json={"organic_results": [
            {"title": "Anker Soundcore Q20i ANC Headphones", "price": "EGP 2,199.00", "extracted_price": 2199.0,
             "link_clean": "https://www.amazon.eg/dp/B0X"},
            {"title": "Carrying Case for Soundcore Q20i", "price": "EGP 180.00", "extracted_price": 180.0},  # accessory
            {"title": "JBL Tune 770NC", "price": "EGP 3,600.00", "extracted_price": 3600.0}]})  # other product

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ls = LiveSearch(provider=SerpApiProvider(api_key="test-key", client=client, amazon=True))
    out = ls.search("Anker Soundcore Q20i")
    assert seen == ["google", "amazon"] and out["status"] == "ok"
    assert [(o["store"], o["price_egp"]) for o in out["results"]] == [("Amazon.eg", 2199.0), ("B.TECH", 2250.0)]


def test_serpapi_without_amazon_uses_one_search():
    import httpx
    from souqsmart.live import SerpApiProvider
    calls = []
    client = httpx.Client(transport=httpx.MockTransport(
        lambda r: calls.append(r.url.params["engine"]) or httpx.Response(200, json={"organic_results": []})))
    SerpApiProvider(api_key="k", client=client, amazon=False).search("ps5")
    assert calls == ["google"]


def test_groq_qwen_env_configuration(monkeypatch):
    from pathlib import Path
    from souqsmart.agent import _load_dotenv, openai_llm_from_env
    root = Path(__file__).resolve().parent.parent
    env_example = (root / "envExample").read_text(encoding="utf-8")
    assert "https://api.groq.com/openai/v1" in env_example
    assert "qwen/qwen3.8-27b" in env_example
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("SOUQ_LLM_MODEL", raising=False)
    _load_dotenv("envExample")
    assert os.environ.get("OPENAI_BASE_URL") == "https://api.groq.com/openai/v1"
    assert os.environ.get("SOUQ_LLM_MODEL") == "qwen/qwen3.8-27b"
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_dummy")
    assert callable(openai_llm_from_env())


def test_ddg_and_web_search_tools():
    from souqsmart.live import DuckDuckGoProvider, LiveSearch, WebSearch
    sample = [
        {"title": "Samsung Galaxy A26 5G 256GB - Noon Egypt", "body": "Buy now for EGP 11,299 in Egypt", "href": "https://www.noon.com/egypt-en/a26"},
        {"title": "Case for Galaxy A26", "body": "Only 150 EGP", "href": "https://www.jumia.com.eg/case"},
    ]
    ddg = LiveSearch(provider=DuckDuckGoProvider(backend=lambda q, n: sample))
    out = ddg.search("Samsung Galaxy A26")
    assert out["status"] == "ok" and len(out["results"]) == 1
    assert out["results"][0]["store"] == "Noon" and out["results"][0]["price_egp"] == 11299.0

    ws = WebSearch(backend=lambda q, n: sample)
    wout = ws.search("Samsung Galaxy A26 Egypt")
    assert wout["status"] == "ok" and len(wout["results"]) == 2
    assert ws.search("Samsung Galaxy A26 Egypt")["cached"] is True


def test_llm_tool_calling_rag_and_online(tmp_path):
    import json
    import httpx
    from souqsmart.agent import SessionStore, ToolCallingLLM
    from souqsmart.live import FixtureProvider, LiveSearch, WebSearch

    turns = {"n": 0}

    def handler(request: httpx.Request):
        body = json.loads(request.content)
        tool_names = {t["function"]["name"] for t in body.get("tools", [])}
        turns["n"] += 1
        if turns["n"] == 1:
            assert {"search_catalog", "value_score", "compare_products", "get_reviews",
                    "search_online_stores", "live_prices_for", "search_web_online"} <= tool_names
            return httpx.Response(200, json={"choices": [{"message": {
                "role": "assistant", "content": "",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "search_catalog", "arguments": json.dumps({"query": "Samsung phone", "category": "phone", "max_price": 15000})}},
                    {"id": "call_2", "type": "function", "function": {"name": "search_web_online", "arguments": json.dumps({"query": "Samsung Galaxy A26 Egypt price"})}},
                ],
            }}]})
        return httpx.Response(200, json={"choices": [{"message": {
            "role": "assistant",
            "content": "From the RAG catalog, Samsung Galaxy A26 5G is 11,250 EGP; online search also found Noon at 11,299 EGP.",
        }}]})

    mock_llm = ToolCallingLLM(api_key="gsk_test", base_url="https://api.groq.com/openai/v1",
                              model="qwen/qwen3.8-27b", client=httpx.Client(transport=httpx.MockTransport(handler)))
    web = WebSearch(backend=lambda q, n: [{"title": "Galaxy A26 Noon", "body": "Price 11,299 EGP", "href": "https://www.noon.com/a26"}])
    ag = ShopperAgent(embedder=HashEmbedder(), sessions=SessionStore(tmp_path / "s.json"),
                      live=LiveSearch(provider=FixtureProvider()), web=web, tool_llm=mock_llm)
    res = ag.chat("llm-test", "find me a Samsung phone under 15000 and check online")
    assert "search_catalog" in res["tools_used"] and "search_web_online" in res["tools_used"]
    assert "11,250 EGP" in res["reply"] and "11,299 EGP" in res["reply"]
    assert res["price_violations"] == [] and res["web_results"]["status"] == "ok"


def _web_agent(tmp_path, store_rows=None, web_rows=None):
    from souqsmart.agent import SessionStore
    from souqsmart.live import DuckDuckGoProvider, LiveSearch, WebSearch
    calls = {"store": [], "web": []}

    def store(q, n):
        calls["store"].append(q)
        return store_rows or []

    def web(q, n):
        calls["web"].append(q)
        return web_rows or []

    ag = ShopperAgent(embedder=HashEmbedder(), sessions=SessionStore(tmp_path / "s.json"),
                      live=LiveSearch(provider=DuckDuckGoProvider(backend=store)), web=WebSearch(backend=web), llm=False)
    return ag, calls


def test_out_of_catalog_product_searches_online_stores(tmp_path):
    rows = [{"title": "Ray-Ban Wayfarer Sunglasses", "body": "Now 6,500 EGP at Jumia", "href": "https://www.jumia.com.eg/ray-ban-wayfarer-2140.html"},
            {"title": "Sunglasses | 120+ Products | Best Prices", "body": "from 300 EGP", "href": "https://www.noon.com/egypt-en/sunglasses"},
            {"title": "Oakley Holbrook", "body": "EGP 14,000", "href": "https://www.amazon.eg/oakley"}]
    ag, calls = _web_agent(tmp_path, store_rows=rows)
    ag.chat("s", "phone under 10000")  # earlier category must not leak into the new product
    r = ag.chat("s", "i want sunglasses under 10k")
    assert calls["store"] and "sunglasses" in calls["store"][-1]
    assert "Ray-Ban Wayfarer" in r["reply"] and "6,500 EGP" in r["reply"]
    assert "Oakley" not in r["reply"]  # over budget
    assert "120+ Products" not in r["reply"]  # listing page, not an offer
    assert r["cards"] == [] and r["price_violations"] == [] and r["state"]["category"] == "phone"


def test_out_of_catalog_product_falls_back_to_web(tmp_path):
    ag, calls = _web_agent(tmp_path, web_rows=[{"title": "PlayStation 5 price in Egypt", "body": "Latest PS5 prices.",
                                                "href": "https://www.btech.com/ps5"}])
    r = ag.chat("p", "ps5 price")
    assert calls["web"] and "ps5" in calls["web"][0].lower()
    assert "PlayStation 5 price in Egypt" in r["reply"] and "search_web_online" in r["tools_used"]


def test_out_of_catalog_nothing_found(tmp_path):
    ag, _ = _web_agent(tmp_path)
    r = ag.chat("n", "i need a cap")
    assert "couldn't find" in r["reply"].lower() and r["cards"] == []


def test_ddg_no_results_is_empty_not_error(monkeypatch):
    import sys, types
    from souqsmart import live

    class NoResults(Exception):
        pass

    class FakeDDGS:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def text(self, *a, **k): raise NoResults("No results found.")

    monkeypatch.setitem(sys.modules, "ddgs", types.SimpleNamespace(DDGS=FakeDDGS))
    assert live._ddg_text("anything", "eg-en", 5) == []


def test_model_not_in_catalog_searches_online(tmp_path):
    rows = [{"title": "Apple iPhone 18 Pro 256GB", "body": "EGP 89,999 at noon", "href": "https://www.noon.com/egypt-en/iphone-18"}]
    ag, calls = _web_agent(tmp_path, store_rows=rows)
    ag.chat("i", "laptop under 200k")  # remembered category/budget must not turn this into a MacBook
    r = ag.chat("i", "i want iphone 18")
    assert "iphone 18" in calls["store"][-1].lower()
    assert "MacBook" not in r["reply"] and "iPhone 18 Pro" in r["reply"] and r["price_violations"] == []


def test_model_in_catalog_still_uses_catalog(tmp_path):
    ag, calls = _web_agent(tmp_path)
    r = ag.chat("c", "iphone 15")
    assert r["cards"] and r["cards"][0]["name"] == "Apple iPhone 15"
    assert ag.chat("c2", "phone under 15000")["cards"]


@pytest.mark.parametrize("text", ["iphone", "ايفون 15", "macbook air"])
def test_apple_names_imply_category(text):
    cats = parse_query(text)["categories"]
    assert cats == (["laptop"] if "macbook" in text else ["phone"])


@pytest.mark.parametrize("text,online", [
    ("i want iphone fold", True), ("iphone air", True), ("galaxy z flip", True), ("dell xps 13", True),
    ("iphone 15", False), ("macbook air", False), ("poco x7 pro", False), ("samsung galaxy buds", False),
    ("lenovo ideapad gaming 3 laptop", False), ("iphone with good camera", False)])
def test_unknown_model_words(agent, text, online):
    assert agent._names_unknown_model(parse_query(text)) is online


def test_iphone_fold_searches_online(tmp_path):
    ag, calls = _web_agent(tmp_path, store_rows=[{"title": "Apple iPhone Fold 512GB", "body": "EGP 120,000",
                                                  "href": "https://www.noon.com/egypt-en/iphone-fold"}])
    r = ag.chat("f", "i want iphone fold")
    assert "iphone fold" in calls["store"][-1].lower() and "iPhone Fold" in r["reply"] and "iPhone 15" not in r["reply"]


def test_llm_answer_without_tools_is_rejected(tmp_path):
    import httpx
    from souqsmart.agent import SessionStore, ToolCallingLLM
    from souqsmart.live import LiveSearch, SerpApiProvider, WebSearch
    made_up = "Top pick: ASUS TUF Gaming F15 (LP-001), RTX 4060, 38,500 EGP."
    llm = ToolCallingLLM(api_key="k", client=httpx.Client(transport=httpx.MockTransport(
        lambda req: httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": made_up}}]}))))
    ag = ShopperAgent(embedder=HashEmbedder(), sessions=SessionStore(tmp_path / "s.json"),
                      live=LiveSearch(provider=SerpApiProvider(api_key="")), web=WebSearch(backend=lambda q, n: []), tool_llm=llm)
    r = ag.chat("g", "best gaming laptop under 40k")
    assert r["engine"] == "rules" and "LP-001" not in r["reply"] and r["cards"]


def test_llm_rate_limit_falls_back(tmp_path):
    import httpx
    from souqsmart.agent import SessionStore, ToolCallingLLM
    from souqsmart.live import LiveSearch, SerpApiProvider, WebSearch
    llm = ToolCallingLLM(api_key="k", client=httpx.Client(transport=httpx.MockTransport(
        lambda req: httpx.Response(429, text='{"error":{"message":"Rate limit reached. Please try again in 30s."}}'))))
    ag = ShopperAgent(embedder=HashEmbedder(), sessions=SessionStore(tmp_path / "s.json"),
                      live=LiveSearch(provider=SerpApiProvider(api_key="")), web=WebSearch(backend=lambda q, n: []), tool_llm=llm)
    r = ag.chat("r", "phone under 15000")
    assert r["engine"] == "rules" and r["cards"]


def test_glued_ddg_results_keep_prices_with_their_own_site():
    from souqsmart.live import DuckDuckGoProvider
    glued = {"title": "Apple iPhone Duo - 256GB - Night Sky| 2B - Title B...Apple iPhone Duo Price in Egypt (EGP)",
             "href": "https://2b.com.eg/en/offers/apple-iphone-duo-256gb-night-sky.html",
             "body": "Buy Apple iPhone Duo - 256GB - Night Sky Now from 2B.. with best price! Oct 23, 2026 · "
                     "Find Apple iPhone Duo price in Egypt (70,420 EGP) – specs."}
    guide = {"title": "Apple iPhone Duo Price in Egypt (EGP) – December 2026",
             "href": "https://www.mobile57.com/eg/phones/apple-iphone-duo-15675",
             "body": "Oct 23, 2026 · Find Apple iPhone Duo price in Egypt (70,420 EGP) – specs."}
    out = DuckDuckGoProvider(backend=lambda q, n: [glued, guide]).search("iphone duo")
    assert not any(o["store"] == "2B" for o in out)  # 2B's own snippet has no price
    assert len(out) == 1 and out[0]["store"] == "mobile57.com (price guide)" and out[0]["source_type"] == "price_guide"


def test_cards_only_for_products_the_answer_names():
    from souqsmart.agent import _cards_in_answer
    cards = [{"id": "PH-018", "name": "Apple iPhone 15"}, {"id": "PH-001", "name": "Samsung Galaxy A16"}]
    assert _cards_in_answer(cards, "The iPhone Duo isn't in my catalog, here are store prices") == []
    assert [c["id"] for c in _cards_in_answer(cards, "Closest option: **iPhone 15** at 37,750 EGP")] == ["PH-018"]


JUMIA_PAGE = ('<html><script type="application/ld+json">{"@context":"https://schema.org","@graph":[{"@type":"Product",'
              '"name":"Apple iPhone Duo 256GB","offers":{"@type":"Offer","availability":"http://schema.org/InStock",'
              '"price":"185555.00","priceCurrency":"EGP"}}]}</script></html>')
TWOB_PAGE = '<html><meta property="product:price:amount" content="199999"/><meta property="product:price:currency" content="EGP"/></html>'
SOLD_OUT_PAGE = ('<script type="application/ld+json">{"@type":"Product","offers":{"price":"99000","priceCurrency":"EGP",'
                 '"availability":"https://schema.org/OutOfStock"}}</script>')


def test_parse_page_price_formats():
    from souqsmart.live import parse_page_price
    assert parse_page_price(JUMIA_PAGE) == {"price_egp": 185555.0, "in_stock": True, "name": "Apple iPhone Duo 256GB"}
    assert parse_page_price(TWOB_PAGE)["price_egp"] == 199999.0
    assert parse_page_price(SOLD_OUT_PAGE)["in_stock"] is False
    assert parse_page_price('<meta property="product:price:amount" content="500"/><meta property="product:price:currency" content="USD"/>') is None
    assert parse_page_price("<html>no price here</html>") is None


def test_store_pages_only_known_stores_and_skips_amazon_noon():
    from souqsmart.live import StorePages
    sp = StorePages(fetch=lambda u: TWOB_PAGE, enabled=True)
    assert sp.can_read("https://2b.com.eg/en/offers/x.html") and sp.can_read("https://www.jumia.com.eg/x.html")
    assert not sp.can_read("https://www.amazon.eg/dp/X") and not sp.can_read("https://www.noon.com/egypt-en/x")
    assert not sp.can_read("https://www.mobile57.com/eg/phones/x") and not StorePages(enabled=False).can_read("https://2b.com.eg/x")


def test_store_page_price_replaces_wrong_snippet_price():
    from souqsmart.live import DuckDuckGoProvider, LiveSearch, StorePages
    raw = [{"title": "Apple iPhone Duo - 256GB - Night Sky| 2B", "href": "https://2b.com.eg/en/offers/iphone-duo.html",
            "body": "Buy now from 2B with best price!"},  # no price in the snippet at all
           {"title": "Apple iPhone Duo 256GB - Jumia Egypt", "href": "https://www.jumia.com.eg/iphone-duo-135332268.html",
            "body": "Now 70,420 EGP"},  # stale snippet price
           {"title": "Apple iPhone Duo Price in Egypt", "href": "https://www.mobile57.com/eg/phones/iphone-duo",
            "body": "price in Egypt (70,420 EGP)"}]
    pages = {"https://2b.com.eg/en/offers/iphone-duo.html": TWOB_PAGE, "https://www.jumia.com.eg/iphone-duo-135332268.html": JUMIA_PAGE}
    prov = DuckDuckGoProvider(backend=lambda q, n: raw, pages=StorePages(fetch=lambda u: pages[u], enabled=True))
    res = LiveSearch(provider=prov).search("iphone duo")["results"]
    assert [(o["store"], o["price_egp"], o["price_source"]) for o in res] == [
        ("Jumia", 185555.0, "store page"), ("2B", 199999.0, "store page"),
        ("mobile57.com (price guide)", 70420.0, "search snippet")]


class _FakeSerp:
    enabled, name = True, "serpapi-google-eg"

    def __init__(self, offers=None, error=None):
        self.offers, self.error = offers or [], error

    def search(self, query, lang="en"):
        if self.error:
            raise self.error
        return [dict(o) for o in self.offers]


def _offer(store, price, url, title="Apple iPhone Duo 256GB", source="google listing"):
    return {"store": store, "title": title, "price_egp": price, "price_text": f"{price:,} EGP", "url": url,
            "price_source": source, "is_accessory": False}


def test_combined_checks_google_prices_on_store_pages_and_fills_missing_stores():
    from souqsmart.live import CombinedProvider, DuckDuckGoProvider, LiveSearch, StorePages
    btech_url, twob_url = "https://btech.com/en/iphone-duo.html", "https://2b.com.eg/en/offers/iphone-duo.html"
    jumia_url = "https://www.jumia.com.eg/iphone-duo-135332268.html"
    serp = _FakeSerp([_offer("B.TECH", 192000.0, btech_url), _offer("Noon", 189999.0, "https://www.noon.com/egypt-en/x"),
                      _offer("Amazon.eg", 188500.0, "https://www.amazon.eg/dp/B0X", source="amazon.eg search"),
                      _offer("2B", 150000.0, twob_url)])  # 2B is sold out on its own page -> dropped
    btech_page = TWOB_PAGE.replace("199999", "192400")
    pages = StorePages(fetch=lambda u: {btech_url: btech_page, twob_url: SOLD_OUT_PAGE, jumia_url: JUMIA_PAGE}[u],
                       enabled=True)
    pages._allowed_by_robots = lambda u: True
    raw = [{"title": "Apple iPhone Duo 256GB - Jumia Egypt", "href": jumia_url, "body": "Now 70,420 EGP"},
           {"title": "Apple iPhone Duo - B.TECH", "href": btech_url, "body": ""}]  # B.TECH already from SerpApi
    ddg = DuckDuckGoProvider(backend=lambda q, n: raw, pages=pages)
    res = LiveSearch(provider=CombinedProvider(serp=serp, ddg=ddg, pages=pages)).search("iphone duo 256gb")["results"]
    got = {o["store"]: (o["price_egp"], o["price_source"]) for o in res}
    assert got == {"B.TECH": (192400.0, "store page"), "Jumia": (185555.0, "store page"),
                   "Noon": (189999.0, "google listing"), "Amazon.eg": (188500.0, "amazon.eg search")}
    assert [o["store"] for o in res][:2] == ["Jumia", "B.TECH"]  # store-page prices first


def test_combined_survives_serpapi_failure_and_reports_it_when_empty():
    from souqsmart.live import CombinedProvider, LiveSearch, StorePages
    pages = StorePages(fetch=lambda u: JUMIA_PAGE, enabled=True)
    pages._allowed_by_robots = lambda u: True

    class _Ddg:
        enabled = True

        def __init__(self, rows):
            self.rows = rows

        def search(self, q, lang="en"):
            return self.rows

    row = _offer("Jumia", 185555.0, "https://www.jumia.com.eg/x.html", source="store page")
    out = CombinedProvider(serp=_FakeSerp(error=RuntimeError("quota")), ddg=_Ddg([row]), pages=pages).search("iphone duo")
    assert [o["store"] for o in out] == ["Jumia"]
    res = LiveSearch(provider=CombinedProvider(serp=_FakeSerp(error=RuntimeError("quota")), ddg=_Ddg([]), pages=pages)
                     ).search("iphone duo")
    assert res["status"] != "ok" and res["results"] == []


def test_get_provider_uses_combined_with_serpapi_key(monkeypatch):
    from souqsmart.live import CombinedProvider, DuckDuckGoProvider, get_provider
    monkeypatch.setenv("SOUQ_LIVE_PROVIDER", "auto")
    monkeypatch.setenv("SERPAPI_KEY", "real-looking-key")
    assert isinstance(get_provider(), CombinedProvider)
    monkeypatch.setenv("SERPAPI_KEY", "your_key_here")
    assert isinstance(get_provider(), DuckDuckGoProvider)


@pytest.mark.parametrize("query,title,ok", [
    ("iphone duo 256gb", "iPhone 18 Pro Max 256GB Burgundy", False),
    ("iphone duo 256gb", "Apple iPhone Duo , 256 GB , 12 GB , 5G", True),
    ("ps5 slim", "Sony PlayStation 5 Slim Console Disc Edition", True),
    ("Samsung Galaxy A26 5G", "Samsung Galaxy A26 5G 8GB 256GB Black", True)])
def test_listing_relevance(query, title, ok):
    from souqsmart.live import is_relevant
    assert is_relevant(query, title) is ok


@pytest.mark.parametrize("title", ["Metal Wall Mount Compatible with PS5 Slim", "Honghao PS5 Slim Cooling Fan",
                                   "PlayStation Disc Drive For PS5 Digital Edition", "DualSense Wireless Controller for PS5"])
def test_more_accessories_filtered(title):
    from souqsmart.live import _ACCESSORY
    assert _ACCESSORY.search(title)


def test_serper_text_maps_google_results_and_sends_egypt():
    import httpx
    from souqsmart.live import _serper_text
    sent = {}

    def handler(request: httpx.Request):
        import json
        sent.update(json.loads(request.content), key=request.headers["X-API-KEY"])
        return httpx.Response(200, json={"organic": [
            {"title": "Apple iPhone Duo 256GB - Jumia Egypt", "link": "https://www.jumia.com.eg/x.html", "snippet": "185,555 EGP"}]})

    os.environ["SERPER_API_KEY"] = "test-serper"
    try:
        out = _serper_text("iphone duo", "eg-en", 20, client=httpx.Client(transport=httpx.MockTransport(handler)))
    finally:
        os.environ["SERPER_API_KEY"] = "your_key_disabled_in_tests"
    assert sent["gl"] == "eg" and sent["num"] == 10 and sent["key"] == "test-serper"
    assert out == [{"title": "Apple iPhone Duo 256GB - Jumia Egypt", "href": "https://www.jumia.com.eg/x.html", "body": "185,555 EGP"}]


def test_web_text_falls_back_to_duckduckgo_when_serper_fails(monkeypatch):
    from souqsmart import live
    monkeypatch.setenv("SERPER_API_KEY", "test-serper")
    monkeypatch.setattr(live, "_serper_text", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("out of credits")))
    monkeypatch.setattr(live, "_ddg_text", lambda q, region, max_results: [{"title": "ddg", "href": "u", "body": ""}])
    assert live.web_text("ps5") == [{"title": "ddg", "href": "u", "body": ""}]
    assert live.web_engine() == "serper" and live.DuckDuckGoProvider().name == "serper-google-eg"
    monkeypatch.setenv("SERPER_API_KEY", "your_key_here")
    assert live.web_engine() == "duckduckgo"


def test_google_redirects_dropped_and_tracking_params_cleaned():
    from souqsmart.live import DuckDuckGoProvider, StorePages, _clean_url
    assert _clean_url("https://2b.com.eg/en/x.html?srsltid=AY6E9&color=1") == "https://2b.com.eg/en/x.html?color=1"
    raw = [{"title": "Apple iPhone Duo 256GB", "href": "https://www.google.com/goto?url=CAESh", "body": "136,000 EGP"},
           {"title": "iPhone Mobiles Deals, Latest iPhones", "href": "https://2b.com.eg/en/deals.html", "body": "282,399 EGP"},
           {"title": "Apple iPhone Duo - 256GB - Night Sky", "href": "https://2b.com.eg/en/duo.html?srsltid=AY6", "body": ""}]
    seen = []
    pages = StorePages(fetch=lambda u: seen.append(u) or TWOB_PAGE, enabled=True)
    pages._allowed_by_robots = lambda u: True
    out = DuckDuckGoProvider(backend=lambda q, n: raw, pages=pages).search("iphone duo 256gb")
    assert [(o["store"], o["price_egp"], o["url"]) for o in out] == [("2B", 199999.0, "https://2b.com.eg/en/duo.html")]
    assert seen == ["https://2b.com.eg/en/duo.html"]


def test_redirect_results_keep_store_from_displayed_address():
    from souqsmart.live import DuckDuckGoProvider, StorePages
    raw = [{"title": "Apple iPhone Duo 256GB (eSIM only)", "href": "https://www.google.com/goto?url=CAES1",
            "site": "https://www.jumia.com.eg", "body": "EGP 189,000"},
           {"title": "Apple iPhone Duo - 256GB - Night Sky", "href": "https://www.google.com/goto?url=CAES2",
            "site": "https://2b.com.eg", "body": "EGP 150,000"},  # 2B's own page below says 199,999
           {"title": "Apple iPhone Duo - 256GB - Night Sky", "href": "https://2b.com.eg/en/duo.html", "body": ""}]
    pages = StorePages(fetch=lambda u: TWOB_PAGE, enabled=True)
    pages._allowed_by_robots = lambda u: True
    out = DuckDuckGoProvider(backend=lambda q, n: raw, pages=pages).search("iphone duo 256gb")
    assert sorted((o["store"], o["price_egp"], o["price_source"]) for o in out) == [
        ("2B", 199999.0, "store page"), ("Jumia", 189000.0, "search snippet")]


@pytest.mark.parametrize("resolve_ok", [True, False])
def test_serper_resolves_google_redirect_links(resolve_ok, monkeypatch):
    import httpx
    from souqsmart.live import _serper_text
    goto = {"title": "Apple iPhone Duo 256GB", "link": "https://www.google.com/goto?url=CAES1",
            "displayedLink": "https://www.jumia.com.eg › ... › iOS Phones", "snippet": ""}
    real = {**goto, "link": "https://www.jumia.com.eg/iphone-duo-135332268.html"}
    paths = []

    def handler(request: httpx.Request):
        paths.append(request.url.path)
        if request.url.path == "/search":
            return httpx.Response(200, json={"organic": [goto]})
        if not resolve_ok:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(200, json={"organic": [real], "retryAfter": 40})

    monkeypatch.setenv("SERPER_API_KEY", "test-serper")
    out = _serper_text("iphone duo", "eg-en", 10, client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert paths == ["/search", "/resolve"]
    if resolve_ok:
        assert out[0]["href"] == "https://www.jumia.com.eg/iphone-duo-135332268.html" and "site" not in out[0]
    else:  # /resolve too slow: keep the redirect, named after the shown address
        assert out[0]["href"].startswith("https://www.google.com/goto") and out[0]["site"] == "https://www.jumia.com.eg"


def test_serper_uses_plain_queries(monkeypatch):
    from souqsmart import live
    monkeypatch.setenv("SERPER_API_KEY", "test-serper")
    seen = []
    monkeypatch.setattr(live, "web_text", lambda q, region="eg-en", max_results=8: seen.append(q) or [])
    live.DuckDuckGoProvider(pages=live.StorePages(enabled=True)).search("ps5 slim")
    assert seen == ["ps5 slim price in egypt", "ps5 slim jumia 2b btech"]
    assert not any(op in q for q in seen for op in ("site:", " OR ", "("))


@pytest.mark.parametrize("title,url,listing", [
    ("Smart TV - Best Price TVs in Egypt | Kaza Stores", "https://kaza.com.eg/en/home-appliances/tvs.html", True),
    ("LG Washing Machine Online - Price in Egypt", "https://www.jumia.com.eg/mlp-lg-washing-machine/", True),
    ("Air Fryers", "https://ehabcenter.com/product-category/air-fryers/", True),
    ("Samsung 55: Shop Online At Best Prices In Egypt", "https://www.amazon.eg/-/en/s?k=samsung+55", True),
    ("شاشة سامسونج 55 بوصة سمارت 4k عبر الانترنت من جوميا", "https://www.jumia.com.eg/ar/samsung-55/", True),
    ("Samsung 55 Inch Smart TV , 4K LED Built-In Receiver", "https://btech.com/en/p/samsung-55-inch-smart-tv", False),
    ("LG Washing Machine 15/8 kg Front Loading", "https://2b.com.eg/en/lg-washing-machine-15-8-kg.html", False),
    ("Apple iPhone Duo 256GB", "https://www.jumia.com.eg/apple-iphone-duo-256gb-135332268.html", False),
    ("Anker Soundcore Q20i ANC Headphones", "https://www.amazon.eg/dp/B0X", False)])
def test_category_pages_detected(title, url, listing):
    from souqsmart.live import _is_listing
    assert _is_listing(title, url) is listing


def test_vague_tv_request_asks_then_follow_ups_refine_the_search(tmp_path):
    rows = [{"title": "Samsung 55 Inch Smart TV 4K UHD", "body": "EGP 21,500", "href": "https://btech.com/en/p/samsung-55-tv"},
            {"title": "LG 55 Inch Smart TV 4K", "body": "EGP 19,900", "href": "https://2b.com.eg/en/lg-55-tv.html"},
            {"title": "Samsung 55 Inch QLED Smart TV", "body": "EGP 29,000", "href": "https://btech.com/en/p/samsung-55-qled"}]
    ag, calls = _web_agent(tmp_path, store_rows=rows)
    r = ag.chat("tv", "i want a tv")
    assert calls["store"] == [] and "inch" in r["reply"] and "budget" in r["reply"]  # asks before searching
    r = ag.chat("tv", "55 inch under 25000")
    assert "tv 55 inch" in calls["store"][-1] and "21,500 EGP" in r["reply"] and "29,000 EGP" not in r["reply"]
    r = ag.chat("tv", "samsung")
    assert "samsung" in calls["store"][-1] and "tv 55 inch" in calls["store"][-1]
    assert "LG" not in r["reply"] and "21,500 EGP" in r["reply"]  # budget kept, only Samsung
    r = ag.chat("tv", "phone under 10000")  # back to the catalog
    assert r["cards"] and r["state"]["category"] == "phone"


def test_vague_request_in_arabic_asks_screen_size(tmp_path):
    ag, calls = _web_agent(tmp_path)
    r = ag.chat("ar", "عايز شاشة")
    assert calls["store"] == [] and "بوصة" in r["reply"]


def test_units_are_not_budgets():
    from souqsmart.nlu import parse_query
    assert parse_query("lg washing machine 8 kg")["budget"] is None
    assert parse_query("airfryer 5 liter")["budget"] is None
    assert parse_query("ac 1.5 hp under 30k")["budget"] == 30000
    assert parse_query("phone 8k")["budget"] == 8000


def test_broad_search_with_only_category_pages_retries_with_product_words(monkeypatch):
    from souqsmart import live
    monkeypatch.setenv("SERPER_API_KEY", "test-serper")
    seen = []
    cats = [{"title": "55 Inch Smart Tvs - Best Prices in Egypt", "href": "https://www.jumia.com.eg/mlp-55-inch-smart-tvs/", "body": ""}]
    prods = [{"title": "LG 55 Inch Smart TV , 4K UHD LED Built-In Receiver", "href": "https://btech.com/en/p/lg-55",
              "body": "EGP 19,999"},
             {"title": "TV 55 inch offer!", "href": "https://www.facebook.com/shop/posts/1", "body": "EGP 9,999"}]
    monkeypatch.setattr(live, "web_text", lambda q, region="eg-en", max_results=8: seen.append(q) or (prods if "receiver" in q else cats))
    out = live.DuckDuckGoProvider(pages=live.StorePages(enabled=True, fetch=lambda u: "")).search("tv 55 inch")
    assert seen[-1] == "tv 55 inch smart led 4k built-in receiver"
    assert [(o["store"], o["price_egp"]) for o in out] == [("B.TECH", 19999.0)]  # facebook post dropped


def test_cheaper_follow_up_lowers_budget_without_searching_the_word(tmp_path):
    rows = [{"title": "Samsung 55 Inch Smart TV 4K UHD", "body": "EGP 23,500", "href": "https://btech.com/en/p/samsung-55-tv"},
            {"title": "Samsung 55 Inch Crystal UHD Smart TV", "body": "EGP 20,000", "href": "https://2b.com.eg/en/samsung-55.html"}]
    ag, calls = _web_agent(tmp_path, store_rows=rows)
    ag.chat("c", "samsung tv 55 inch under 30000")
    r = ag.chat("c", "cheaper")
    assert "cheaper" not in calls["store"][-1] and "samsung tv 55 inch" in calls["store"][-1]
    # nothing under 90% of the cheapest shown (18,000): says so, then lists the closest
    assert "within 18,000 EGP" in r["reply"] and r["reply"].index("20,000 EGP") < r["reply"].index("23,500 EGP")


def test_nothing_within_budget_shows_closest_offers(tmp_path):
    rows = [{"title": "Nutricook 2 Air Fryer , 5.5 Liter", "body": "EGP 6,279", "href": "https://btech.com/en/p/nutricook-2"},
            {"title": "Beko Air Fryer 2 in 1, 8.5 L", "body": "EGP 11,990", "href": "https://www.jumia.com.eg/beko-air-fryer-123.html"}]
    ag, calls = _web_agent(tmp_path, store_rows=rows)
    r = ag.chat("af", "air fryer under 5000")
    assert "within 5,000 EGP" in r["reply"] and "6,279 EGP" in r["reply"] and r["price_violations"] == []
    assert len(calls["store"]) == 2 or len(set(calls["store"])) <= 2  # the second look reuses the cached search


def test_price_guard_allows_differences_and_currency_first_prices():
    from souqsmart.agent import _harvest_numbers, verify_prices
    allowed = set()
    _harvest_numbers({"snippet": "Haier 50 inch EGP 16,299.00 EGP 23,599.00"}, allowed)
    assert {16299.0, 23599.0} <= allowed
    text, bad = verify_prices("2B 22,999 EGP vs B.TECH 23,689 EGP: 2B is cheaper by 690 EGP, not 700 EGP", {22999.0, 23689.0})
    assert "690 EGP" in text and bad == ["700 EGP"]


class _NoAI:
    """A tool-calling LLM that must not be called."""
    model = "none"

    def complete(self, *a, **k):
        raise AssertionError("the AI should not be used for this message")


def test_ai_engine_asks_broad_question_without_calling_the_ai(tmp_path):
    from souqsmart.agent import SessionStore
    from souqsmart.live import DuckDuckGoProvider, LiveSearch, WebSearch
    ag = ShopperAgent(embedder=HashEmbedder(), sessions=SessionStore(tmp_path / "s.json"), tool_llm=_NoAI(),
                      live=LiveSearch(provider=DuckDuckGoProvider(backend=lambda q, n: [])), web=WebSearch(backend=lambda q, n: []))
    r = ag.chat("ai", "i want a tv")
    assert r["engine"] == "rules" and "inch" in r["reply"]
    st = ag.sessions.load("ai")
    assert st["online_query"] == "tv"
    assert not ag._rules_first(st, __import__("souqsmart.nlu", fromlist=["parse_query"]).parse_query("samsung"), "samsung")


def test_tag_pages_and_price_guides():
    from souqsmart.live import _is_listing, _is_price_guide
    assert _is_listing("Samsung 55 Inch 4K UHD AI Smart TV", "https://tv-it.com/product-tags/ai-smart-led-tv")
    assert _is_listing("Samsung Store", "https://2b.com.eg/en/offers/brand-samsung.html")
    assert _is_price_guide("https://arkhasfeen.com/guides/samsung-tv-55")
