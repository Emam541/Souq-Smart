import os
import pytest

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
    canned = "Best value: Samsung Galaxy A26 5G."
    llm = ToolCallingLLM(api_key="k", client=httpx.Client(transport=httpx.MockTransport(
        lambda req: httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": canned}}]}))))
    ag = ShopperAgent(embedder=HashEmbedder(), sessions=SessionStore(tmp_path / "s.json"),
                      live=LiveSearch(provider=SerpApiProvider(api_key="")), web=WebSearch(backend=lambda q, n: []), tool_llm=llm)
    assert ag.chat("e", "phone under 15000")["reply"] == canned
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

    def handler(request: httpx.Request):
        assert request.url.params["engine"] == "google_shopping"
        assert request.url.params["gl"] == "eg"
        return httpx.Response(200, json={
            "shopping_results": [
                {"title": "Anker Soundcore Q20i ANC Headphones", "source": "Amazon.eg", "price": "EGP 2,199", "extracted_price": 2199.0},
                {"title": "Carrying Case for Q20i", "source": "Jumia", "price": "EGP 180", "extracted_price": 180.0},
            ]
        })

    client = httpx.Client(transport=httpx.MockTransport(handler))
    prov = SerpApiProvider(api_key="test-key", client=client)
    ls = LiveSearch(provider=prov)
    out = ls.search("Anker Soundcore Q20i")
    assert out["status"] == "ok" and len(out["results"]) == 1
    assert out["results"][0]["store"] == "Amazon.eg" and out["results"][0]["price_egp"] == 2199.0


def test_groq_qwen_env_configuration(monkeypatch):
    from pathlib import Path
    from souqsmart.agent import _load_dotenv, openai_llm_from_env
    root = Path(__file__).resolve().parent.parent
    env_example = (root / "envExample").read_text(encoding="utf-8")
    assert "https://api.groq.com/openai/v1" in env_example
    assert "qwen3.8-27b" in env_example
    assert (root / ".env").exists()
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("SOUQ_LLM_MODEL", raising=False)
    _load_dotenv("envExample")
    assert os.environ.get("OPENAI_BASE_URL") == "https://api.groq.com/openai/v1"
    assert os.environ.get("SOUQ_LLM_MODEL") == "qwen3.8-27b"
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
                              model="qwen3.8-27b", client=httpx.Client(transport=httpx.MockTransport(handler)))
    web = WebSearch(backend=lambda q, n: [{"title": "Galaxy A26 Noon", "body": "Price 11,299 EGP", "href": "https://www.noon.com/a26"}])
    ag = ShopperAgent(embedder=HashEmbedder(), sessions=SessionStore(tmp_path / "s.json"),
                      live=LiveSearch(provider=FixtureProvider()), web=web, tool_llm=mock_llm)
    res = ag.chat("llm-test", "find me a Samsung phone under 15000 and check online")
    assert "search_catalog" in res["tools_used"] and "search_web_online" in res["tools_used"]
    assert "11,250 EGP" in res["reply"] and "11,299 EGP" in res["reply"]
    assert res["price_violations"] == [] and res["web_results"]["status"] == "ok"
