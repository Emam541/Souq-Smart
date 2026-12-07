"""Shopper agent: understand -> extract slots (session memory) -> search -> score -> compare -> recommend.

A plain tool-calling pipeline (each step is a small function over a shared state dict - the same shape a
LangGraph StateGraph would have). All prices in replies are rendered from tool output and then re-verified by
`verify_prices`, which rewrites any price the text cannot trace back to a tool result as "unavailable".
"""
import json
import os
import re
import threading
import time
from pathlib import Path

from .cache import Metrics, make_cache, make_key
from .catalog import DATA_DIR, Catalog, ProductNotFound, UNAVAILABLE, fmt_price
from .embeddings import get_embedder
from .nlu import normalize_text, parse_query
from .tools import ToolBox
from .vectorstore import VectorIndex

BASKET_WEIGHTS = {"laptop": 0.50, "phone": 0.35, "headphones": 0.15}
CAT_LABEL = {"phone": "phone", "laptop": "laptop", "headphones": "headphones"}
CAT_LABEL_AR = {"phone": "موبايل", "laptop": "لابتوب", "headphones": "سماعات"}
_AR = re.compile(r"[\u0600-\u06ff]")
_PRICE_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)(\s*)(EGP|جنيه|L\.?E\.?)", re.I)
_PRICE_FIRST_RE = re.compile(r"(?<![A-Za-z])(?:EGP|E£|L\.?E\.?|جنيه)\s*(\d[\d,]*(?:\.\d+)?)", re.I)  # "EGP 8,839.00" in web text


# ---------------------------------------------------------------- guardrail
def verify_prices(text: str, allowed: set) -> tuple[str, list]:
    """Rewrite any '<number> EGP' claim whose number is not in `allowed` (tool outputs / user budget) as 'unavailable'."""
    bad = []
    quoted = []
    for m in _PRICE_RE.finditer(text):
        try:
            v = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        if any(abs(v - a) < 0.5 for a in allowed):
            quoted.append(v)
    # "the 2B listing is cheaper by 690 EGP": a difference between two prices from the tools is fine too
    allowed = set(allowed) | {abs(x - y) for i, x in enumerate(quoted) for y in quoted[i + 1:]}

    def fix(m):
        try:
            val = float(m.group(1).replace(",", ""))
        except ValueError:
            return UNAVAILABLE
        if any(abs(val - a) < 0.5 for a in allowed):
            return m.group(0)
        bad.append(m.group(0))
        return UNAVAILABLE

    return _PRICE_RE.sub(fix, text), bad


# ---------------------------------------------------------------- sessions
def new_state():
    return {"budget": None, "brand": None, "category": None, "must_haves": [], "shopping_list": [],
            "last_picks": [], "history": []}


class SessionStore:
    """JSON-file session persistence so a returning shopper finds their history and preferences."""
    def __init__(self, path=None):
        self.path = Path(path or DATA_DIR / "sessions.json")
        self._lock, self._mem = threading.Lock(), {}
        if self.path.exists():
            try:
                self._mem = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                self._mem = {}

    def load(self, sid):
        with self._lock:
            return json.loads(json.dumps(self._mem.get(sid) or new_state()))

    def save(self, sid, state):
        with self._lock:
            self._mem[sid] = state
            try:
                self.path.parent.mkdir(exist_ok=True)
                self.path.write_text(json.dumps(self._mem, ensure_ascii=False), encoding="utf-8")
            except OSError:
                pass

    def sessions(self):
        return sorted(self._mem)


def _load_dotenv(filename: str | None = None):
    """Load key=value pairs from env files. Real environment variables win, then a local `.env` (gitignored, holds
    secrets such as GROQ_API_KEY), then the main env file (`envExample` by default, or `SOUQ_ENV_FILE`)."""
    if filename is None and (DATA_DIR.parent / ".env").exists():
        _read_env_file(DATA_DIR.parent / ".env")
    target = filename or os.environ.get("SOUQ_ENV_FILE", "envExample")
    _read_env_file(Path(target) if Path(target).is_absolute() else (DATA_DIR.parent / target))


def _read_env_file(env_path: Path):
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ and not v.startswith("your_"):
            os.environ[k] = v


_load_dotenv()


def _similar(a: str, b: str, threshold: float = 0.9) -> bool:
    """True when two replies are (near-)identical - used to catch an LLM repeating its previous answer."""
    from difflib import SequenceMatcher
    a, b = (a or "").strip(), (b or "").strip()
    return bool(a and b) and (a == b or SequenceMatcher(None, a, b).ratio() >= threshold)


def _harvest_numbers(obj, allowed: set):
    """Collect any numeric price values from tool outputs so verify_prices trusts them."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("price_egp", "budget_egp", "extracted_price") and isinstance(v, (int, float)):
                allowed.add(float(v))
                allowed.add(float(round(v)))
            else:
                _harvest_numbers(v, allowed)
    elif isinstance(obj, list):
        for x in obj:
            _harvest_numbers(x, allowed)
    elif isinstance(obj, str):
        for m in list(_PRICE_RE.finditer(obj)) + list(_PRICE_FIRST_RE.finditer(obj)):
            try:
                v = float(m.group(1).replace(",", ""))
            except ValueError:
                continue
            allowed.add(v)
            allowed.add(float(round(v)))


_DROP_KEYS = {"thumbnail", "matched_chunks", "similarity", "tags", "reviews", "fetched_at", "fetch_ms", "cached",
              "is_accessory", "markdown", "all_store_prices", "provider", "query", "pros_hint", "cons_hint"}


def _compact(obj, depth=0):
    """Shrink a tool output before sending it to the LLM (free tiers allow only a few thousand tokens a minute)."""
    if isinstance(obj, dict):
        return {k: _compact(v, depth + 1) for k, v in obj.items() if k not in _DROP_KEYS and v not in (None, "", [], {})}
    if isinstance(obj, list):
        return [_compact(x, depth + 1) for x in obj[:5]]
    if isinstance(obj, str) and len(obj) > 220:
        return obj[:220] + "…"
    return obj


def _cards_in_answer(cards: list, text: str) -> list:
    """Only the catalog products the answer actually names: a catalog search the LLM ran and then moved past
    (e.g. it looked for 'iPhone Duo', found only the iPhone 15, and answered from online stores) shows no cards."""
    norm = normalize_text(text)

    def named(c):
        name = normalize_text(c["name"])
        short = name.split(" ", 1)[-1]  # "apple iphone 15" is often written "iphone 15"
        return name in norm or short in norm or (c.get("id") and c["id"].lower() in norm)

    return [c for c in cards if named(c)]


class ToolCallingLLM:
    """OpenAI/Groq-compatible LLM client with native function/tool calling (RAG + Online Search tools)."""
    def __init__(self, api_key: str, base_url: str = "https://api.groq.com/openai/v1",
                 model: str = "qwen/qwen3.8-27b", timeout: float = 45.0, client=None):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._client = client  # injectable httpx.Client for unit tests

    @classmethod
    def from_env(cls):
        _load_dotenv()
        key = os.environ.get("GROQ_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not key or key.startswith("your_"):
            return None
        base_url = (os.environ.get("OPENAI_BASE_URL") or os.environ.get("GROQ_BASE_URL")
                    or "https://api.groq.com/openai/v1")
        model = os.environ.get("SOUQ_LLM_MODEL", "qwen/qwen3.8-27b")
        return cls(api_key=key, base_url=base_url, model=model)

    def complete(self, messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.2) -> dict:
        import httpx
        body = {"model": self.model, "temperature": temperature, "messages": messages}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        client = self._client or httpx.Client(timeout=self.timeout)
        try:
            for attempt in range(2):
                r = client.post(f"{self.base_url}/chat/completions",
                                headers={"Authorization": f"Bearer {self.api_key}"}, json=body)
                if r.status_code == 429 and attempt == 0:
                    # free-tier tokens-per-minute limit: wait once if the server says it's short, else give up
                    m = re.search(r"try again in ([\d.]+)s", r.text)
                    wait = float(m.group(1)) if m else float(r.headers.get("retry-after", 99))
                    if wait <= 8:
                        time.sleep(wait + 0.3)
                        continue
                r.raise_for_status()
                return r.json()["choices"][0]["message"]
        finally:
            if self._client is None:
                client.close()

    def __call__(self, facts: str, user_msg: str, arabic: bool) -> str:
        sys = ("You are SouqSmart, an Egyptian shopping assistant. Rewrite the FACTS as a short helpful answer. "
               "Use ONLY prices and numbers present in FACTS. If a price is missing say 'unavailable'. "
               + ("Answer in Egyptian Arabic." if arabic else "Answer in English."))
        msg = self.complete([{"role": "system", "content": sys},
                             {"role": "user", "content": f"User: {user_msg}\n\nFACTS:\n{facts}"}])
        return re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.S).strip()


def openai_llm_from_env():
    """Return a ToolCallingLLM configured from envExample/.env (default: qwen/qwen3.8-27b on Groq), or None."""
    return ToolCallingLLM.from_env()


# ---------------------------------------------------------------- agent
class ShopperAgent:
    def __init__(self, catalog=None, embedder=None, cache=None, sessions=None, llm=None, live=None, web=None, tool_llm=None):
        self.catalog = catalog or Catalog()
        self.embedder = embedder or get_embedder()
        self.index = VectorIndex(self.catalog, self.embedder)
        self.tools = ToolBox(self.catalog, self.index, live=live, web=web)
        self.cache = cache or make_cache()
        self.sessions = sessions or SessionStore()
        self.metrics = Metrics()
        if tool_llm is not None:
            self.tool_llm = tool_llm
            self.llm = llm
        elif isinstance(llm, ToolCallingLLM):
            self.tool_llm = llm
            self.llm = None
        elif llm is None:
            self.tool_llm = ToolCallingLLM.from_env()
            self.llm = None
        else:
            self.tool_llm = None
            self.llm = llm

    # -------- cached retrieval -> score -> compare pipeline
    def recommend(self, category, budget, brand, must_haves, query_text, is_range: bool = False):
        filters = {"category": category, "brand": brand, "max_price": budget, "must_haves": list(must_haves or [])}
        if budget is not None and is_range:
            filters["min_price"] = round(budget * 0.65, -2)
            filters["max_price"] = round(budget * 1.15, -2)
        key = make_key(query_text, {**filters, "is_range": is_range})
        cached = self.cache.get(key)
        if cached is not None:
            return cached, True, key
        t = self.tools
        relaxed, used = [], dict(filters)
        hits = t.search_catalog(query_text, used, k=12)
        if not hits and used["brand"]:
            relaxed.append(f"no {used['brand']} product fit, showing all brands"); used["brand"] = None
            hits = t.search_catalog(query_text, used, k=12)
        if not hits and used["must_haves"]:
            relaxed.append("no product has all must-haves (" + ", ".join(used["must_haves"]) + "), relaxed them"); used["must_haves"] = []
            hits = t.search_catalog(query_text, used, k=12)
        scored = []
        eff_max = filters["max_price"]
        for h in hits:
            vs = t.value_score(h["id"], eff_max)
            if vs["score"] is not None:
                scored.append({**h, "value_score": vs["score"], "spec_score": vs["spec_score"], "budget_used_pct": vs["budget_used_pct"]})
        scored.sort(key=lambda r: -r["value_score"])
        unpriced = [h for h in hits if h["price_egp"] is None]
        top_ids = [r["id"] for r in scored[:4]]
        comparison = t.compare_products(top_ids, eff_max) if top_ids else None
        cheapest = None
        if not scored and budget is not None:  # nothing within budget/range -> tell the truth about the closest/cheapest alternative
            pool = [self.catalog.summary(p) for p in self.catalog.filter(category=category, brand=None) if p["tags"] is not None
                    and all(m in p["tags"] for m in filters["must_haves"])]
            pool = [p for p in pool if p["price_egp"] is not None]
            if pool:
                cheapest = min(pool, key=lambda p: abs(p["price_egp"] - budget)) if is_range else min(pool, key=lambda p: p["price_egp"])
        payload = {"ranked": scored, "unpriced": unpriced, "comparison": comparison, "relaxed": relaxed,
                   "cheapest_alternative": cheapest, "is_range": is_range,
                   "filters": {k: v for k, v in used.items()}}
        self.cache.set(key, payload)
        return payload, False, key

    # -------- reply composition (facts come from payload only)
    def _cards(self, payload):
        return [{"id": r["id"], "name": r["name"], "price_text": r["price_text"], "price_egp": r["price_egp"],
                 "store": r["store"], "value_score": r["value_score"], "rating": r["rating"],
                 "budget_used_pct": r["budget_used_pct"]} for r in payload["ranked"][:4]]

    def _highlights(self, pid):
        p = self.catalog.get(pid)
        s = p["specs"]
        if p["category"] == "phone":
            return f"{s['chipset']}, {s['ram_gb']}GB/{s['storage_gb']}GB, {s['battery_mah']}mAh, {s['refresh_hz']}Hz, {s['network']}"
        if p["category"] == "laptop":
            return f"{s['cpu']}, {s['ram_gb']}GB RAM, {s['storage_gb']}GB SSD, {s['gpu']}"
        return f"{s['type']}, {'ANC' if s['anc'] else 'no ANC'}, {s['battery_hours']}h battery, Bluetooth {s['bluetooth']}"

    def _compose(self, category, payload, budget, ar):
        lab = CAT_LABEL_AR[category] if (ar and category in CAT_LABEL_AR) else (category or "product")
        lines = []
        if not payload["ranked"]:
            if payload["unpriced"]:
                names = ", ".join(u["name"] for u in payload["unpriced"][:3])
                lines.append(f"Price unavailable for: {names}. I can't rank them." if not ar else f"السعر غير متاح لـ: {names}.")
            alt = payload["cheapest_alternative"]
            if budget is not None and payload.get("is_range"):
                msg = (f"We don't have any {lab} in the {fmt_price(budget)} range in our catalog."
                       if not ar else f"معندناش {lab} في رينج {fmt_price(budget)} في الكتالوج حالياً.")
                if alt:
                    msg += (f" The closest available option is **{alt['name']}** at {alt['price_text']} ({alt['store']})."
                            if not ar else f" أقرب اختيار متاح عندنا هو **{alt['name']}** بسعر {alt['price_text']} ({alt['store']}).")
                lines.append(msg)
            elif budget is not None and alt:
                lines.append(f"No {lab} found within {fmt_price(budget)}. The cheapest match is {alt['name']} at {alt['price_text']} ({alt['store']})."
                             if not ar else f"مفيش {lab} في حدود {fmt_price(budget)}. أرخص اختيار: {alt['name']} بسعر {alt['price_text']} ({alt['store']}).")
            elif not lines:
                lines.append("We don't have a matching product in our catalog." if not ar else "معندناش منتج مطابق في الكتالوج حالياً.")
            return "\n".join(lines)
        best = payload["ranked"][0]
        for note in payload["relaxed"]:
            lines.append(f"Note: {note}.")
        hl = self._highlights(best["id"])
        rev = self.tools.get_reviews(best["id"], 3)
        quote = next((r["text"] for r in rev["excerpts"] if (r["lang"] == "ar") == ar), rev["excerpts"][0]["text"])
        if ar:
            lines.append(f"أفضل قيمة: **{best['name']}** بسعر {best['price_text']} من {best['store']} (تقييم القيمة {best['value_score']}/100).")
            lines.append(f"المواصفات: {hl}.")
            lines.append(f"رأي مشتري: \"{quote}\" (متوسط التقييم {rev['avg_rating']}/5).")
        else:
            lines.append(f"Best value: **{best['name']}** at {best['price_text']} from {best['store']} (value score {best['value_score']}/100).")
            lines.append(f"Key specs: {hl}.")
            lines.append(f"Shopper review: \"{quote}\" (avg {rev['avg_rating']}/5).")
        if len(payload["ranked"]) > 1:
            lines.append(("Alternatives: " if not ar else "بدائل: ") + "; ".join(
                f"{r['name']} - {r['price_text']} ({r['store']}), score {r['value_score']}" for r in payload["ranked"][1:4]))
        if payload["unpriced"]:
            lines.append("Price unavailable for: " + ", ".join(u["name"] for u in payload["unpriced"][:3]) + ".")
        return "\n".join(lines)

    # -------- main entry
    def chat(self, session_id: str, message: str) -> dict:
        t0 = time.perf_counter()
        st = self.sessions.load(session_id)
        ar = bool(_AR.search(message))
        parsed = parse_query(message)
        allowed, cards, compare_md, hit, key, compared = set(), [], None, None, None, []
        live_res = {"status": "disabled", "provider": self.tools.live.provider.name, "results": []}
        web_res = {"status": "idle", "provider": "duckduckgo-web", "results": []}
        tools_used = []
        intents = parsed["intents"]
        engine = "rules"  # which part answered: "ai" (LLM tool-calling agent) or "rules" (deterministic pipeline)

        if "clear" in intents:
            st = {**new_state(), "history": st["history"]}
            reply = "Cleared your preferences and list. What are you shopping for?" if not ar else "تمام، مسحت التفضيلات والقايمة. بتدور على إيه؟"
        elif "show_list" in intents:
            reply = self._show_list(st, allowed)
        elif "add" in intents and st["last_picks"]:
            reply = self._add_to_list(st, st["last_picks"][0], allowed)
        elif "reviews" in intents and st["last_picks"] and not parsed["categories"]:
            rev = self.tools.get_reviews(st["last_picks"][0], 3)
            tools_used.append("get_reviews")
            reply = f"Reviews for {rev['name']} (avg {rev['avg_rating']}/5):\n" + "\n".join(
                f"- \"{r['text']}\" ({r['rating']}/5, {r['store']})" for r in rev["excerpts"])
        elif ({"greeting", "about", "thanks", "goodbye", "ack"} & set(intents)
              and not (parsed["categories"] or parsed["budget"] or parsed["brand"] or parsed["must_haves"]
                       or any(i not in ("greeting", "about", "thanks", "goodbye", "ack") for i in intents)
                       or self._find_product_mention(message))):
            if "thanks" in intents:
                reply = (
                    "العفو! لو احتجت تقارن منتجات تانية أو تدور على عروض جديدة في مصر، قولي وأنا موجود."
                    if ar else
                    "You're welcome! Whenever you want to compare more products or check prices in Egypt, just let me know."
                )
            elif "goodbye" in intents:
                reply = (
                    "مع السلامة! تقدر ترجع في أي وقت وهتلاقي تفضيلاتك وقايمتك محفوظين هنا."
                    if ar else
                    "Goodbye! Come back anytime — your preferences and shopping list will be right here."
                )
            elif "about" in intents:
                reply = (
                    "اسمي SouqSmart، وأنا مساعدك الذكي للتسوق في مصر. مهمتي أساعدك تلاقي أفضل منتج يناسب احتياجاتك وميزانيتك — "
                    "سواء موبايل أو لابتوب أو سماعات — وأقارنلك الأسعار والمواصفات وتقييمات المشترين من المتاجر المصرية."
                    if ar else
                    "My name is SouqSmart, and I'm your Egyptian shopping assistant! I'm here to help you find the best product "
                    "for your needs and budget — whether it's a phone, laptop, or headphones — by comparing local prices, specs, value scores, and reviews."
                )
            elif "ack" in intents and "greeting" not in intents:
                reply = (
                    "تمام! قولي تحب تدور على إيه دلوقتي أو لو عايز تضيف منتج لقائمتك أو تقارن بين اختيارات."
                    if ar else
                    "Got it! Let me know what product you'd like to explore next, or if you want to compare options or check reviews."
                )
            else:
                reply = (
                    "أهلاً بك! أنا بخير، ودايماً جاهز أساعدك تلاقي أفضل منتج يناسب احتياجاتك وميزانيتك في مصر. "
                    "قولي بتدور على إيه — زي موبايل أو لابتوب أو سماعات — وميزانيتك بالجنيه أو المواصفات اللي تهمك، وهقارنلك أحسن الاختيارات."
                    if ar else
                    "I'm doing great, thanks for asking! I'm here to help you find the best product for your needs and budget in Egypt. "
                    "Tell me what you're looking for — like a phone, laptop, or headphones — along with your budget in EGP or any must-have features, and I'll compare top options for you."
                )
        elif self.tool_llm is not None and self._rules_first(st, parsed, message):
            # a broad request ("i want a tv"): ask size / budget / brand first, the same way every time
            reply, cards, compare_md, hit, key, compared, live_res, web_res, tools_used = self._deterministic_turn(
                st, parsed, message, allowed, ar)
        elif self.tool_llm is not None:
            # ---- native LLM tool-calling loop with BOTH RAG tools and Online Search tools
            reply_llm = self._run_llm_tool_loop(st, parsed, message, allowed, ar)
            prev = next((h["content"] for h in reversed(st["history"]) if h["role"] == "assistant"), None)
            if reply_llm is not None and prev and _similar(reply_llm[0], prev):
                reply_llm = None  # the model just echoed its last answer -> use the deterministic path instead
            if reply_llm is not None:
                reply, cards, compare_md, live_res, web_res, tools_used = reply_llm
                engine = "ai"
            else:
                reply, cards, compare_md, hit, key, compared, live_res, web_res, tools_used = self._deterministic_turn(
                    st, parsed, message, allowed, ar)
        else:
            reply, cards, compare_md, hit, key, compared, live_res, web_res, tools_used = self._deterministic_turn(
                st, parsed, message, allowed, ar)

        # ---- LLM polish (optional callable) + hard price guardrail
        if self.llm and cards:
            try:
                reply = self.llm(reply, message, ar)
            except Exception:
                pass
        reply, violations = verify_prices(reply, allowed)
        latency = round((time.perf_counter() - t0) * 1000, 3)
        if hit is not None:
            self.metrics.record(message, key, st["category"], hit, latency, compared)
        st["history"] += [{"role": "user", "content": message}, {"role": "assistant", "content": reply}]
        st["history"] = st["history"][-60:]
        self.sessions.save(session_id, st)
        return {"reply": reply, "cards": cards, "comparison_markdown": compare_md, "cache_hit": hit,
                "latency_ms": latency, "price_violations": violations, "live": live_res,
                "web_results": web_res, "tools_used": tools_used, "engine": engine,
                "state": {k: st[k] for k in ("budget", "brand", "category", "must_haves", "shopping_list")}}

    def _rules_first(self, st, parsed, message) -> bool:
        """A broad online product ('a tv', 'عايز غساله') needs a question (size, budget, brand) before any search:
        the rules ask it the same way every time, without spending AI tokens or credits on a search."""
        if self._find_product_mention(message) or self._refines_online(st, parsed):
            return False
        if parsed["categories"] or not self._has_unknown_product_term(parsed["norm"]):
            return False
        return bool(self._is_shopping_request(parsed) and self._broad_question(parsed, self._search_query(parsed), False))

    # -------- LLM tool-calling loop (RAG + online search tools)
    def _run_llm_tool_loop(self, st, parsed, message, allowed, ar, max_rounds=5):
        cats = parsed["categories"]
        if len(cats) == 1 and cats[0] != st["category"]:
            st["category"] = cats[0]
            if not parsed["brand"]: st["brand"] = None
            st["must_haves"] = []
        if parsed["budget"]: st["budget"] = parsed["budget"]
        if parsed["brand"]: st["brand"] = parsed["brand"]
        st["must_haves"] = sorted(set(st["must_haves"]) | set(parsed["must_haves"]))
        if st["budget"]: allowed.add(float(st["budget"]))

        sys_prompt = (
            "You are SouqSmart, an Egyptian shopping assistant with TWO sets of tools:\n"
            "1) Local RAG Catalog tools: search_catalog, value_score, compare_products, get_reviews.\n"
            "2) Live Online Search tools: search_online_stores, live_prices_for, search_web_online.\n"
            "Always combine RAG tools (for structured value scoring & comparison) with online search tools "
            "(for live Egyptian store prices or items not in the local dataset) when helpful.\n"
            "STRICT RULES: Before recommending or naming ANY product you MUST call a tool (search_catalog for phones, "
            "laptops and headphones; search_online_stores or search_web_online for anything else or for models not in "
            "the catalog). Only mention products, specs and catalog IDs that appear in tool outputs - never from memory. "
            "ONLY quote EGP prices returned by tool outputs, always written as '<number> EGP'. Never invent a price; "
            "if missing say 'unavailable'. Results whose store says '(price guide)' come from price-comparison or news "
            "sites: call them estimates, never a store's price, and prefer real store results (Jumia, Noon, Amazon.eg, "
            "B.TECH, 2B). Never attribute a price to a store unless that store's own result shows it. Results with "
            "price_source 'store page' were read from the store's own product page just now: the most reliable prices.\n"
            "Answer ONLY the user's LATEST message. Do not repeat a previous answer. If the latest message is unrelated to "
            "earlier ones, ignore the session memory. If neither the catalog nor online search answers it, say plainly "
            "that you don't know instead of reusing an earlier reply.\n"
            f"Shopper session memory: budget={st['budget']}, brand={st['brand']}, category={st['category']}, must_haves={st['must_haves']}.\n"
            + (f"The last online product search was '{st['online_query']}'"
               + (f" with budget {fmt_price(st['online_budget'])}" if st.get("online_budget") else "")
               + (f", cheapest result {fmt_price(st['online_low'])}" if st.get("online_low") else "")
               + ". If the latest message only adds a size, brand or budget, or asks for something cheaper, call "
                 "search_online_stores again for that product with those details added (e.g. 'tv 55 inch' + "
                 "'samsung' -> 'samsung tv 55 inch'); for 'cheaper' set max_price below the cheapest result.\n"
               if st.get("online_query") and not parsed["categories"] else "")
            + ("Respond in Egyptian Arabic." if ar else "Respond concisely in English.")
        )
        msgs = [{"role": "system", "content": sys_prompt}]
        for h in st["history"][-4:]:
            msgs.append({"role": h["role"], "content": h["content"][:600]})
        msgs.append({"role": "user", "content": message})

        schemas = self.tools.tool_schemas()
        cards, compare_md, tools_used = [], None, []
        live_res = {"status": "disabled", "provider": self.tools.live.provider.name, "results": []}
        web_res = {"status": "idle", "provider": "duckduckgo-web", "results": []}

        try:
            for _ in range(max_rounds):
                msg = self.tool_llm.complete(msgs, tools=schemas)
                tcalls = msg.get("tool_calls") or []
                if not tcalls:
                    text = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.S).strip()
                    if not text:
                        return None
                    if not tools_used and (parsed["categories"] or parsed["budget"] or parsed["brand"]
                                           or self._has_unknown_product_term(parsed["norm"])):
                        return None  # a shopping answer that no tool backs up -> let the rules answer instead
                    return text, _cards_in_answer(cards, text), compare_md, live_res, web_res, tools_used
                msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tcalls})
                for tc in tcalls:
                    fn = tc["function"]["name"]
                    raw_args = tc["function"].get("arguments") or "{}"
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    out = self.tools.dispatch(fn, args)
                    tools_used.append(fn)
                    _harvest_numbers(out, allowed)
                    if fn == "search_catalog" and isinstance(out, list):
                        scored = []
                        for item in out[:4]:
                            vs = self.tools.value_score(item["id"], st["budget"])
                            if vs.get("score") is not None:
                                scored.append({**item, "value_score": vs["score"], "budget_used_pct": vs["budget_used_pct"]})
                        if scored:
                            cards = scored
                            st["last_picks"] = [c["id"] for c in cards]
                    elif fn == "compare_products" and isinstance(out, dict) and out.get("markdown"):
                        compare_md = out["markdown"]
                    elif fn in ("search_online_stores", "live_prices_for") and isinstance(out, dict):
                        live_res = out
                        if fn == "search_online_stores" and args.get("query") and not parsed["categories"]:
                            from .nlu import parse_query
                            q = parse_query(str(args["query"]))
                            st["online_query"] = self._search_query(q)
                            st["online_budget"] = args.get("max_price") or parsed["budget"] or st.get("online_budget")
                            prices = [o["price_egp"] for o in out.get("results") or [] if o.get("price_egp")]
                            if prices:
                                st["online_low"] = min(prices)
                    elif fn == "search_web_online" and isinstance(out, dict):
                        web_res = out
                    msgs.append({"role": "tool", "tool_call_id": tc["id"], "name": fn,
                                 "content": json.dumps(_compact(out), ensure_ascii=False)[:2500]})
            # final synthesis if max_rounds reached
            msg = self.tool_llm.complete(msgs)
            text = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.S).strip()
            return (text, _cards_in_answer(cards, text), compare_md, live_res, web_res, tools_used) if text else None
        except Exception as e:
            self.last_llm_error = f"{type(e).__name__}: {e}"[:300]  # why the rules answered instead (for debugging)
            return None

    _FILLER_WORDS = {
        "i", "me", "my", "we", "you", "want", "need", "looking", "look", "for", "the", "a", "an", "best", "good",
        "great", "top", "cheap", "cheapest", "find", "get", "buy", "show", "recommend", "give", "have", "do", "does",
        "is", "are", "can", "please", "pls", "only", "just", "with", "without", "in", "on", "at", "to", "of", "from",
        "under", "below", "max", "up", "budget", "within", "less", "than", "around", "about", "range", "approx",
        "approximately", "roughly", "price", "prices", "cost", "egp", "le", "k", "or", "and", "something", "anything",
        "product", "products", "item", "items", "cheaper", "bigger", "smaller", "larger", "one",
        "عايز", "محتاج", "انا", "بدور", "علي", "على", "في", "من", "الي", "اللي", "افضل", "احسن", "ارخص", "هات",
        "ابحث", "دور", "اشتري", "سعر", "اسعار", "حدود", "اقل", "ميزانيتي", "ميزانيه", "بحد", "اقصي", "تحت", "لحد",
        "حوالي", "رينج", "جنيه", "الف", "الاف", "لو", "سمحت", "ممكن", "يا", "عندك", "عندكم", "موجود", "ايه", "هل",
    }

    def _has_unknown_product_term(self, norm: str) -> bool:
        """True when the user named a product/noun that isn't a budget cue, filler word, or supported category."""
        return bool(self._product_terms(norm))

    def _product_terms(self, norm: str) -> list[str]:
        """The words left after removing budget numbers and filler: what the shopper is actually asking for."""
        cleaned = re.sub(r"(?<![a-z])\d+(?:[.,]\d+)?\s*(?:k|\u0627\u0644\u0641|\u0627\u0644\u0627\u0641|\u0623\u0644\u0641|\u0622\u0644\u0627\u0641|egp|le|l\.e\.|\u062c\u0646\u064a\u0647)?(?![a-z0-9])", " ", norm)
        return [t for t in re.findall(r"[a-z0-9\u0600-\u06ff]+", cleaned) if len(t) > 1 and t not in self._FILLER_WORDS]

    _SHOPPING_CUES = re.compile(
        r"\b(price|prices|cost|costs|how much|buy|sell|selling|shop|store|deal|deals|offer|offers|discount|cheap|cheapest|"
        r"best|want|need|looking for|recommend|under|below|budget)\b"
        r"|(\u0633\u0639\u0631|\u0627\u0633\u0639\u0627\u0631|\u0628\u0643\u0627\u0645|\u0643\u0627\u0645 \u0633\u0639\u0631|\u0627\u0634\u062a\u0631\u064a|\u0639\u0627\u064a\u0632|\u0639\u0627\u064a\u0632\u0647|\u0645\u062d\u062a\u0627\u062c|\u0645\u062d\u062a\u0627\u062c\u0647|\u0627\u0631\u062e\u0635|\u0627\u062d\u0633\u0646|\u0627\u0641\u0636\u0644|\u0639\u0631\u0648\u0636|\u0639\u0631\u0636|\u062e\u0635\u0645|\u0645\u064a\u0632\u0627\u0646\u064a\u062a\u064a|\u062d\u062f\u0648\u062f|\u062a\u062d\u062a)")

    _SPEC_TOKEN = re.compile(r"^\d+(gb|tb|mah|hz|mp|wh|w|g|inch|in|k|m)$")
    _UNITS = {"gb", "tb", "mah", "hz", "mp", "wh", "inch", "k", "egp", "le", "الف", "جنيه"}

    def _catalog_tokens(self):
        if not hasattr(self, "_cat_tokens"):
            from .nlu import BRAND_ALIASES, normalize_text
            names = " ".join(normalize_text(p["name"]) for p in self.catalog.items)
            self._cat_tokens = set(re.findall(r"[a-z0-9]+", names)) | set(BRAND_ALIASES)
        return self._cat_tokens

    def _names_unknown_model(self, parsed) -> bool:
        """True when the message names a model ('iphone 18', 'galaxy s25', 'ps5') that no catalog product has."""
        toks = re.findall(r"[a-z0-9]+", parsed["norm"])
        known = self._catalog_tokens()
        budget = parsed["budget"]
        models = []
        for i, t in enumerate(toks):
            prev, nxt = (toks[i - 1] if i else ""), (toks[i + 1] if i + 1 < len(toks) else "")
            if re.fullmatch(r"[a-z]+\d+[a-z]*|\d+[a-z]+", t) and not self._SPEC_TOKEN.match(t):
                models.append(t)  # s25, ps5, m4, 14t
            elif (re.fullmatch(r"\d{1,4}", t) and nxt not in self._UNITS and prev in known and prev.isalpha()
                  and not (budget and float(t) in (budget, budget / 1000))):
                models.append(t)  # "iphone 18" -> 18, "rtx 4050" -> 4050
        if any(m not in known for m in models):
            return True
        # model words after a brand / product line: "iphone fold", "galaxy z flip", "dell xps", "gaming mouse"
        from .nlu import BRAND_ALIASES, CATEGORY_WORDS, MUST_HAVE_WORDS
        stop = set(self._FILLER_WORDS) | {w for ws in CATEGORY_WORDS.values() for w in ws} \
            | {w for ws in MUST_HAVE_WORDS.values() for w in ws}
        anchors = ({t for t in known if t.isalpha() and len(t) >= 3} - stop) | set(BRAND_ALIASES)
        if not hasattr(self, "_name_token_sets"):
            from .nlu import normalize_text
            self._name_token_sets = [set(re.findall(r"[a-z0-9]+", normalize_text(p["name"]))) for p in self.catalog.items]
        for i, t in enumerate(toks):
            if t not in anchors:
                continue
            phrase = []
            for nxt in toks[i + 1:]:
                if nxt in stop or nxt in self._UNITS or not nxt.isalpha():
                    break
                if len(nxt) >= 2:
                    phrase.append(nxt)
            # unknown if no single catalog product carries all of these words ("iphone air" vs "MacBook Air")
            if phrase and not any(set(phrase) | {t} <= names for names in self._name_token_sets):
                return True
        return False

    def _search_query(self, parsed) -> str:
        """Search words for an online lookup: product words and model numbers, without filler or the budget."""
        b = parsed["budget"]
        out, after_budget = [], False
        for t in re.findall(r"[a-z0-9؀-ۿ]+", parsed["norm"]):
            m = re.fullmatch(r"(\d+(?:\.\d+)?)(k)?", t)
            if m and b and float(m.group(1)) * (1000 if m.group(2) else 1) in (b, b / 1000):
                after_budget = True
                continue
            if after_budget and t in self._UNITS:
                continue
            after_budget = False
            if t in self._FILLER_WORDS or t in ("a", "i", "k", "و") or not t:
                continue
            out.append(t)
        return " ".join(out) or parsed["norm"]

    def _is_shopping_request(self, parsed) -> bool:
        """'sunglasses under 10k', 'ps5 price', 'smart watch' -> shopping; 'what is jumia's return policy?' -> not."""
        norm = parsed["norm"]
        if parsed["budget"] or self._SHOPPING_CUES.search(norm):
            return True
        if any(re.search(pattern, norm) for pattern, _, _ in self._BROAD_ITEMS):
            return True  # "lg washing machine 8 kg": a kind of product, not a question
        return not parsed.get("is_question") and len(self._product_terms(norm)) <= 3

    # products outside the catalog that are too broad to search well on their own -> what to ask first
    _BROAD_ITEMS = [
        (r"\b(tv|tvs|television|smart tv|screen)\b|شاشه|شاشة|تلفزيون|تليفزيون",
         "What screen size (43, 50, 55 or 65 inch), your budget in EGP, and any brand you prefer (Samsung, LG, Sony, TCL, Toshiba)?",
         "مقاس الشاشة كام (43 أو 50 أو 55 أو 65 بوصة)، وميزانيتك كام بالجنيه، وتحب ماركة معينة (سامسونج، إل جي، سوني، TCL، توشيبا)؟"),
        (r"\b(washing machine|washer)\b|غساله|غسالة",
         "What capacity (7, 8, 10 kg…), front or top loading, and your budget in EGP?",
         "سعة كام كيلو (7، 8، 10…)، فتحة أمامية ولا علوية، وميزانيتك كام بالجنيه؟"),
        (r"\b(fridge|refrigerator)\b|ثلاجه|ثلاجة|تلاجه|تلاجة",
         "What size (in feet or liters), and your budget in EGP? Any brand you prefer?",
         "حجم كام (بالقدم أو باللتر)، وميزانيتك كام بالجنيه؟ تحب ماركة معينة؟"),
        (r"\b(ac|air conditioner|air conditioning)\b|تكييف|مكيف",
         "What horsepower (1.5, 2.25, 3 HP), cooling only or hot/cold, and your budget in EGP?",
         "قدرة كام حصان (1.5 أو 2.25 أو 3)، بارد بس ولا بارد/ساخن، وميزانيتك كام بالجنيه؟"),
        (r"\b(air ?fryer|airfryer)\b|قلايه|قلاية",
         "What size (in liters) and your budget in EGP? Any brand you prefer (Philips, Tefal, Black+Decker…)?",
         "حجم كام لتر، وميزانيتك كام بالجنيه؟ تحب ماركة معينة (فيليبس، تيفال، بلاك آند ديكر…)؟"),
    ]
    _VAGUE_WORDS = {"new", "good", "nice", "cheap", "best", "smart", "one", "some", "something", "jadid", "جديد", "جديده",
                    "كويس", "كويسه", "حلو", "حلوه", "رخيص", "رخيصه", "سمارت"}

    def _broad_question(self, parsed, query, ar):
        """'i want a tv' (no size, brand, model or budget) -> the question to ask before searching, else None."""
        if parsed["budget"] or parsed["brand"] or re.search(r"\d", query):
            return None
        for pattern, en, arq in self._BROAD_ITEMS:
            if re.search(pattern, query):
                rest = re.sub(pattern, " ", query)
                if all(t in self._VAGUE_WORDS for t in rest.split()):
                    return arq if ar else en
        return None

    _REFINE_WORDS = {"inch", "inches", "in", "kg", "kilo", "liter", "liters", "litre", "l", "hp", "horse", "feet", "ft",
                     "cheaper", "cheapest", "bigger", "smaller", "larger", "big", "small", "smart", "4k", "8k", "uhd",
                     "oled", "qled", "led", "front", "top", "loading", "load", "inverter", "cold", "hot", "only", "and",
                     "or", "with", "size", "brand", "budget", "max", "maximum", "around", "about", "range",
                     "بوصه", "بوصة", "انش", "كيلو", "لتر", "حصان", "قدم", "ارخص", "اكبر", "اصغر", "مقاس", "ماركه", "ماركة",
                     "فتحه", "فتحة", "اماميه", "امامية", "علويه", "علوية", "بارد", "ساخن", "انفرتر"}

    def _refines_online(self, st, parsed) -> bool:
        """After an online-only product ('a tv'): does this message just add size / brand / budget / 'cheaper'?"""
        if not st.get("online_query") or parsed["categories"]:
            return False
        from .nlu import BRAND_ALIASES
        terms = [t for t in self._product_terms(parsed["norm"])
                 if t not in self._REFINE_WORDS and t not in BRAND_ALIASES and not re.fullmatch(r"\d+[a-z]*", t)
                 and t not in self._VAGUE_WORDS]
        adds = (parsed["budget"] or parsed["brand"] or re.search(r"\d", parsed["norm"])
                or any(t in self._REFINE_WORDS for t in re.findall(r"[a-z0-9؀-ۿ]+", parsed["norm"])))
        return bool(adds) and not terms

    def _online_followup(self, st, parsed, message, allowed, ar):
        """Combine the remembered online product with this message's size / brand / budget and search again."""
        from .nlu import parse_query
        merged = parse_query(f"{st['online_query']} {message}")
        if not merged["budget"] and st.get("online_budget"):
            merged["budget"] = st["online_budget"]  # keep the budget from before unless a new one is given
        if re.search(r"\bcheaper\b|\bcheapest\b|ارخص", parsed["norm"]) and not parsed["budget"] and st.get("online_low"):
            merged["budget"] = round(st["online_low"] * 0.9, -2)  # cheaper than the cheapest shown so far
        return self._online_product_search(st, merged, allowed, ar)

    def _online_product_search(self, st, parsed, allowed, ar):
        """A product outside the catalog: search Egyptian online stores, then the web, for it."""
        lang = "ar" if ar else "en"
        query = self._search_query(parsed)
        budget = parsed["budget"]
        st["online_query"] = query  # follow-ups ("55 inch", "samsung", "under 20000", "cheaper") build on it
        st["online_budget"] = budget
        ask = self._broad_question(parsed, query, ar)
        if ask:
            lead = (f"Happy to find a **{query}** for you in Egyptian stores. " if not ar
                    else f"تمام، هدورلك على **{query}** في المتاجر المصرية. ")
            return lead + ask, {"status": "idle", "provider": self.tools.live.provider.name, "results": []}, \
                {"status": "idle", "provider": "web", "results": []}, []
        lo = hi = None
        if budget:
            allowed.add(float(budget))
            lo, hi = (round(budget * 0.65, -2), round(budget * 1.15, -2)) if parsed.get("is_range_budget") else (None, budget)
        tools_used = ["search_online_stores"]
        live_res = self.tools.search_online_stores(query, max_price=hi, min_price=lo, lang=lang)
        _harvest_numbers(live_res, allowed)
        web_res = {"status": "idle", "provider": "duckduckgo-web", "results": []}
        within = f" within {fmt_price(budget)}" if budget else ""
        if live_res.get("status") == "ok" and live_res.get("results"):
            st["online_low"] = min(o["price_egp"] for o in live_res["results"][:5])
            head = (f"That isn't in my catalog, so I searched Egyptian online stores for **{query}**{within}:" if not ar
                    else f"\u062f\u0647 \u0645\u0634 \u0645\u0648\u062c\u0648\u062f \u0641\u064a \u0627\u0644\u0643\u062a\u0627\u0644\u0648\u062c\u060c \u0641\u062f\u0648\u0631\u062a\u0644\u0643 \u0639\u0644\u0649 **{query}** \u0641\u064a \u0627\u0644\u0645\u062a\u0627\u062c\u0631 \u0623\u0648\u0646\u0644\u0627\u064a\u0646:")
            lines = [head] + [f"- **{o['title']}** - {o['price_text']} ({o['store']})"
                              + (" ✓ checked on the store's page" if o.get("price_source") == "store page" else "")
                              + (f" [link]({o['url']})" if o.get("url") else "")
                              for o in live_res["results"][:5]]
            lines.append("_Live online prices; check the store page before buying._" if not ar else "_\u0623\u0633\u0639\u0627\u0631 \u0623\u0648\u0646\u0644\u0627\u064a\u0646 \u0645\u0628\u0627\u0634\u0631\u0629\u060c \u0627\u062a\u0623\u0643\u062f \u0645\u0646 \u0635\u0641\u062d\u0629 \u0627\u0644\u0645\u062a\u062c\u0631 \u0642\u0628\u0644 \u0627\u0644\u0634\u0631\u0627\u0621._")
            return "\n".join(lines), live_res, web_res, tools_used
        if hi and live_res.get("status") == "ok":
            # found offers, just none within the budget: say so and show the closest ones (same cached search)
            above = self.tools.search_online_stores(query, min_price=lo, lang=lang)
            offers = sorted((o for o in above.get("results") or [] if o.get("source_type") != "price_guide"),
                            key=lambda o: o["price_egp"])[:3]
            if offers:
                _harvest_numbers(above, allowed)
                st["online_low"] = offers[0]["price_egp"]
                head = (f"I couldn't find **{query}** within {fmt_price(budget)} in Egyptian online stores. The closest:"
                        if not ar else f"\u0645\u0644\u0642\u064a\u062a\u0634 **{query}** \u0641\u064a \u062d\u062f\u0648\u062f {fmt_price(budget)}. \u0623\u0642\u0631\u0628 \u062d\u0627\u062c\u0629:")
                lines = [head] + [f"- **{o['title']}** - {o['price_text']} ({o['store']})"
                                  + (" \u2713 checked on the store's page" if o.get("price_source") == "store page" else "")
                                  + (f" [link]({o['url']})" if o.get("url") else "") for o in offers]
                lines.append("Want me to look at a different brand or size?" if not ar
                             else "\u062a\u062d\u0628 \u0623\u062f\u0648\u0631 \u0639\u0644\u0649 \u0645\u0627\u0631\u0643\u0629 \u0623\u0648 \u0645\u0642\u0627\u0633 \u062a\u0627\u0646\u064a\u061f")
                return "\n".join(lines), above, web_res, tools_used
        if self.tools.web.enabled:
            # store-targeted first (finds Jumia/Noon/Amazon.eg pages), then a broader query. Google (Serper) gives
            # real links only for plain searches, so no OR / brackets there.
            from .live import web_engine
            first = (f"{query} price in egypt jumia noon amazon" if web_engine() == "serper"
                     else f"{query} price Egypt (jumia OR noon OR amazon.eg OR btech OR 2b)")
            for q in (first, f"{query} Egypt"):
                web_res = self.tools.search_web_online(q, max_results=5)
                if web_res.get("status") == "ok" and web_res.get("results"):
                    break
            tools_used.append("search_web_online")
            _harvest_numbers(web_res, allowed)
            if web_res.get("status") == "ok" and web_res.get("results"):
                head = (f"That isn't in my catalog, so here is what I found online for **{query}**:" if not ar
                        else f"\u062f\u0647 \u0645\u0634 \u0645\u0648\u062c\u0648\u062f \u0641\u064a \u0627\u0644\u0643\u062a\u0627\u0644\u0648\u062c\u060c \u0648\u062f\u064a \u0646\u062a\u0627\u064a\u062c \u0627\u0644\u0628\u062d\u062b \u0623\u0648\u0646\u0644\u0627\u064a\u0646 \u0639\u0646 **{query}**:")
                lines = [head] + [f"- **{r['title']}** ({r['store']}): {r['snippet'][:160]}" + (f" [link]({r['url']})" if r.get("url") else "")
                                  for r in web_res["results"][:5]]
                lines.append("_Web results are unverified; prices from them are only shown if they appear in the source text._"
                             if not ar else "_\u0646\u062a\u0627\u064a\u062c \u0627\u0644\u0648\u064a\u0628 \u063a\u064a\u0631 \u0645\u0624\u0643\u062f\u0629._")
                return "\n".join(lines), live_res, web_res, tools_used
        st.pop("online_query", None)  # nothing found: don't build the next message on it
        return ((f"I couldn't find **{query}** in my catalog or online right now. I can help you compare "
                 "**phones, laptops, and headphones** in Egypt." if not ar else
                 f"\u0645\u0634 \u0644\u0627\u0642\u064a **{query}** \u0641\u064a \u0627\u0644\u0643\u062a\u0627\u0644\u0648\u062c \u0648\u0644\u0627 \u0623\u0648\u0646\u0644\u0627\u064a\u0646 \u062f\u0644\u0648\u0642\u062a\u064a. \u0623\u0642\u062f\u0631 \u0623\u0633\u0627\u0639\u062f\u0643 \u062a\u0642\u0627\u0631\u0646 \u0628\u064a\u0646 **\u0627\u0644\u0645\u0648\u0628\u0627\u064a\u0644\u0627\u062a \u0648\u0627\u0644\u0644\u0627\u0628\u062a\u0648\u0628\u0627\u062a \u0648\u0627\u0644\u0633\u0645\u0627\u0639\u0627\u062a**."),
                live_res, web_res, tools_used)

    # -------- deterministic RAG + online pipeline (fallback & fast offline mode)
    def _deterministic_turn(self, st, parsed, message, allowed, ar):
        cards, compare_md, hit, key, compared = [], None, None, None, []
        live_res = {"status": "disabled", "provider": self.tools.live.provider.name, "results": []}
        web_res = {"status": "idle", "provider": "duckduckgo-web", "results": []}
        tools_used = []
        intents = parsed["intents"]

        if "live" in intents and not parsed["categories"]:
            reply, live_res, web_res, tu = self._live_only(st, message, allowed, ar)
            return reply, cards, compare_md, hit, key, compared, live_res, web_res, tu

        # ---- a specific product named in the question ("is the Poco X7 Pro good?") -> answer about THAT product
        prod = self._find_product_mention(message)
        if prod and not parsed["budget"] and len(parsed["categories"]) <= 1:
            reply, cards, live_res, tools_used = self._product_answer(prod, st, allowed, ar)
            return reply, cards, compare_md, hit, key, compared, live_res, web_res, tools_used
        # ---- adds size / brand / budget to the online-only product asked about before ("a tv" -> "55 inch, samsung")
        if not prod and self._refines_online(st, parsed):
            reply, live_res, web_res, tools_used = self._online_followup(st, parsed, message, allowed, ar)
            return reply, cards, compare_md, hit, key, compared, live_res, web_res, tools_used
        if parsed["categories"]:
            st.pop("online_query", None)  # back to the catalog (phones, laptops, headphones)
        # ---- a specific model the catalog doesn't carry ("iphone 18", "galaxy s25") -> look it up online
        if not prod and self._names_unknown_model(parsed):
            reply, live_res, web_res, tools_used = self._online_product_search(st, parsed, allowed, ar)
            return reply, cards, compare_md, hit, key, compared, live_res, web_res, tools_used

        # ---- no NEW shopping signal in THIS message -> don't silently re-run the previous search
        budget_new = bool(parsed["budget"]) and parsed["budget"] != st.get("budget")
        brand_new = bool(parsed["brand"]) and parsed["brand"] != st.get("brand")
        must_new = bool(set(parsed["must_haves"]) - set(st.get("must_haves") or []))
        cat_new = bool(parsed["categories"])
        # a question about the products already shown ("is it worth it?", "which one has the best battery?",
        # "is the camera good?") - only when the message actually points at them, not for any question at all
        shown = st.get("shown") or st.get("last_picks") or []
        points_at_picks = (parsed.get("refers_back") or parsed.get("asks_compare")
                           or any(w in parsed["norm"] for words in self.ATTR_WORDS.values() for w in words))
        if shown and points_at_picks and not (cat_new or budget_new or brand_new):
            reply, cards, compare_md, tools_used = self._followup_answer(st, parsed, message, allowed, ar)
            return reply, cards, compare_md, hit, key, compared, live_res, web_res, tools_used
        if (not cat_new and not brand_new and not must_new and not (shown and points_at_picks)
                and self._has_unknown_product_term(parsed["norm"])):
            # not something the catalog covers -> look it up online instead of refusing
            if self._is_shopping_request(parsed):
                reply, live_res, web_res, tools_used = self._online_product_search(st, parsed, allowed, ar)
            else:
                reply, web_res, tools_used = self._unknown_question(st, message, allowed, ar)
            return reply, cards, compare_md, hit, key, compared, live_res, web_res, tools_used
        if not (cat_new or budget_new or brand_new or must_new):
            reply, web_res, tools_used = self._unknown_question(st, message, allowed, ar)
            return reply, cards, compare_md, hit, key, compared, live_res, web_res, tools_used

        cats = parsed["categories"]
        if len(cats) == 1 and cats[0] != st["category"]:
            st["category"] = cats[0]
            if not parsed["brand"]: st["brand"] = None
            st["must_haves"] = []
        if parsed["budget"]: st["budget"] = parsed["budget"]
        if parsed["brand"]: st["brand"] = parsed["brand"]
        st["must_haves"] = sorted(set(st["must_haves"]) | set(parsed["must_haves"]))
        if st["budget"]: allowed.add(float(st["budget"]))

        if len(cats) >= 2:
            reply, cards, hit, key, compared = self._basket(st, cats, parsed, allowed, ar)
            tools_used = ["search_catalog", "value_score"]
        elif not st["category"]:
            if self.tools.live.enabled or "live" in intents:
                reply, live_res, web_res, tools_used = self._live_only(st, message, allowed, ar)
            else:
                reply = ("Tell me what you're shopping for (phone, laptop or headphones) and your budget in EGP."
                         if not ar else "قولي بتدور على إيه (موبايل، لابتوب أو سماعات) وميزانيتك بالجنيه.")
        else:
            qtext = f"{st['category']} " + " ".join(st["must_haves"])
            payload, hit, key = self.recommend(
                st["category"], st["budget"], st["brand"], st["must_haves"], qtext,
                is_range=parsed.get("is_range_budget", False),
            )
            tools_used = ["search_catalog", "value_score", "compare_products", "get_reviews"]
            self._collect(payload, allowed)
            reply = self._compose(st["category"], payload, st["budget"], ar)
            cards = self._cards(payload)
            compare_md = payload["comparison"]["markdown"] if payload["comparison"] else None
            compared = [c["id"] for c in cards[:3]]
            st["last_picks"] = [c["id"] for c in cards]
            st["shown"] = list(st["last_picks"])  # the result list follow-up questions refer to
            if payload["ranked"] and (self.tools.live.enabled or "live" in intents):
                live_line, live_res, web_res, tu = self._augment_with_live(payload, st, qtext, allowed, ar)
                tools_used += tu
                if live_line:
                    reply += "\n" + live_line
            if payload["comparison"] and not payload["comparison"]["meets_minimum"]:
                reply += "\n(Only %d matching product(s) found, fewer than the usual 3.)" % len(cards)
            if st["budget"] is None:
                reply += "\nTip: tell me your budget in EGP for a tighter pick." if not ar else "\nقولي ميزانيتك لو عايز اختيار أدق."
            ctx = "Using: " + ", ".join(x for x in [
                f"budget {fmt_price(st['budget'])}" if st["budget"] else None,
                f"brand {st['brand']}" if st["brand"] else None,
                ("must-haves " + "/".join(st["must_haves"])) if st["must_haves"] else None] if x)
            reply += f"\n_{ctx}_" if ctx != "Using: " else ""
        return reply, cards, compare_md, hit, key, compared, live_res, web_res, tools_used

    # -------- helpers
    def _collect(self, payload, allowed):
        for r in payload["ranked"] + payload["unpriced"]:
            p = self.catalog.get(r["id"])
            allowed.update(float(o["price_egp"]) for o in p["offers"] if o["price_egp"] is not None)
        if payload["comparison"]:
            for r in payload["comparison"]["products"]:
                for v in r["all_store_prices"].values():
                    m = re.match(r"([\d,]+) EGP", v)
                    if m: allowed.add(float(m.group(1).replace(",", "")))
        if payload["cheapest_alternative"]:
            allowed.add(float(payload["cheapest_alternative"]["price_egp"]))

    def _basket(self, st, cats, parsed, allowed, ar):
        budget = st["budget"]
        if not budget:
            return ("Give me a total budget in EGP and I'll split it across: " + ", ".join(cats) + "."
                    if not ar else "قولي الميزانية الإجمالية وهوزعها على: " + ", ".join(CAT_LABEL_AR[c] for c in cats)), [], None, None, []
        order = sorted(cats, key=lambda c: -BASKET_WEIGHTS.get(c, .2))
        remaining, wsum = float(budget), sum(BASKET_WEIGHTS.get(c, .2) for c in order)
        lines, cards, hits, picks, total = [], [], [], [], 0
        st["shopping_list"] = []
        for c in order:
            allot = remaining * BASKET_WEIGHTS.get(c, .2) / wsum
            wsum -= BASKET_WEIGHTS.get(c, .2)
            payload, hit, key = self.recommend(c, round(allot, -2), parsed["brand"], [m for m in st["must_haves"]], f"{c} " + " ".join(st["must_haves"]))
            hits.append(hit); self._collect(payload, allowed)
            allowed.add(round(allot, -2))
            if payload["ranked"]:
                b = payload["ranked"][0]
                remaining -= b["price_egp"]; total += b["price_egp"]
                picks.append(b["id"])
                st["shopping_list"].append({"id": b["id"], "name": b["name"], "price_egp": b["price_egp"], "store": b["store"]})
                cards.append(self._cards(payload)[0])
                lines.append(f"- {c}: **{b['name']}** {b['price_text']} ({b['store']}), value score {b['value_score']} (allotted {fmt_price(round(allot, -2))})")
            else:
                lines.append(f"- {c}: no match within {fmt_price(round(allot, -2))}")
        allowed.update({float(total), float(budget - total)})
        lines.insert(0, f"Shopping list within your {fmt_price(budget)} budget:")
        lines.append(f"Total: {fmt_price(total)}. Left over: {fmt_price(budget - total)}." if total <= budget else "Over budget!")
        st["last_picks"] = picks
        return "\n".join(lines), cards, all(hits), "basket:" + make_key(" ".join(order), {"b": budget}), picks

    def _show_list(self, st, allowed):
        if not st["shopping_list"]:
            return "Your shopping list is empty."
        for x in st["shopping_list"]: allowed.add(float(x["price_egp"]))
        total = sum(x["price_egp"] for x in st["shopping_list"]); allowed.add(float(total))
        return "Your shopping list:\n" + "\n".join(f"- {x['name']}: {fmt_price(x['price_egp'])} ({x['store']})" for x in st["shopping_list"]) + f"\nTotal: {fmt_price(total)}"

    def _add_to_list(self, st, pid, allowed):
        s = self.catalog.summary(self.catalog.get(pid))
        if s["price_egp"] is None:
            return f"Can't add {s['name']}: price unavailable."
        if not any(x["id"] == pid for x in st["shopping_list"]):
            st["shopping_list"].append({"id": pid, "name": s["name"], "price_egp": s["price_egp"], "store": s["store"]})
        return self._show_list(st, allowed)

    # -------- follow-up questions about the products already shown
    ATTRIBUTES = {  # keyword -> {category: (spec_key, higher_is_better, label)}
        "battery": {"phone": ("battery_mah", True, "battery (mAh)"), "laptop": ("battery_wh", True, "battery (Wh)"),
                    "headphones": ("battery_hours", True, "battery (hours)")},
        "camera": {"phone": ("camera_mp", True, "main camera (MP)")},
        "screen": {"phone": ("refresh_hz", True, "screen refresh (Hz)"), "laptop": ("screen", None, "screen")},
        "ram": {"phone": ("ram_gb", True, "RAM (GB)"), "laptop": ("ram_gb", True, "RAM (GB)")},
        "storage": {"phone": ("storage_gb", True, "storage (GB)"), "laptop": ("storage_gb", True, "SSD (GB)")},
        "gaming": {"phone": ("benchmark_tier", True, "performance tier"), "laptop": ("gpu_tier", True, "GPU tier")},
        "performance": {"phone": ("benchmark_tier", True, "performance tier"), "laptop": ("benchmark_tier", True, "CPU tier")},
        "weight": {"laptop": ("weight_kg", False, "weight (kg)")},
        "noise": {"headphones": ("anc", True, "noise cancelling")},
        "sound": {"headphones": ("audio_tier", True, "audio tier")},
    }
    ATTR_WORDS = {
        "battery": ["battery", "charge", "بطاري", "شحن"], "camera": ["camera", "photo", "كاميرا", "تصوير"],
        "screen": ["screen", "display", "شاشه"], "ram": ["ram", "رام"], "storage": ["storage", "space", "مساحه", "تخزين"],
        "gaming": ["gaming", "games", "جيمنج", "العاب"], "performance": ["fast", "performance", "speed", "processor", "سريع", "اداء", "معالج"],
        "weight": ["light", "weight", "heavy", "portable", "خفيف", "تقيل", "وزن"], "noise": ["noise", "anc", "عزل"],
        "sound": ["sound", "audio", "bass", "صوت"],
    }

    def _followup_answer(self, st, parsed, message, allowed, ar):
        norm = parsed["norm"]
        picks = [self.catalog.get(pid) for pid in (st.get("shown") or st["last_picks"])[:4]]
        attr = next((a for a, words in self.ATTR_WORDS.items() if any(w in norm for w in words)), None)
        if attr is None and "gaming" in parsed["must_haves"]:
            attr = "gaming"
        if attr is None and "long_battery" in parsed["must_haves"]:
            attr = "battery"
        if attr is None and "good_camera" in parsed["must_haves"]:
            attr = "camera"
        for p in picks:
            for o in p["offers"]:
                if o["price_egp"] is not None:
                    allowed.add(float(o["price_egp"]))
        cards = [{"id": p["id"], "name": p["name"], **{k: self.catalog.summary(p)[k] for k in ("price_text", "price_egp", "store")},
                  "value_score": self.tools.value_score(p, st.get("budget")).get("raw_score"), "rating": p["rating"],
                  "budget_used_pct": None} for p in picks]
        # 1) a specific attribute -> rank the current picks on it
        if attr:
            spec = self.ATTRIBUTES[attr].get(picks[0]["category"])
            if not spec:
                return (f"I don't have {attr} data for {picks[0]['category']}s in my catalog.", cards, None, [])
            key, higher, label = spec
            rows = [(p, p["specs"].get(key)) for p in picks]
            if higher is not None:
                rows.sort(key=lambda r: (r[1] is None, -(r[1] or 0) if higher else (r[1] or 0)))
            best = rows[0][0]
            lines = [f"On **{label}**, among the products I just showed you:"]
            lines += [f"- {p['name']}: {v if v is not None else 'unavailable'} ({self.catalog.summary(p)['price_text']})" for p, v in rows]
            if higher is not None:
                lines.append(f"Best on {label}: **{best['name']}**.")
            if attr in ("gaming", "camera", "battery") and not st.get("must_haves"):
                lines.append(f"_Say \"{attr} {picks[0]['category']}\" if you want me to search specifically for that._")
            st["last_picks"] = [r[0]["id"] for r in rows]
            return "\n".join(lines), cards, None, ["compare_products"]
        # 2) "which one / difference / compare" -> comparison table of the current picks
        if parsed.get("asks_compare") and len(picks) >= 2:
            cmp = self.tools.compare_products([p["id"] for p in picks[:3]], st.get("budget"))
            best = max(cmp["products"], key=lambda r: r["value_score"] or 0)
            return (f"Side by side, **{best['name']}** has the best value score ({best['value_score']}/100) "
                    f"at {best['best_price']}.\n\n{cmp['markdown']}", cards, cmp["markdown"], ["compare_products"])
        # 3) "is it good / worth it?" -> details of the top pick
        reply, c, _, tools_used = self._product_answer(picks[0], st, allowed, ar)
        return reply, c, None, tools_used

    # -------- answering questions that are NOT a new product search
    def _find_product_mention(self, message: str, min_score: float = 0.6):
        """Return the catalog product the user names explicitly (model tokens, not just a brand), or None."""
        from .live import _tokens, match_score
        msg_tokens = _tokens(message)
        if not msg_tokens:
            return None
        best, best_s = None, 0.0
        for p in self.catalog.items:
            model_tokens = _tokens(p["name"]) - _tokens(p["brand"])
            if not (model_tokens & msg_tokens):
                continue  # brand-only mention is a filter, not a product question
            s = match_score(p["name"], message)
            if s > best_s:
                best, best_s = p, s
        return best if best_s >= min_score else None

    def _product_answer(self, p, st, allowed, ar):
        s = self.catalog.summary(p)
        vs = self.tools.value_score(p["id"], st.get("budget"))
        rev = self.tools.get_reviews(p["id"], 3)
        if s["price_egp"] is not None:
            allowed.add(float(s["price_egp"]))
        for o in p["offers"]:
            if o["price_egp"] is not None:
                allowed.add(float(o["price_egp"]))
        stores = ", ".join(f"{o['store']} {fmt_price(o['price_egp']) if o['in_stock'] else '(out of stock)'}" for o in p["offers"])
        score = vs.get("score") if vs.get("score") is not None else vs.get("raw_score")
        lines = [
            f"**{p['name']}** - best price {s['price_text']}" + (f" at {s['store']}" if s["store"] else "") + f" (catalog updated {p['last_updated']}).",
            f"Key specs: {self._highlights(p['id'])}.",
            f"Value score: {score if score is not None else 'unavailable'}/100 · rating {p['rating']}/5.",
            f"Store prices: {stores}.",
            "Reviews: " + " | ".join(f"\"{r['text']}\"" for r in rev["excerpts"]),
        ]
        if vs.get("over_budget"):
            lines.append(f"Note: it's above your budget of {fmt_price(st['budget'])}.")
        st["last_picks"] = [p["id"]]
        cards = [{"id": p["id"], "name": p["name"], "price_text": s["price_text"], "price_egp": s["price_egp"],
                  "store": s["store"], "value_score": score, "rating": p["rating"], "budget_used_pct": vs.get("budget_used_pct")}]
        live_res = {"status": "disabled", "provider": self.tools.live.provider.name, "results": []}
        tools_used = ["value_score", "get_reviews"]
        if self.tools.live.enabled:
            live_res = self.tools.live_prices_for(p["id"], lang="ar" if ar else "en")
            tools_used.append("live_prices_for")
            _harvest_numbers(live_res, allowed)
            if live_res.get("status") == "ok" and live_res.get("results"):
                lines.append("Live: " + "; ".join(f"{o['price_text']} ({o['store']})" for o in live_res["results"][:3]))
        return "\n".join(lines), cards, live_res, tools_used

    def _unknown_question(self, st, message, allowed, ar):
        """The message has no category/budget/brand/feature: answer it from the web if it looks like a real
        product/shopping/factual query, otherwise respond conversationally without searching random chitchat."""
        web_res = {"status": "idle", "provider": "duckduckgo-web", "results": []}
        tools_used = []
        norm = parse_query(message)["norm"]
        looks_conversational = bool(
            re.search(r"\b(you|your|yourself|i am|i'm|my name)\b", norm)
            or (len(norm.split()) <= 3 and not re.search(r"\d", norm))
        )
        if self.tools.web.enabled and not looks_conversational:
            web_res = self.tools.search_web_online(message, max_results=4)
            tools_used.append("search_web_online")
            if web_res.get("status") == "ok" and web_res.get("results"):
                _harvest_numbers(web_res, allowed)
                head = ("That isn't in my product catalog, so here is what I found online:" if not ar
                        else "المعلومة دي مش موجودة في الكتالوج، ودي نتايج البحث أونلاين:")
                lines = [head] + [f"- **{r['title']}** ({r['store']}): {r['snippet'][:160]}" for r in web_res["results"][:4]]
                lines.append("_Web results are unverified; prices from them are only shown if they appear in the source text._"
                             if not ar else "_نتايج الويب غير مؤكدة._")
                return "\n".join(lines), web_res, tools_used
        if looks_conversational:
            reply = (
                "أنا SouqSmart، مساعدك الذكي للتسوق في مصر! أنا هنا علشان أساعدك تلاقي أفضل موبايل أو لابتوب أو سماعات يناسب ميزانيتك. "
                "قولي بتدور على إيه وميزانيتك بالجنيه، وهقارنلك أحسن الاختيارات."
                if ar else
                "I'm SouqSmart, your Egyptian shopping assistant! I'm here to help you find the best phone, laptop, or headphones for your budget. "
                "Tell me what you're looking for or your budget in EGP, and I'll find the top options for you."
            )
            return reply, web_res, tools_used
        ctx = f" (still remembering: {st['category']}" + (f", budget {fmt_price(st['budget'])}" if st.get("budget") else "") + ")" if st.get("category") else ""
        if st.get("budget"):
            allowed.add(float(st["budget"]))
        q = message.strip().rstrip("?؟")[:80]
        if ar:
            reply = (f"مش لاقي إجابة لـ \"{q}\" في الكتالوج بتاعي ولا في البحث أونلاين. أقدر أساعدك في الموبايلات واللابتوبات "
                     "والسماعات: قولي الفئة والميزانية، أو اسم منتج معين، أو 'قارن'، أو 'تقييمات'.")
        else:
            reply = (f"I don't know the answer to \"{q}\" - it isn't in my catalog and online search found nothing{ctx}. "
                     "I can help with phones, laptops and headphones: tell me a category and budget, name a specific "
                     "product, or ask me to compare or show reviews.")
        return reply, web_res, tools_used

    def _augment_with_live(self, payload, st, qtext, allowed, ar):
        lang = "ar" if ar else "en"
        web_res = {"status": "idle", "provider": "duckduckgo-web", "results": []}
        tools_used = []
        if payload["ranked"]:
            live_res = self.tools.live_prices_for(payload["ranked"][0]["id"], lang=lang)
            tools_used.append("live_prices_for")
            if live_res["status"] == "ok" and not live_res["results"]:
                live_res = self.tools.search_online_stores(payload["ranked"][0]["name"], max_price=st["budget"], lang=lang)
                tools_used.append("search_online_stores")
            q_web = f"{payload['ranked'][0]['name']} price Egypt"
        else:
            q = " ".join(x for x in [st.get("brand"), st.get("category"), " ".join(st.get("must_haves") or [])] if x) or qtext
            live_res = self.tools.search_online_stores(q, max_price=st["budget"], lang=lang)
            tools_used.append("search_online_stores")
            q_web = f"{q} price Egypt"
        _harvest_numbers(live_res, allowed)
        if live_res["status"] == "ok" and live_res["results"]:
            items = "; ".join(f"{o['title'][:45]} - {o['price_text']} ({o['store']})" for o in live_res["results"][:3])
            head = "Live online stores" if not ar else "أسعار المتاجر أونلاين الآن"
            return f"{head} ({live_res['provider']}): {items}", live_res, web_res, tools_used
        # Fallback to keyless web search if store provider is disabled
        if live_res["status"] == "disabled" and self.tools.web.enabled:
            web_res = self.tools.search_web_online(q_web, max_results=3)
            tools_used.append("search_web_online")
            _harvest_numbers(web_res, allowed)
            if web_res["status"] == "ok" and web_res["results"]:
                items = "; ".join(f"{r['title'][:50]} ({r['store']})" for r in web_res["results"][:3])
                head = "Web search results" if not ar else "نتائج البحث أونلاين"
                return f"{head}: {items}", live_res, web_res, tools_used
        return "", live_res, web_res, tools_used

    def _live_only(self, st, message, allowed, ar):
        lang = "ar" if ar else "en"
        web_res = {"status": "idle", "provider": "duckduckgo-web", "results": []}
        tools_used = []
        if st["last_picks"] and len(message.split()) <= 4:
            live_res = self.tools.live_prices_for(st["last_picks"][0], lang=lang)
            tools_used.append("live_prices_for")
            q_web = f"{self.catalog.get(st['last_picks'][0])['name']} price Egypt"
        else:
            live_res = self.tools.search_online_stores(message, max_price=st["budget"], lang=lang)
            tools_used.append("search_online_stores")
            q_web = message
        _harvest_numbers(live_res, allowed)
        if live_res["status"] == "ok" and live_res["results"]:
            head = f"Live online offers ({live_res['provider']}):" if not ar else f"عروض المتاجر أونلاين ({live_res['provider']}):"
            lines = [head] + [f"- **{o['title']}** - {o['price_text']} ({o['store']})" for o in live_res["results"][:5]]
            return "\n".join(lines), live_res, web_res, tools_used
        if self.tools.web.enabled:
            web_res = self.tools.search_web_online(q_web, max_results=5)
            tools_used.append("search_web_online")
            _harvest_numbers(web_res, allowed)
            if web_res["status"] == "ok" and web_res["results"]:
                head = "Online web results:" if not ar else "نتائج البحث أونلاين:"
                lines = [head] + [f"- **{r['title']}** ({r['store']}) — {r['snippet'][:140]}" for r in web_res["results"][:5]]
                return "\n".join(lines), live_res, web_res, tools_used
        if live_res["status"] != "ok":
            return live_res.get("message", "Live search unavailable."), live_res, web_res, tools_used
        return ("No live online offers matched your query." if not ar else "مفيش عروض أونلاين مطابقة حالياً."), live_res, web_res, tools_used
