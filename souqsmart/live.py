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
                        r"mount|cooling|fan|dock|docking|charging station|disc drive|controller|remote|lens|adapter|"
                        r"compatible with|for (?:the )?(?:ps5|ps4|playstation|xbox|iphone|ipad|galaxy|samsung|macbook|airpods)|"
                        r"جراب|سكرينة|اسكرينه|شاحن|كابل|حافظه|حامل|مروحه)\b", re.I)
_SPEC_TOKEN = re.compile(r"^\d+(gb|tb|mah|hz|mp|w|inch)$")
_ALIASES = {"ps5": "playstation 5", "ps4": "playstation 4", "xsx": "xbox series x"}


def is_relevant(query: str, title: str) -> bool:
    """Is this listing the product asked for? Every model word of the query must be in the title; specs such as
    '256gb' are ignored, so 'iphone duo 256gb' does not match 'iPhone 18 Pro Max 256GB'."""
    q = {t for t in _tokens(query) if not _SPEC_TOKEN.match(t) and t not in ("price", "egypt", "egp")}
    if not q:
        return True
    t = normalize_text(title)
    for short, long in _ALIASES.items():  # "PlayStation 5" is "ps5"
        if long in t:
            t += " " + short
    title_tokens = _tokens(t)
    # a brand is never optional: "tv 55 inch samsung" must not match an LG TV ("سامسونج" also matches "Samsung")
    if not _BRAND_CACHE:
        _BRAND_CACHE.update(_brand_words())
    brands = {tok for tok in q if tok in _BRAND_CACHE}
    for b in brands:
        canon = _BRAND_CACHE[b]
        if b not in title_tokens and not (canon and canon <= title_tokens):
            return False
    rest = q - brands
    missing = len(rest - title_tokens)
    return missing == 0 or (len(q) >= 4 and missing == 1)


def _brand_words():
    from .nlu import BRAND_ALIASES
    out = {normalize_text(a): set(_tokens(b)) for a, b in BRAND_ALIASES.items() if " " not in normalize_text(a)}
    for b in ("lg", "tcl", "toshiba", "sharp", "philips", "tefal", "tornado", "haier", "beko", "hisense", "zanussi",
              "kiriazi", "fresh", "panasonic", "bosch", "braun", "kenwood", "moulinex", "unionaire", "carrier"):
        out.setdefault(b, {b})
    # brand names used as product lines in the catalog ('iphone', 'airpods') are not required brand words
    return {k: v for k, v in out.items() if k not in ("iphone", "macbook", "airpods", "redmi", "poco", "soundcore")}


_BRAND_CACHE = {}


# search-results / category pages ("Laptops | 283+ Products | Best Prices") are not single product offers
_LISTING_PAGE = re.compile(
    r"\b\d+\+?\s*(products|items|results)\b|\bbest price offers\b|\bshop online\b|\bprice list\b"
    r"|\bbuy\b.*\bonline\b.*\||^shop\b|\bshop (now|all|the)\b|\bat (the )?best prices?\b|\bbest prices? (in|on|for)\b"
    r"|^[\w .&+-]{1,30} (store|shop)$|\bbest price [a-z]+s\b|\bonline\s*[-–|:]\s*price in egypt\b|\b(deals|offers) (in|on)\b|\blatest [a-z]+s\b"
    # plural product nouns: a category page ("Samsung 55-inch Smart TVs", "LG Washing Machines")
    r"|\b(tvs|televisions|screens|washing machines|washers|dryers|refrigerators|fridges|freezers|air fryers|airfryers"
    r"|air conditioners|microwaves|ovens|cookers|dishwashers|vacuums|vacuum cleaners|heaters|fans|blenders"
    r"|smartphones|mobile phones|mobiles|laptops|tablets|monitors|consoles|appliances|brands)\b"
    r"|تسوق|عبر الانترنت|عبر الإنترنت|اونلاين|أونلاين|افضل الاسعار|أفضل الأسعار|افضل العروض|أفضل العروض"
    r"|شاشات|تلفزيونات|غسالات|ثلاجات|تكييفات|موبايلات|لابتوبات", re.I)
# URLs of search / category pages rather than one product
_LISTING_URL = re.compile(
    r"/mlp-|/product-category/|/category/|/categories/|/catalog/?(\?|$)|/collections/[^/?#]+/?(\?|#|$)|/c/|/brand/"
    r"|/s\?|/search\b|[?&](q|k|query|keyword|text)=|/deals?(/|$)|/offers/?$|/brand-|/brands/|/product-tags?/|/tags?/", re.I)


# words single-product titles use, per kind of product: added to a broad search that found only category pages
_TITLE_HINTS = [
    (r"\b(tv|television|screen)\b|شاشه|شاشة|تلفزيون|تليفزيون", "smart led 4k built-in receiver"),
    (r"\b(washing machine|washer)\b|غساله|غسالة", "front load kg rpm"),
    (r"\b(fridge|refrigerator)\b|ثلاجه|ثلاجة|تلاجه|تلاجة", "no frost liters"),
    (r"\b(ac|air conditioner)\b|تكييف|مكيف", "split hp cool"),
    (r"\b(air ?fryer)\b|قلايه|قلاية", "liter digital"),
    (r"\b(microwave)\b|ميكرويف", "liter grill"),
    (r"\b(vacuum|vacuum cleaner)\b|مكنسه|مكنسة", "watt"),
]
# social media posts are not store offers ("TV with 6000 off!" on facebook)
_SOCIAL = re.compile(r"://(www\.|m\.|web\.)?(facebook|instagram|tiktok|youtube|twitter|x|threads|pinterest|reddit)\.com/", re.I)


def _title_hint(query: str) -> str:
    q = normalize_text(query)
    for pattern, hint in _TITLE_HINTS:
        if re.search(pattern, q):
            return hint
    return ""


def _is_listing(title: str, url: str = "") -> bool:
    """A category, search or offers page (many products, no single price) instead of one product's page."""
    if _LISTING_PAGE.search(title or "") or _LISTING_URL.search(url or ""):
        return True
    # Jumia product pages end in "-<id>.html"; anything else there is a category or campaign page
    return bool(re.search(r"jumia\.com\.eg/", url or "") and not re.search(r"-\d+\.html", url or ""))


_PRICE_IN_TEXT = re.compile(r"(?:EGP|E£|LE|جنيه|ج\.م)\s*([0-9][0-9,]*(?:\.\d+)?)|([0-9][0-9,]*(?:\.\d+)?)\s*(?:EGP|E£|LE|جنيه|ج\.م)", re.I)
# amounts that are not the product price: installments, savings, shipping thresholds
_NOT_PRICE = re.compile(r"month|monthly|/mo\b|installment|instalment|save|saving|off\b|discount|shipping|delivery|orders? over"
                        r"|cashback|from\b|starting|شهري|شهر|قسط|تقسيط|وفر|خصم|شحن", re.I)


# price-comparison / news / classifieds sites: their numbers are estimates or old, not a store's current price
_PRICE_GUIDES = ("mobile57", "pricena", "mob4me", "mobilemasr", "dubizzle", "olx", "gsmarena", "gadgets360",
                 "youm7", "masrawy", "elwatan", "arabhardware", "grokipedia", "wikipedia", "yaoota", "priceintl",
                 "arkhasfeen", "/guides/", "/guide/", "://blog.", "/blog/")  # a store's blog ("best phones for 20,000 EGP") is not an offer
_DATE_STAMP = re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2}, \d{4} · ")


def _is_price_guide(url: str) -> bool:
    u = (url or "").lower()
    return any(g in u for g in _PRICE_GUIDES)


def _own_title(title: str) -> str:
    """First title only, when ddgs glued several together ('A | 2B - TitleB...TitleC')."""
    return re.split(r"\.\.\.(?=\S)", title.strip())[0].strip()


def _own_snippet(body: str) -> str:
    """First snippet only: glued snippets from other sites start with their own 'Oct 23, 2026 · ' date stamp."""
    parts = [p.strip() for p in _DATE_STAMP.split(body.strip())]
    return next((p for p in parts if p), "")


def _snippet_price(text: str):
    """First EGP amount in a search snippet that isn't an installment, saving or shipping figure."""
    for m in _PRICE_IN_TEXT.finditer(text):
        ctx = text[max(0, m.start() - 25):m.end() + 12]
        if _NOT_PRICE.search(ctx):
            continue
        try:
            return float((m.group(1) or m.group(2)).replace(",", ""))
        except ValueError:
            continue
    return None


def _ddg_text(query: str, region: str, max_results: int, attempts: int = 2) -> list[dict]:
    """DuckDuckGo text search via `ddgs`. 'No results' is an empty list, not an error; other failures retry once."""
    from ddgs import DDGS
    for i in range(attempts):
        try:
            with DDGS() as ddgs:
                return list(ddgs.text(query, region=region, max_results=max_results) or [])
        except Exception as e:
            if "no results" in str(e).lower():
                return []
            if i == attempts - 1:
                raise
            time.sleep(0.5)
    return []


SERPER_URL = "https://google.serper.dev/search"
_GOOGLE_REDIRECT = re.compile(r"^https?://(www\.)?google\.[a-z.]+/(goto|url|aclk)\b", re.I)
_TRACKING_PARAM = re.compile(r"[?&](srsltid|utm_[a-z]+|gclid|fbclid)=[^&#]*", re.I)


def _clean_url(url: str) -> str:
    """Drop tracking parameters Google adds (srsltid, utm_*), so the same page is not read or listed twice."""
    u = _TRACKING_PARAM.sub("", url or "")
    if "?" not in u and "&" in u:
        u = u.replace("&", "?", 1)
    return u


def serper_key():
    key = os.environ.get("SERPER_API_KEY", "")
    return "" if key.startswith("your_") else key


SERPER_RESOLVE_URL = "https://google.serper.dev/resolve"


def _serper_resolve(data: dict, client=None) -> dict:
    """Swap Google's /goto redirect links for the real store URLs through Serper's /resolve (no credits).
    It can take up to ~30 s right after a search and may resolve only some links (then it sends `retryAfter`),
    so it gets a short time limit (SOUQ_SERPER_RESOLVE_TIMEOUT, default 8 s, 0 = off) and is not retried here:
    links still unresolved keep their store name from the displayed address."""
    import httpx
    limit = float(os.environ.get("SOUQ_SERPER_RESOLVE_TIMEOUT", 8))
    if limit <= 0:
        return data
    c = client or httpx.Client(timeout=limit)
    try:
        r = c.post(SERPER_RESOLVE_URL, headers={"X-API-KEY": serper_key()}, json=data, timeout=limit)
        resolved = r.json() if r.status_code == 200 else None
    except Exception:
        resolved = None
    finally:
        if client is None:
            c.close()
    if not isinstance(resolved, dict) or not isinstance(resolved.get("organic"), list):
        return data
    return resolved


def _serper_text(query: str, region: str, max_results: int, client=None) -> list[dict]:
    """Google results through Serper.dev (1 credit per search, up to 10 results), in the same shape as `ddgs`."""
    import httpx
    gl, hl = ("eg", "ar") if region.endswith("-ar") or region.startswith("xa-ar") else ("eg", "en")
    body = {"q": query, "gl": gl, "hl": hl, "num": min(int(max_results), 10)}
    c = client or httpx.Client(timeout=float(os.environ.get("SOUQ_LIVE_TIMEOUT", 20)))
    try:
        r = c.post(SERPER_URL, headers={"X-API-KEY": serper_key()}, json=body)
        data = r.json()
    finally:
        if client is None:
            c.close()
    if r.status_code != 200:
        raise RuntimeError(f"Serper error {r.status_code}: {str(data.get('message', ''))[:120]}")
    if any(_GOOGLE_REDIRECT.search(it.get("link") or "") for it in data.get("organic") or []):
        data = _serper_resolve(data, client)
    out = []
    for it in data.get("organic") or []:
        row = {"title": it.get("title") or "", "href": it.get("link") or "", "body": it.get("snippet") or ""}
        # Google sometimes hands out encrypted /goto redirect links; the shown address still names the store
        m = re.match(r"https?://[^\s›/]+", it.get("displayedLink") or "")
        if m and _GOOGLE_REDIRECT.search(row["href"]):
            row["site"] = m.group(0)
        out.append(row)
    return out


def web_text(query: str, region: str = "eg-en", max_results: int = 8) -> list[dict]:
    """Web search used by the store search and the web_search tool: Serper (Google) when SERPER_API_KEY is set,
    otherwise free DuckDuckGo. If Serper fails (credits used up, network), DuckDuckGo is tried instead."""
    if serper_key():
        try:
            return _serper_text(query, region, max_results)
        except Exception:
            pass
    return _ddg_text(query, region=region, max_results=max_results)


def web_engine() -> str:
    return "serper" if serper_key() else "duckduckgo"


def _now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _store_name(source: str) -> str:
    s = (source or "").lower()
    for k, v in KNOWN_STORES.items():
        if k in s:
            return v
    return source or "unknown"


def _site_name(url: str, title: str = "") -> str:
    """Known store name, else the bare domain ('games2egypt.com'), never the whole URL."""
    known = _store_name(url or title)
    if known in KNOWN_STORES.values():
        return known
    m = re.match(r"^https?://(?:www\.)?([^/]+)", url or "")
    return m.group(1) if m else "Web"


# ------------------------------------------------------------------ store product pages
_LD_JSON = re.compile(r'<script[^>]+application/ld\+json[^>]*>(.*?)</script>', re.S | re.I)
_META_PRICE = re.compile(r'<meta[^>]+(?:property|name|itemprop)="(?:product:price:amount|og:price:amount|price)"[^>]*'
                         r'content="([\d.,]+)"', re.I)
_META_CURRENCY = re.compile(r'<meta[^>]+(?:property|name|itemprop)="(?:product:price:currency|og:price:currency|priceCurrency)"'
                            r'[^>]*content="([A-Za-z]{3})"', re.I)


def _to_float(v):
    try:
        return float(str(v).replace(",", ""))
    except (TypeError, ValueError):
        return None


def _ld_products(node):
    """Yield every schema.org Product object inside a JSON-LD block (plain, list or @graph)."""
    if isinstance(node, list):
        for x in node:
            yield from _ld_products(x)
    elif isinstance(node, dict):
        t = node.get("@type")
        if t == "Product" or (isinstance(t, list) and "Product" in t):
            yield node
        for k in ("@graph", "mainEntity", "itemListElement"):
            if k in node:
                yield from _ld_products(node[k])


def parse_page_price(html: str) -> dict | None:
    """Current price from a product page: schema.org Product offers first, then product:price meta tags.
    Returns {"price_egp", "in_stock", "name"} or None. Only EGP (or unlabelled) prices are trusted."""
    for blk in _LD_JSON.findall(html or ""):
        try:
            data = json.loads(blk.strip())
        except ValueError:
            continue
        for prod in _ld_products(data):
            offers = prod.get("offers")
            for off in (offers if isinstance(offers, list) else [offers]):
                if not isinstance(off, dict):
                    continue
                cur = (off.get("priceCurrency") or "EGP").upper()
                price = _to_float(off.get("price") if off.get("price") is not None else off.get("lowPrice"))
                if price and cur == "EGP":
                    avail = str(off.get("availability") or "")
                    return {"price_egp": price, "in_stock": "OutOfStock" not in avail and "SoldOut" not in avail,
                            "name": prod.get("name")}
    m = _META_PRICE.search(html or "")
    if m:
        cur = _META_CURRENCY.search(html)
        if not cur or cur.group(1).upper() == "EGP":
            price = _to_float(m.group(1))
            if price:
                return {"price_egp": price, "in_stock": True, "name": None}
    return None


class StorePages:
    """Reads a product's current price from the store's own product page (2B, Jumia, B.TECH, ...).

    Polite by design: only known Egyptian store domains, robots.txt is checked and obeyed per host (Amazon.eg
    disallows bots, Noon blocks them, so both are skipped), a few pages per query, short timeouts, cached results.
    Turn off with SOUQ_READ_STORE_PAGES=0."""
    UA = "Mozilla/5.0 (compatible; SouqSmartBot/1.0; price check)"
    STORE_HOSTS = ("2b.com.eg", "jumia.com.eg", "btech.com", "raya.com", "rayashop.com", "dubaiphone.net",
                   "select-egypt.com", "carrefouregypt.com", "elarabygroup.com", "tradeline-stores.com")
    SKIP_HOSTS = ("amazon.", "noon.com")

    def __init__(self, fetch=None, timeout=None, ttl=None, enabled=None):
        self._fetch = fetch  # injectable callable(url) -> html for tests
        self.timeout = float(timeout or os.environ.get("SOUQ_PAGE_TIMEOUT", 6))
        self.ttl = float(ttl if ttl is not None else os.environ.get("SOUQ_LIVE_TTL", 900))
        self.enabled = (os.environ.get("SOUQ_READ_STORE_PAGES", "1") != "0") if enabled is None else enabled
        self._cache, self._robots, self._lock = {}, {}, threading.Lock()

    def can_read(self, url: str) -> bool:
        host = (re.match(r"^https?://(?:www\.)?([^/]+)", url or "") or [None, ""])[1].lower()
        return (self.enabled and bool(host) and any(host.endswith(h) for h in self.STORE_HOSTS)
                and not any(s in host for s in self.SKIP_HOSTS))

    def _get(self, url):
        if self._fetch is not None:
            return self._fetch(url)
        import httpx
        r = httpx.get(url, headers={"User-Agent": self.UA, "Accept-Language": "en"}, timeout=self.timeout,
                      follow_redirects=True)
        r.raise_for_status()
        return r.text

    def _allowed_by_robots(self, url: str) -> bool:
        if self._fetch is not None:
            return True
        import urllib.robotparser
        root = re.match(r"^https?://[^/]+", url).group(0)
        with self._lock:
            parser = self._robots.get(root)
        if parser is None:
            parser = urllib.robotparser.RobotFileParser()
            try:
                parser.parse(self._get(root + "/robots.txt").splitlines())
            except Exception:
                parser = False  # robots.txt unreachable -> don't read that store
            with self._lock:
                self._robots[root] = parser
        return bool(parser) and parser.can_fetch(self.UA, url)

    def price(self, url: str) -> dict | None:
        """Price info for one product page, or None (not a store page, disallowed, failed, or no price on it)."""
        if not self.can_read(url):
            return None
        with self._lock:
            hit = self._cache.get(url)
        if hit and hit[0] > time.time():
            return hit[1]
        info = None
        try:
            if self._allowed_by_robots(url):
                info = parse_page_price(self._get(url))
        except Exception:
            info = None
        with self._lock:
            self._cache[url] = (time.time() + self.ttl, info)
        return info

    def prices(self, urls: list[str], max_pages: int = 4) -> dict:
        """Read several pages in parallel; returns {url: info} for the ones that gave a price."""
        from concurrent.futures import ThreadPoolExecutor
        todo = [u for u in dict.fromkeys(urls) if self.can_read(u)][:max_pages]
        if not todo:
            return {}
        with ThreadPoolExecutor(max_workers=len(todo)) as ex:
            return {u: info for u, info in zip(todo, ex.map(self.price, todo)) if info}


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
def parse_google_organic(payload: dict) -> list[dict]:
    """SerpApi google (web) JSON -> offers from organic results that carry an EGP price in their rich snippet."""
    out = []
    for it in payload.get("organic_results") or []:
        rs = it.get("rich_snippet") or {}
        ext = {}
        for part in ("bottom", "top"):
            ext = (rs.get(part) or {}).get("detected_extensions") or {}
            if ext.get("price"):
                break
        price, cur = ext.get("price"), str(ext.get("currency") or "")
        title, link = (it.get("title") or "").strip(), it.get("link") or ""
        if not title or not price or "EGP" not in cur.upper() or _is_listing(title, link):
            continue
        extensions = " ".join(str(x) for x in (rs.get("bottom") or {}).get("extensions") or [])
        if re.search(r"out of stock|sold out|غير متوفر|نفذ", extensions, re.I):
            continue
        guide = _is_price_guide(link)
        out.append({"title": title, "store": _site_name(link, it.get("source") or "") + (" (price guide)" if guide else ""),
                    "price_egp": round(float(price), 2), "price_text": f"{int(round(float(price))):,} EGP", "url": link,
                    "source_type": "price_guide" if guide else "store", "price_source": "google listing",
                    "rating": None, "reviews": None, "thumbnail": None, "is_accessory": bool(_ACCESSORY.search(title))})
    return out


def parse_serpapi_amazon(payload: dict) -> list[dict]:
    """SerpApi amazon engine JSON (amazon.eg) -> offers in EGP."""
    out = []
    for it in payload.get("organic_results") or []:
        title = (it.get("title") or "").strip()
        price = it.get("extracted_price")
        if price is None:
            price = _egp_price({"price": it.get("price")}) if "EGP" in str(it.get("price") or "").upper() else None
        if not title or not price:
            continue
        out.append({"title": title, "store": "Amazon.eg", "price_egp": round(float(price), 2),
                    "price_text": f"{int(round(float(price))):,} EGP", "url": it.get("link_clean") or it.get("link"),
                    "source_type": "store", "price_source": "amazon.eg search", "rating": it.get("rating"),
                    "reviews": it.get("reviews"), "thumbnail": it.get("thumbnail"),
                    "is_accessory": bool(_ACCESSORY.search(title))})
    return out


class SerpApiProvider:
    """Live Egyptian store prices through SerpApi.

    Google Shopping is not offered for Egypt (`gl=eg` is rejected), so this uses two SerpApi engines instead:
      1. Google web search for Egypt (`gl=eg`): store results with an EGP price in their rich snippet
         (B.TECH, 2B, Noon, Jumia and smaller Egyptian shops);
      2. SerpApi's Amazon engine on amazon.eg (set SOUQ_SERPAPI_AMAZON=0 to skip it and save quota).
    Each search therefore costs up to 2 SerpApi searches (results are cached for SOUQ_LIVE_TTL)."""
    name = "serpapi-google-eg"

    def __init__(self, api_key=None, timeout=None, client=None, amazon=None):
        self.api_key = api_key or os.environ.get("SERPAPI_KEY")
        self.timeout = float(timeout or os.environ.get("SOUQ_LIVE_TIMEOUT", 15))
        self._client = client  # injectable httpx.Client (tests)
        self.amazon = (os.environ.get("SOUQ_SERPAPI_AMAZON", "1") != "0") if amazon is None else amazon

    @property
    def enabled(self):
        return bool(self.api_key and not str(self.api_key).startswith("your_"))

    def _call(self, params: dict) -> dict:
        import httpx
        client = self._client or httpx.Client(timeout=self.timeout)
        try:
            r = client.get(SERPAPI_URL, params={**params, "api_key": self.api_key})
            data = r.json()
        finally:
            if self._client is None:
                client.close()
        if r.status_code != 200 or data.get("error"):
            raise RuntimeError(data.get("error") or f"HTTP {r.status_code}")
        return data

    def search(self, query: str, lang: str = "en") -> list[dict]:
        google = self._call({"engine": "google", "q": f"{query} price", "gl": "eg", "google_domain": "google.com.eg",
                             "hl": "ar" if lang == "ar" else "en", "num": 20})
        offers = parse_serpapi(google) + parse_google_organic(google)  # inline shopping blocks, if Google shows any
        if self.amazon:
            try:
                offers += parse_serpapi_amazon(self._call({"engine": "amazon", "k": query, "amazon_domain": "amazon.eg"}))
            except Exception:
                pass  # Amazon is a bonus; the Google results still stand
        # keep listings that are actually this product (Amazon returns related items such as other phones)
        relevant = [o for o in offers if is_relevant(query, o["title"])]
        seen, out = set(), []
        for o in relevant:
            key = (o["store"], o["price_egp"])
            if key not in seen:
                seen.add(key)
                out.append(o)
        return out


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


    def __init__(self, backend=None, pages=None):
        self._backend = backend  # injectable callable(query, max_results) for tests
        # reads real prices from store product pages; off by default when a fake search backend is injected
        self.pages = pages if pages is not None else (StorePages() if backend is None else None)

    @property
    def name(self):
        return "duckduckgo-eg" if self._backend is not None or not serper_key() else "serper-google-eg"

    @property
    def enabled(self):
        if self._backend is not None or serper_key():
            return True
        import importlib.util
        return bool(importlib.util.find_spec("ddgs"))

    def _raw_search(self, query: str, max_results: int = 8) -> list[dict]:
        if self._backend is not None:
            return self._backend(query, max_results)
        return web_text(query, region="eg-en", max_results=max_results)

    def search(self, query: str, lang: str = "en") -> list[dict]:
        # Google (Serper) gives real links only for plain searches: `site:`, OR and brackets turn most into redirects
        google = self._backend is None and bool(serper_key())
        q = f"{query} price in egypt" if google else f"{query} price EGP Egypt (jumia OR noon OR amazon.eg OR btech OR 2b)"
        raw = self._raw_search(q, max_results=10)
        if self.pages and self.pages.enabled:
            # a second search aimed at stores whose product pages we can read, so their real prices show up
            try:
                extra = self._raw_search(f"{query} jumia 2b btech" if google else
                                         f"{query} site:2b.com.eg OR site:jumia.com.eg OR site:btech.com",
                                         max_results=10 if google else 6)
            except Exception:
                extra = []
            raw = extra + raw  # store-site results first, so their pages are the ones read
        out = self._offers(query, raw)
        hint = _title_hint(query) if google and self.pages and self.pages.enabled else ""
        if hint and sum(o["source_type"] == "store" for o in out) < 2:
            # a broad search ("tv 55 inch") finds mostly category pages, or the products it finds are sold out:
            # search again with the words product titles use ("smart led 4k built-in receiver"), which brings up
            # single products (1 more credit; pages already read come from the cache)
            try:
                out = self._offers(query, self._raw_search(f"{query} {hint}", max_results=10) + raw)
            except Exception:
                pass
        return out

    def _offers(self, query: str, raw: list[dict]) -> list[dict]:
        """Search results -> offers: drop category pages, other products and social posts, read store pages."""
        rows, hrefs = [], set()
        for it in raw:
            href = _clean_url(it.get("href") or it.get("link") or "")
            # ddgs sometimes glues several results into one: keep only the part that belongs to this URL
            title = _own_title(it.get("title") or "")
            body = _own_snippet(it.get("body") or it.get("snippet") or "")
            site = it.get("site") or ""  # the store behind a Google redirect link (Serper's displayed address)
            if not href or href in hrefs or _SOCIAL.search(href) or (_GOOGLE_REDIRECT.search(href) and not site):
                continue  # a redirect that doesn't say which store it leads to
            hrefs.add(href)
            if title and not _is_listing(title, href) and is_relevant(query, title):
                rows.append((title, href, _snippet_price(f"{title} {body}"), site or href))
        # the store's own product page is the real price: read it for store results (snippet prices are often stale).
        # Only results that look like the product asked for get here, so category pages don't use up the reads.
        page = self.pages.prices([h for _, h, _, _ in rows], max_pages=6) if self.pages else {}
        out, seen = [], set()
        for title, href, snippet_price, store_url in rows:
            info = page.get(href)
            if info and not info["in_stock"]:
                continue
            price = info["price_egp"] if info else snippet_price
            if price is None or price < 200 or price > 500000:
                continue
            if info and info.get("name"):
                title = re.sub(r"\s+", " ", info["name"]).strip()  # the store's own product name beats a glued title
            store = _site_name(store_url, title)
            guide = _is_price_guide(store_url)
            key = (normalize_text(title), store, price)
            if key in seen:
                continue
            seen.add(key)
            out.append({"title": title, "store": store + (" (price guide)" if guide else ""), "price_egp": round(price, 2),
                        "price_text": f"{int(round(price)):,} EGP", "url": href,
                        "source_type": "price_guide" if guide else "store",
                        "price_source": "store page" if info else "search snippet",
                        "rating": None, "reviews": None, "thumbnail": None,
                        "is_accessory": bool(_ACCESSORY.search(title))})
        checked = {o["store"] for o in out if o["price_source"] == "store page"}
        # a store whose own page was read: its older search-text prices would only contradict that
        return [o for o in out if o["price_source"] == "store page" or o["store"] not in checked]


class WebSearch:
    """General online web search tool (specs, reviews, Egyptian store pages) via DuckDuckGo (`ddgs`) with TTL cache."""
    def __init__(self, backend=None, ttl=None):
        self._backend = backend
        self.ttl = float(ttl if ttl is not None else os.environ.get("SOUQ_LIVE_TTL", 900))
        self._cache, self._lock = {}, threading.Lock()
        self.calls = self.cache_hits = self.errors = 0

    @property
    def enabled(self):
        if self._backend is not None or serper_key():
            return True
        import importlib.util
        return bool(importlib.util.find_spec("ddgs"))

    def search(self, query: str, region: str = "eg-en", max_results: int = 5) -> dict:
        engine = "duckduckgo" if self._backend is not None else web_engine()
        base = {"query": query, "provider": f"{engine}-web", "results": []}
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
                raw = web_text(query, region=region, max_results=max_results)
            self.calls += 1
            res = [{"title": _own_title(r.get("title") or ""),
                    "snippet": _own_snippet(r.get("body") or r.get("snippet") or "")[:320],
                    "url": r.get("href") or r.get("link") or "",
                    # a Google redirect link is named after the store it leads to (Serper's displayed address)
                    "store": _site_name(r.get("site") or r.get("href") or r.get("link") or "", r.get("title") or "")
                    + (" (price guide)" if _is_price_guide(r.get("site") or r.get("href") or r.get("link") or "") else "")}
                   for r in raw if r.get("title")]
            fetched_at = _now_iso()
            with self._lock:
                self._cache[key] = (time.time() + self.ttl, res, fetched_at)
            return {**base, "status": "ok", "cached": False, "fetched_at": fetched_at,
                    "fetch_ms": round((time.perf_counter() - t0) * 1000, 1), "results": res}
        except Exception as e:
            self.errors += 1
            return {**base, "status": "error", "message": f"Online web search failed ({type(e).__name__})."}


class CombinedProvider:
    """SerpApi for coverage (Noon, Amazon.eg, many shops) + the stores' own product pages for accuracy.

    1. SerpApi (Google Egypt + Amazon.eg) and a DuckDuckGo store search run at the same time.
    2. SerpApi listings from stores whose pages we may read (Jumia, 2B, B.TECH, ...) get their price checked on that
       page: Google's price can be days old, the page's price is the current one. Sold-out listings are dropped.
    3. Those stores, when SerpApi missed them, are added from the DuckDuckGo search (only with a price read from
       their own page, never a snippet guess). Set SOUQ_FILL_STORES=0 to skip this step and its search.
    Costs no extra SerpApi searches; page reads are cached for SOUQ_LIVE_TTL."""
    name = "serpapi+store-pages"

    def __init__(self, serp=None, ddg=None, pages=None, fill=None):
        self.pages = pages or StorePages()
        self.serp = serp or SerpApiProvider()
        self.fill = (os.environ.get("SOUQ_FILL_STORES", "1") != "0") if fill is None else fill
        self.ddg = ddg if ddg is not None else (DuckDuckGoProvider(pages=self.pages) if self.fill else None)

    @property
    def enabled(self):
        return self.serp.enabled

    def search(self, query: str, lang: str = "en") -> list[dict]:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as ex:
            serp_job = ex.submit(self.serp.search, query, lang)
            ddg_job = ex.submit(self.ddg.search, query, lang) if (self.ddg and getattr(self.ddg, "enabled", False)) else None
            serp_error = None
            try:
                offers = serp_job.result()
            except Exception as e:
                if ddg_job is None:
                    raise
                serp_error, offers = e, []  # SerpApi failed (quota, network): the store-page results below still stand
            try:
                extra = ddg_job.result() if ddg_job else []
            except Exception:
                extra = []
        # 2) check SerpApi prices on the store's own page
        page = self.pages.prices([o["url"] for o in offers if o.get("url")], max_pages=4) if self.pages.enabled else {}
        checked = []
        for o in offers:
            info = page.get(o.get("url"))
            if info:
                if not info["in_stock"]:
                    continue
                o = {**o, "price_egp": round(info["price_egp"], 2), "price_text": f"{int(round(info['price_egp'])):,} EGP",
                     "price_source": "store page", "listed_price_egp": o["price_egp"]}
            checked.append(o)
        # 3) add readable stores SerpApi missed (store-page prices only)
        have = {o["store"] for o in checked}
        for o in extra:
            if o.get("price_source") == "store page" and o["store"] not in have and is_relevant(query, o["title"]):
                checked.append(o)
                have.add(o["store"])
        if serp_error is not None and not checked:
            raise serp_error  # nothing to show: report SerpApi's error instead of "no offers"
        return checked


def get_provider():
    mode = os.environ.get("SOUQ_LIVE_PROVIDER", "auto").lower()  # auto: SerpApi with a key, else free DuckDuckGo
    if mode == "fixture":
        return FixtureProvider()
    if mode == "ddg":
        return DuckDuckGoProvider()
    if mode == "auto":
        serp = SerpApiProvider()
        return CombinedProvider(serp=serp) if serp.enabled else DuckDuckGoProvider()
    return CombinedProvider()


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
        # prices read from a store's own page first, then other store results, then price-guide estimates
        res.sort(key=lambda o: (o.get("source_type") == "price_guide", o.get("price_source") != "store page", o["price_egp"]))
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
