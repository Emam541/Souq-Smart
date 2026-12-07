"""Query understanding: Arabic/English normalisation + budget / brand / category / must-have extraction."""
import re

AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_TASHKEEL = re.compile(r"[\u064B-\u0652\u0640]")


def normalize_text(text: str) -> str:
    """Lowercase, Arabic digits -> ASCII, strip diacritics, unify alef/ya/ta-marbuta."""
    t = (text or "").translate(AR_DIGITS).lower()
    t = _TASHKEEL.sub("", t)
    t = re.sub("[إأآ]", "ا", t).replace("ى", "ي").replace("ة", "ه")
    t = t.replace("،", " ").replace("؟", " ")
    return re.sub(r"\s+", " ", t).strip()


def _n(words):
    return [normalize_text(w) for w in words]


CATEGORY_WORDS = {
    "phone": _n(["phone", "phones", "smartphone", "mobile", "iphone", "موبايل", "موبايلات", "تليفون", "هاتف", "فون", "ايفون"]),
    "laptop": _n(["laptop", "laptops", "notebook", "macbook", "لابتوب", "لاب توب", "لاب", "كمبيوتر محمول", "ماك بوك"]),
    "headphones": _n(["headphone", "headphones", "earbuds", "earphones", "headset", "airpods", "سماعه", "سماعات", "ايربودز"]),
}
BRAND_ALIASES = {  # normalised alias -> canonical brand in catalog
    "samsung": "Samsung", "سامسونج": "Samsung", "سامسونغ": "Samsung",
    "xiaomi": "Xiaomi", "شاومي": "Xiaomi", "redmi": "Xiaomi", "poco": "Xiaomi", "ريدمي": "Xiaomi",
    "oppo": "Oppo", "اوبو": "Oppo", "realme": "Realme", "ريلمي": "Realme",
    "infinix": "Infinix", "انفينكس": "Infinix", "honor": "Honor", "هونر": "Honor",
    "apple": "Apple", "ابل": "Apple", "iphone": "Apple", "ايفون": "Apple", "macbook": "Apple", "airpods": "Apple",
    "lenovo": "Lenovo", "لينوفو": "Lenovo", "hp": "HP", "اتش بي": "HP", "dell": "Dell", "ديل": "Dell",
    "asus": "Asus", "اسوس": "Asus", "acer": "Acer", "ايسر": "Acer",
    "anker": "Anker Soundcore", "soundcore": "Anker Soundcore", "انكر": "Anker Soundcore",
    "jbl": "JBL", "جي بي ال": "JBL", "sony": "Sony", "سوني": "Sony",
}
MUST_HAVE_WORDS = {
    "5g": _n(["5g"]),
    "anc": _n(["noise cancelling", "noise canceling", "anc", "عزل", "عازل"]),
    "gaming": _n(["gaming", "games", "gamer", "جيمنج", "جيمينج", "العاب", "جيمر"]),
    "oled": _n(["oled", "amoled", "اوليد"]),
    "long_battery": _n(["long battery", "battery life", "good battery", "بطاريه قويه", "بطاريه تعيش", "بطاريه كبيره", "بطاريه"]),
    "good_camera": _n(["camera", "كاميرا", "تصوير"]),
    "light": _n(["lightweight", "light weight", "portable", "خفيف"]),
    "multitasking": _n(["multitasking", "16gb ram", "16 gb ram"]),
    "earbuds": _n(["earbuds", "airpods", "true wireless", "ايربودز"]),
    "ios": _n(["ios", "iphone", "ايفون"]),
}
INTENT_WORDS = {
    "reviews": _n(["review", "reviews", "ratings", "what do people say", "تقييم", "تقييمات", "اراء", "رايك", "مراجعات"]),
    "show_list": _n(["my list", "shopping list", "my basket", "show list", "قائمتي", "قايمتي", "ليستة"]),
    "add": _n(["add it", "add this", "add to my list", "add to list", "ضيفه", "ضيف", "اضيفه", "اضف"]),
    "clear": _n(["clear list", "clear my list", "reset", "start over", "new search", "امسح", "ابدا من جديد"]),
    "live": _n(["live", "online", "live price", "live prices", "search online", "online stores", "current price", "اونلاين", "أونلاين", "لايف", "سعر السوق", "الاسعار الحاليه"]),
    "greeting": _n([
        "hi", "hello", "hey", "hiya", "howdy", "greetings", "yo", "sup",
        "good morning", "good afternoon", "good evening", "whats up", "what's up",
        "how are you", "how are you doing", "how r u", "hows it going", "how's it going", "how do you do",
        "how is your day", "hows your day", "nice to meet you", "pleased to meet you",
        "salam", "ahlan", "marhaba", "ezayak",
        "اهلا", "اهلين", "مرحبا", "سلام", "السلام عليكم", "ازيك", "ازيكم", "تشرفت",
        "عامل ايه", "عامله ايه", "اخبارك", "اخبارك ايه", "صباح الخير", "مساء الخير", "هاي", "هلو",
    ]),
    "about": _n([
        "who are you", "what are you", "what can you do", "what do you do", "how can you help",
        "whats your name", "what's your name", "what is your name", "your name",
        "who made you", "who created you", "tell me about yourself",
        "are you a bot", "are you an ai", "are you ai", "are you human", "are you real",
        "how do you work", "how does this work", "help", "help me",
        "انت مين", "اسمك ايه", "انت اسمك ايه", "مين عملك", "انت روبوت", "انت ذكاء اصطناعي",
        "بتعمل ايه", "تقدر تعمل ايه", "تساعدني في ايه", "بتشتغل ازاي", "ازاي استخدمك", "مساعده", "ساعدني",
    ]),
    "thanks": _n([
        "thank you", "thanks", "thx", "ty", "appreciate it", "that helps", "very helpful", "great job",
        "شكرا", "متشكر", "تسلم", "يعطيك العافيه", "عاش",
    ]),
    "goodbye": _n([
        "bye", "goodbye", "see you", "see ya", "good night", "take care",
        "مع السلامه", "باي", "تصبح على خير",
    ]),
    "ack": _n([
        "ok", "okay", "sure", "cool", "nice", "great", "awesome", "alright", "got it", "i see",
        "تمام", "ماشي", "طيب", "كويس", "حلو", "جميل", "اوك", "اوكي", "فهمت",
    ]),
}
# words that point back at the products already shown ("is IT good?", "which ONE", "فيه", "ده")
REFERENCE_WORDS = _n(["it", "this", "that", "these", "those", "them", "this one", "that one", "which one", "the first",
                      "the second", "the best one", "فيه", "ده", "دي", "دول", "الاول", "التاني", "انهي", "اني واحد"])
COMPARE_WORDS = _n(["which", "difference", "compare", "vs", "versus", "better", "best one", "الفرق", "قارن", "انهي", "احسن", "افضل"])
QUESTION_START = re.compile(r"^(is|are|does|do|has|have|can|will|how|what|why|هل|ايه|امتي|ازاي|كام)\b")
BUDGET_CUES = _n(["under", "below", "max", "up to", "budget", "within", "less than", "around", "about", "range", "in range", "حدود", "اقل من", "ميزانيتي",
                  "ميزانيه", "بحد اقصي", "تحت", "لحد", "حوالي", "رينج", "total", "اجمالي", "مجموع"])
RANGE_CUES = _n(["in range", "range", "around", "about", "approx", "approximately", "roughly", "في حدود", "رينج", "حوالي", "قرابه"])
_NUM = r"(\d+(?:[.,]\d+)?)\s*(k|الف|الاف|ألف|آلاف)?"


def _to_number(num: str, mult: str | None) -> float:
    v = float(num.replace(",", "")) if re.fullmatch(r"\d{1,3}(,\d{3})+", num) else float(num.replace(",", "."))
    if mult:
        v *= 1000
    return v


def extract_budget(norm: str):
    """Return budget in EGP or None. Handles '15k', '15000', 'حدود 15 الف', '15,000 جنيه'."""
    # drop RAM/storage/battery numbers so '8gb' / '5000mah' are not read as prices
    cleaned = re.sub(r"\d+(?:\.\d+)?\s*(gb|tb|mah|hz|mp|wh|inch|inches|kg|kilo|liters?|litres?|hp|feet|ft|جيجا|جيجابايت|ميجا|كيلو|لتر|حصان|بوصه|بوصة|قدم)(?![a-z])", " ", norm)
    cands = []
    for m in re.finditer(_NUM, cleaned):
        mult = m.group(2)
        try:
            val = _to_number(m.group(1), mult)
        except ValueError:
            continue
        near_cue = any(c in cleaned[max(0, m.start() - 20):m.start()] for c in BUDGET_CUES)
        has_cur = bool(re.match(r"\s*(egp|le|l\.e|جنيه|ج\b)", cleaned[m.end():m.end() + 8]))
        if not (mult or has_cur) and 1990 <= val <= 2035 and float(val).is_integer():
            continue  # a bare year ("what about 2024 models") is not a budget, even after a cue word like "about"
        if val >= 300 and (mult or near_cue or has_cur or val >= 1000):
            cands.append((near_cue or has_cur or bool(mult), val))
    if not cands:
        return None
    cands.sort(key=lambda c: not c[0])
    return cands[0][1]


def _find(norm, words):
    for w in words:
        if re.search(r"[\u0600-\u06ff]", w):
            # Arabic attaches prefixes (و ف ب ل ك ال) and suffixes (ه ها ات ...): allow those, but require a real word
            # boundary otherwise - plain substring matching made "البديل"/"موديل" match "ديل" (Dell).
            pat = (r"(?<![\u0600-\u06ff])(?:و|ف|ب|ل|ك)?(?:ال|لل)?" + re.escape(w)
                   + r"(?:ه|ها|هم|ات|ين|ك|ي)?(?![\u0600-\u06ff])")
            if re.search(pat, norm):
                return True
        elif re.search(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])", norm):
            return True
    return False


def parse_query(text: str) -> dict:
    """Extract structured intent from one user message."""
    norm = normalize_text(text)
    out = {"norm": norm, "categories": [], "budget": extract_budget(norm), "brand": None, "must_haves": [], "intents": []}
    for cat, words in CATEGORY_WORDS.items():
        if _find(norm, words):
            out["categories"].append(cat)
    for alias, brand in BRAND_ALIASES.items():
        if _find(norm, [alias]):
            out["brand"] = brand
            break
    for tag, words in MUST_HAVE_WORDS.items():
        if _find(norm, words):
            out["must_haves"].append(tag)
    if "earbuds" in out["must_haves"] and "headphones" not in out["categories"]:
        out["categories"].append("headphones")
    for intent, words in INTENT_WORDS.items():
        if _find(norm, words):
            out["intents"].append(intent)
    out["is_total_budget"] = _find(norm, _n(["total", "اجمالي", "مجموع", "all together", "في المجموع"]))
    out["is_range_budget"] = bool(out["budget"]) and _find(norm, RANGE_CUES)
    out["refers_back"] = _find(norm, REFERENCE_WORDS)
    out["asks_compare"] = _find(norm, COMPARE_WORDS)
    out["is_question"] = bool(QUESTION_START.match(norm)) or norm.endswith("?")
    return out
