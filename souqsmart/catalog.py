"""Catalog access + price helpers. All prices shown anywhere come from here."""
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CATALOG_PATH = DATA_DIR / "catalog.json"
UNAVAILABLE = "unavailable"


class ProductNotFound(KeyError):
    pass


def fmt_price(p):
    return f"{int(p):,} EGP" if p is not None else UNAVAILABLE


def best_offer(product: dict):
    """Cheapest in-stock offer or None (-> price 'unavailable')."""
    live = [o for o in product.get("offers", []) if o.get("in_stock") and o.get("price_egp") is not None]
    return min(live, key=lambda o: o["price_egp"]) if live else None


def min_price(product: dict):
    o = best_offer(product)
    return o["price_egp"] if o else None


class Catalog:
    def __init__(self, path: Path = CATALOG_PATH):
        self.path = Path(path)
        self.items = json.loads(self.path.read_text(encoding="utf-8"))
        self.by_id = {p["id"]: p for p in self.items}

    def get(self, pid: str) -> dict:
        if pid not in self.by_id:
            raise ProductNotFound(pid)
        return self.by_id[pid]

    def filter(self, category=None, brand=None, max_price=None, min_price_=None, store=None, q=None):
        res = []
        for p in self.items:
            if category and p["category"] != category: continue
            if brand and p["brand"].lower() != brand.lower(): continue
            price = min_price(p)
            if max_price is not None and (price is None or price > max_price): continue
            if min_price_ is not None and (price is None or price < min_price_): continue
            if store and not any(o["store"].lower() == store.lower() and o["in_stock"] for o in p["offers"]): continue
            if q and q.lower() not in p["name"].lower(): continue
            res.append(p)
        return res

    def summary(self, p: dict) -> dict:
        o = best_offer(p)
        return {"id": p["id"], "name": p["name"], "brand": p["brand"], "category": p["category"],
                "price_egp": o["price_egp"] if o else None,
                "price_text": fmt_price(o["price_egp"] if o else None),
                "store": o["store"] if o else None, "rating": p["rating"],
                "last_updated": p["last_updated"]}
