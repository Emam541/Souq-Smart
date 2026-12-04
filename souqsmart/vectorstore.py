"""Product-level chunking + vector store (Chroma, with a NumPy fallback) + metadata-filtered retrieval."""
import uuid

import numpy as np

from .catalog import Catalog, min_price, best_offer, fmt_price

try:
    import chromadb
except Exception:  # chroma optional
    chromadb = None


def _specs_text(p):
    s = ", ".join(f"{k}: {v}" for k, v in p["specs"].items())
    return f"{p['name']} ({p['brand']}, {p['category']}). Specs - {s}. Features: {', '.join(p['tags'])}."


def _reviews_text(p):
    r = " | ".join(x["text"] for x in p["reviews"])
    return f"Customer reviews of {p['name']} (avg {p['rating']}/5): {r}"


def build_chunks(catalog: Catalog):
    """3 chunks per product (specs / description / reviews), every chunk tied to its product id."""
    chunks = []
    for p in catalog.items:
        price = min_price(p)
        o = best_offer(p)
        meta = {
            "product_id": p["id"], "category": p["category"], "brand": p["brand"],
            "price": float(price) if price is not None else -1.0,   # -1 => price unavailable
            "store": o["store"] if o else "none",
        }
        for ctype, text in (("specs", _specs_text(p)),
                            ("description", f"{p['name']}. {p['description']}"),
                            ("reviews", _reviews_text(p))):
            chunks.append({"id": f"{p['id']}::{ctype}", "text": text, "meta": {**meta, "chunk_type": ctype}})
    return chunks


def _match(meta, f):
    if f.get("category") and meta["category"] != f["category"]: return False
    if f.get("brand") and meta["brand"].lower() != f["brand"].lower(): return False
    if f.get("max_price") is not None and not (0 <= meta["price"] <= f["max_price"]): return False
    if f.get("min_price") is not None and not (meta["price"] >= f["min_price"]): return False
    return True


class VectorIndex:
    def __init__(self, catalog: Catalog, embedder, backend="auto"):
        self.catalog, self.embedder = catalog, embedder
        self.chunks = build_chunks(catalog)
        self.vecs = np.asarray(embedder.embed_documents([c["text"] for c in self.chunks]), dtype=np.float32)
        self.backend = "chroma" if (chromadb is not None and backend in ("auto", "chroma")) else "numpy"
        if self.backend == "chroma":
            client = chromadb.EphemeralClient()
            self.col = client.create_collection(f"souq_{uuid.uuid4().hex[:8]}", metadata={"hnsw:space": "cosine"})
            self.col.add(ids=[c["id"] for c in self.chunks], embeddings=self.vecs.tolist(),
                         documents=[c["text"] for c in self.chunks], metadatas=[c["meta"] for c in self.chunks])

    @staticmethod
    def _where(f):
        conds = []
        if f.get("category"): conds.append({"category": f["category"]})
        if f.get("brand"): conds.append({"brand": f["brand"]})
        if f.get("max_price") is not None:
            conds += [{"price": {"$lte": float(f["max_price"])}}, {"price": {"$gte": 0.0}}]
        if f.get("min_price") is not None: conds.append({"price": {"$gte": float(f["min_price"])}})
        return None if not conds else (conds[0] if len(conds) == 1 else {"$and": conds})

    def query(self, text, filters=None, n=60):
        """Return [(chunk, similarity)] best first, hard-filtered by metadata."""
        f = filters or {}
        q = np.asarray(self.embedder.embed_query(text), dtype=np.float32)
        if self.backend == "chroma":
            where = self._where(f)
            total = self.col.count()
            res = self.col.query(query_embeddings=[q.tolist()], n_results=min(n, total), where=where,
                                 include=["metadatas", "documents", "distances"])
            return [({"id": i, "text": d, "meta": m}, 1 - dist)
                    for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])]
        sims = self.vecs @ q
        order = np.argsort(-sims)
        out = [(self.chunks[i], float(sims[i])) for i in order if _match(self.chunks[i]["meta"], f)]
        return out[:n]

    def search_products(self, text, filters=None, k=8):
        """Aggregate chunk hits to products: score = best chunk similarity + small bonus per extra matching chunk."""
        hits = self.query(text, filters, n=min(len(self.chunks), 300))
        agg = {}
        for ch, sim in hits:
            pid = ch["meta"]["product_id"]
            a = agg.setdefault(pid, {"best": sim, "n": 0, "types": []})
            a["best"] = max(a["best"], sim); a["n"] += 1; a["types"].append(ch["meta"]["chunk_type"])
        ranked = sorted(agg.items(), key=lambda kv: -(kv[1]["best"] + 0.02 * kv[1]["n"]))
        return [(pid, a["best"] + 0.02 * a["n"], a["types"]) for pid, a in ranked[:k]]
