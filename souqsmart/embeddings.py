"""Multilingual embedders.

Order of preference (env SOUQ_EMBEDDER = auto | e5 | hash):
  1. intfloat/multilingual-e5-small via sentence-transformers (real multilingual semantic model)
  2. HashEmbedder - offline fallback: hashed word + char n-gram vectors with a small
     Arabic->English concept map, so Arabic and English queries land in the same space.
"""
import os
import re
import zlib

import numpy as np

from .nlu import normalize_text, _n

E5_MODEL = os.environ.get("SOUQ_E5_MODEL", "intfloat/multilingual-e5-small")

CONCEPTS = {  # normalised arabic/franco word -> english concept token
    **{w: "phone" for w in _n(["موبايل", "موبايلات", "تليفون", "هاتف", "فون", "smartphone", "mobile"])},
    **{w: "laptop" for w in _n(["لابتوب", "لاب", "notebook", "كمبيوتر"])},
    **{w: "headphones" for w in _n(["سماعه", "سماعات", "ايربودز", "headset", "earbuds", "earphones"])},
    **{w: "battery" for w in _n(["بطاريه", "بطارية"])},
    **{w: "screen" for w in _n(["شاشه", "شاشة"])},
    **{w: "camera" for w in _n(["كاميرا", "تصوير"])},
    **{w: "gaming" for w in _n(["العاب", "جيمنج", "جيمينج", "جيمر", "games"])},
    **{w: "noise cancelling" for w in _n(["عزل", "عازل", "anc"])},
    **{w: "cheap" for w in _n(["رخيص", "اقتصادي", "اقتصاديه", "سعر حلو"])},
    **{w: "good" for w in _n(["ممتاز", "حلو", "جيد", "كويس"])},
    **{w: "samsung" for w in _n(["سامسونج", "سامسونغ"])},
    **{w: "xiaomi" for w in _n(["شاومي", "ريدمي"])},
    **{w: "apple" for w in _n(["ابل", "ايفون"])},
    **{w: "lenovo" for w in _n(["لينوفو"])}, **{w: "dell" for w in _n(["ديل"])},
    **{w: "asus" for w in _n(["اسوس"])}, **{w: "acer" for w in _n(["ايسر"])},
}


class HashEmbedder:
    name = "hash-ngram-bilingual"
    dim = 768

    def _vec(self, text):
        toks = re.findall(r"[a-z0-9]+|[\u0600-\u06ff]+", normalize_text(text))
        toks = [CONCEPTS.get(t, t) for t in toks]
        # re-split multiword concepts
        toks = [x for t in toks for x in t.split()]
        v = np.zeros(self.dim, dtype=np.float32)
        for t in toks:
            for feat, w in [(t, 1.0)] + [(f"#{t[i:i+3]}", 0.35) for i in range(max(1, len(t) - 2))]:
                h = zlib.crc32(feat.encode())
                v[h % self.dim] += w * (1 if (h >> 16) & 1 else -1)
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts):
        return np.vstack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


class E5Embedder:
    def __init__(self, local_only=True):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(E5_MODEL, local_files_only=local_only)
        self.name = E5_MODEL

    def embed_documents(self, texts):
        return self.model.encode([f"passage: {t}" for t in texts], normalize_embeddings=True, show_progress_bar=False)

    def embed_query(self, text):
        return self.model.encode([f"query: {text}"], normalize_embeddings=True, show_progress_bar=False)[0]


def get_embedder(mode=None):
    mode = (mode or os.environ.get("SOUQ_EMBEDDER", "auto")).lower()
    if mode == "auto" and os.environ.get("SOUQ_ALLOW_DOWNLOAD") != "1":
        # avoid a slow torch import when the model was never downloaded
        from pathlib import Path
        hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
        if not (hub / ("models--" + E5_MODEL.replace("/", "--"))).exists():
            print(f"[embeddings] {E5_MODEL} not cached; using offline HashEmbedder (set SOUQ_EMBEDDER=e5 to download)")
            return HashEmbedder()
    if mode in ("auto", "e5"):
        try:
            return E5Embedder(local_only=(mode == "auto" and os.environ.get("SOUQ_ALLOW_DOWNLOAD") != "1"))
        except Exception as e:  # model not cached / no network
            if mode == "e5":
                raise
            print(f"[embeddings] {E5_MODEL} unavailable locally ({type(e).__name__}); using offline HashEmbedder")
    return HashEmbedder()
