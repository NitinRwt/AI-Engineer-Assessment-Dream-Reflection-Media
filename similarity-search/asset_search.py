"""
KeaBuilder – Asset Similarity Search
Text + image template matching using TF-IDF and simulated visual embeddings.
Production path: swap visual_embedding() with CLIP, store in pgvector/FAISS.
"""

import math
import json
import uuid
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class Asset:
    asset_id: str
    user_id: str
    asset_type: str          # image | template | text
    name: str
    tags: list[str]
    description: str
    text_embedding: dict     # TF-IDF sparse vector
    visual_embedding: list   # Dense vector (CLIP in prod, random here)
    url: str
    created_at: float = field(default_factory=time.time)


# ── Pure-Python TF-IDF ────────────────────────────────────────────────────────

def tokenize(text: str) -> list[str]:
    return [w.lower().strip(".,!?") for w in text.split() if len(w) > 2]

def tf(tokens: list) -> dict:
    c = defaultdict(int)
    for t in tokens: c[t] += 1
    n = len(tokens) or 1
    return {t: v/n for t, v in c.items()}

def build_idf(corpus: list[list]) -> dict:
    N = len(corpus)
    df = defaultdict(int)
    for tokens in corpus:
        for t in set(tokens): df[t] += 1
    return {t: math.log(N / (1 + df[t])) for t in df}

def tfidf(tokens: list, tf_scores: dict, idf_scores: dict) -> dict:
    return {t: tf_scores.get(t,0) * idf_scores.get(t,0) for t in idf_scores}

def cosine(a: dict, b: dict) -> float:
    keys = set(a) | set(b)
    dot  = sum(a.get(k,0) * b.get(k,0) for k in keys)
    ma   = math.sqrt(sum(v**2 for v in a.values()))
    mb   = math.sqrt(sum(v**2 for v in b.values()))
    return dot / (ma * mb) if ma and mb else 0.0

def vec_cosine(a: list, b: list) -> float:
    dot = sum(x*y for x,y in zip(a,b))
    ma  = math.sqrt(sum(x**2 for x in a))
    mb  = math.sqrt(sum(y**2 for y in b))
    return dot / (ma * mb) if ma and mb else 0.0


# ── Index ─────────────────────────────────────────────────────────────────────

class AssetIndex:
    def __init__(self):
        self.assets: list[Asset] = []
        self.idf_scores: dict    = {}

    def _rebuild_idf(self):
        corpus = [tokenize(a.description + " " + " ".join(a.tags)) for a in self.assets]
        self.idf_scores = build_idf(corpus)
        for asset, tokens in zip(self.assets, corpus):
            tf_s = tf(tokens)
            asset.text_embedding = tfidf(tokens, tf_s, self.idf_scores)

    def add(self, asset: Asset):
        self.assets.append(asset)
        self._rebuild_idf()

    def search_by_text(self, query: str, top_k: int = 3, asset_type: str = None) -> list[dict]:
        q_tokens = tokenize(query)
        q_vec    = tfidf(q_tokens, tf(q_tokens), self.idf_scores)
        results  = []
        for a in self.assets:
            if asset_type and a.asset_type != asset_type:
                continue
            score = cosine(q_vec, a.text_embedding)
            results.append({"asset": a, "score": score, "match_type": "text"})
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def search_by_visual(self, query_embedding: list, top_k: int = 3, asset_type: str = None) -> list[dict]:
        results = []
        for a in self.assets:
            if asset_type and a.asset_type != asset_type:
                continue
            score = vec_cosine(query_embedding, a.visual_embedding)
            results.append({"asset": a, "score": score, "match_type": "visual"})
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def search_hybrid(self, query: str, query_embedding: list, top_k: int = 3,
                      text_weight: float = 0.4, visual_weight: float = 0.6) -> list[dict]:
        """Combine text + visual scores (RRF-style weighted fusion)."""
        text_results   = {r["asset"].asset_id: r["score"] for r in self.search_by_text(query, top_k=len(self.assets))}
        visual_results = {r["asset"].asset_id: r["score"] for r in self.search_by_visual(query_embedding, top_k=len(self.assets))}
        all_ids = set(text_results) | set(visual_results)
        fused   = []
        for aid in all_ids:
            t_score = text_results.get(aid, 0)
            v_score = visual_results.get(aid, 0)
            combined = text_weight * t_score + visual_weight * v_score
            asset = next(a for a in self.assets if a.asset_id == aid)
            fused.append({"asset": asset, "score": combined, "text_score": t_score,
                          "visual_score": v_score, "match_type": "hybrid"})
        fused.sort(key=lambda x: x["score"], reverse=True)
        return fused[:top_k]


# ── Fixtures ──────────────────────────────────────────────────────────────────

import random
random.seed(7)

def rand_vec(n=64): return [random.gauss(0,1) for _ in range(n)]

SAMPLE_ASSETS = [
    ("template", "Sales Funnel – E-commerce",      ["ecommerce","sales","funnel","product"],   rand_vec()),
    ("template", "Lead Capture – SaaS Trial",      ["saas","leads","trial","signup","funnel"],  rand_vec()),
    ("template", "Webinar Registration Page",       ["webinar","event","registration","leads"],  rand_vec()),
    ("image",    "Hero Banner – Tech Startup",      ["hero","banner","tech","modern","blue"],    rand_vec()),
    ("image",    "Social Media Post – Promo",       ["social","instagram","promo","bright"],     rand_vec()),
    ("image",    "Email Header – Newsletter",       ["email","newsletter","header","clean"],     rand_vec()),
    ("template", "Agency Portfolio Funnel",         ["agency","portfolio","services","leads"],   rand_vec()),
    ("text",     "Facebook Ad Copy – Conversion",  ["ad","facebook","copy","conversion","cta"], rand_vec()),
    ("text",     "Email Subject Lines – SaaS",     ["email","subject","saas","open-rate"],      rand_vec()),
]

def build_sample_index() -> AssetIndex:
    idx = AssetIndex()
    for i, (atype, name, tags, vec) in enumerate(SAMPLE_ASSETS):
        asset = Asset(
            asset_id=f"asset_{i:03d}",
            user_id="user_demo",
            asset_type=atype,
            name=name,
            tags=tags,
            description=f"{name}. Tags: {', '.join(tags)}",
            text_embedding={},
            visual_embedding=vec,
            url=f"https://cdn.keabuilder.io/assets/{i:03d}",
        )
        idx.add(asset)
    return idx


# ── Demo ──────────────────────────────────────────────────────────────────────

def fmt(results):
    return [{"name": r["asset"].name, "type": r["asset"].asset_type,
             "score": round(r["score"], 4), "match": r["match_type"]} for r in results]

if __name__ == "__main__":
    idx = build_sample_index()

    print("\n── Text Search: 'lead capture funnel for SaaS' ─────────")
    print(json.dumps(fmt(idx.search_by_text("lead capture funnel for SaaS", top_k=3)), indent=2))

    print("\n── Text Search (templates only): 'webinar signup' ──────")
    print(json.dumps(fmt(idx.search_by_text("webinar signup", top_k=3, asset_type="template")), indent=2))

    print("\n── Visual Search: similar to asset_003 ─────────────────")
    query_vec = SAMPLE_ASSETS[3][3]  # Hero Banner vec
    print(json.dumps(fmt(idx.search_by_visual(query_vec, top_k=3, asset_type="image")), indent=2))

    print("\n── Hybrid Search: 'email marketing campaign' ────────────")
    print(json.dumps(fmt(idx.search_hybrid("email marketing campaign", rand_vec(), top_k=3)), indent=2))
