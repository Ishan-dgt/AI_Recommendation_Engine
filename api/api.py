"""
AI-Powered E-Commerce Recommendation Engine — REST API
FastAPI backend serving personalized recommendations in real-time

Endpoints:
  GET  /                             Health check
  GET  /recommendations/{user_id}    Personalized recommendations
  GET  /similar/{product_id}         Content-based similar products
  GET  /also-bought/{product_id}     Item-item CF "also bought"
  GET  /trending                     Popularity-based recommendations
  POST /recommendations/context      Context-aware recommendations
  GET  /user/{user_id}/profile       User profile & stats
  GET  /products/{product_id}        Product details
  GET  /metrics                      System performance metrics
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import pandas as pd
import numpy as np
import sys, os, json, time
from functools import lru_cache

sys.path.insert(0, "/home/claude/recommendation_engine/models")
from collaborative_filtering import SVDRecommender, ItemItemCF
from content_based import ContentBasedRecommender
from advanced_models import HybridRecommender, ColdStartHandler, ContextAwareRecommender

# ─────────────────────────────────────────────
#  APP INITIALIZATION
# ─────────────────────────────────────────────
app = FastAPI(
    title="🛒 AI Recommendation Engine API",
    description="Real-time personalized e-commerce recommendations powered by Hybrid ML models",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
#  MODEL REGISTRY (loaded once at startup)
# ─────────────────────────────────────────────
DATA_DIR = "/home/claude/recommendation_engine/data"

class ModelRegistry:
    ratings: pd.DataFrame = None
    products: pd.DataFrame = None
    interactions: pd.DataFrame = None
    users: pd.DataFrame = None
    svd: SVDRecommender = None
    item_cf: ItemItemCF = None
    cbf: ContentBasedRecommender = None
    hybrid: HybridRecommender = None
    cold_start: ColdStartHandler = None
    ctx_rec: ContextAwareRecommender = None
    loaded: bool = False
    load_time_ms: float = 0.0

registry = ModelRegistry()


@app.on_event("startup")
async def load_models():
    t0 = time.time()
    print("🚀 Loading models...")

    registry.ratings = pd.read_csv(f"{DATA_DIR}/ratings.csv")
    registry.products = pd.read_csv(f"{DATA_DIR}/products.csv")
    registry.interactions = pd.read_csv(f"{DATA_DIR}/interactions.csv")
    registry.users = pd.read_csv(f"{DATA_DIR}/users.csv")

    registry.svd = SVDRecommender(n_components=20)
    registry.svd.fit(registry.ratings)

    registry.item_cf = ItemItemCF()
    registry.item_cf.fit(registry.ratings)

    registry.cbf = ContentBasedRecommender(max_features=500)
    registry.cbf.fit(registry.products)

    registry.hybrid = HybridRecommender(cf_weight=0.65, cbf_weight=0.35)
    registry.hybrid.fit(registry.svd, registry.cbf)

    registry.cold_start = ColdStartHandler()
    registry.cold_start.fit(registry.interactions, registry.products)

    registry.ctx_rec = ContextAwareRecommender(registry.hybrid)

    registry.loaded = True
    registry.load_time_ms = round((time.time() - t0) * 1000, 1)
    print(f"✅ All models loaded in {registry.load_time_ms}ms")


# ─────────────────────────────────────────────
#  SCHEMA MODELS
# ─────────────────────────────────────────────
class ContextRequest(BaseModel):
    user_id: int
    time_slot: Optional[str] = "afternoon"   # morning/afternoon/evening/night
    device: Optional[str] = "desktop"         # mobile/desktop/tablet
    location: Optional[str] = None
    n: Optional[int] = 10


class RecommendationItem(BaseModel):
    product_id: int
    product_name: str
    category: str
    price: float
    avg_rating: float
    score: float
    reason: str


# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
def enrich_recommendations(product_ids_scores, reason: str = "recommended") -> List[dict]:
    """Add product metadata to raw (product_id, score) tuples"""
    product_map = registry.products.set_index("product_id").to_dict("index")
    results = []
    for item in product_ids_scores:
        if isinstance(item, tuple):
            pid, score = item
        else:
            pid, score = item, 1.0
        p = product_map.get(int(pid), {})
        if p:
            results.append({
                "product_id": int(pid),
                "product_name": p.get("product_name", "Unknown"),
                "category": p.get("category", ""),
                "price": float(p.get("price", 0)),
                "avg_rating": float(p.get("avg_rating", 0)),
                "score": round(float(score), 4),
                "reason": reason,
            })
    return results


def check_user_exists(user_id: int):
    if user_id not in registry.users["user_id"].values:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found")


def check_product_exists(product_id: int):
    if product_id not in registry.products["product_id"].values:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")


# ─────────────────────────────────────────────
#  ROUTES
# ─────────────────────────────────────────────

@app.get("/", tags=["System"])
async def health_check():
    return {
        "status": "✅ Online",
        "service": "AI Recommendation Engine API v2.0",
        "models_loaded": registry.loaded,
        "load_time_ms": registry.load_time_ms,
        "total_users": len(registry.users),
        "total_products": len(registry.products),
        "total_interactions": len(registry.interactions),
    }


@app.get("/recommendations/{user_id}", tags=["Recommendations"])
async def get_recommendations(
    user_id: int,
    n: int = Query(default=10, ge=1, le=50),
    strategy: str = Query(default="hybrid", description="hybrid | svd | collaborative"),
):
    """
    Get personalized recommendations for a user.
    Strategy options: hybrid (best), svd, collaborative
    """
    t0 = time.time()
    check_user_exists(user_id)

    # Check if user has interaction history
    has_history = user_id in (registry.ratings["user_id"].values if registry.ratings is not None else [])

    if not has_history:
        # Cold start: new user
        cold_recs = registry.cold_start.recommend_new_user(n=n)
        enriched = enrich_recommendations([(p, 1.0) for p in cold_recs], "trending — new user")
        return {
            "user_id": user_id,
            "strategy": "cold_start",
            "cold_start": True,
            "recommendations": enriched,
            "latency_ms": round((time.time() - t0) * 1000, 2),
        }

    if strategy == "svd":
        raw = registry.svd.recommend(user_id, n_recommendations=n)
        reason = "SVD matrix factorization"
    elif strategy == "collaborative":
        raw = registry.item_cf.recommend(user_id, n_recommendations=n)
        reason = "Item-Item collaborative filtering"
    else:
        raw = registry.hybrid.recommend(user_id, registry.interactions, n_recommendations=n)
        reason = "Hybrid AI (Collaborative + Content-Based)"

    enriched = enrich_recommendations(raw, reason)

    return {
        "user_id": user_id,
        "strategy": strategy,
        "cold_start": False,
        "count": len(enriched),
        "recommendations": enriched,
        "latency_ms": round((time.time() - t0) * 1000, 2),
    }


@app.get("/similar/{product_id}", tags=["Products"])
async def get_similar_products(
    product_id: int,
    n: int = Query(default=10, ge=1, le=20),
):
    """Content-based product similarity using TF-IDF"""
    check_product_exists(product_id)
    similar = registry.cbf.get_similar_products(product_id, n=n)
    return {
        "source_product_id": product_id,
        "similar_products": similar,
        "count": len(similar),
    }


@app.get("/also-bought/{product_id}", tags=["Products"])
async def also_bought(
    product_id: int,
    n: int = Query(default=10, ge=1, le=20),
):
    """'Customers who bought this also bought' — Item-Item CF"""
    check_product_exists(product_id)
    related_ids = registry.item_cf.also_bought(product_id, n=n)
    enriched = enrich_recommendations([(p, 1.0) for p in related_ids], "customers also bought")
    return {
        "source_product_id": product_id,
        "also_bought": enriched,
        "count": len(enriched),
    }


@app.get("/trending", tags=["Recommendations"])
async def get_trending(
    n: int = Query(default=10, ge=1, le=30),
    category: Optional[str] = Query(default=None),
):
    """Popularity-based trending products (cold start / new users)"""
    recs = registry.cold_start.recommend_new_user(n=n, category_preference=category)
    enriched = enrich_recommendations([(p, 1.0) for p in recs], "trending")
    return {
        "category_filter": category,
        "trending_products": enriched,
        "count": len(enriched),
    }


@app.post("/recommendations/context", tags=["Recommendations"])
async def context_aware_recommendations(request: ContextRequest):
    """
    Context-aware recommendations adjusting for time, device, and location.
    Boosts categories relevant to user's current context.
    """
    t0 = time.time()
    check_user_exists(request.user_id)

    context = {
        "time_slot": request.time_slot,
        "device": request.device,
        "location": request.location,
    }

    raw = registry.ctx_rec.recommend(
        request.user_id,
        registry.interactions,
        registry.products,
        context=context,
        n=request.n,
    )

    enriched = enrich_recommendations(raw, f"context-aware ({request.time_slot}, {request.device})")

    return {
        "user_id": request.user_id,
        "context": context,
        "recommendations": enriched,
        "count": len(enriched),
        "latency_ms": round((time.time() - t0) * 1000, 2),
    }


@app.get("/user/{user_id}/profile", tags=["Users"])
async def get_user_profile(user_id: int):
    """User behavior summary and top categories"""
    check_user_exists(user_id)
    user = registry.users[registry.users["user_id"] == user_id].iloc[0].to_dict()
    user_events = registry.interactions[registry.interactions["user_id"] == user_id]

    event_counts = user_events["event_type"].value_counts().to_dict()
    top_categories = (
        user_events.merge(registry.products[["product_id", "category"]], on="product_id", how="left")
        ["category"].value_counts().head(3).to_dict()
    )

    return {
        "user_id": user_id,
        "profile": {k: (v if not isinstance(v, float) or not np.isnan(v) else None) for k, v in user.items()},
        "behavior": {
            "total_interactions": len(user_events),
            "event_breakdown": event_counts,
            "top_categories": top_categories,
        },
    }


@app.get("/products/{product_id}", tags=["Products"])
async def get_product(product_id: int):
    """Product details with recommendation context"""
    check_product_exists(product_id)
    product = registry.products[registry.products["product_id"] == product_id].iloc[0].to_dict()

    # Interaction stats
    p_events = registry.interactions[registry.interactions["product_id"] == product_id]
    stats = {
        "total_views": len(p_events[p_events["event_type"] == "view"]),
        "total_purchases": len(p_events[p_events["event_type"] == "purchase"]),
        "wishlist_count": len(p_events[p_events["event_type"] == "wishlist"]),
    }

    keywords = registry.cbf.get_top_keywords(product_id, top_n=5)

    return {
        "product": product,
        "interaction_stats": stats,
        "top_keywords": keywords,
    }


@app.get("/metrics", tags=["System"])
async def get_system_metrics():
    """Return model performance metrics"""
    metrics = {}
    for fname in ["cf_metrics.json", "cbf_metrics.json", "advanced_metrics.json", "ab_test_results.json"]:
        fpath = f"/home/claude/recommendation_engine/outputs/{fname}"
        if os.path.exists(fpath):
            with open(fpath) as f:
                key = fname.replace(".json", "")
                metrics[key] = json.load(f)
    return {"model_metrics": metrics}


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
