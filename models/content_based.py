"""
Content-Based Filtering Module
Uses TF-IDF vectorization on product descriptions + metadata
to compute product-product similarity and make content-aware recommendations
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import json, re
import warnings
warnings.filterwarnings("ignore")


def load_data(data_dir="/home/claude/recommendation_engine/data"):
    products = pd.read_csv(f"{data_dir}/products.csv")
    interactions = pd.read_csv(f"{data_dir}/interactions.csv")
    return products, interactions


def preprocess_text(text):
    """Normalize text: lowercase, remove punctuation"""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class ContentBasedRecommender:
    """
    TF-IDF Content-Based Recommender
    
    Builds product similarity matrix from enriched product text features
    combining: description + category + brand + product name + tags
    """

    def __init__(self, max_features=500, ngram_range=(1, 2)):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words="english",
            min_df=1,
        )
        self.similarity_matrix = None
        self.products_df = None
        self.product_indices = None

    def _build_feature_text(self, row):
        """Combine product fields into enriched feature string"""
        parts = [
            row.get("product_name", ""),
            row.get("category", ""),
            row.get("brand", ""),
            row.get("description", ""),
            row.get("tags", ""),
            # Repeat category and brand for higher weight
            row.get("category", ""),
            row.get("brand", ""),
        ]
        return preprocess_text(" ".join(str(p) for p in parts))

    def fit(self, products_df):
        self.products_df = products_df.reset_index(drop=True).copy()
        self.product_indices = {
            pid: i for i, pid in enumerate(self.products_df["product_id"])
        }

        # Build feature corpus
        self.products_df["feature_text"] = self.products_df.apply(
            self._build_feature_text, axis=1
        )
        corpus = self.products_df["feature_text"].tolist()

        # TF-IDF vectorization
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        print(f"   TF-IDF matrix shape: {self.tfidf_matrix.shape}")
        print(f"   Vocabulary size: {len(self.vectorizer.vocabulary_)}")

        # Cosine similarity between all product pairs
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix)
        print(f"   Similarity matrix: {self.similarity_matrix.shape[0]}×{self.similarity_matrix.shape[1]}")

        return self

    def get_similar_products(self, product_id, n=10, exclude_same_category=False):
        """Find products most similar to a given product"""
        if product_id not in self.product_indices:
            return []

        idx = self.product_indices[product_id]
        sim_scores = list(enumerate(self.similarity_matrix[idx]))
        sim_scores.sort(key=lambda x: x[1], reverse=True)
        sim_scores = [(i, s) for i, s in sim_scores if i != idx]

        results = []
        for i, score in sim_scores:
            if score < 0.01:
                continue
            row = self.products_df.iloc[i]
            if exclude_same_category:
                src_cat = self.products_df.iloc[idx]["category"]
                if row["category"] == src_cat:
                    continue
            results.append({
                "product_id": int(row["product_id"]),
                "product_name": row["product_name"],
                "category": row["category"],
                "price": float(row["price"]),
                "similarity_score": round(float(score), 4),
            })
            if len(results) >= n:
                break

        return results

    def recommend_for_user(self, user_id, interactions_df, n_recommendations=10):
        """
        Recommend products based on user's interaction history.
        Builds a weighted 'user profile vector' from products they liked.
        """
        user_events = interactions_df[interactions_df["user_id"] == user_id].copy()
        if user_events.empty:
            return []

        # Event weights for implicit feedback
        event_weights = {"purchase": 5, "cart_add": 3, "wishlist": 2, "click": 1.5, "view": 1}
        user_events["weight"] = user_events["event_type"].map(event_weights).fillna(1)

        # Build user profile as weighted average of product TF-IDF vectors
        profile_vector = np.zeros(self.tfidf_matrix.shape[1])
        total_weight = 0.0
        interacted_ids = set()

        for _, row in user_events.iterrows():
            pid = row["product_id"]
            interacted_ids.add(pid)
            if pid in self.product_indices:
                idx = self.product_indices[pid]
                vec = self.tfidf_matrix[idx].toarray().flatten()
                profile_vector += vec * row["weight"]
                total_weight += row["weight"]

        if total_weight == 0:
            return []

        profile_vector /= total_weight

        # Compute similarity of user profile to all products
        scores = cosine_similarity(profile_vector.reshape(1, -1), self.tfidf_matrix)[0]

        results = []
        for i, score in enumerate(scores):
            pid = int(self.products_df.iloc[i]["product_id"])
            if pid in interacted_ids:
                continue
            results.append({
                "product_id": pid,
                "product_name": self.products_df.iloc[i]["product_name"],
                "category": self.products_df.iloc[i]["category"],
                "price": float(self.products_df.iloc[i]["price"]),
                "score": round(float(score), 4),
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:n_recommendations]

    def get_top_keywords(self, product_id, top_n=10):
        """Extract top TF-IDF keywords for a product"""
        if product_id not in self.product_indices:
            return []
        idx = self.product_indices[product_id]
        feature_names = self.vectorizer.get_feature_names_out()
        scores = self.tfidf_matrix[idx].toarray().flatten()
        top_indices = scores.argsort()[::-1][:top_n]
        return [(feature_names[i], round(float(scores[i]), 4)) for i in top_indices if scores[i] > 0]

    def evaluate_diversity(self):
        """Measure intra-list diversity of recommendations"""
        diversities = []
        sample_ids = self.products_df["product_id"].sample(min(50, len(self.products_df)), random_state=42)
        for pid in sample_ids:
            sims = self.get_similar_products(pid, n=10)
            if len(sims) < 2:
                continue
            scores = [s["similarity_score"] for s in sims]
            diversities.append(1.0 - np.mean(scores))
        return round(np.mean(diversities), 4) if diversities else 0.0


def run_evaluation():
    print("\n" + "="*60)
    print("  CONTENT-BASED FILTERING — EVALUATION")
    print("="*60)

    products, interactions = load_data()

    print("\n📝 Fitting TF-IDF Content-Based Recommender...")
    cbf = ContentBasedRecommender(max_features=500, ngram_range=(1, 2))
    cbf.fit(products)

    # Demo: Similar products
    test_pid = 1001
    test_name = products[products["product_id"] == test_pid]["product_name"].values[0]
    print(f"\n🔍 Products similar to: '{test_name}'")
    similar = cbf.get_similar_products(test_pid, n=5)
    for s in similar:
        print(f"   [{s['similarity_score']:.4f}] {s['product_name']} ({s['category']}) — ₹{s['price']}")

    # Demo: Keywords
    print(f"\n🏷️  Top TF-IDF keywords for '{test_name}':")
    keywords = cbf.get_top_keywords(test_pid, top_n=8)
    print("   " + " | ".join([f"{kw}({sc:.3f})" for kw, sc in keywords]))

    # Demo: User recommendation
    print("\n🎯 Content-Based Recs for User 42:")
    recs = cbf.recommend_for_user(42, interactions, n_recommendations=5)
    for r in recs:
        print(f"   [{r['score']:.4f}] {r['product_name']} ({r['category']})")

    # Diversity score
    diversity = cbf.evaluate_diversity()
    print(f"\n📊 Intra-List Diversity Score: {diversity}")

    metrics = {
        "vocabulary_size": len(cbf.vectorizer.vocabulary_),
        "matrix_shape": list(cbf.tfidf_matrix.shape),
        "diversity_score": diversity,
    }
    with open("/home/claude/recommendation_engine/outputs/cbf_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n✅ Content-based filtering evaluation complete!")
    return cbf


if __name__ == "__main__":
    run_evaluation()
