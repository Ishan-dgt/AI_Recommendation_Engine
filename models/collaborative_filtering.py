"""
Collaborative Filtering Module
Implements:
  - User-User Collaborative Filtering
  - Item-Item Collaborative Filtering
  - Matrix Factorization via Truncated SVD
  - Evaluation with RMSE and Precision@K
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from scipy.sparse import csr_matrix
import warnings, json
warnings.filterwarnings("ignore")


def load_data(data_dir="/home/claude/recommendation_engine/data"):
    ratings = pd.read_csv(f"{data_dir}/ratings.csv")
    products = pd.read_csv(f"{data_dir}/products.csv")
    users = pd.read_csv(f"{data_dir}/users.csv")
    return ratings, products, users


def build_user_item_matrix(ratings_df):
    """Build the user-item interaction matrix"""
    matrix = ratings_df.pivot_table(
        index="user_id", columns="product_id", values="rating", fill_value=0
    )
    return matrix


# ─────────────────────────────────────────────
#  1. USER-USER COLLABORATIVE FILTERING
# ─────────────────────────────────────────────
class UserUserCF:
    def __init__(self, top_k_users=20):
        self.top_k = top_k_users
        self.similarity_matrix = None
        self.user_item_matrix = None

    def fit(self, ratings_df):
        self.user_item_matrix = build_user_item_matrix(ratings_df)
        sparse = csr_matrix(self.user_item_matrix.values)
        self.similarity_matrix = cosine_similarity(sparse)
        self.similarity_df = pd.DataFrame(
            self.similarity_matrix,
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.index,
        )
        return self

    def recommend(self, user_id, n_recommendations=10, already_seen=None):
        if user_id not in self.user_item_matrix.index:
            return []

        sim_scores = self.similarity_df[user_id].sort_values(ascending=False)
        top_similar_users = sim_scores.iloc[1 : self.top_k + 1].index.tolist()
        similar_matrix = self.user_item_matrix.loc[top_similar_users]

        # Weighted average of ratings from similar users
        weights = sim_scores[top_similar_users].values
        weighted_sum = np.dot(weights, similar_matrix.values)
        weight_total = np.sum(np.abs(weights)) + 1e-10
        pred_ratings = weighted_sum / weight_total

        product_ids = self.user_item_matrix.columns.tolist()
        user_rated = self.user_item_matrix.loc[user_id]
        unrated_mask = user_rated == 0

        recommendations = []
        for pid, score, rated in zip(product_ids, pred_ratings, unrated_mask):
            if rated and score > 0:
                if already_seen is None or pid not in already_seen:
                    recommendations.append((pid, round(float(score), 4)))

        recommendations.sort(key=lambda x: x[1], reverse=True)
        return recommendations[:n_recommendations]


# ─────────────────────────────────────────────
#  2. ITEM-ITEM COLLABORATIVE FILTERING
# ─────────────────────────────────────────────
class ItemItemCF:
    def __init__(self):
        self.item_similarity = None
        self.user_item_matrix = None

    def fit(self, ratings_df):
        self.user_item_matrix = build_user_item_matrix(ratings_df)
        item_matrix = self.user_item_matrix.T  # shape: items x users
        sparse = csr_matrix(item_matrix.values)
        sim = cosine_similarity(sparse)
        self.item_similarity = pd.DataFrame(
            sim, index=item_matrix.index, columns=item_matrix.index
        )
        return self

    def also_bought(self, product_id, n=10):
        """'Customers who bought X also bought...' logic"""
        if product_id not in self.item_similarity.index:
            return []
        sims = self.item_similarity[product_id].sort_values(ascending=False)
        sims = sims[sims.index != product_id]
        return list(sims.head(n).index)

    def recommend(self, user_id, n_recommendations=10):
        if user_id not in self.user_item_matrix.index:
            return []

        user_ratings = self.user_item_matrix.loc[user_id]
        rated_items = user_ratings[user_ratings > 0]
        if rated_items.empty:
            return []

        scores = pd.Series(0.0, index=self.item_similarity.columns)
        for pid, rating in rated_items.items():
            if pid in self.item_similarity.columns:
                scores += self.item_similarity[pid] * rating

        # Exclude already rated
        scores = scores[user_ratings == 0]
        scores = scores.sort_values(ascending=False)
        return list(zip(scores.head(n_recommendations).index, 
                        scores.head(n_recommendations).round(4).values))


# ─────────────────────────────────────────────
#  3. MATRIX FACTORIZATION (SVD)
# ─────────────────────────────────────────────
class SVDRecommender:
    def __init__(self, n_components=20):
        self.n_components = n_components
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.scaler = MinMaxScaler()
        self.user_item_matrix = None
        self.reconstructed = None

    def fit(self, ratings_df):
        self.user_item_matrix = build_user_item_matrix(ratings_df)
        matrix = self.user_item_matrix.values.astype(float)

        # Mean-center ratings
        self.user_means = np.where(
            (matrix != 0).sum(axis=1, keepdims=True) > 0,
            np.sum(matrix, axis=1, keepdims=True) / np.maximum((matrix != 0).sum(axis=1, keepdims=True), 1),
            0,
        )
        matrix_centered = np.where(matrix != 0, matrix - self.user_means, 0)

        # SVD decomposition
        self.U = self.svd.fit_transform(matrix_centered)
        self.Sigma = np.diag(self.svd.singular_values_)
        self.VT = self.svd.components_
        self.reconstructed = np.dot(self.U, self.VT) + self.user_means
        self.reconstructed = np.clip(self.reconstructed, 1.0, 5.0)

        self.rec_df = pd.DataFrame(
            self.reconstructed,
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.columns,
        )
        print(f"   SVD Explained Variance Ratio: {self.svd.explained_variance_ratio_.sum():.3f}")
        return self

    def predict_rating(self, user_id, product_id):
        if user_id in self.rec_df.index and product_id in self.rec_df.columns:
            return round(float(self.rec_df.loc[user_id, product_id]), 3)
        return None

    def recommend(self, user_id, n_recommendations=10):
        if user_id not in self.rec_df.index:
            return []

        pred = self.rec_df.loc[user_id]
        already_rated = self.user_item_matrix.loc[user_id]
        unrated = pred[already_rated == 0].sort_values(ascending=False)
        recs = list(zip(unrated.head(n_recommendations).index,
                        unrated.head(n_recommendations).round(4).values))
        return recs

    def evaluate(self, ratings_df, test_size=0.2):
        """RMSE evaluation on held-out ratings"""
        train, test = train_test_split(ratings_df, test_size=test_size, random_state=42)
        self.fit(train)

        preds, actuals = [], []
        for _, row in test.iterrows():
            pred = self.predict_rating(row["user_id"], row["product_id"])
            if pred is not None:
                preds.append(pred)
                actuals.append(row["rating"])

        if preds:
            rmse = np.sqrt(np.mean((np.array(preds) - np.array(actuals)) ** 2))
            mae = np.mean(np.abs(np.array(preds) - np.array(actuals)))
            return {"rmse": round(rmse, 4), "mae": round(mae, 4), "n_evaluated": len(preds)}
        return {}


# ─────────────────────────────────────────────
#  PRECISION@K EVALUATION
# ─────────────────────────────────────────────
def precision_at_k(recommender, ratings_df, k=10, threshold=4.0):
    """Precision@K: fraction of top-K recommendations that are actually relevant"""
    test_users = ratings_df[ratings_df["rating"] >= threshold]["user_id"].unique()
    test_users = test_users[:100]  # Sample for speed

    precisions = []
    for user_id in test_users:
        relevant = set(
            ratings_df[
                (ratings_df["user_id"] == user_id) & (ratings_df["rating"] >= threshold)
            ]["product_id"]
        )
        if not relevant:
            continue
        recs = recommender.recommend(user_id, n_recommendations=k)
        rec_ids = [r[0] for r in recs] if recs and isinstance(recs[0], tuple) else recs
        if not rec_ids:
            continue
        hits = len(set(rec_ids[:k]) & relevant)
        precisions.append(hits / k)

    return round(np.mean(precisions), 4) if precisions else 0.0


def run_evaluation():
    print("\n" + "="*60)
    print("  COLLABORATIVE FILTERING — EVALUATION SUITE")
    print("="*60)

    ratings, products, users = load_data()
    print(f"\n📦 Dataset: {len(ratings)} ratings | {ratings['user_id'].nunique()} users | {ratings['product_id'].nunique()} products")

    # Split for evaluation
    train_r, test_r = train_test_split(ratings, test_size=0.2, random_state=42)

    # ── SVD ──
    print("\n🔢 Fitting SVD Matrix Factorization...")
    svd = SVDRecommender(n_components=20)
    metrics = svd.evaluate(ratings.copy())
    print(f"   RMSE: {metrics['rmse']} | MAE: {metrics['mae']} | Evaluated on: {metrics['n_evaluated']} ratings")

    # Refit on full training set for P@K
    svd.fit(train_r)
    pk_svd = precision_at_k(svd, test_r)
    print(f"   Precision@10: {pk_svd}")

    # ── Item-Item CF ──
    print("\n🔗 Fitting Item-Item CF...")
    iicf = ItemItemCF()
    iicf.fit(train_r)
    pk_ii = precision_at_k(iicf, test_r)
    print(f"   Precision@10: {pk_ii}")

    # ── User-User CF ──
    print("\n👥 Fitting User-User CF...")
    uucf = UserUserCF(top_k_users=20)
    uucf.fit(train_r)
    pk_uu = precision_at_k(uucf, test_r)
    print(f"   Precision@10: {pk_uu}")

    # ── Demo recommendations ──
    print("\n🎯 Sample Recommendations for User 42:")
    recs_svd = svd.recommend(42, n_recommendations=5)
    product_map = products.set_index("product_id")["product_name"].to_dict()
    for pid, score in recs_svd:
        name = product_map.get(pid, f"Product {pid}")
        print(f"   [{score:.3f}] {name}")

    print("\n🔗 'Also Bought' for Product 1001:")
    also = iicf.also_bought(1001, n=5)
    for pid in also:
        print(f"   → {product_map.get(pid, pid)}")

    results = {
        "svd": {"rmse": metrics["rmse"], "mae": metrics["mae"], "precision_at_10": pk_svd},
        "item_item_cf": {"precision_at_10": pk_ii},
        "user_user_cf": {"precision_at_10": pk_uu},
    }
    with open("/home/claude/recommendation_engine/outputs/cf_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n✅ Metrics saved to outputs/cf_metrics.json")
    return results, svd, iicf, uucf


if __name__ == "__main__":
    run_evaluation()
