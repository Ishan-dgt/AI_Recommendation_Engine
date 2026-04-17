"""
Advanced Recommendation Models:
  1. Hybrid Recommender (Collaborative + Content-Based)
  2. Neural Collaborative Filtering (NCF) — Deep Learning
  3. Context-Aware Recommendations
  4. Cold Start Handler
  5. A/B Testing Framework
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from scipy.stats import ttest_ind, chi2_contingency
import json, warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  1. HYBRID RECOMMENDATION ENGINE
# ─────────────────────────────────────────────
class HybridRecommender:
    """
    Combines Collaborative Filtering + Content-Based Filtering
    using a weighted score ensemble
    """

    def __init__(self, cf_weight=0.65, cbf_weight=0.35):
        self.cf_weight = cf_weight
        self.cbf_weight = cbf_weight
        self.cf_model = None
        self.cbf_model = None

    def fit(self, cf_model, cbf_model):
        self.cf_model = cf_model
        self.cbf_model = cbf_model
        return self

    def recommend(self, user_id, interactions_df, n_recommendations=10):
        """Merge and re-rank recommendations from both models"""
        cf_recs = {}
        cbf_recs = {}

        # CF recommendations
        try:
            cf_raw = self.cf_model.recommend(user_id, n_recommendations=20)
            max_cf = max([s for _, s in cf_raw], default=1.0) or 1.0
            for pid, score in cf_raw:
                cf_recs[pid] = score / max_cf
        except Exception:
            pass

        # CBF recommendations
        try:
            cbf_raw = self.cbf_model.recommend_for_user(user_id, interactions_df, n_recommendations=20)
            max_cbf = max([r["score"] for r in cbf_raw], default=1.0) or 1.0
            for r in cbf_raw:
                cbf_recs[r["product_id"]] = r["score"] / max_cbf
        except Exception:
            pass

        # Merge scores
        all_products = set(cf_recs.keys()) | set(cbf_recs.keys())
        merged = {}
        for pid in all_products:
            cf_s = cf_recs.get(pid, 0.0)
            cbf_s = cbf_recs.get(pid, 0.0)
            merged[pid] = self.cf_weight * cf_s + self.cbf_weight * cbf_s

        ranked = sorted(merged.items(), key=lambda x: x[1], reverse=True)
        return ranked[:n_recommendations]


# ─────────────────────────────────────────────
#  2. NEURAL COLLABORATIVE FILTERING (NCF)
# ─────────────────────────────────────────────
class NeuralCF:
    """
    Lightweight NCF using NumPy (no PyTorch dependency)
    Architecture: User Embedding + Item Embedding → MLP → Output
    Implements Gradient Descent with mini-batches
    """

    def __init__(self, embedding_dim=32, hidden_layers=(64, 32, 16), lr=0.001,
                 n_epochs=15, batch_size=256, reg=0.001):
        self.embedding_dim = embedding_dim
        self.hidden_layers = hidden_layers
        self.lr = lr
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.reg = reg
        self.user_enc = LabelEncoder()
        self.item_enc = LabelEncoder()
        self.train_losses = []

    def _init_weights(self, n_users, n_items):
        np.random.seed(42)
        d = self.embedding_dim
        # Embeddings
        self.U = np.random.normal(0, 0.01, (n_users, d))
        self.V = np.random.normal(0, 0.01, (n_items, d))

        # MLP layers: input = 2*d
        layer_dims = [2 * d] + list(self.hidden_layers)
        self.W = []
        self.b = []
        for i in range(len(layer_dims) - 1):
            fan_in = layer_dims[i]
            fan_out = layer_dims[i + 1]
            w = np.random.randn(fan_in, fan_out) * np.sqrt(2.0 / fan_in)
            self.W.append(w)
            self.b.append(np.zeros((1, fan_out)))

        # Output layer
        self.W_out = np.random.randn(layer_dims[-1], 1) * 0.01
        self.b_out = np.zeros((1, 1))

    def _relu(self, x):
        return np.maximum(0, x)

    def _forward(self, u_idx, i_idx):
        u_emb = self.U[u_idx]  # (batch, d)
        i_emb = self.V[i_idx]  # (batch, d)
        x = np.concatenate([u_emb, i_emb], axis=1)  # (batch, 2d)

        self.activations = [x]
        for W, b in zip(self.W, self.b):
            x = self._relu(np.dot(x, W) + b)
            self.activations.append(x)

        out = np.dot(x, self.W_out) + self.b_out  # (batch, 1)
        return out.flatten()

    def _mse_loss(self, preds, targets):
        return np.mean((preds - targets) ** 2)

    def fit(self, ratings_df):
        print("   🧠 Training Neural Collaborative Filtering (NCF)...")
        r = ratings_df.copy()

        # Encode users and items
        r["user_idx"] = self.user_enc.fit_transform(r["user_id"])
        r["item_idx"] = self.item_enc.fit_transform(r["product_id"])

        n_users = r["user_idx"].nunique()
        n_items = r["item_idx"].nunique()
        self._init_weights(n_users, n_items)

        scaler = MinMaxScaler(feature_range=(0, 1))
        r["rating_norm"] = scaler.fit_transform(r[["rating"]])
        self.scaler = scaler

        user_arr = r["user_idx"].values
        item_arr = r["item_idx"].values
        rating_arr = r["rating_norm"].values
        n = len(r)

        for epoch in range(self.n_epochs):
            perm = np.random.permutation(n)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, n, self.batch_size):
                idx = perm[start: start + self.batch_size]
                u_b = user_arr[idx]
                i_b = item_arr[idx]
                y_b = rating_arr[idx]

                # Forward
                preds = self._forward(u_b, i_b)
                loss = self._mse_loss(preds, y_b)
                epoch_loss += loss
                n_batches += 1

                # Backward (gradient of MSE)
                grad = 2 * (preds - y_b) / len(idx)

                # Output layer gradients
                last_act = self.activations[-1]
                dW_out = np.dot(last_act.T, grad.reshape(-1, 1))
                db_out = np.sum(grad)

                # Backprop through MLP (simplified)
                delta = np.dot(grad.reshape(-1, 1), self.W_out.T)

                dW_list, db_list = [], []
                for k in range(len(self.W) - 1, -1, -1):
                    act = self.activations[k]
                    relu_mask = (self.activations[k + 1] > 0).astype(float)
                    delta = delta * relu_mask
                    dW = np.dot(act.T, delta) + self.reg * self.W[k]
                    db = np.sum(delta, axis=0, keepdims=True)
                    dW_list.insert(0, dW)
                    db_list.insert(0, db)
                    delta = np.dot(delta, self.W[k].T)

                # Embedding gradients
                np.add.at(self.U, u_b, -self.lr * delta[:, :self.embedding_dim])
                np.add.at(self.V, i_b, -self.lr * delta[:, self.embedding_dim:])

                # Update weights
                for k in range(len(self.W)):
                    self.W[k] -= self.lr * dW_list[k]
                    self.b[k] -= self.lr * db_list[k]
                self.W_out -= self.lr * dW_out
                self.b_out -= self.lr * db_out

            avg_loss = epoch_loss / max(n_batches, 1)
            self.train_losses.append(avg_loss)
            if (epoch + 1) % 5 == 0:
                print(f"   Epoch {epoch+1}/{self.n_epochs} | Loss: {avg_loss:.5f}")

        self.ratings_df = r
        self.n_users = n_users
        self.n_items = n_items
        return self

    def predict(self, user_id, product_id):
        if user_id not in self.user_enc.classes_ or product_id not in self.item_enc.classes_:
            return None
        u_idx = self.user_enc.transform([user_id])[0]
        i_idx = self.item_enc.transform([product_id])[0]
        pred_norm = self._forward(np.array([u_idx]), np.array([i_idx]))[0]
        pred_norm = np.clip(pred_norm, 0, 1)
        return float(self.scaler.inverse_transform([[pred_norm]])[0][0])

    def evaluate(self, test_df):
        preds, actuals = [], []
        for _, row in test_df.iterrows():
            p = self.predict(row["user_id"], row["product_id"])
            if p is not None:
                preds.append(p)
                actuals.append(row["rating"])
        if preds:
            rmse = np.sqrt(np.mean((np.array(preds) - np.array(actuals)) ** 2))
            mae = np.mean(np.abs(np.array(preds) - np.array(actuals)))
            return {"rmse": round(rmse, 4), "mae": round(mae, 4), "n": len(preds)}
        return {}


# ─────────────────────────────────────────────
#  3. CONTEXT-AWARE RECOMMENDER
# ─────────────────────────────────────────────
class ContextAwareRecommender:
    """
    Boosts/adjusts recommendations based on:
    - Time of day (morning/afternoon/evening/night)
    - User location
    - Device type
    """

    CONTEXT_BOOSTS = {
        "time": {
            "morning": {"Books": 1.3, "Sports & Fitness": 1.2, "Electronics": 0.9},
            "afternoon": {"Electronics": 1.2, "Clothing": 1.1, "Home & Kitchen": 1.0},
            "evening": {"Home & Kitchen": 1.3, "Clothing": 1.2, "Books": 1.1},
            "night": {"Electronics": 1.3, "Books": 1.2, "Sports & Fitness": 0.9},
        },
        "device": {
            "mobile": {"Clothing": 1.2, "Books": 1.1, "Electronics": 1.1},
            "desktop": {"Electronics": 1.2, "Books": 1.2, "Home & Kitchen": 1.1},
            "tablet": {"Books": 1.3, "Electronics": 1.1, "Home & Kitchen": 1.1},
        },
    }

    def __init__(self, base_recommender):
        self.base = base_recommender

    def recommend(self, user_id, interactions_df, products_df, context: dict, n=10):
        """
        context = {"time_slot": "evening", "device": "mobile", "location": "Bangalore"}
        """
        base_recs = self.base.recommend(user_id, interactions_df, n_recommendations=n * 3)
        if not base_recs:
            return []

        product_map = products_df.set_index("product_id").to_dict("index")
        time_slot = context.get("time_slot", "afternoon")
        device = context.get("device", "desktop")

        boosted = []
        for pid, score in base_recs:
            product = product_map.get(pid, {})
            category = product.get("category", "")

            boost = 1.0
            boost *= self.CONTEXT_BOOSTS["time"].get(time_slot, {}).get(category, 1.0)
            boost *= self.CONTEXT_BOOSTS["device"].get(device, {}).get(category, 1.0)

            boosted.append((pid, score * boost))

        boosted.sort(key=lambda x: x[1], reverse=True)
        return boosted[:n]


# ─────────────────────────────────────────────
#  4. COLD START HANDLER
# ─────────────────────────────────────────────
class ColdStartHandler:
    """
    Strategies for new users and new products:
    - New Users: Popularity-based + Onboarding survey matching
    - New Products: Content-based fallback using description similarity
    """

    def __init__(self):
        self.popular_products = None
        self.category_trending = None

    def fit(self, interactions_df, products_df):
        # Global popularity ranking
        purchase_counts = (
            interactions_df[interactions_df["event_type"] == "purchase"]
            .groupby("product_id")["interaction_id"].count()
            .reset_index(name="purchase_count")
        )
        view_counts = (
            interactions_df.groupby("product_id")["interaction_id"]
            .count()
            .reset_index(name="view_count")
        )
        pop = pd.merge(purchase_counts, view_counts, on="product_id", how="outer").fillna(0)
        pop["popularity_score"] = 0.7 * pop["purchase_count"] + 0.3 * pop["view_count"]
        pop = pop.merge(products_df[["product_id", "avg_rating", "category"]], on="product_id")
        pop["final_score"] = pop["popularity_score"] * pop["avg_rating"]
        self.popular_products = pop.sort_values("final_score", ascending=False)

        # Category-level trending
        self.category_trending = (
            pop.groupby("category")
            .apply(lambda g: g.nlargest(5, "final_score")["product_id"].tolist())
            .to_dict()
        )
        return self

    def recommend_new_user(self, n=10, category_preference=None):
        """For completely new users — no interaction history"""
        if category_preference:
            subset = self.popular_products[
                self.popular_products["category"] == category_preference
            ]
            if len(subset) >= n:
                return subset.head(n)["product_id"].tolist()

        return self.popular_products.head(n)["product_id"].tolist()

    def recommend_survey_based(self, survey_answers: dict, n=10):
        """
        Onboarding survey: user selects interests
        survey_answers = {"interests": ["Electronics", "Books"], "budget": "medium"}
        """
        interests = survey_answers.get("interests", [])
        budget = survey_answers.get("budget", "medium")
        budget_ranges = {"low": (0, 50), "medium": (50, 200), "high": (200, 9999)}
        min_p, max_p = budget_ranges.get(budget, (0, 9999))

        filtered = self.popular_products[
            self.popular_products["category"].isin(interests)
        ]
        # We'd join with prices here; simplified version:
        return filtered.head(n)["product_id"].tolist()

    def recommend_new_product(self, product_id, cbf_model, n=10):
        """For new products with no ratings — use content similarity"""
        return cbf_model.get_similar_products(product_id, n=n)


# ─────────────────────────────────────────────
#  5. A/B TESTING FRAMEWORK
# ─────────────────────────────────────────────
class ABTestingFramework:
    """
    Compare Group A (Baseline) vs Group B (AI Recommendations)
    Metrics: CTR, Conversion Rate, AOV, Revenue Lift, Statistical Significance
    """

    def __init__(self):
        self.results = {}

    def run_analysis(self, interactions_df):
        print("\n" + "="*55)
        print("  A/B TESTING FRAMEWORK — RESULTS")
        print("="*55)

        df = interactions_df.copy()
        group_a = df[df["ab_group"] == "A"]
        group_b = df[df["ab_group"] == "B"]

        def calc_metrics(g):
            total = len(g)
            purchases = g[g["event_type"] == "purchase"]
            clicks = g[g["event_type"].isin(["click", "cart_add", "purchase"])]
            n_purchases = len(purchases)
            n_clicks = len(clicks)
            revenue = purchases["revenue"].sum()
            aov = revenue / n_purchases if n_purchases > 0 else 0
            return {
                "total_sessions": total,
                "purchases": n_purchases,
                "clicks": n_clicks,
                "conversion_rate": round(n_purchases / total * 100, 3),
                "ctr": round(n_clicks / total * 100, 3),
                "total_revenue": round(revenue, 2),
                "aov": round(aov, 2),
            }

        ma = calc_metrics(group_a)
        mb = calc_metrics(group_b)

        # Statistical significance (chi-squared for conversion)
        contingency = np.array([
            [ma["purchases"], ma["total_sessions"] - ma["purchases"]],
            [mb["purchases"], mb["total_sessions"] - mb["purchases"]],
        ])
        chi2, p_value, _, _ = chi2_contingency(contingency)

        # T-test on revenue (for users who purchased)
        rev_a = group_a[group_a["revenue"] > 0]["revenue"].values
        rev_b = group_b[group_b["revenue"] > 0]["revenue"].values
        t_stat, p_rev = ttest_ind(rev_b, rev_a) if len(rev_a) > 1 and len(rev_b) > 1 else (0, 1)

        # Compute lifts
        conv_lift = ((mb["conversion_rate"] - ma["conversion_rate"]) / (ma["conversion_rate"] + 1e-10)) * 100
        aov_lift = ((mb["aov"] - ma["aov"]) / (ma["aov"] + 1e-10)) * 100
        rev_lift = ((mb["total_revenue"] - ma["total_revenue"]) / (ma["total_revenue"] + 1e-10)) * 100
        ctr_lift = ((mb["ctr"] - ma["ctr"]) / (ma["ctr"] + 1e-10)) * 100

        self.results = {
            "group_a": ma,
            "group_b": mb,
            "lifts": {
                "conversion_rate_lift_pct": round(conv_lift, 2),
                "aov_lift_pct": round(aov_lift, 2),
                "revenue_lift_pct": round(rev_lift, 2),
                "ctr_lift_pct": round(ctr_lift, 2),
            },
            "statistical_tests": {
                "chi2_statistic": round(chi2, 4),
                "conversion_p_value": round(p_value, 4),
                "revenue_t_stat": round(t_stat, 4),
                "revenue_p_value": round(p_rev, 4),
                "conversion_significant": p_value < 0.05,
                "revenue_significant": p_rev < 0.05,
            },
        }

        # Print results
        print(f"\n{'Metric':<28} {'Group A (Baseline)':>20} {'Group B (AI Recs)':>18} {'Lift':>10}")
        print("-" * 80)
        metrics = [
            ("Conversion Rate", f"{ma['conversion_rate']}%", f"{mb['conversion_rate']}%", f"{conv_lift:+.1f}%"),
            ("Click-Through Rate", f"{ma['ctr']}%", f"{mb['ctr']}%", f"{ctr_lift:+.1f}%"),
            ("Avg Order Value", f"₹{ma['aov']}", f"₹{mb['aov']}", f"{aov_lift:+.1f}%"),
            ("Total Revenue", f"₹{ma['total_revenue']:,.0f}", f"₹{mb['total_revenue']:,.0f}", f"{rev_lift:+.1f}%"),
        ]
        for name, va, vb, lift in metrics:
            print(f"{name:<28} {va:>20} {vb:>18} {lift:>10}")

        print(f"\n📊 Statistical Significance:")
        print(f"   Conversion p-value: {p_value:.4f} {'✅ Significant' if p_value < 0.05 else '❌ Not Significant'}")
        print(f"   Revenue p-value:    {p_rev:.4f} {'✅ Significant' if p_rev < 0.05 else '❌ Not Significant'}")

        with open("/home/claude/recommendation_engine/outputs/ab_test_results.json", "w") as f:
            json.dump(self.results, f, indent=2)

        print("\n✅ A/B results saved!")
        return self.results


def run_all_advanced():
    import sys
    sys.path.insert(0, "/home/claude/recommendation_engine/models")
    from collaborative_filtering import SVDRecommender
    from content_based import ContentBasedRecommender

    print("\n" + "="*60)
    print("  ADVANCED MODELS — FULL EVALUATION")
    print("="*60)

    ratings = pd.read_csv("/home/claude/recommendation_engine/data/ratings.csv")
    interactions = pd.read_csv("/home/claude/recommendation_engine/data/interactions.csv")
    products = pd.read_csv("/home/claude/recommendation_engine/data/products.csv")
    users = pd.read_csv("/home/claude/recommendation_engine/data/users.csv")

    train_r, test_r = train_test_split(ratings, test_size=0.2, random_state=42)

    # Fit base models
    print("\n🔢 Fitting SVD for Hybrid...")
    svd = SVDRecommender(n_components=20)
    svd.fit(train_r)

    print("📝 Fitting CBF for Hybrid...")
    cbf = ContentBasedRecommender()
    cbf.fit(products)

    # Hybrid
    print("\n🔀 Building Hybrid Recommender...")
    hybrid = HybridRecommender(cf_weight=0.65, cbf_weight=0.35)
    hybrid.fit(svd, cbf)
    hybrid_recs = hybrid.recommend(42, interactions)
    pmap = products.set_index("product_id")["product_name"].to_dict()
    print("   Hybrid Recs for User 42:")
    for pid, score in hybrid_recs[:5]:
        print(f"   [{score:.4f}] {pmap.get(pid, pid)}")

    # NCF
    print("\n🧠 Training NCF (Neural Collaborative Filtering)...")
    ncf = NeuralCF(embedding_dim=32, hidden_layers=(64, 32), lr=0.005, n_epochs=15, batch_size=128)
    ncf.fit(train_r)
    ncf_metrics = ncf.evaluate(test_r)
    print(f"   NCF RMSE: {ncf_metrics.get('rmse', 'N/A')} | MAE: {ncf_metrics.get('mae', 'N/A')}")

    # Context-Aware
    print("\n🌍 Testing Context-Aware Recommendations...")
    ctx_rec = ContextAwareRecommender(hybrid)
    ctx_recs = ctx_rec.recommend(
        42, interactions, products,
        context={"time_slot": "evening", "device": "mobile"},
        n=5,
    )
    print("   Evening/Mobile Recs for User 42:")
    for pid, score in ctx_recs:
        print(f"   [{score:.4f}] {pmap.get(pid, pid)}")

    # Cold Start
    print("\n❄️  Cold Start Strategy...")
    cold = ColdStartHandler()
    cold.fit(interactions, products)
    new_user_recs = cold.recommend_new_user(n=5, category_preference="Electronics")
    print("   New User (Electronics preference):")
    for pid in new_user_recs:
        print(f"   → {pmap.get(pid, pid)}")

    # A/B Testing
    ab = ABTestingFramework()
    ab_results = ab.run_analysis(interactions)

    # Save all metrics
    all_metrics = {
        "ncf": ncf_metrics,
        "ab_test": ab_results["lifts"],
        "hybrid_top_rec_user_42": [(int(p), float(s)) for p, s in hybrid_recs[:5]],
    }
    with open("/home/claude/recommendation_engine/outputs/advanced_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    print("\n✅ All advanced models evaluated!")
    return hybrid, ncf, cold, ab


if __name__ == "__main__":
    run_all_advanced()
