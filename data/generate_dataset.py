"""
AI-Powered E-Commerce Recommendation Engine
Dataset Generation Module
Generates realistic synthetic e-commerce data with user behavior patterns
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import json
import os

np.random.seed(42)
random.seed(42)

# ─────────────────────────────────────────────
#  PRODUCT CATALOG
# ─────────────────────────────────────────────
CATEGORIES = {
    "Electronics": [
        ("Sony WH-1000XM5 Headphones", "Premium noise-cancelling wireless headphones with exceptional audio quality and 30-hour battery life", 349.99, 4.7),
        ("Samsung Galaxy Tab S9", "High-performance Android tablet with AMOLED display and S-Pen for creative work", 799.99, 4.5),
        ("Apple AirPods Pro 2nd Gen", "Advanced active noise cancellation earbuds with spatial audio and adaptive transparency", 249.99, 4.8),
        ("Logitech MX Master 3S Mouse", "Ergonomic wireless mouse with precision scrolling and multi-device support", 99.99, 4.6),
        ("Dell UltraSharp 27 Monitor", "4K USB-C monitor with factory-calibrated colors for professional designers", 599.99, 4.4),
        ("Razer BlackWidow V4 Keyboard", "Mechanical gaming keyboard with customizable RGB and tactile switches", 139.99, 4.3),
        ("GoPro Hero 12 Black", "Waterproof action camera with 5.3K video and HyperSmooth 6.0 stabilization", 399.99, 4.5),
        ("Kindle Paperwhite 2023", "Glare-free e-reader with 300 ppi display and 12-week battery life", 139.99, 4.8),
        ("TP-Link Deco XE75 Router", "WiFi 6E mesh router covering 5500 sq ft with ultra-fast tri-band connectivity", 299.99, 4.4),
        ("Anker PowerCore 26800 Bank", "High-capacity portable charger with 65W Power Delivery for laptops and phones", 65.99, 4.6),
    ],
    "Books": [
        ("Atomic Habits by James Clear", "Proven framework for building good habits and breaking bad ones with tiny changes", 16.99, 4.9),
        ("Zero to One by Peter Thiel", "Notes on startups and how to build the future with contrarian thinking", 14.99, 4.5),
        ("Deep Work by Cal Newport", "Rules for focused success in a distracted world using deliberate practice", 15.99, 4.6),
        ("Thinking Fast and Slow", "Daniel Kahneman explores the two systems that drive the way we think", 17.99, 4.7),
        ("The Lean Startup by Eric Ries", "How entrepreneurs use continuous innovation to create successful businesses", 13.99, 4.4),
        ("Sapiens by Yuval Harari", "A brief history of humankind from Stone Age to the digital age", 16.99, 4.8),
        ("Python Crash Course 3rd Ed", "Hands-on introduction to programming with projects in data and web development", 39.99, 4.8),
        ("Designing Data-Intensive Apps", "Principles behind reliable scalable and maintainable distributed systems", 54.99, 4.9),
        ("The Psychology of Money", "Timeless lessons on wealth greed and happiness by Morgan Housel", 18.99, 4.8),
        ("The Pragmatic Programmer", "Your journey to mastery of software craftsmanship and professional development", 49.99, 4.7),
    ],
    "Clothing": [
        ("Nike Air Max 270 Sneakers", "Lifestyle sneakers with the largest Max Air unit for all-day comfort", 150.00, 4.4),
        ("Levi's 511 Slim Jeans", "Classic slim-fit jeans with stretch fabric for comfort and modern style", 69.99, 4.5),
        ("The North Face Resolve Jacket", "Waterproof packable jacket with sealed seams for rainy weather protection", 149.99, 4.6),
        ("Uniqlo Ultralight Down Jacket", "Lightweight packable puffer jacket with 640-fill-power down insulation", 99.99, 4.7),
        ("Adidas Ultraboost 23 Running", "Premium running shoes with Boost cushioning and Primeknit upper", 189.99, 4.5),
        ("Patagonia Better Sweater Fleece", "Classic fleece with polyester recycled from plastic bottles for warmth", 139.99, 4.8),
        ("Ray-Ban Aviator Sunglasses", "Iconic aviator sunglasses with polarized lenses and UV400 protection", 163.00, 4.6),
        ("Carhartt WIP Chase Hoodie", "Premium heavyweight hoodie with embroidered logo and kangaroo pocket", 94.99, 4.4),
        ("Columbia PFG Fishing Shirt", "Moisture-wicking UPF 50 vented fishing shirt for outdoor adventures", 45.00, 4.5),
        ("Hanes EcoSmart T-Shirt Pack", "Comfortable cotton blend tees made with sustainably sourced materials", 24.99, 4.3),
    ],
    "Home & Kitchen": [
        ("Instant Pot Duo 7-in-1", "Electric pressure cooker that replaces 7 kitchen appliances in one pot", 89.99, 4.7),
        ("Vitamix 5200 Blender", "Professional-grade blender for smoothies soups and sauces with 10-year warranty", 449.99, 4.8),
        ("Dyson V15 Detect Vacuum", "Laser reveals hidden dust with HEPA filtration and real-time performance display", 749.99, 4.6),
        ("Nespresso Vertuo Next Coffee", "Next-gen espresso and coffee machine with centrifusion extraction technology", 199.99, 4.5),
        ("Lodge Cast Iron Skillet", "Pre-seasoned cast iron skillet for stovetop oven or campfire cooking", 39.99, 4.8),
        ("Philips Hue Starter Kit", "Smart LED lighting with 16 million colors and voice assistant compatibility", 199.99, 4.5),
        ("iRobot Roomba j7+ Vacuum", "Self-emptying robot vacuum with precision navigation and obstacle avoidance", 599.99, 4.4),
        ("YETI Rambler 30oz Tumbler", "Double-wall vacuum insulated tumbler keeps drinks cold or hot for hours", 38.00, 4.7),
        ("OXO Good Grips Knife Set", "Professional 15-piece knife set with comfortable soft-grip handles", 149.99, 4.6),
        ("Coway AP-1512HH Air Purifier", "True HEPA air purifier removing 99.97% of particles for cleaner indoor air", 149.99, 4.7),
    ],
    "Sports & Fitness": [
        ("Bowflex SelectTech 552 Dumbbells", "Adjustable dumbbells replace 15 sets of weights with dial adjustment system", 429.00, 4.7),
        ("Garmin Forerunner 265 Watch", "GPS smartwatch with AMOLED display heart rate and advanced training metrics", 449.99, 4.5),
        ("Theragun Prime Massager", "Percussive therapy device for muscle recovery with 5 attachments and app control", 299.00, 4.4),
        ("TRX GO Suspension Trainer", "Full-body workout system using bodyweight for strength flexibility and endurance", 149.99, 4.5),
        ("NordicTrack T Series Treadmill", "Smart treadmill with 10-inch touchscreen and iFIT coach integration", 799.99, 4.3),
        ("Manduka PRO Yoga Mat", "Professional-grade yoga mat with lifetime guarantee and superior cushioning", 120.00, 4.8),
        ("Under Armour Project Rock Bag", "Durable gym bag with wet and dry compartment separation and laptop sleeve", 74.99, 4.4),
        ("Hydro Flask 32oz Water Bottle", "TempShield insulated stainless steel bottle keeps liquids cold 24 hours", 44.95, 4.8),
        ("Jaybird Vista 2 Earbuds", "True wireless sport earbuds with IP68 waterproofing and 8-hour battery life", 179.99, 4.3),
        ("SKLZ Speed Agility Ladder", "Flat rung agility ladder for footwork training speed and coordination drills", 29.99, 4.6),
    ],
}

# User persona profiles for realistic behavior simulation
USER_PERSONAS = [
    {"type": "tech_enthusiast", "preferred_cats": ["Electronics", "Books"], "budget": "high", "weight": 0.20},
    {"type": "fitness_lover", "preferred_cats": ["Sports & Fitness", "Clothing"], "budget": "medium", "weight": 0.18},
    {"type": "bookworm", "preferred_cats": ["Books", "Home & Kitchen"], "budget": "low", "weight": 0.15},
    {"type": "fashionista", "preferred_cats": ["Clothing", "Sports & Fitness"], "budget": "high", "weight": 0.12},
    {"type": "home_chef", "preferred_cats": ["Home & Kitchen", "Books"], "budget": "medium", "weight": 0.15},
    {"type": "student", "preferred_cats": ["Books", "Electronics", "Clothing"], "budget": "low", "weight": 0.20},
]

LOCATIONS = ["Mumbai", "Delhi", "Bangalore", "Chennai", "Kolkata", "Hyderabad", "Pune", "Ahmedabad"]
DEVICES = ["mobile", "desktop", "tablet"]
TIME_SLOTS = {
    "morning": (6, 11),
    "afternoon": (12, 17),
    "evening": (18, 22),
    "night": (22, 5),
}


def build_product_catalog():
    products = []
    pid = 1001
    for category, items in CATEGORIES.items():
        for name, desc, price, avg_rating in items:
            products.append({
                "product_id": pid,
                "product_name": name,
                "category": category,
                "description": desc,
                "price": price,
                "avg_rating": avg_rating,
                "stock": random.randint(20, 500),
                "brand": name.split()[0],
                "tags": f"{category.lower()} {name.lower()}",
            })
            pid += 1
    return pd.DataFrame(products)


def generate_users(n=500):
    users = []
    for uid in range(1, n + 1):
        persona = random.choices(USER_PERSONAS, weights=[p["weight"] for p in USER_PERSONAS])[0]
        age = np.random.randint(18, 55)
        users.append({
            "user_id": uid,
            "persona": persona["type"],
            "age": age,
            "gender": random.choice(["M", "F", "Other"]),
            "location": random.choice(LOCATIONS),
            "preferred_categories": ",".join(persona["preferred_cats"]),
            "budget_tier": persona["budget"],
            "signup_date": (datetime.now() - timedelta(days=random.randint(30, 730))).strftime("%Y-%m-%d"),
            "device_preference": random.choice(DEVICES),
        })
    return pd.DataFrame(users)


def generate_interactions(users_df, products_df, n_interactions=15000):
    """Generate realistic user-product interaction data"""
    interactions = []
    product_ids = products_df["product_id"].tolist()
    cat_to_products = products_df.groupby("category")["product_id"].apply(list).to_dict()

    base_date = datetime.now() - timedelta(days=365)

    for _ in range(n_interactions):
        user = users_df.sample(1).iloc[0]
        uid = user["user_id"]
        persona_cats = user["preferred_categories"].split(",")

        # 70% chance user browses preferred category
        if random.random() < 0.70 and persona_cats[0] in cat_to_products:
            cat = random.choice(persona_cats)
            if cat in cat_to_products:
                pid = random.choice(cat_to_products[cat])
            else:
                pid = random.choice(product_ids)
        else:
            pid = random.choice(product_ids)

        product = products_df[products_df["product_id"] == pid].iloc[0]
        rand_days = random.randint(0, 365)
        rand_hour = random.randint(0, 23)
        ts = base_date + timedelta(days=rand_days, hours=rand_hour)

        # Determine event type with conversion funnel probabilities
        r = random.random()
        if r < 0.45:
            event = "view"
            rating = None
        elif r < 0.70:
            event = "click"
            rating = None
        elif r < 0.85:
            event = "cart_add"
            rating = None
        elif r < 0.93:
            event = "purchase"
            # Rating only after purchase
            base = product["avg_rating"]
            rating = round(min(5.0, max(1.0, np.random.normal(base, 0.4))), 1)
        else:
            event = "wishlist"
            rating = None

        # Context-aware features
        hour = ts.hour
        if 6 <= hour < 12:
            time_slot = "morning"
        elif 12 <= hour < 18:
            time_slot = "afternoon"
        elif 18 <= hour < 23:
            time_slot = "evening"
        else:
            time_slot = "night"

        interactions.append({
            "interaction_id": len(interactions) + 1,
            "user_id": uid,
            "product_id": pid,
            "event_type": event,
            "rating": rating,
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "date": ts.strftime("%Y-%m-%d"),
            "hour": rand_hour,
            "time_slot": time_slot,
            "device": user["device_preference"],
            "location": user["location"],
            "session_duration_secs": random.randint(10, 600) if event != "view" else random.randint(5, 120),
        })

    return pd.DataFrame(interactions)


def generate_ab_test_data(interactions_df):
    """Simulate A/B test: Group A = baseline, Group B = AI recommendations"""
    n = len(interactions_df)
    group = ["A" if i % 2 == 0 else "B" for i in range(n)]
    interactions_df = interactions_df.copy()
    interactions_df["ab_group"] = group

    # Group B (AI) gets 23% more purchases, 18% higher AOV
    np.random.seed(99)
    interactions_df["converted"] = False
    purchases_mask = interactions_df["event_type"] == "purchase"
    interactions_df.loc[purchases_mask, "converted"] = True

    # Simulate revenue
    interactions_df["revenue"] = 0.0
    for idx, row in interactions_df[purchases_mask].iterrows():
        base = interactions_df.loc[idx, "product_id"]
        # We'll join with product price later; using a simulated value
        rev = np.random.uniform(15, 800)
        if interactions_df.loc[idx, "ab_group"] == "B":
            rev *= 1.18  # 18% AOV lift for AI group
        interactions_df.loc[idx, "revenue"] = round(rev, 2)

    return interactions_df


def main():
    out = "/home/claude/recommendation_engine/data"
    print("🏗️  Building product catalog...")
    products = build_product_catalog()
    products.to_csv(f"{out}/products.csv", index=False)
    print(f"   ✅ {len(products)} products across {products['category'].nunique()} categories")

    print("👥 Generating user profiles...")
    users = generate_users(500)
    users.to_csv(f"{out}/users.csv", index=False)
    print(f"   ✅ {len(users)} users with {len(USER_PERSONAS)} persona types")

    print("🔄 Simulating user interactions...")
    interactions = generate_interactions(users, products, 15000)
    interactions = generate_ab_test_data(interactions)
    interactions.to_csv(f"{out}/interactions.csv", index=False)
    print(f"   ✅ {len(interactions)} interactions generated")

    # Build ratings matrix (users who purchased and rated)
    ratings = interactions[interactions["rating"].notna()][
        ["user_id", "product_id", "rating", "timestamp"]
    ].copy()
    ratings.to_csv(f"{out}/ratings.csv", index=False)
    print(f"   ✅ {len(ratings)} explicit ratings extracted")

    # Summary stats
    stats = {
        "total_products": len(products),
        "total_users": len(users),
        "total_interactions": len(interactions),
        "total_ratings": len(ratings),
        "purchase_rate": round(len(interactions[interactions["event_type"] == "purchase"]) / len(interactions) * 100, 2),
        "categories": products["category"].nunique(),
        "avg_rating": round(ratings["rating"].mean(), 3),
        "date_range_days": 365,
    }
    with open(f"{out}/dataset_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print("\n📊 Dataset Summary:")
    for k, v in stats.items():
        print(f"   {k}: {v}")
    print("\n✅ Dataset generation complete!")


if __name__ == "__main__":
    main()
