from __future__ import annotations
import numpy as np
import pandas as pd
from config import DEMO_DATA, RAW_DATA, RANDOM_STATE

FEATURES = ["shipping_mode", "market", "region", "category", "scheduled_days", "order_value", "quantity", "supplier_reliability", "distance_km", "month", "is_peak_season"]
TARGET = "late_delivery"


def make_demo_data(n: int = 5000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Create clearly-labelled synthetic training/demo data; not real company records."""
    rng = np.random.default_rng(seed)
    modes = rng.choice(["Standard", "First Class", "Second Class", "Same Day"], n, p=[.48, .18, .26, .08])
    markets = rng.choice(["North America", "Europe", "LATAM", "Asia Pacific"], n)
    regions = rng.choice(["North", "South", "East", "West", "Central"], n)
    categories = rng.choice(["Electronics", "Apparel", "Home", "Sports", "Office"], n)
    scheduled = rng.integers(1, 8, n)
    value = np.round(rng.lognormal(4.1, .75, n), 2)
    quantity = rng.integers(1, 9, n)
    reliability = np.round(rng.uniform(.65, 1.0, n), 3)
    distance = np.round(rng.gamma(2.2, 420, n), 1)
    month = rng.integers(1, 13, n)
    peak = np.isin(month, [11, 12]).astype(int)
    mode_penalty = np.select([modes == "Standard", modes == "Second Class", modes == "First Class", modes == "Same Day"], [.45, .2, -.25, -.7])
    market_penalty = np.select([markets == "Asia Pacific", markets == "LATAM", markets == "Europe"], [.25, .2, -.05], default=0)
    logit = (1.2 - .48 * scheduled + 1.0 * (1-reliability)*4 + distance/2600 + .12*np.log1p(value) + .08*quantity + .65*peak + mode_penalty + market_penalty)
    probability = 1 / (1 + np.exp(-logit))
    late = rng.binomial(1, probability)
    return pd.DataFrame({"shipping_mode": modes, "market": markets, "region": regions, "category": categories,
        "scheduled_days": scheduled, "order_value": value, "quantity": quantity,
        "supplier_reliability": reliability, "distance_km": distance, "month": month,
        "is_peak_season": peak, TARGET: late})


def load_training_data() -> tuple[pd.DataFrame, str]:
    if RAW_DATA.exists():
        df = pd.read_csv(RAW_DATA, encoding="latin-1")
        # Normalize DataCo column names. Only pre-delivery/order-time fields are eligible.
        rename = {"Shipping Mode":"shipping_mode", "Market":"market", "Order Region":"region",
                  "Category Name":"category", "Days for shipment (scheduled)":"scheduled_days",
                  "Sales":"order_value", "Order Item Quantity":"quantity",
                  "Late_delivery_risk":"late_delivery", "order date (DateOrders)":"order_date"}
        df = df.rename(columns=rename)
        required = ["shipping_mode", "market", "region", "category", "scheduled_days", "order_value", "quantity", "late_delivery"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"DataCo file is missing required columns: {missing}")
        # Supplier reliability and distance are unavailable in this public dataset; use neutral values.
        df["supplier_reliability"] = 0.85
        df["distance_km"] = 500.0
        if "order_date" in df:
            dt = pd.to_datetime(df["order_date"], errors="coerce")
            df["month"] = dt.dt.month.fillna(6).astype(int)
        else:
            df["month"] = 6
        df["is_peak_season"] = df["month"].isin([11,12]).astype(int)
        # Exclude all post-outcome fields and identifiers. DataCo target may encode its historical label definition.
        df = df[FEATURES + [TARGET]].copy()
        df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
        df = df.dropna(subset=[TARGET])
        df[TARGET] = df[TARGET].astype(int)
        return df, "DataCo Smart Supply Chain (user-provided CSV; historical label)"
    if not DEMO_DATA.exists():
        DEMO_DATA.parent.mkdir(parents=True, exist_ok=True)
        make_demo_data().to_csv(DEMO_DATA, index=False)
    return pd.read_csv(DEMO_DATA), "Synthetic demonstration dataset (not real transactions)"
