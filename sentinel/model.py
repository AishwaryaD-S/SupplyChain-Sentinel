from __future__ import annotations
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from config import MODEL_DIR, MODEL_PATH, METRICS_PATH, RANDOM_STATE
from sentinel.data import FEATURES, TARGET, load_training_data

CAT = ["shipping_mode", "market", "region", "category"]
NUM = [c for c in FEATURES if c not in CAT]


def train_and_save():
    df, source = load_training_data()
    X, y = df[FEATURES], df[TARGET]
    if y.nunique() < 2:
        raise ValueError("Training data must contain both late and on-time examples.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=RANDOM_STATE, stratify=y)
    prep = ColumnTransformer([
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CAT),
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUM)
    ])
    model = Pipeline([("preprocess", prep), ("classifier", RandomForestClassifier(n_estimators=250, min_samples_leaf=3, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1))])
    model.fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= .5).astype(int)
    metrics = {"source": source, "rows": int(len(df)), "features": FEATURES,
        "accuracy": float(accuracy_score(y_test, pred)), "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)), "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, prob)), "pr_auc": float(average_precision_score(y_test, prob)),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(), "test_rows": int(len(y_test)),
        "threshold": .5, "caveat": "Synthetic data metrics are demonstration-only. DataCo metrics describe retrospective labels and do not prove prospective deployment performance."}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return model, metrics


def load_model():
    if not MODEL_PATH.exists():
        return train_and_save()[0]
    return joblib.load(MODEL_PATH)
