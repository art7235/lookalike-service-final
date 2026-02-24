import pandas as pd
import numpy as np
import pickle
import os
from lightgbm import LGBMClassifier

FEATURE_COLS = [
    "age_bucket", "gender_cd", "region_type", "vip_status",
    "tx_count", "tx_unique_merchants", "online_share", "avg_amount_bucket",
    "account_count", "active_accounts",
    "auto", "traveler", "entrepreneur",
    "receipt_count", "avg_items_cost", "total_items",
]

MODEL_PATH = "models/lookalike_model.pkl"
FEATURES_PATH = "models/user_features.pkl"


def get_feature_cols(df: pd.DataFrame) -> list:
    return [c for c in FEATURE_COLS if c in df.columns]


def build_target(features_df: pd.DataFrame,
                 offer_activation: pd.DataFrame,
                 offer_reward: pd.DataFrame,
                 transactions: pd.DataFrame,
                 merchants: pd.DataFrame) -> pd.Series:
    positive_users = set()

    if not offer_reward.empty and "user_id" in offer_reward.columns:
        positive_users.update(offer_reward["user_id"].unique())

    if len(positive_users) < 10:
        if "tx_count" in features_df.columns:
            threshold = features_df["tx_count"].quantile(0.90)
            return (features_df["tx_count"] > threshold).astype(int)
        else:
            return pd.Series(0, index=features_df.index)

    return features_df["user_id"].isin(positive_users).astype(int)


def train_model(features_df: pd.DataFrame, offer_activation: pd.DataFrame,
                transactions: pd.DataFrame, merchants: pd.DataFrame,
                offers: pd.DataFrame, offer_reward: pd.DataFrame = None):

    if features_df.empty:
        return None

    if offer_reward is None:
        offer_reward = pd.DataFrame()

    features_df = features_df.copy()

    y = build_target(features_df, offer_activation, offer_reward, transactions, merchants)

    feat_cols = get_feature_cols(features_df)
    if not feat_cols:
        return None

    X = features_df[feat_cols].fillna(0)

    pos = int(y.sum())
    neg = len(y) - pos

    if pos < 5:
        print(f"[train] Слишком мало позитивных примеров: {pos}, пропускаем обучение")
        return None

    scale = min(neg / pos if pos > 0 else 1.0, 20.0)
    print(f"[train] pos={pos}, neg={neg}, scale_pos_weight={scale:.1f}, features={feat_cols}")

    model = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=63,
        max_depth=6,
        min_child_samples=20,
        scale_pos_weight=scale,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
        reg_alpha=0.1,
        reg_lambda=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
    )
    model.fit(X, y)
    return model


def save_model(model, user_features: pd.DataFrame):
    os.makedirs("models", exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(FEATURES_PATH, "wb") as f:
        pickle.dump(user_features, f)


def load_model():
    if not os.path.exists(MODEL_PATH):
        return None, None
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(FEATURES_PATH, "rb") as f:
        user_features = pickle.load(f)
    return model, user_features


def predict_lookalike(model, user_features: pd.DataFrame,
                      offer_id: int, merchant_id: int,
                      transactions: pd.DataFrame, merchants: pd.DataFrame,
                      offers: pd.DataFrame, top_n: int = 100):
    if model is None or user_features is None or user_features.empty:
        return [], []

    offer_row = offers[offers["offer_id"] == offer_id] if not offers.empty else pd.DataFrame()
    if offer_row.empty:
        return None, None

    merchant_row = merchants[merchants["merchant_id_offer"] == merchant_id] if not merchants.empty else pd.DataFrame()
    if merchant_row.empty:
        return None, None

    brand_dks = merchant_row["brand_dk"].unique()

    existing_users = set()
    if not transactions.empty and len(brand_dks) > 0:
        start_date = pd.to_datetime(offer_row.iloc[0].get("start_date", None), errors="coerce")
        tx_merchant = transactions[transactions["brand_dk"].isin(brand_dks)]
        if pd.notna(start_date) and "event_date" in transactions.columns:
            tx_merchant = tx_merchant[
                pd.to_datetime(tx_merchant["event_date"], errors="coerce") < start_date
            ]
        existing_users = set(tx_merchant["user_id"].unique())

    candidates = user_features[~user_features["user_id"].isin(existing_users)].copy()

    feat_cols = get_feature_cols(candidates)
    if not feat_cols or candidates.empty:
        return [], []

    X = candidates[feat_cols].fillna(0)
    scores = model.predict_proba(X)[:, 1]
    candidates = candidates.copy()
    candidates["score"] = scores

    top = candidates.nlargest(top_n, "score")[["user_id", "score"]]

    reasons = _get_reasons(model, X, feat_cols)

    audience = [
        {"user_id": int(row["user_id"]), "score": round(float(row["score"]), 4)}
        for _, row in top.iterrows()
    ]
    return audience, reasons


def _get_reasons(model, X: pd.DataFrame, feat_cols: list) -> list:
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        sample = X.iloc[:min(200, len(X))]
        shap_values = explainer.shap_values(sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        mean_abs = np.abs(shap_values).mean(axis=0)
        mean_signed = shap_values.mean(axis=0)
        total = mean_abs.sum() + 1e-9
        reasons = sorted(
            [{"feature": f, "impact": round(float(mean_signed[i]) / total, 4)}
             for i, f in enumerate(feat_cols)],
            key=lambda x: abs(x["impact"]), reverse=True
        )[:5]
    except Exception:
        importances = model.feature_importances_
        total = sum(importances) + 1e-9
        reasons = sorted(
            [{"feature": f, "impact": round(float(imp) / total, 4)}
             for f, imp in zip(feat_cols, importances)],
            key=lambda x: abs(x["impact"]), reverse=True
        )[:5]
    return reasons