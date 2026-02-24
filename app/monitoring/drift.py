import pandas as pd
import numpy as np
from typing import Dict

DRIFT_THRESHOLD = 0.3

def check_drift(old_features: pd.DataFrame, new_features: pd.DataFrame) -> dict:
    if old_features.empty or new_features.empty:
        return {"drift_detected": False, "drift_score": 0.0, "action_taken": "none"}

    numeric_cols = old_features.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != "user_id" and c in new_features.columns]

    if not numeric_cols:
        return {"drift_detected": False, "drift_score": 0.0, "action_taken": "none"}

    psi_scores = []
    for col in numeric_cols:
        psi = compute_psi(old_features[col].fillna(0), new_features[col].fillna(0))
        psi_scores.append(psi)

    drift_score = float(np.mean(psi_scores)) if psi_scores else 0.0
    drift_detected = drift_score > DRIFT_THRESHOLD

    return {
        "drift_detected": drift_detected,
        "drift_score": round(drift_score, 4),
        "action_taken": "retrained" if drift_detected else "none"
    }


def compute_psi(expected: pd.Series, actual: pd.Series, buckets: int = 10) -> float:
    def get_buckets(s, bins):
        return pd.cut(s, bins=bins, labels=False, include_lowest=True)

    try:
        combined = pd.concat([expected, actual])
        bins = np.percentile(combined.dropna(), np.linspace(0, 100, buckets + 1))
        bins = np.unique(bins)
        if len(bins) < 2:
            return 0.0

        exp_counts = get_buckets(expected, bins).value_counts(normalize=True).sort_index()
        act_counts = get_buckets(actual, bins).value_counts(normalize=True).sort_index()

        exp_counts = exp_counts.reindex(range(len(bins) - 1), fill_value=1e-4)
        act_counts = act_counts.reindex(range(len(bins) - 1), fill_value=1e-4)

        exp_counts = exp_counts.replace(0, 1e-4)
        act_counts = act_counts.replace(0, 1e-4)

        psi = np.sum((act_counts - exp_counts) * np.log(act_counts / exp_counts))
        return float(abs(psi))
    except Exception:
        return 0.0