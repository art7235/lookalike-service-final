import pandas as pd
import numpy as np
from typing import Dict

DRIFT_THRESHOLD = 0.15
KS_THRESHOLD = 0.1


def check_drift(old_features: pd.DataFrame, new_features: pd.DataFrame) -> dict:
    if old_features is None or new_features is None:
        return {"drift_detected": False, "drift_score": 0.0, "action_taken": "none"}
    if old_features.empty or new_features.empty:
        return {"drift_detected": False, "drift_score": 0.0, "action_taken": "none"}

    numeric_cols = old_features.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != "user_id" and c in new_features.columns]

    if not numeric_cols:
        return {"drift_detected": False, "drift_score": 0.0, "action_taken": "none"}

    psi_scores = []
    ks_scores = []

    for col in numeric_cols:
        old_col = old_features[col].fillna(0)
        new_col = new_features[col].fillna(0)

        psi = compute_psi(old_col, new_col)
        psi_scores.append(psi)

        ks = compute_ks(old_col, new_col)
        ks_scores.append(ks)

    drift_score = float(np.mean(psi_scores)) if psi_scores else 0.0
    ks_score = float(np.mean(ks_scores)) if ks_scores else 0.0

    drift_detected = drift_score > DRIFT_THRESHOLD or ks_score > KS_THRESHOLD

    return {
        "drift_detected": drift_detected,
        "drift_score": round(drift_score, 4),
        "ks_score": round(ks_score, 4),
        "action_taken": "retrained" if drift_detected else "none"
    }


def compute_psi(expected: pd.Series, actual: pd.Series, buckets: int = 10) -> float:
    try:
        combined = pd.concat([expected, actual])
        bins = np.percentile(combined.dropna(), np.linspace(0, 100, buckets + 1))
        bins = np.unique(bins)
        if len(bins) < 2:
            return 0.0

        exp_counts = pd.cut(expected, bins=bins, labels=False, include_lowest=True).value_counts(normalize=True).sort_index()
        act_counts = pd.cut(actual, bins=bins, labels=False, include_lowest=True).value_counts(normalize=True).sort_index()

        exp_counts = exp_counts.reindex(range(len(bins) - 1), fill_value=1e-4)
        act_counts = act_counts.reindex(range(len(bins) - 1), fill_value=1e-4)

        exp_counts = exp_counts.replace(0, 1e-4)
        act_counts = act_counts.replace(0, 1e-4)

        psi = np.sum((act_counts - exp_counts) * np.log(act_counts / exp_counts))
        return float(abs(psi))
    except Exception:
        return 0.0


def compute_ks(expected: pd.Series, actual: pd.Series) -> float:
    try:
        from scipy import stats
        stat, _ = stats.ks_2samp(expected.dropna(), actual.dropna())
        return float(stat)
    except Exception:
        try:
            combined_sorted = np.sort(np.concatenate([expected.dropna(), actual.dropna()]))
            if len(combined_sorted) == 0:
                return 0.0
            cdf_exp = np.searchsorted(np.sort(expected.dropna()), combined_sorted, side='right') / max(len(expected.dropna()), 1)
            cdf_act = np.searchsorted(np.sort(actual.dropna()), combined_sorted, side='right') / max(len(actual.dropna()), 1)
            return float(np.max(np.abs(cdf_exp - cdf_act)))
        except Exception:
            return 0.0