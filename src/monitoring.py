"""
Lightweight drift-detection utility using the Population Stability Index (PSI) to
compare incoming (production) feature distributions against the training distribution.
Stands in for the "drift-detection check" step in the system architecture.

Rule of thumb interpretation of PSI per feature:
  < 0.1  -> no significant shift
  0.1-0.25 -> moderate shift, worth investigating
  > 0.25 -> significant shift, investigate / consider retraining
"""
from typing import Dict

import numpy as np
import pandas as pd


def _psi_for_feature(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    breakpoints = np.quantile(expected, np.linspace(0, 1, bins + 1))
    breakpoints[0], breakpoints[-1] = -np.inf, np.inf
    breakpoints = np.unique(breakpoints)

    expected_pct = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    actual_pct = np.histogram(actual, bins=breakpoints)[0] / max(len(actual), 1)

    # Avoid division by zero / log(0)
    expected_pct = np.where(expected_pct == 0, 1e-6, expected_pct)
    actual_pct = np.where(actual_pct == 0, 1e-6, actual_pct)

    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


def compute_drift_report(
    reference_df: pd.DataFrame, current_df: pd.DataFrame, feature_columns: list
) -> Dict[str, Dict]:
    """Returns a PSI score + flag for each feature comparing current_df (recent
    production traffic) against reference_df (the training distribution)."""
    report = {}
    for col in feature_columns:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        psi = _psi_for_feature(reference_df[col].values, current_df[col].values)
        if psi < 0.1:
            status = "stable"
        elif psi < 0.25:
            status = "moderate_shift"
        else:
            status = "significant_shift"
        report[col] = {"psi": round(psi, 4), "status": status}
    return report


if __name__ == "__main__":
    import json
    import os

    train_df = pd.read_csv(os.path.join("data", "processed", "train.csv"))
    test_df = pd.read_csv(os.path.join("data", "processed", "test.csv"))
    with open(os.path.join("models", "feature_columns.json")) as f:
        feature_columns = json.load(f)

    report = compute_drift_report(train_df, test_df, feature_columns)
    flagged = {k: v for k, v in report.items() if v["status"] != "stable"}
    print(json.dumps(report, indent=2))
    print(f"\n{len(flagged)} of {len(report)} features show drift beyond 'stable'.")
