"""
Session-scoped fixture that prepares a small synthetic dataset and trains a fast
(logistic regression only) model so tests/test_api.py can exercise the real API
end-to-end without requiring the full train.py run (all 4 candidate models + SMOTE).
"""
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import joblib  # noqa: E402
import pytest  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from src.data_processing import engineer_features, generate_synthetic_dataset, split_and_save  # noqa: E402
from src.train import FEATURE_COLUMNS  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def trained_test_model(tmp_path_factory):
    os.makedirs("models", exist_ok=True)
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)

    df = generate_synthetic_dataset(n_rows=2000, fraud_rate=0.02)
    engineered = engineer_features(df)
    split_and_save(engineered, test_size=0.2)

    import pandas as pd
    train_df = pd.read_csv(os.path.join("data", "processed", "train.csv"))

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df["Class"]
    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    model.fit(X_train, y_train)

    joblib.dump(model, os.path.join("models", "fraud_model.pkl"))
    with open(os.path.join("models", "feature_columns.json"), "w") as f:
        json.dump(FEATURE_COLUMNS, f)

    q1, q3 = train_df["Amount"].quantile([0.25, 0.75])
    with open(os.path.join("models", "amount_scaling_stats.json"), "w") as f:
        json.dump({"median": float(train_df["Amount"].median()), "iqr": float(q3 - q1)}, f)

    yield
