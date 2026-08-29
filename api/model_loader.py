"""
Loads the production model + feature list, and applies the *same* feature engineering
logic used at training time (src/data_processing.py) to a single incoming transaction.
Keeping this transform in sync with training is what the architecture doc calls step 2:
"the transaction is transformed using the same feature engineering logic applied
during model training."
"""
import json
import os

import joblib
import pandas as pd

MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "fraud_model.pkl")
FEATURES_PATH = os.path.join(MODELS_DIR, "feature_columns.json")

# Precomputed from the training set's Amount distribution (median, IQR) so the API
# doesn't need to reload the whole training set just to scale one field.
STATS_PATH = os.path.join(MODELS_DIR, "amount_scaling_stats.json")


class ModelBundle:
    def __init__(self):
        self.model = None
        self.feature_columns = None
        self.amount_median = 0.0
        self.amount_iqr = 1.0
        self.version = "unversioned"

    def load(self):
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"No trained model found at {MODEL_PATH}. Run `python src/train.py` first."
            )
        self.model = joblib.load(MODEL_PATH)
        with open(FEATURES_PATH) as f:
            self.feature_columns = json.load(f)

        if os.path.exists(STATS_PATH):
            with open(STATS_PATH) as f:
                stats = json.load(f)
            self.amount_median = stats["median"]
            self.amount_iqr = stats["iqr"] or 1.0
        else:
            # Fallback: derive from processed train split if stats weren't exported.
            train_path = os.path.join("data", "processed", "train.csv")
            if os.path.exists(train_path):
                train_df = pd.read_csv(train_path)
                q1, q3 = train_df["Amount"].quantile([0.25, 0.75])
                self.amount_median = float(train_df["Amount"].median())
                self.amount_iqr = float(q3 - q1) or 1.0

        self.version = os.environ.get("MODEL_VERSION", "1.0.0")
        return self

    def transform(self, transaction: dict) -> pd.DataFrame:
        """Mirrors src/data_processing.py::engineer_features for a single record."""
        row = dict(transaction)
        seconds_in_day = 24 * 3600
        row["hour_of_day"] = (row["Time"] % seconds_in_day) // 3600
        row["day_of_week"] = (row["Time"] // seconds_in_day) % 7
        row["Amount_scaled"] = (row["Amount"] - self.amount_median) / self.amount_iqr
        row["is_amount_outlier"] = int(abs(row["Amount_scaled"]) > 3)

        df = pd.DataFrame([row])
        return df[self.feature_columns]


_bundle: ModelBundle = None


def get_model_bundle() -> ModelBundle:
    global _bundle
    if _bundle is None:
        _bundle = ModelBundle().load()
    return _bundle
