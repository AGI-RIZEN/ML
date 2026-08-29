"""
SHAP-based explainability layer. Given a fitted model and a single transaction's
feature vector, returns the top contributing factors behind the fraud score —
used both by the API (per-prediction explanation) and offline analysis.
"""
import os
from typing import List, Dict

import joblib
import numpy as np
import pandas as pd
import shap

MODELS_DIR = "models"


class FraudExplainer:
    def __init__(self, model, background_data: pd.DataFrame):
        """background_data: a sample of training data used to initialize the SHAP
        explainer's baseline (expected value)."""
        self.model = model
        model_type = type(model).__name__
        if model_type in ("RandomForestClassifier", "XGBClassifier", "LGBMClassifier"):
            self.explainer = shap.TreeExplainer(model)
        else:
            # Linear / other models: KernelExplainer is slower, so cap the background sample.
            sample = shap.sample(background_data, min(100, len(background_data)))
            self.explainer = shap.KernelExplainer(model.predict_proba, sample)

    def top_factors(self, x_row: pd.DataFrame, top_n: int = 5) -> List[Dict]:
        shap_values = self.explainer.shap_values(x_row)

        # Normalize output shape across explainer types (binary classification, class-1 output).
        if isinstance(shap_values, list):
            values = np.array(shap_values[1])[0]
        elif shap_values.ndim == 3:
            values = shap_values[0, :, 1]
        else:
            values = np.array(shap_values)[0]

        contributions = sorted(
            zip(x_row.columns, values, x_row.iloc[0].values),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:top_n]

        return [
            {
                "feature": feature,
                "value": float(value),
                "shap_contribution": round(float(shap_val), 4),
                "direction": "increases_risk" if shap_val > 0 else "decreases_risk",
            }
            for feature, shap_val, value in contributions
        ]


def load_explainer() -> FraudExplainer:
    model = joblib.load(os.path.join(MODELS_DIR, "fraud_model.pkl"))
    train_df = pd.read_csv(os.path.join("data", "processed", "train.csv"))
    import json
    with open(os.path.join(MODELS_DIR, "feature_columns.json")) as f:
        feature_columns = json.load(f)
    background = train_df[feature_columns].sample(min(200, len(train_df)), random_state=42)
    return FraudExplainer(model, background)
