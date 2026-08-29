"""
Trains candidate models (Logistic Regression, Random Forest, XGBoost, LightGBM) on the
processed training set, compares them on PR-AUC (the right metric under severe class
imbalance), and saves the best-performing model + feature list to models/.

Class imbalance handling:
  - Logistic Regression / Random Forest: class_weight="balanced"
  - XGBoost / LightGBM: scale_pos_weight set to legit:fraud ratio
  - SMOTE oversampling is applied as an additional comparison run (train data only).
"""
import json
import os
from typing import Dict, Tuple

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

PROCESSED_DIR = os.path.join("data", "processed")
MODELS_DIR = "models"
RANDOM_STATE = 42

FEATURE_COLUMNS = (
    [f"V{i}" for i in range(1, 29)]
    + ["Amount_scaled", "hour_of_day", "day_of_week", "is_amount_outlier"]
)
TARGET_COLUMN = "Class"


def load_processed() -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
    test_df = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))
    return train_df, test_df


def build_candidates(scale_pos_weight: float) -> Dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", max_depth=12,
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "xgboost": XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            scale_pos_weight=scale_pos_weight, eval_metric="aucpr",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=400, max_depth=-1, learning_rate=0.05,
            scale_pos_weight=scale_pos_weight, random_state=RANDOM_STATE,
            n_jobs=-1, verbose=-1
        ),
    }


def evaluate_candidate(model, X_test, y_test) -> Dict[str, float]:
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "pr_auc": float(average_precision_score(y_test, proba)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
    }


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    train_df, test_df = load_processed()

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN]

    n_legit = (y_train == 0).sum()
    n_fraud = (y_train == 1).sum()
    scale_pos_weight = n_legit / max(n_fraud, 1)
    print(f"Train class balance -> legit: {n_legit}, fraud: {n_fraud}, "
          f"scale_pos_weight: {scale_pos_weight:.1f}")

    # SMOTE oversampling variant (train-only, per the proposal's imbalance strategy).
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

    results = {}
    fitted_models = {}

    for name, model in build_candidates(scale_pos_weight).items():
        print(f"Training {name} (class-weighted)...")
        model.fit(X_train, y_train)
        metrics = evaluate_candidate(model, X_test, y_test)
        results[name] = metrics
        fitted_models[name] = model
        print(f"  {name}: PR-AUC={metrics['pr_auc']:.4f}  ROC-AUC={metrics['roc_auc']:.4f}")

    print("Training logistic_regression_smote (SMOTE-resampled)...")
    smote_model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    smote_model.fit(X_train_smote, y_train_smote)
    smote_metrics = evaluate_candidate(smote_model, X_test, y_test)
    results["logistic_regression_smote"] = smote_metrics
    fitted_models["logistic_regression_smote"] = smote_model
    print(f"  logistic_regression_smote: PR-AUC={smote_metrics['pr_auc']:.4f}  "
          f"ROC-AUC={smote_metrics['roc_auc']:.4f}")

    best_name = max(results, key=lambda k: results[k]["pr_auc"])
    best_model = fitted_models[best_name]
    print(f"\nBest model by PR-AUC: {best_name} ({results[best_name]['pr_auc']:.4f})")

    joblib.dump(best_model, os.path.join(MODELS_DIR, "fraud_model.pkl"))
    with open(os.path.join(MODELS_DIR, "feature_columns.json"), "w") as f:
        json.dump(FEATURE_COLUMNS, f, indent=2)
    with open(os.path.join(MODELS_DIR, "training_report.json"), "w") as f:
        json.dump({"best_model": best_name, "results": results}, f, indent=2)

    # Export Amount scaling stats so the API can replicate RobustScaler at inference
    # time without reloading the full training set.
    q1, q3 = train_df["Amount"].quantile([0.25, 0.75])
    with open(os.path.join(MODELS_DIR, "amount_scaling_stats.json"), "w") as f:
        json.dump(
            {"median": float(train_df["Amount"].median()), "iqr": float(q3 - q1)}, f, indent=2
        )

    print(f"Saved best model to {MODELS_DIR}/fraud_model.pkl")


if __name__ == "__main__":
    main()
