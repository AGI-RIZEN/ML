"""
Evaluates the saved production model against the held-out test set using metrics
appropriate for severe class imbalance: precision/recall/F1 for the fraud class,
ROC-AUC, PR-AUC, and a confusion matrix.
"""
import json
import os

import joblib
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

PROCESSED_DIR = os.path.join("data", "processed")
MODELS_DIR = "models"


def main():
    model = joblib.load(os.path.join(MODELS_DIR, "fraud_model.pkl"))
    with open(os.path.join(MODELS_DIR, "feature_columns.json")) as f:
        feature_columns = json.load(f)

    test_df = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))
    X_test, y_test = test_df[feature_columns], test_df["Class"]

    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)

    print("=== Classification report (fraud class = 1) ===")
    print(classification_report(y_test, preds, target_names=["legit", "fraud"], digits=4))

    print(f"ROC-AUC: {roc_auc_score(y_test, proba):.4f}")
    print(f"PR-AUC:  {average_precision_score(y_test, proba):.4f}")

    cm = confusion_matrix(y_test, preds)
    print("\n=== Confusion matrix ===")
    print("                 predicted legit   predicted fraud")
    print(f"actual legit     {cm[0][0]:>15}   {cm[0][1]:>15}")
    print(f"actual fraud     {cm[1][0]:>15}   {cm[1][1]:>15}")

    fn, fp = cm[1][0], cm[0][1]
    print(f"\nFalse negatives (missed fraud): {fn}  |  False positives (flagged legit): {fp}")


if __name__ == "__main__":
    main()
