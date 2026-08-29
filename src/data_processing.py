"""
Data loading, cleaning, and feature engineering for the fraud detection pipeline.

Two data sources are supported:
  1. The real Kaggle "Credit Card Fraud Detection" dataset placed at data/raw/creditcard.csv
     (Time, V1..V28, Amount, Class columns).
  2. A synthetic, schema-compatible dataset generated on the fly for demos/testing when the
     real dataset isn't available (--synthetic flag).

Output: data/processed/train.csv and data/processed/test.csv, stratified on Class.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

RAW_PATH = os.path.join("data", "raw", "creditcard.csv")
PROCESSED_DIR = os.path.join("data", "processed")
RANDOM_STATE = 42


def generate_synthetic_dataset(
    n_rows: int = 20000, fraud_rate: float = 0.0017, random_state: int = RANDOM_STATE
) -> pd.DataFrame:
    """Generates a schema-compatible synthetic dataset mirroring the Kaggle credit-card
    fraud dataset: Time, V1..V28 (PCA-like anonymized features), Amount, Class.
    Fraudulent rows are drawn from a shifted distribution so a model has real signal
    to learn, while staying rare (severe class imbalance) like the real data.
    """
    rng = np.random.default_rng(random_state)
    n_fraud = max(1, int(n_rows * fraud_rate))
    n_legit = n_rows - n_fraud

    n_v_features = 28
    legit_v = rng.normal(loc=0.0, scale=1.0, size=(n_legit, n_v_features))
    fraud_v = rng.normal(loc=1.5, scale=2.2, size=(n_fraud, n_v_features))

    legit_amount = np.abs(rng.normal(loc=60, scale=80, size=n_legit))
    fraud_amount = np.abs(rng.normal(loc=400, scale=350, size=n_fraud))

    legit_time = rng.integers(0, 172800, size=n_legit)  # ~48h window, seconds
    fraud_time = rng.integers(0, 172800, size=n_fraud)

    df_legit = pd.DataFrame(legit_v, columns=[f"V{i}" for i in range(1, n_v_features + 1)])
    df_legit["Time"] = legit_time
    df_legit["Amount"] = legit_amount
    df_legit["Class"] = 0

    df_fraud = pd.DataFrame(fraud_v, columns=[f"V{i}" for i in range(1, n_v_features + 1)])
    df_fraud["Time"] = fraud_time
    df_fraud["Amount"] = fraud_amount
    df_fraud["Class"] = 1

    df = pd.concat([df_legit, df_fraud], ignore_index=True)
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    cols = ["Time"] + [f"V{i}" for i in range(1, n_v_features + 1)] + ["Amount", "Class"]
    return df[cols]


def load_raw_dataset(synthetic: bool) -> pd.DataFrame:
    if synthetic or not os.path.exists(RAW_PATH):
        if not synthetic:
            print(f"[warn] {RAW_PATH} not found — generating synthetic dataset instead. "
                  f"Run scripts/download_data.sh to fetch the real Kaggle dataset.")
        return generate_synthetic_dataset()
    return pd.read_csv(RAW_PATH)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Applies feature engineering consistent with what the API must replicate at
    inference time (see api/model_loader.py transform_features)."""
    df = df.copy()

    # Missing value handling
    df = df.fillna(df.median(numeric_only=True))

    # Time-based features derived from the raw "seconds since first transaction" field.
    seconds_in_day = 24 * 3600
    df["hour_of_day"] = (df["Time"] % seconds_in_day) // 3600
    df["day_of_week"] = (df["Time"] // seconds_in_day) % 7

    # Robust scaling for outlier-heavy Amount field.
    scaler = RobustScaler()
    df["Amount_scaled"] = scaler.fit_transform(df[["Amount"]])

    # Statistical outlier flag (transaction amount far from the median, robustly scaled).
    df["is_amount_outlier"] = (df["Amount_scaled"].abs() > 3).astype(int)

    return df


def split_and_save(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = RANDOM_STATE
) -> None:
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    train_df, test_df = train_test_split(
        df, test_size=test_size, stratify=df["Class"], random_state=random_state
    )
    train_df.to_csv(os.path.join(PROCESSED_DIR, "train.csv"), index=False)
    test_df.to_csv(os.path.join(PROCESSED_DIR, "test.csv"), index=False)
    print(f"Saved {len(train_df)} train rows and {len(test_df)} test rows to {PROCESSED_DIR}/")
    print(f"Train fraud rate: {train_df['Class'].mean():.4%} | "
          f"Test fraud rate: {test_df['Class'].mean():.4%}")


def main():
    parser = argparse.ArgumentParser(description="Prepare fraud detection dataset.")
    parser.add_argument(
        "--synthetic", action="store_true",
        help="Force use of a synthetic dataset instead of data/raw/creditcard.csv",
    )
    args = parser.parse_args()

    raw_df = load_raw_dataset(synthetic=args.synthetic)
    print(f"Loaded {len(raw_df)} rows, {raw_df['Class'].sum()} labeled fraud "
          f"({raw_df['Class'].mean():.4%}).")

    processed_df = engineer_features(raw_df)
    split_and_save(processed_df)


if __name__ == "__main__":
    main()
