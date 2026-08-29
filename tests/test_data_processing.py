from src.data_processing import engineer_features, generate_synthetic_dataset


def test_generate_synthetic_dataset_shape_and_columns():
    df = generate_synthetic_dataset(n_rows=1000, fraud_rate=0.02)
    expected_cols = {"Time", "Amount", "Class"} | {f"V{i}" for i in range(1, 29)}
    assert expected_cols.issubset(set(df.columns))
    assert len(df) == 1000
    assert set(df["Class"].unique()).issubset({0, 1})


def test_generate_synthetic_dataset_is_imbalanced():
    df = generate_synthetic_dataset(n_rows=5000, fraud_rate=0.01)
    fraud_rate = df["Class"].mean()
    assert fraud_rate < 0.05, "Fraud class should remain rare, mirroring real-world imbalance"


def test_engineer_features_adds_expected_columns():
    df = generate_synthetic_dataset(n_rows=200)
    engineered = engineer_features(df)
    for col in ["hour_of_day", "day_of_week", "Amount_scaled", "is_amount_outlier"]:
        assert col in engineered.columns

    assert engineered["hour_of_day"].between(0, 23).all()
    assert engineered["day_of_week"].between(0, 6).all()
    assert set(engineered["is_amount_outlier"].unique()).issubset({0, 1})


def test_engineer_features_handles_missing_values():
    df = generate_synthetic_dataset(n_rows=50)
    df.loc[0, "V1"] = None
    engineered = engineer_features(df)
    assert engineered["V1"].isna().sum() == 0
