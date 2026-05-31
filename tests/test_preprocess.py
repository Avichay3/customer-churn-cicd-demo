import pandas as pd
from src.preprocess import clean_total_charges, prepare_features


def test_total_charges_converted_to_numeric():
    df = pd.DataFrame({
        "TotalCharges": ["10.5", "20.0", " "]
    })

    cleaned = clean_total_charges(df)

    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])
    assert cleaned["TotalCharges"].isnull().sum() == 0


def test_prepare_features_returns_x_and_y():
    df = pd.read_csv("data/data.csv")

    X, y = prepare_features(df)

    assert len(X) == len(y)
    assert "customerID" not in X.columns
    assert "Churn" not in X.columns


def test_target_is_binary_after_preprocessing():
    df = pd.read_csv("data/data.csv")

    _, y = prepare_features(df)

    assert set(y.unique()).issubset({0, 1})


def test_features_are_numeric_after_preprocessing():
    df = pd.read_csv("data/data.csv")

    X, _ = prepare_features(df)

    non_numeric_columns = X.select_dtypes(exclude=["number", "bool"]).columns

    assert len(non_numeric_columns) == 0