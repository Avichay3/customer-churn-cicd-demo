import pandas as pd


DATA_PATH = "data/data.csv"


def load_data():
    return pd.read_csv(DATA_PATH)


def test_dataset_is_not_empty():
    df = load_data()
    assert len(df) > 0


def test_dataset_has_minimum_number_of_rows():
    df = load_data()
    assert len(df) >= 1000


def test_required_columns_exist():
    df = load_data()

    required_columns = {
        "customerID",
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "InternetService",
        "Contract",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges",
        "Churn",
    }

    assert required_columns.issubset(set(df.columns))


def test_churn_values_are_valid():
    df = load_data()
    assert set(df["Churn"].unique()).issubset({"Yes", "No"})


def test_gender_values_are_valid():
    df = load_data()
    assert set(df["gender"].unique()).issubset({"Male", "Female"})


def test_senior_citizen_values_are_valid():
    df = load_data()
    assert set(df["SeniorCitizen"].unique()).issubset({0, 1})


def test_monthly_charges_are_non_negative():
    df = load_data()
    assert (df["MonthlyCharges"] >= 0).all()


def test_tenure_is_non_negative():
    df = load_data()
    assert (df["tenure"] >= 0).all()


def test_target_has_two_classes():
    df = load_data()
    assert df["Churn"].nunique() == 2


def test_customer_id_is_unique():
    df = load_data()
    assert df["customerID"].is_unique


def test_no_duplicate_rows():
    df = load_data()
    assert df.duplicated().sum() == 0


def test_missing_values_are_reasonable():
    df = load_data()
    missing_ratio = df.isnull().mean().max()
    assert missing_ratio < 0.05