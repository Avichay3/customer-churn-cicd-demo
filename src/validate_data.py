import pandas as pd

df = pd.read_csv("data/data.csv")

required_columns = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Churn"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise Exception(
        f"missing columns: {missing_columns}"
    )

if len(df) == 0:
    raise Exception("dataset is empty")

print("data validation passed")