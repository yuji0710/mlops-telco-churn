from zenml import step
import pandas as pd


@step
def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate the Telco Customer Churn dataset.

    Checks:
    1. Required columns exist
    2. Dataset is not empty
    3. Missing values are within an acceptable limit
    4. Churn contains both classes
    """

    print("=" * 60)
    print("DATA VALIDATION")
    print("=" * 60)

    # ---------------------------------------------------------
    # 1. Check dataset is not empty
    # ---------------------------------------------------------

    if df.empty:
        raise ValueError("Validation failed: dataset is empty.")

    print(f"Dataset shape: {df.shape}")

    # ---------------------------------------------------------
    # 2. Check required columns
    # ---------------------------------------------------------

    required_columns = [
        "customerID",
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges",
        "Churn",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Validation failed. Missing columns: {missing_columns}"
        )

    print("Required columns: PASS")

    # ---------------------------------------------------------
    # 3. Check missing values
    # ---------------------------------------------------------

    missing_values = df.isnull().sum()

    total_missing = missing_values.sum()

    print(f"Total missing values: {total_missing}")

    # TotalCharges may contain values that need conversion later,
    # so we do not reject the dataset based on that here.

    if total_missing > len(df) * 0.50:
        raise ValueError(
            "Validation failed: too many missing values."
        )

    print("Missing-value check: PASS")

    # ---------------------------------------------------------
    # 4. Check Churn column
    # ---------------------------------------------------------

    if "Churn" not in df.columns:
        raise ValueError(
            "Validation failed: Churn column is missing."
        )

    churn_values = df["Churn"].dropna().unique()

    print(f"Churn values: {list(churn_values)}")

    valid_churn_values = {"Yes", "No"}

    if not set(churn_values).issubset(valid_churn_values):
        raise ValueError(
            "Validation failed: Churn contains unexpected values."
        )

    # ---------------------------------------------------------
    # 5. Check class balance
    # ---------------------------------------------------------

    churn_counts = df["Churn"].value_counts()

    print("\nChurn distribution:")
    print(churn_counts)

    if len(churn_counts) < 2:
        raise ValueError(
            "Validation failed: only one Churn class is present."
        )

    print("Class-balance check: PASS")

    # ---------------------------------------------------------
    # Final result
    # ---------------------------------------------------------

    print("\n" + "=" * 60)
    print("DATA VALIDATION PASSED")
    print("=" * 60)

    return df