from zenml import step
import pandas as pd
from typing import Tuple


@step
def preprocess_data(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Clean the Telco dataset and separate features and target.
    """

    print("=" * 60)
    print("DATA PREPROCESSING")
    print("=" * 60)

    # Make a copy so the original ZenML artifact is not modified
    data = df.copy()

    # ---------------------------------------------------------
    # 1. Convert TotalCharges to numeric
    # ---------------------------------------------------------

    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"],
        errors="coerce",
    )

    print("TotalCharges converted to numeric.")

    # ---------------------------------------------------------
    # 2. Remove customerID
    # ---------------------------------------------------------

    data = data.drop(
        columns=["customerID"]
    )

    print("customerID removed.")

    # ---------------------------------------------------------
    # 3. Remove rows with missing TotalCharges
    # ---------------------------------------------------------

    before = len(data)

    data = data.dropna(
        subset=["TotalCharges"]
    )

    after = len(data)

    print(
        f"Rows removed because of missing TotalCharges: "
        f"{before - after}"
    )

    # ---------------------------------------------------------
    # 4. Convert target
    # ---------------------------------------------------------

    data["Churn"] = data["Churn"].map(
        {
            "No": 0,
            "Yes": 1,
        }
    )

    # ---------------------------------------------------------
    # 5. Separate features and target
    # ---------------------------------------------------------

    X = data.drop(
        columns=["Churn"]
    )

    y = data["Churn"]

    # ---------------------------------------------------------
    # 6. Final checks
    # ---------------------------------------------------------

    print(f"\nFeature shape: {X.shape}")
    print(f"Target shape: {y.shape}")

    print("\nTarget distribution:")
    print(y.value_counts())

    print("\nPreprocessing completed successfully.")

    return X, y