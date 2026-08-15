import pandas as pd

from zenml import step


@step
def combine_data(
    initial_data: pd.DataFrame,
    new_data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Combine the existing training data with newly arrived data.
    """

    print("=" * 60)
    print("COMBINING INITIAL + NEW DATA")
    print("=" * 60)

    print(
        f"Initial data shape: {initial_data.shape}"
    )

    print(
        f"New data shape:     {new_data.shape}"
    )

    # -----------------------------------------------------
    # Combine datasets
    # -----------------------------------------------------

    combined_data = pd.concat(
        [
            initial_data,
            new_data,
        ],
        ignore_index=True,
    )

    # -----------------------------------------------------
    # Remove duplicate customers
    # -----------------------------------------------------

    before = len(combined_data)

    if "customerID" in combined_data.columns:

        combined_data = combined_data.drop_duplicates(
            subset=["customerID"],
            keep="last",
        )

    after = len(combined_data)

    duplicates_removed = before - after

    # -----------------------------------------------------
    # Output
    # -----------------------------------------------------

    print("\nCombined dataset shape:")

    print(
        combined_data.shape
    )

    print(
        f"Duplicate customers removed: "
        f"{duplicates_removed}"
    )

    print("\n" + "=" * 60)
    print("DATA COMBINATION COMPLETE")
    print("=" * 60)

    return combined_data