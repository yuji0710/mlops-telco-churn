from pathlib import Path

import pandas as pd
from zenml import step


@step
def ingest_data(
    data_path: str = "data/initial/telco_initial.csv",
) -> pd.DataFrame:
    """
    Load a Telco Churn dataset from the supplied data path.

    The path can point to the initial training batch
    or a newly arrived data batch.
    """

    print("=" * 60)
    print("DATA INGESTION")
    print("=" * 60)

    # -----------------------------------------------------
    # 1. Check file
    # -----------------------------------------------------

    file_path = Path(data_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    print(
        f"Loading dataset from:\n{file_path}"
    )

    # -----------------------------------------------------
    # 2. Load dataset
    # -----------------------------------------------------

    df = pd.read_csv(file_path)

    # -----------------------------------------------------
    # 3. Basic information
    # -----------------------------------------------------

    print(
        f"\nDataset shape: {df.shape}"
    )

    print(
        f"Number of columns: {len(df.columns)}"
    )

    print("\nColumns:")

    print(
        df.columns.tolist()
    )

    print("\n" + "=" * 60)

    return df