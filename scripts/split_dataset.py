import pandas as pd
from pathlib import Path


# =========================================================
# Configuration
# =========================================================

INPUT_FILE = Path("data/raw/telco_churn.csv")

INITIAL_FILE = Path(
    "data/initial/telco_initial.csv"
)

NEW_DATA_FILE = Path(
    "data/new_data/telco_new_batch.csv"
)

INITIAL_RATIO = 0.80


# =========================================================
# Main
# =========================================================

def split_dataset():

    print("=" * 60)
    print("TELCO CHURN DATASET SPLIT")
    print("=" * 60)

    # -----------------------------------------------------
    # 1. Load original dataset
    # -----------------------------------------------------

    print("\nLoading dataset...")

    df = pd.read_csv(INPUT_FILE)

    print(
        f"Original dataset shape: {df.shape}"
    )

    # -----------------------------------------------------
    # 2. Shuffle dataset
    # -----------------------------------------------------

    df = df.sample(
        frac=1,
        random_state=42,
    ).reset_index(drop=True)

    # -----------------------------------------------------
    # 3. Calculate split
    # -----------------------------------------------------

    initial_size = int(
        len(df) * INITIAL_RATIO
    )

    # -----------------------------------------------------
    # 4. Create batches
    # -----------------------------------------------------

    initial_data = df.iloc[
        :initial_size
    ].copy()

    new_data = df.iloc[
        initial_size:
    ].copy()

    # -----------------------------------------------------
    # 5. Create directories
    # -----------------------------------------------------

    INITIAL_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    NEW_DATA_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------------------
    # 6. Save datasets
    # -----------------------------------------------------

    initial_data.to_csv(
        INITIAL_FILE,
        index=False,
    )

    new_data.to_csv(
        NEW_DATA_FILE,
        index=False,
    )

    # -----------------------------------------------------
    # 7. Display results
    # -----------------------------------------------------

    print("\n" + "=" * 60)
    print("SPLIT COMPLETE")
    print("=" * 60)

    print(
        f"Initial data: "
        f"{initial_data.shape}"
    )

    print(
        f"New data:     "
        f"{new_data.shape}"
    )

    print(
        f"\nInitial file:"
    )

    print(
        INITIAL_FILE
    )

    print(
        f"\nNew data file:"
    )

    print(
        NEW_DATA_FILE
    )

    print("\n" + "=" * 60)

    # -----------------------------------------------------
    # 8. Show churn distribution
    # -----------------------------------------------------

    print("\nInitial batch churn distribution:")

    print(
        initial_data["Churn"]
        .value_counts()
    )

    print("\nNew batch churn distribution:")

    print(
        new_data["Churn"]
        .value_counts()
    )

    print("\n" + "=" * 60)


# =========================================================
# Run
# =========================================================

if __name__ == "__main__":

    split_dataset()