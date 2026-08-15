from zenml import pipeline

from steps.ingest_step import ingest_data
from steps.validate_step import validate_data
from steps.combine_data_step import combine_data
from steps.preprocess_step import preprocess_data
from steps.train_step import train_model
from steps.evaluate_step import evaluate_model
from steps.mlflow_promotion_step import mlflow_promotion


@pipeline
def training_pipeline(
    new_data_path: str = "data/new_data/telco_new_batch.csv",
):

    # =====================================================
    # 1. Load initial training data
    # =====================================================

    initial_data = ingest_data(
        data_path="data/initial/telco_initial.csv"
    )

    # =====================================================
    # 2. Load new data
    # =====================================================

    new_data = ingest_data(
        data_path=new_data_path
    )

    # =====================================================
    # 3. Validate initial data
    # =====================================================

    validated_initial = validate_data(
        initial_data
    )

    # =====================================================
    # 4. Validate new data
    # =====================================================

    validated_new = validate_data(
        new_data
    )

    # =====================================================
    # 5. Combine data
    # =====================================================

    combined_data = combine_data(
        initial_data=validated_initial,
        new_data=validated_new,
    )

    # =====================================================
    # 6. Preprocess
    # =====================================================

    X, y = preprocess_data(
        combined_data
    )

    # =====================================================
    # 7. Train
    # =====================================================

    model, X_test, y_test = train_model(
    X,
    y,
)

 
    candidate_f1 = evaluate_model(
    model,
    X_test,
    y_test,
)

# =====================================================
# 9. Compare with production
# =====================================================

    import os

    if os.getenv("RUN_MLFLOW_PROMOTION", "false").lower() == "true":
        mlflow_promotion(
        candidate_f1=candidate_f1,
    )
    else:
        print("=" * 60)
        print("MLFLOW PROMOTION SKIPPED")
        print("Running training inside standalone Docker container.")
        print("=" * 60)


if __name__ == "__main__":

    training_pipeline()