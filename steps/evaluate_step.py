import mlflow

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

from zenml import step


@step
def evaluate_model(
    model,
    X_test,
    y_test,
) -> float:

    print("=" * 60)
    print("MODEL EVALUATION + MLFLOW")
    print("=" * 60)

    print(
        f"Testing samples: {len(X_test)}"
    )

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0,
    )

    print("\n" + "=" * 60)
    print("MODEL RESULTS")
    print("=" * 60)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            target_names=[
                "No Churn",
                "Churn",
            ],
        )
    )

    print(
        "Logging evaluation metrics to MLflow..."
    )

    mlflow.log_metric(
        "accuracy",
        float(accuracy),
    )

    mlflow.log_metric(
        "precision",
        float(precision),
    )

    mlflow.log_metric(
        "recall",
        float(recall),
    )

    mlflow.log_metric(
        "f1",
        float(f1),
    )

    print(
        "Evaluation metrics logged successfully."
    )

    print("=" * 60)

    return float(f1)