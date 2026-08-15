import mlflow

from zenml import step


REGISTERED_MODEL_NAME = "TelcoChurnModel"
PRODUCTION_ALIAS = "production"


@step
def mlflow_promotion(
    candidate_f1: float,
) -> bool:

    print("=" * 60)
    print("MLFLOW AUTOMATIC PROMOTION")
    print("=" * 60)

    client = mlflow.MlflowClient()

    # -----------------------------------------------------
    # 1. Get current production model
    # -----------------------------------------------------

    try:

        production_version = (
            client.get_model_version_by_alias(
                REGISTERED_MODEL_NAME,
                PRODUCTION_ALIAS,
            )
        )

    except Exception as error:

        raise RuntimeError(
            "Could not find the current production "
            "model in MLflow."
        ) from error

    production_version_number = (
        production_version.version
    )

    # -----------------------------------------------------
    # 2. Read production F1
    # -----------------------------------------------------

    production_f1 = production_version.tags.get(
        "f1"
    )

    if production_f1 is None:

        raise RuntimeError(
            "Production model does not have "
            "an 'f1' tag."
        )

    production_f1 = float(
        production_f1
    )

    # -----------------------------------------------------
    # 3. Display comparison
    # -----------------------------------------------------

    print(
        f"Production Version: "
        f"{production_version_number}"
    )

    print(
        f"Production F1: "
        f"{production_f1:.4f}"
    )

    print(
        f"Candidate F1: "
        f"{candidate_f1:.4f}"
    )

    improvement = (
        candidate_f1 - production_f1
    )

    print(
        f"Improvement: "
        f"{improvement:+.4f}"
    )

    # -----------------------------------------------------
    # 4. Promotion decision
    # -----------------------------------------------------

    if candidate_f1 > production_f1:

        print("\n" + "=" * 60)
        print("PROMOTION APPROVED")
        print("=" * 60)

        print(
            "Candidate model is better "
            "than production."
        )

        return True

    # -----------------------------------------------------
    # 5. Reject
    # -----------------------------------------------------

    print("\n" + "=" * 60)
    print("PROMOTION REJECTED")
    print("=" * 60)

    print(
        "Candidate model is not better "
        "than production."
    )

    print(
        "Production model remains unchanged."
    )

    return False