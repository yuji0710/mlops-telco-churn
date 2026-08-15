import mlflow

from mlflow import MlflowClient


# =========================================================
# Configuration
# =========================================================

EXPERIMENT_NAME = "Telco Churn"

RUN_NAME = "optuna_training"

MODEL_ARTIFACT_PATH = "model"

REGISTERED_MODEL_NAME = "TelcoChurnModel"

PRODUCTION_ALIAS = "production"


# =========================================================
# Main
# =========================================================

def register_first_model():

    print("=" * 60)
    print("MLFLOW MODEL REGISTRATION")
    print("=" * 60)

    # -----------------------------------------------------
    # 1. Get experiment
    # -----------------------------------------------------

    experiment = mlflow.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:
        raise RuntimeError(
            f"Experiment '{EXPERIMENT_NAME}' not found."
        )

    print(
        f"Experiment found: {EXPERIMENT_NAME}"
    )

    print(
        f"Experiment ID: {experiment.experiment_id}"
    )

    # -----------------------------------------------------
    # 2. Create MLflow client
    # -----------------------------------------------------

    client = MlflowClient()

    # -----------------------------------------------------
    # 3. Find successful training runs
    # -----------------------------------------------------

    runs = client.search_runs(
        experiment_ids=[
            experiment.experiment_id
        ],
        filter_string=(
            f"attributes.run_name = '{RUN_NAME}' "
            "and attributes.status = 'FINISHED'"
        ),
        order_by=[
            "attributes.start_time DESC"
        ],
        max_results=10,
    )

    if not runs:

        raise RuntimeError(
            "No successful optuna_training run "
            "was found."
        )

    # -----------------------------------------------------
    # 4. Use latest successful run
    # -----------------------------------------------------

    latest_run = runs[0]

    run_id = latest_run.info.run_id

    print(
        "\nLatest successful training run found."
    )

    print(
        f"Run ID: {run_id}"
    )

    print(
        f"Run Name: "
        f"{latest_run.info.run_name}"
    )

    # -----------------------------------------------------
    # 5. Check model artifact
    # -----------------------------------------------------

    print(
        "\nChecking model artifact..."
    )

    artifacts = client.list_artifacts(
        run_id,
        MODEL_ARTIFACT_PATH,
    )

    if not artifacts:

        raise RuntimeError(
            "Model artifact was not found "
            f"at '{MODEL_ARTIFACT_PATH}'."
        )

    print(
        "Model artifact found successfully."
    )

    # -----------------------------------------------------
    # 6. Create model URI
    # -----------------------------------------------------

    model_uri = (
        f"runs:/{run_id}/"
        f"{MODEL_ARTIFACT_PATH}"
    )

    print(
        f"\nModel URI:"
    )

    print(
        model_uri
    )

    # -----------------------------------------------------
    # 7. Register model
    # -----------------------------------------------------

    print(
        "\nRegistering model..."
    )

    model_version = mlflow.register_model(
        model_uri=model_uri,
        name=REGISTERED_MODEL_NAME,
    )

    print(
        "\nModel registered successfully."
    )

    print(
        f"Registered Model: "
        f"{model_version.name}"
    )

    print(
        f"Model Version: "
        f"{model_version.version}"
    )

    # -----------------------------------------------------
    # 8. Add tags
    # -----------------------------------------------------

    version = model_version.version

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=version,
        key="status",
        value="production",
    )

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=version,
        key="model_type",
        value="RandomForest",
    )

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=version,
        key="source",
        value="ZenML + Optuna",
    )

    # -----------------------------------------------------
    # 9. Set production alias
    # -----------------------------------------------------

    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias=PRODUCTION_ALIAS,
        version=version,
    )

    print(
        "\nProduction alias assigned successfully."
    )

    print(
        f"{PRODUCTION_ALIAS} "
        f"-> Version {version}"
    )

    # -----------------------------------------------------
    # 10. Final result
    # -----------------------------------------------------

    print("\n" + "=" * 60)
    print("REGISTRATION COMPLETE")
    print("=" * 60)

    print(
        f"Registered Model : "
        f"{REGISTERED_MODEL_NAME}"
    )

    print(
        f"Production Version: "
        f"{version}"
    )

    print(
        f"Production Alias : "
        f"{PRODUCTION_ALIAS}"
    )

    print("=" * 60)


# =========================================================
# Run
# =========================================================

if __name__ == "__main__":

    register_first_model()