import mlflow

from mlflow import MlflowClient


# =========================================================
# Configuration
# =========================================================

EXPERIMENT_NAME = "Telco Churn"

TRAINING_RUN_NAME = "optuna_training"

EVALUATION_RUN_NAME = "model_evaluation"

MODEL_ARTIFACT_PATH = "model"

REGISTERED_MODEL_NAME = "TelcoChurnModel"


# =========================================================
# Main
# =========================================================

def register_candidate():

    print("=" * 60)
    print("REGISTER CANDIDATE MODEL")
    print("=" * 60)

    client = MlflowClient()

    # -----------------------------------------------------
    # 1. Find experiment
    # -----------------------------------------------------

    experiment = mlflow.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:
        raise RuntimeError(
            f"Experiment '{EXPERIMENT_NAME}' not found."
        )

    experiment_id = experiment.experiment_id

    print(
        f"Experiment ID: {experiment_id}"
    )

    # -----------------------------------------------------
    # 2. Find latest successful training run
    # -----------------------------------------------------

    training_runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=(
            f"attributes.run_name = "
            f"'{TRAINING_RUN_NAME}' "
            f"and attributes.status = 'FINISHED'"
        ),
        order_by=[
            "attributes.start_time DESC"
        ],
        max_results=10,
    )

    if not training_runs:

        raise RuntimeError(
            "No successful training run found."
        )

    training_run = training_runs[0]

    training_run_id = training_run.info.run_id

    print(
        f"\nTraining Run: {training_run_id}"
    )

    # -----------------------------------------------------
    # 3. Find latest successful evaluation run
    # -----------------------------------------------------

    evaluation_runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=(
            f"attributes.run_name = "
            f"'{EVALUATION_RUN_NAME}' "
            f"and attributes.status = 'FINISHED'"
        ),
        order_by=[
            "attributes.start_time DESC"
        ],
        max_results=10,
    )

    if not evaluation_runs:

        raise RuntimeError(
            "No successful evaluation run found."
        )

    evaluation_run = evaluation_runs[0]

    evaluation_run_id = evaluation_run.info.run_id

    print(
        f"Evaluation Run: {evaluation_run_id}"
    )

    # -----------------------------------------------------
    # 4. Get candidate F1
    # -----------------------------------------------------

    candidate_f1 = evaluation_run.data.metrics.get(
        "f1"
    )

    if candidate_f1 is None:

        raise RuntimeError(
            "F1 metric was not found in "
            "evaluation run."
        )

    candidate_f1 = float(candidate_f1)

    print(
        f"Candidate F1: {candidate_f1:.4f}"
    )

    # -----------------------------------------------------
    # 5. Create model URI
    # -----------------------------------------------------

    model_uri = (
        f"runs:/{training_run_id}/"
        f"{MODEL_ARTIFACT_PATH}"
    )

    print(
        f"\nModel URI:"
    )

    print(model_uri)

    # -----------------------------------------------------
    # 6. Register candidate
    # -----------------------------------------------------

    print(
        "\nRegistering candidate model..."
    )

    registered_version = mlflow.register_model(
        model_uri=model_uri,
        name=REGISTERED_MODEL_NAME,
    )

    version = registered_version.version

    print(
        f"Candidate registered as Version {version}"
    )

    # -----------------------------------------------------
    # 7. Add candidate metadata
    # -----------------------------------------------------

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=version,
        key="status",
        value="candidate",
    )

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=version,
        key="f1",
        value=str(candidate_f1),
    )

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=version,
        key="training_run_id",
        value=training_run_id,
    )

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=version,
        key="evaluation_run_id",
        value=evaluation_run_id,
    )

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=version,
        key="source",
        value="ZenML + Optuna + MLflow",
    )

    # -----------------------------------------------------
    # 8. Final result
    # -----------------------------------------------------

    print("\n" + "=" * 60)
    print("CANDIDATE REGISTRATION COMPLETE")
    print("=" * 60)

    print(
        f"Model: {REGISTERED_MODEL_NAME}"
    )

    print(
        f"Version: {version}"
    )

    print(
        f"Status: candidate"
    )

    print(
        f"F1: {candidate_f1:.4f}"
    )

    print("=" * 60)


# =========================================================
# Run
# =========================================================

if __name__ == "__main__":

    register_candidate()