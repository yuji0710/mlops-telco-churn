from mlflow import MlflowClient


# =========================================================
# Configuration
# =========================================================

REGISTERED_MODEL_NAME = "TelcoChurnModel"

PRODUCTION_ALIAS = "production"

PRODUCTION_F1 = 0.6328


# =========================================================
# Initialize Production Model
# =========================================================

def initialize_production():

    print("=" * 60)
    print("INITIALIZE PRODUCTION MODEL")
    print("=" * 60)

    client = MlflowClient()

    # -----------------------------------------------------
    # Get current production version
    # -----------------------------------------------------

    production_version = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        PRODUCTION_ALIAS,
    )

    version = production_version.version

    print(
        f"Production Version: {version}"
    )

    print(
        f"Production F1: {PRODUCTION_F1:.4f}"
    )

    # -----------------------------------------------------
    # Add F1 tag
    # -----------------------------------------------------

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=version,
        key="f1",
        value=str(PRODUCTION_F1),
    )

    # -----------------------------------------------------
    # Add status tag
    # -----------------------------------------------------

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=version,
        key="status",
        value="production",
    )

    # -----------------------------------------------------
    # Add source tag
    # -----------------------------------------------------

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=version,
        key="source",
        value="ZenML + Optuna + MLflow",
    )

    # -----------------------------------------------------
    # Final output
    # -----------------------------------------------------

    print("\n" + "=" * 60)
    print("PRODUCTION INITIALIZED")
    print("=" * 60)

    print(
        f"Model: {REGISTERED_MODEL_NAME}"
    )

    print(
        f"Version: {version}"
    )

    print(
        f"Alias: {PRODUCTION_ALIAS}"
    )

    print(
        f"F1: {PRODUCTION_F1:.4f}"
    )

    print("=" * 60)


# =========================================================
# Run
# =========================================================

if __name__ == "__main__":

    initialize_production()