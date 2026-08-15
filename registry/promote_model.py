from mlflow import MlflowClient


# =========================================================
# Configuration
# =========================================================

REGISTERED_MODEL_NAME = "TelcoChurnModel"

PRODUCTION_ALIAS = "production"


# =========================================================
# Main Promotion Logic
# =========================================================

def promote_best_model():

    print("=" * 60)
    print("MODEL PROMOTION CHECK")
    print("=" * 60)

    client = MlflowClient()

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
            "Production model was not found. "
            "Make sure Version 1 has the "
            "'production' alias."
        ) from error

    production_version_number = (
        production_version.version
    )

    print(
        f"\nProduction Version: "
        f"{production_version_number}"
    )

    # -----------------------------------------------------
    # 2. Get production F1
    # -----------------------------------------------------

    production_f1 = (
        production_version.tags.get("f1")
    )

    if production_f1 is None:

        raise RuntimeError(
            "Production model does not have "
            "an 'f1' tag."
        )

    production_f1 = float(
        production_f1
    )

    print(
        f"Production F1: "
        f"{production_f1:.4f}"
    )

    # -----------------------------------------------------
    # 3. Get all registered model versions
    # -----------------------------------------------------

    versions = client.search_model_versions(
        filter_string=(
            f"name = '{REGISTERED_MODEL_NAME}'"
        )
    )

    if not versions:

        raise RuntimeError(
            "No registered model versions found."
        )

    # -----------------------------------------------------
    # 4. Find candidate versions
    # -----------------------------------------------------

    candidates = []

    for version in versions:

        status = version.tags.get(
            "status"
        )

        if status == "candidate":

            candidates.append(
                version
            )

    if not candidates:

        raise RuntimeError(
            "No candidate model found."
        )

    # -----------------------------------------------------
    # 5. Select latest candidate
    # -----------------------------------------------------

    candidate_version = max(
        candidates,
        key=lambda version: int(
            version.version
        ),
    )

    candidate_version_number = (
        candidate_version.version
    )

    print(
        f"\nCandidate Version: "
        f"{candidate_version_number}"
    )

    # -----------------------------------------------------
    # 6. Get candidate F1
    # -----------------------------------------------------

    candidate_f1 = (
        candidate_version.tags.get("f1")
    )

    if candidate_f1 is None:

        raise RuntimeError(
            "Candidate model does not have "
            "an 'f1' tag."
        )

    candidate_f1 = float(
        candidate_f1
    )

    print(
        f"Candidate F1: "
        f"{candidate_f1:.4f}"
    )

    # -----------------------------------------------------
    # 7. Compare models
    # -----------------------------------------------------

    improvement = (
        candidate_f1 - production_f1
    )

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print(
        f"Production F1 : "
        f"{production_f1:.4f}"
    )

    print(
        f"Candidate F1  : "
        f"{candidate_f1:.4f}"
    )

    print(
        f"Improvement   : "
        f"{improvement:+.4f}"
    )

    # -----------------------------------------------------
    # 8. Promotion decision
    # -----------------------------------------------------

    if candidate_f1 > production_f1:

        print("\n" + "=" * 60)
        print("PROMOTION APPROVED")
        print("=" * 60)

        print(
            "Candidate model is better."
        )

        # -------------------------------------------------
        # Move production alias
        # -------------------------------------------------

        client.set_registered_model_alias(
            name=REGISTERED_MODEL_NAME,
            alias=PRODUCTION_ALIAS,
            version=candidate_version_number,
        )

        # -------------------------------------------------
        # Update candidate status
        # -------------------------------------------------

        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME,
            version=candidate_version_number,
            key="status",
            value="production",
        )

        # -------------------------------------------------
        # Update old production status
        # -------------------------------------------------

        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME,
            version=production_version_number,
            key="status",
            value="previous_production",
        )

        print(
            f"\nProduction alias moved:"
        )

        print(
            f"Version "
            f"{production_version_number}"
            f" → Version "
            f"{candidate_version_number}"
        )

        print(
            f"\nNew Production F1: "
            f"{candidate_f1:.4f}"
        )

    else:

        print("\n" + "=" * 60)
        print("PROMOTION REJECTED")
        print("=" * 60)

        print(
            "Candidate model is not better."
        )

        print(
            "Production model remains unchanged."
        )

        print(
            f"\nProduction Version: "
            f"{production_version_number}"
        )

        print(
            f"Production F1: "
            f"{production_f1:.4f}"
        )

        # -------------------------------------------------
        # Keep candidate as rejected
        # -------------------------------------------------

        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME,
            version=candidate_version_number,
            key="status",
            value="rejected",
        )

    # -----------------------------------------------------
    # Final result
    # -----------------------------------------------------

    print("\n" + "=" * 60)
    print("PROMOTION CHECK COMPLETE")
    print("=" * 60)


# =========================================================
# Run
# =========================================================

if __name__ == "__main__":

    promote_best_model()