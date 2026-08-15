from typing import Tuple

import mlflow
import mlflow.sklearn
import optuna
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from zenml import step


# =========================================================
# Configuration
# =========================================================

MLFLOW_EXPERIMENT = "Telco Churn"

OPTUNA_TRIALS = 20

OPTUNA_TIMEOUT = 120


# =========================================================
# Training Step
# =========================================================

@step
def train_model(
    X: pd.DataFrame,
    y: pd.Series,
) -> Tuple[Pipeline, pd.DataFrame, pd.Series]:
    
    print("=" * 60)
    print("MODEL TRAINING")
    print("=" * 60)

    # -----------------------------------------------------
    # 1. Train / test split
    # -----------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print(
        f"Training samples: {len(X_train)}"
    )

    print(
        f"Testing samples:  {len(X_test)}"
    )

    # -----------------------------------------------------
    # 2. Identify feature types
    # -----------------------------------------------------

    numeric_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    print("\nNumeric features:")
    print(numeric_features)

    print("\nCategorical features:")
    print(categorical_features)

    # -----------------------------------------------------
    # 3. Preprocessor
    # -----------------------------------------------------

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                "passthrough",
                numeric_features,
            ),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categorical_features,
            ),
        ]
    )

    # -----------------------------------------------------
    # 4. Optuna objective
    # -----------------------------------------------------

    def objective(trial):

        n_estimators = trial.suggest_int(
            "n_estimators",
            100,
            400,
        )

        max_depth = trial.suggest_int(
            "max_depth",
            5,
            25,
        )

        min_samples_split = trial.suggest_int(
            "min_samples_split",
            2,
            15,
        )

        min_samples_leaf = trial.suggest_int(
            "min_samples_leaf",
            1,
            8,
        )

        max_features = trial.suggest_categorical(
            "max_features",
            ["sqrt", "log2"],
        )

        classifier = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=42,
            n_jobs=-1,
        )

        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    preprocessor,
                ),
                (
                    "classifier",
                    classifier,
                ),
            ]
        )

        pipeline.fit(
            X_train,
            y_train,
        )

        predictions = pipeline.predict(
            X_test
        )

        score = f1_score(
            y_test,
            predictions,
        )

        return score

    # -----------------------------------------------------
    # 5. Optuna study
    # -----------------------------------------------------

    print("\nStarting Optuna...")

    study = optuna.create_study(
        direction="maximize"
    )

    study.optimize(
        objective,
        n_trials=OPTUNA_TRIALS,
        timeout=OPTUNA_TIMEOUT,
    )

    # -----------------------------------------------------
    # 6. Best parameters
    # -----------------------------------------------------

    best_params = study.best_params

    best_f1 = study.best_value

    print("\n" + "=" * 60)
    print("OPTUNA RESULTS")
    print("=" * 60)

    print(
        f"Trials completed: "
        f"{len(study.trials)}"
    )

    print(
        f"Best F1: "
        f"{best_f1:.4f}"
    )

    print("\nBest parameters:")

    for parameter, value in best_params.items():

        print(
            f"{parameter}: {value}"
        )

    # -----------------------------------------------------
    # 7. Train final model
    # -----------------------------------------------------

    print(
        "\nTraining final model using "
        "best parameters..."
    )

    final_classifier = RandomForestClassifier(
        **best_params,
        random_state=42,
        n_jobs=-1,
    )

    final_pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "classifier",
                final_classifier,
            ),
        ]
    )

    final_pipeline.fit(
        X_train,
        y_train,
    )

    print(
        "Final model training completed."
    )

    # -----------------------------------------------------
    # 8. MLflow
    # -----------------------------------------------------

    mlflow.set_experiment(
        MLFLOW_EXPERIMENT
    )

    print(
        "\nLogging training information "
        "to MLflow..."
    )

    with mlflow.start_run(
        run_name="optuna_training"
    ):

        # Model information
        mlflow.log_param(
            "model_type",
            "RandomForestClassifier",
        )

        # Optuna configuration
        mlflow.log_param(
            "optuna_trials",
            OPTUNA_TRIALS,
        )

        mlflow.log_param(
            "optuna_timeout_seconds",
            OPTUNA_TIMEOUT,
        )

        # Best hyperparameters
        for parameter, value in best_params.items():

            mlflow.log_param(
                parameter,
                value,
            )

        # Best Optuna score
        mlflow.log_metric(
            "optuna_best_f1",
            float(best_f1),
        )

        # -------------------------------------------------
        # Log model
        # -------------------------------------------------

        mlflow.sklearn.log_model(
            sk_model=final_pipeline,
            name="telco_churn_model",
            skops_trusted_types=[
                "numpy.dtype",
            ],
        )

        print(
            "Trained model logged to MLflow."
        )

    print(
        "Training information logged successfully."
    )

    print("=" * 60)

    # -----------------------------------------------------
    # Return ONLY model
    # -----------------------------------------------------

    return final_pipeline,X_test,y_test