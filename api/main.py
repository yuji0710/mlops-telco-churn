from fastapi import FastAPI
from fastapi.responses import Response
from pydantic import BaseModel
import joblib
import pandas as pd
from pathlib import Path
import time

from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
)


# =========================================================
# FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title="Telco Customer Churn API",
    description="API for predicting customer churn using a trained Random Forest model",
    version="1.0.0",
)


# =========================================================
# LOAD MODEL
# =========================================================

MODEL_PATH = Path("models/telco_churn_model.pkl")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)


# =========================================================
# PROMETHEUS METRICS
# =========================================================

REQUEST_COUNT = Counter(
    "api_requests_total",
    "Total number of API requests",
    ["endpoint", "method"],
)

PREDICTION_COUNT = Counter(
    "churn_predictions_total",
    "Total number of churn predictions",
    ["prediction"],
)

REQUEST_LATENCY = Histogram(
    "api_request_latency_seconds",
    "API request latency in seconds",
    ["endpoint"],
)


# =========================================================
# INPUT DATA MODEL
# =========================================================

class CustomerData(BaseModel):

    SeniorCitizen: int
    tenure: int
    MonthlyCharges: float
    TotalCharges: float

    gender: str
    Partner: str
    Dependents: str
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str


# =========================================================
# HOME
# =========================================================

@app.get("/")
def home():

    REQUEST_COUNT.labels(
        endpoint="/",
        method="GET",
    ).inc()

    return {
        "message": "Telco Customer Churn API",
        "status": "running",
        "model": "Random Forest",
    }


# =========================================================
# HEALTH CHECK
# =========================================================

@app.get("/health")
def health():

    REQUEST_COUNT.labels(
        endpoint="/health",
        method="GET",
    ).inc()

    return {
        "status": "healthy",
    }


# =========================================================
# PREDICTION
# =========================================================

@app.post("/predict")
def predict(data: CustomerData):

    start_time = time.time()

    # -----------------------------------------------------
    # Convert request to DataFrame
    # -----------------------------------------------------

    input_data = pd.DataFrame(
        [data.model_dump()]
    )

    # -----------------------------------------------------
    # Make prediction
    # -----------------------------------------------------

    prediction = int(
        model.predict(input_data)[0]
    )

    # -----------------------------------------------------
    # Record prediction metric
    # -----------------------------------------------------

    PREDICTION_COUNT.labels(
        prediction=str(prediction)
    ).inc()

    # -----------------------------------------------------
    # Record request metric
    # -----------------------------------------------------

    REQUEST_COUNT.labels(
        endpoint="/predict",
        method="POST",
    ).inc()

    # -----------------------------------------------------
    # Calculate probability
    # -----------------------------------------------------

    churn_probability = None

    if hasattr(model, "predict_proba"):

        probability = model.predict_proba(
            input_data
        )[0][1]

        churn_probability = round(
            float(probability),
            4,
        )

    # -----------------------------------------------------
    # Record latency
    # -----------------------------------------------------

    REQUEST_LATENCY.labels(
        endpoint="/predict"
    ).observe(
        time.time() - start_time
    )

    # -----------------------------------------------------
    # Response
    # -----------------------------------------------------

    response = {
        "prediction": prediction,
        "churn": "Yes" if prediction == 1 else "No",
    }

    if churn_probability is not None:

        response["churn_probability"] = (
            churn_probability
        )

    return response


# =========================================================
# PROMETHEUS METRICS
# =========================================================

@app.get("/metrics")
def metrics():

    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )