import joblib
import pandas as pd


# ---------------------------------------------------------
# 1. Load trained model
# ---------------------------------------------------------

MODEL_PATH = "models/telco_churn_model.pkl"

print("Loading trained model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully.")


# ---------------------------------------------------------
# 2. Create sample customer
# ---------------------------------------------------------

customer = pd.DataFrame([
    {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 53.85,
        "TotalCharges": 108.15,
    }
])


# ---------------------------------------------------------
# 3. Make prediction
# ---------------------------------------------------------

prediction = model.predict(customer)

probability = model.predict_proba(customer)


# ---------------------------------------------------------
# 4. Display result
# ---------------------------------------------------------

if prediction[0] == 1:
    result = "Yes - Customer is likely to churn"
else:
    result = "No - Customer is unlikely to churn"


print("\n" + "=" * 60)
print("CUSTOMER CHURN PREDICTION")
print("=" * 60)

print(f"Prediction: {result}")

print(
    f"Churn Probability: {probability[0][1]:.2%}"
)

print(
    f"Stay Probability: {probability[0][0]:.2%}"
)

print("=" * 60)