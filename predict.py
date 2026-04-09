import joblib
import pandas as pd
import os
import numpy as np


# =========================
# Load models and preprocessors
# =========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

fraud_model = joblib.load(os.path.join(BASE_DIR, "models", "fraud_model.pkl"))
type_model = joblib.load(os.path.join(BASE_DIR, "models", "type_model.pkl"))
risk_model = joblib.load(os.path.join(BASE_DIR, "models", "risk_score_model.pkl"))

preprocessor_fraud = joblib.load(os.path.join(BASE_DIR, "preprocessors", "preprocessor_fraud.pkl"))
preprocessor_type = joblib.load(os.path.join(BASE_DIR, "preprocessors", "preprocessor_type.pkl"))
preprocessor_risk = joblib.load(os.path.join(BASE_DIR, "preprocessors", "preprocessor_regression.pkl"))

# =========================
# Prediction function
# =========================

def predict_all(data):
    # convert input dict into dataframe
    input_df = pd.DataFrame([data])

    # -------------------------
    # Fraud prediction
    # -------------------------
    fraud_input = input_df.copy()

    if "Time" in fraud_input.columns and "Date" in fraud_input.columns:
        fraud_input = fraud_input.drop(columns=["Time", "Date"])

    fraud_processed = preprocessor_fraud.transform(fraud_input)
    fraud_pred = fraud_model.predict(fraud_processed)[0]

    # -------------------------
    # Laundering type prediction
    # -------------------------
    type_input = input_df.copy()

    if "Time" in type_input.columns and "Date" in type_input.columns:
        type_input = type_input.drop(columns=["Time", "Date"])

    type_processed = preprocessor_type.transform(type_input)
    laundering_type_pred = type_model.predict(type_processed)[0]

    # -------------------------
    # Risk score prediction
    # -------------------------
    risk_input = input_df.copy()

    # feature engineering same as training
    #risk_input["log_amount"] = risk_input["Amount"].apply(lambda x: pd.np.log1p(x))
    risk_input["log_amount"] = risk_input["Amount"].apply(lambda x: np.log1p(x))
    #risk_input["amount_bin"] = 0
    
    # create bins similar to training
    risk_input["amount_bin"] = pd.cut(
    risk_input["Amount"],
    bins=[-1, 1000, 5000, 10000, 50000, 1000000],
    labels=False
    )





    #risk_input["log_amount"] = risk_input["Amount"].apply(lambda x: np.log1p(x))
    risk_input["currency_match_flag"] = (
        risk_input["Payment_currency"] == risk_input["Received_currency"]
    ).astype(int)
    risk_input["location_match_flag"] = (
        risk_input["Sender_bank_location"] == risk_input["Receiver_bank_location"]
    ).astype(int)
    risk_input["is_large_transaction"] = (risk_input["Amount"] > risk_input["Amount"].median()).astype(int)

    risk_input["Time"] = risk_input["Time"].astype(str)
    risk_input["hour_extracted"] = pd.to_numeric(
        risk_input["Time"].str.split(":").str[0],
        errors="coerce"
    )

    risk_input["Date"] = pd.to_datetime(risk_input["Date"], errors="coerce")
    risk_input["day_of_week"] = risk_input["Date"].dt.dayofweek
    risk_input["day_of_month"] = risk_input["Date"].dt.day
    risk_input["month_extracted"] = risk_input["Date"].dt.month

    risk_input = risk_input.drop(columns=["Time", "Date"])

    risk_processed = preprocessor_risk.transform(risk_input)
    risk_score_pred = risk_model.predict(risk_processed)[0]

    return {
        "fraud_prediction": int(fraud_pred),
        "laundering_type_prediction": str(laundering_type_pred),
        "risk_score_prediction": float(round(risk_score_pred, 2))
    }