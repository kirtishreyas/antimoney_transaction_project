from flask import Flask, render_template, request, jsonify
from predict import predict_all

app = Flask(__name__)

# =========================
# Home page
# =========================
@app.route("/")
def home():
    return render_template("index.html")


# =========================
# HTML form prediction
# =========================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = {
            "Time": request.form["Time"],
            "Date": request.form["Date"],
            "Amount": float(request.form["Amount"]),
            "Payment_currency": request.form["Payment_currency"],
            "Received_currency": request.form["Received_currency"],
            "Sender_bank_location": request.form["Sender_bank_location"],
            "Receiver_bank_location": request.form["Receiver_bank_location"],
            "Payment_type": request.form["Payment_type"],
            "is_cross_border": int(request.form["is_cross_border"]),
            "is_currency_mismatch": int(request.form["is_currency_mismatch"]),
            "is_high_amount": int(request.form["is_high_amount"]),
            "location_match": int(request.form["location_match"]),
            "currency_match": int(request.form["currency_match"])
        }

        result = predict_all(data)

        fraud_label = "Fraud / Laundering" if result["fraud_prediction"] == 1 else "Normal"

        return render_template(
            "result.html",
            fraud_prediction=fraud_label,
            fraud_value=result["fraud_prediction"],
            laundering_type=result["laundering_type_prediction"],
            risk_score=result["risk_score_prediction"]
        )

    except Exception as e:
        return render_template("result.html", error=str(e))


# =========================
# JSON API prediction
# =========================
@app.route("/predict_api", methods=["POST"])
def predict_api():
    try:
        data = request.get_json()

        result = predict_all(data)
        return jsonify({
            "status": "success",
            "fraud_prediction": result["fraud_prediction"],
            "laundering_type_prediction": result["laundering_type_prediction"],
            "risk_score_prediction": result["risk_score_prediction"]
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        })


if __name__ == "__main__":
    app.run(debug=True)