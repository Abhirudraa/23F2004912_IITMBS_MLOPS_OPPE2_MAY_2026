from flask import Flask, request, jsonify
import pandas as pd
import joblib
import logging

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

# Load the saved model pipeline
model = joblib.load("model.joblib")

FEATURES = [
    "age", "gender", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]

@app.route("/", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "service": "heart-disease-prediction-api"
    })

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data:
            return jsonify({"error": "JSON body required"}), 400

        # Check for missing features
        missing = [f for f in FEATURES if f not in data]
        if missing:
            return jsonify({"error": f"Missing features: {missing}"}), 400

        # Convert request to DataFrame
        df_input = pd.DataFrame([data])

        # Prediction
        prediction = int(model.predict(df_input)[0])
        prediction_label = "yes" if prediction == 1 else "no"

        # Per-sample structured log
        log_entry = {
            "event": "heart_prediction",
            "timestamp": pd.Timestamp.utcnow().isoformat(),
            "input": {feature: data[feature] for feature in FEATURES},
            "prediction": prediction,
            "label": prediction_label
        }

        logging.info(log_entry)

        return jsonify({
            "prediction": prediction,
            "label": prediction_label
        })

    except Exception as e:
        logging.error(f"Prediction error: {str(e)}")
        return jsonify({"error": "Internal server error"}), 500
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8081)
