from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("hypertension_model.pkl")
scaler = joblib.load("scaler.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    def get_float(name):
        value = request.form.get(name)
        if value is None or value == "":
            return 0.0
        return float(value)

    features = np.array([[
        get_float("sex"),
        get_float("age"),
        get_float("education"),
        get_float("currentSmoker"),
        get_float("cigsPerDay"),
        get_float("BPMeds"),
        get_float("prevalentStroke"),
        get_float("prevalentHyp"),
        get_float("diabetes"),
        get_float("totChol"),
        get_float("BMI"),
        get_float("heartRate"),
        get_float("glucose")
    ]])

    features_scaled = scaler.transform(features)

    prediction = model.predict(features_scaled)

    stages = ["Normal", "Pre-Hypertension", "Hypertension"]

    result = stages[int(prediction[0])]

    return render_template("index.html", prediction_text=result)


if __name__ == "__main__":
    app.run(debug=True)