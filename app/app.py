from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# load model 

model = pickle.load(open("../models/churn_model.pkl", "rb"))
scaler = pickle.load(open("../models/scaler.pkl", "rb"))

def get_reason(data):
    reasons = []

    if float(data['Tenure']) < 6:
        reasons.append("low tenure")

    if float(data['MonthlyCharges']) > 80:
        reasons.append("High Montlhy Charges")

    return reasons

def recommend_action(reasons):
    actions = []

    if "low tenure" in reasons:
        actions.append("Provide onboarding supports")

    if "High Monthly Charges" in reasons:
        actions.append("Offer discount")

    return actions

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.form

    features = [
        float(data['Age']),
        float(data['Tenure']),
        float(data['MonthlyCharges']),
        float(data['TotalCharges'])
    ]

    features = scaler.transform([features])
    prediction = model.predict(features)[0]

    result = "Churn" if prediction == 1 else "No Churn"

    reasons = get_reason(data)
    actions = recommend_action(reasons)

    return render_template("index.html",
                           prediction=result,
                           reasons=reasons,
                           actions=actions)

if __name__ == "__main__":
    app.run(debug=True)