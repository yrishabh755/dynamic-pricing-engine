from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)
model = joblib.load("models/xgboost_model.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    df = pd.DataFrame([data])
    prediction = model.predict(df)[0]

    return jsonify({
        "price_multiplier": round(float(prediction), 2)
    })

if __name__ == "__main__":
    app.run(debug=True)
