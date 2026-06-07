from flask import Flask, request, jsonify
from src.predict import predict_hemoglobin

app = Flask(__name__)

@app.route("/")
def home():
    return "Hemoglobin Prediction API Running"

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    prediction = predict_hemoglobin(
        data["Green_P2P"],
        data["Green_ACDC"],
        data["Red_P2P"],
        data["Red_ACDC"],
        data["IR_P2P"],
        data["IR_ACDC"]
    )

    return jsonify({
        "Predicted_Hemoglobin": prediction
    })

if __name__ == "__main__":
    app.run(debug=True)