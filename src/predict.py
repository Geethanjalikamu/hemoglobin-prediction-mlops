import joblib
import pandas as pd

# Load model once
model = joblib.load("models/best_model.pkl")

def predict_hemoglobin(
    Green_P2P,
    Green_ACDC,
    Red_P2P,
    Red_ACDC,
    IR_P2P,
    IR_ACDC
):

    features = pd.DataFrame(
        [[
            Green_P2P,
            Green_ACDC,
            Red_P2P,
            Red_ACDC,
            IR_P2P,
            IR_ACDC
        ]],
        columns=[
            "Green_P2P",
            "Green_ACDC",
            "Red_P2P",
            "Red_ACDC",
            "IR_P2P",
            "IR_ACDC"
        ]
    )

    prediction = model.predict(features)[0]

    return round(float(prediction), 2)