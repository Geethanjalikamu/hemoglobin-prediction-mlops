from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(
    title="Hemoglobin Prediction API"
)

model = joblib.load("models/best_model.pkl")

class PatientData(BaseModel):
    Green_P2P: float
    Green_ACDC: float
    Red_P2P: float
    Red_ACDC: float
    IR_P2P: float
    IR_ACDC: float

@app.get("/")
def home():
    return {
        "message": "Hemoglobin Prediction API Running"
    }

@app.post("/predict")
def predict(data: PatientData):

    features = pd.DataFrame(
        [[
            data.Green_P2P,
            data.Green_ACDC,
            data.Red_P2P,
            data.Red_ACDC,
            data.IR_P2P,
            data.IR_ACDC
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

    return {
        "Predicted_Hemoglobin":
        round(float(prediction), 2)
    }