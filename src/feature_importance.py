import pandas as pd
import joblib

model = joblib.load("models/best_model.pkl")

features = [
    "Green_P2P",
    "Green_ACDC",
    "Red_P2P",
    "Red_ACDC",
    "IR_P2P",
    "IR_ACDC"
]

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print(importance)