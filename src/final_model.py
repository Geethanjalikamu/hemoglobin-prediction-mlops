import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor

# Load Dataset
df = pd.read_excel("data/3rd Patient Features.xlsx")

df = df.iloc[1:].reset_index(drop=True)

df.columns = [
    "Patient_ID",
    "Hemoglobin",
    "Green_P2P",
    "Green_ACDC",
    "Drop1",
    "Red_P2P",
    "Red_ACDC",
    "Drop2",
    "IR_P2P",
    "IR_ACDC"
]

df = df.drop(columns=["Drop1", "Drop2"])

for col in df.columns:
    df[col] = pd.to_numeric(df[col])

X = df[
    [
        "Green_P2P",
        "Green_ACDC",
        "Red_P2P",
        "Red_ACDC",
        "IR_P2P",
        "IR_ACDC"
    ]
]

y = df["Hemoglobin"]

# Final Tuned Model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=None,
    min_samples_leaf=3,
    min_samples_split=2,
    random_state=42
)

model.fit(X, y)

joblib.dump(model, "models/best_model.pkl")

print("Final model saved successfully!")