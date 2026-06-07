import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_excel("data/3rd Patient Features.xlsx")

# Remove subheader row
df = df.iloc[1:].reset_index(drop=True)

# Rename columns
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

# Remove empty columns
df = df.drop(columns=["Drop1", "Drop2"])

# Convert to numeric
for col in df.columns:
    df[col] = pd.to_numeric(df[col])

# Features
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

# Target
y = df["Hemoglobin"]

# Split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42
)

# Scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_val_scaled = scaler.transform(X_val)

X_test_scaled = scaler.transform(X_test)

# Save scaler
joblib.dump(scaler, "artifacts/scaler.pkl")

print("Scaler saved successfully")

print("Train Shape:", X_train_scaled.shape)
print("Validation Shape:", X_val_scaled.shape)
print("Test Shape:", X_test_scaled.shape)