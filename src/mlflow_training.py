import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, KFold

# ==========================
# Load Dataset
# ==========================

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

# ==========================
# Features and Target
# ==========================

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

# ==========================
# MLflow Setup
# ==========================
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Hemoglobin_Prediction")



with mlflow.start_run():

    # Best tuned model
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=3,
        min_samples_split=2,
        random_state=42
    )

    # 5-Fold Cross Validation
    kf = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scores = cross_val_score(
        model,
        X,
        y,
        cv=kf,
        scoring="r2"
    )

    mean_r2 = scores.mean()
    std_r2 = scores.std()

    # Train final model
    model.fit(X, y)

    # Log Parameters
    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("max_depth", None)
    mlflow.log_param("min_samples_leaf", 3)
    mlflow.log_param("min_samples_split", 2)

    # Log Metrics
    mlflow.log_metric("mean_r2", mean_r2)
    mlflow.log_metric("std_r2", std_r2)

    # Log Model
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="random_forest_model"
    )

    print("\n===== MLFLOW RESULTS =====")
    print(f"Mean R2 : {mean_r2:.4f}")
    print(f"Std R2  : {std_r2:.4f}")
    print("Model Logged Successfully!")