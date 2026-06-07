import pandas as pd
import numpy as np

from sklearn.model_selection import KFold
from sklearn.model_selection import cross_val_score

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge

from sklearn.svm import SVR

from sklearn.ensemble import RandomForestRegressor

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

# Convert all columns to numeric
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
# Models
# ==========================

models = {

    "Linear Regression":
        LinearRegression(),

    "Ridge Regression":
        Ridge(alpha=1.0),

    "SVR":
        SVR(
            kernel="rbf",
            C=10,
            gamma="scale"
        ),

    "Random Forest":
        RandomForestRegressor(
            n_estimators=50,
            max_depth=3,
            random_state=42
        )
}

# ==========================
# 5-Fold Cross Validation
# ==========================

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

for name, model in models.items():

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", model)
        ]
    )

    scores = cross_val_score(
        pipeline,
        X,
        y,
        cv=kf,
        scoring="r2"
    )

    results.append(
        [
            name,
            np.mean(scores),
            np.std(scores)
        ]
    )

# ==========================
# Results Table
# ==========================

results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Mean_R2",
        "Std_R2"
    ]
)

results_df = results_df.sort_values(
    by="Mean_R2",
    ascending=False
)

print("\n===== 5-FOLD CROSS VALIDATION RESULTS =====\n")

print(results_df)

print("\nBest Model:")

print(results_df.iloc[0])