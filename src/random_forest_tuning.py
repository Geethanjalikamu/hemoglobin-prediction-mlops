import pandas as pd

from sklearn.model_selection import GridSearchCV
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

model = RandomForestRegressor(
    random_state=42
)

param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [2, 3, 4, 5, None],
    "min_samples_split": [2, 4, 6],
    "min_samples_leaf": [1, 2, 3]
}

grid = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

grid.fit(X, y)

print("\nBest Parameters:")
print(grid.best_params_)

print("\nBest R2:")
print(grid.best_score_)