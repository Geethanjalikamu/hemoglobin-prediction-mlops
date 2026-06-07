import pandas as pd

# Load dataset
df = pd.read_excel("data/3rd Patient Features.xlsx")

# Remove row containing subheaders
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

# Convert numeric columns
numeric_cols = [
    "Hemoglobin",
    "Green_P2P",
    "Green_ACDC",
    "Red_P2P",
    "Red_ACDC",
    "IR_P2P",
    "IR_ACDC"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col])

print(df.head())

print("\nShape:")
print(df.shape)

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())