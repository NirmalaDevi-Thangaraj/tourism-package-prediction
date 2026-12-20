
import pandas as pd
import os

DATA_PATH = "tourism_project/data/tourism.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

expected_columns = [
    "ProdTaken",
    "Age",
    "TypeofContact",
    "CityTier",
    "DurationOfPitch",
    "Occupation",
    "Gender",
    "NumberOfPersonVisiting",
    "NumberOfFollowups",
    "ProductPitched",
    "PreferredPropertyStar",
    "MaritalStatus",
    "NumberOfTrips",
    "Passport",
    "PitchSatisfactionScore",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "Designation",
    "MonthlyIncome"
]

missing = [col for col in expected_columns if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

print("Dataset registration successful!")
print("Dataset shape:", df.shape)
print(df.head())
