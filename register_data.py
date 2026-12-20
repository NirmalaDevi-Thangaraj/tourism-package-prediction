from pathlib import Path
import pandas as pd

DATA_PATH = Path("tourism_project/data/tourism.csv")
EXPECTED = ["CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier", "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting", "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar", "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome"]

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    missing = sorted(set(EXPECTED) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    if "ProdTaken" not in df or not set(df["ProdTaken"].dropna().unique()).issubset({0, 1}):
        raise ValueError("ProdTaken must contain binary values 0 and 1")
    print("DATA REGISTRATION SUCCESSFUL")
    print(f"Rows: {len(df):,}; columns: {len(df.columns)}")
    print("Target distribution:")
    print(df["ProdTaken"].value_counts(dropna=False).sort_index().to_string())
    print("Missing values:", int(df.isna().sum().sum()))

if __name__ == "__main__":
    main()
