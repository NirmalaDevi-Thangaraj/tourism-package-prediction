from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path("tourism_project/data/tourism.csv")
TARGET = "ProdTaken"
# Only variables available before the marketing contact are used.
FEATURES = ["Age", "CityTier", "Occupation", "Gender", "NumberOfPersonVisiting", "PreferredPropertyStar", "MaritalStatus", "NumberOfTrips", "Passport", "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome"]

def main():
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=[c for c in ["Unnamed: 0", "CustomerID"] if c in df.columns])
    df = df.drop_duplicates().copy()
    for col in FEATURES:
        if col in df.select_dtypes(include="object").columns:
            df[col] = df[col].fillna("Unknown")
        else:
            df[col] = df[col].fillna(df[col].median())
    df[TARGET] = pd.to_numeric(df[TARGET], errors="raise").astype(int)
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train.to_csv("Xtrain.csv", index=False)
    X_test.to_csv("Xtest.csv", index=False)
    y_train.to_frame(TARGET).to_csv("ytrain.csv", index=False)
    y_test.to_frame(TARGET).to_csv("ytest.csv", index=False)
    print(f"Cleaned rows: {len(df)}")
    print(f"Training rows: {len(X_train)}; test rows: {len(X_test)}")
    print("Features:", FEATURES)
    print("Train/test target rates:", round(y_train.mean(), 4), round(y_test.mean(), 4))

if __name__ == "__main__":
    main()
