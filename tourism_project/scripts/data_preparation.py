
import pandas as pd
from sklearn.model_selection import train_test_split

# Load registered dataset
DATA_PATH = "tourism_project/data/tourism.csv"
df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)

# Remove unnecessary columns
df = df.drop(columns=["CustomerID", "Unnamed: 0"], errors="ignore")

# Separate features and target
X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Save prepared datasets
X_train.to_csv("Xtrain.csv", index=False)
X_test.to_csv("Xtest.csv", index=False)
y_train.to_csv("ytrain.csv", index=False)
y_test.to_csv("ytest.csv", index=False)

print("Data preparation completed successfully!")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
