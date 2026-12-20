from pathlib import Path
import json
import joblib
try:
    import mlflow
    import mlflow.sklearn
except ImportError:
    mlflow = None
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix

TARGET = "ProdTaken"
MODEL_PATH = Path("tourism_project/deployment/best_model.pkl")

def main():
    X_train, X_test = pd.read_csv("Xtrain.csv"), pd.read_csv("Xtest.csv")
    y_train = pd.read_csv("ytrain.csv")[TARGET]
    y_test = pd.read_csv("ytest.csv")[TARGET]
    categorical = X_train.select_dtypes(include="object").columns.tolist()
    numeric = [c for c in X_train.columns if c not in categorical]
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical)
    ])
    pipe = Pipeline([("preprocess", prep), ("model", RandomForestClassifier(random_state=42, class_weight="balanced", n_jobs=-1))])
    grid = {"model__n_estimators": [150, 250], "model__max_depth": [None, 12], "model__min_samples_leaf": [1, 2]}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    search = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=-1, refit=True, verbose=1)
    search.fit(X_train, y_train)
    pred = search.predict(X_test)
    proba = search.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba)
    }
    if mlflow is not None:
        mlflow.set_tracking_uri("file:./mlruns")
        mlflow.set_experiment("Tourism Package Prediction")
        with mlflow.start_run(run_name="RandomForest_GridSearch"):
            mlflow.log_params(search.best_params_)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(search.best_estimator_, artifact_path="model")
    else:
        print("MLflow is not installed in this runtime; parameters and metrics are printed below.")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(search.best_estimator_, MODEL_PATH)
    with open(MODEL_PATH.parent / "model_metadata.json", "w") as f:
        json.dump({"features": X_train.columns.tolist(), "best_params": search.best_params_, "metrics": metrics}, f, indent=2)
    print("BEST PARAMETERS:", search.best_params_)
    print("TEST METRICS:", json.dumps(metrics, indent=2))
    print("CONFUSION MATRIX:\n", confusion_matrix(y_test, pred))
    print("CLASSIFICATION REPORT:\n", classification_report(y_test, pred, zero_division=0))
    print("Saved model:", MODEL_PATH)

if __name__ == "__main__":
    main()
