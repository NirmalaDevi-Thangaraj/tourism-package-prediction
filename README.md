# Tourism Package Prediction – MLOps Project

Predicts the likelihood that a customer purchases the Wellness Tourism Package (`ProdTaken`). The model uses only customer attributes expected to be available before a marketing contact; contact/pitch fields are intentionally excluded to avoid using post-contact information.

## Repository workflow
1. `register_data.py` validates required columns and target values.
2. `data_preparation.py` removes identifier columns, handles missing values, removes duplicate rows, and creates stratified train/test splits.
3. `train_model.py` tunes a Random Forest with GridSearchCV, logs parameters/metrics to MLflow, evaluates the held-out test set, and saves the best pipeline.
4. GitHub Actions transfers train/test splits between jobs and commits the trained model to `main`.
5. Streamlit Community Cloud serves `tourism_project/deployment/app.py`.

## Run locally
```bash
pip install -r requirements.txt
python tourism_project/scripts/register_data.py
python tourism_project/scripts/data_preparation.py
python tourism_project/scripts/train_model.py
streamlit run tourism_project/deployment/app.py
```

## Deploy Streamlit
Create a public Streamlit Community Cloud app using this repository, branch `main`, and main file `tourism_project/deployment/app.py`. Use Python 3.11. The model must exist at `tourism_project/deployment/best_model.pkl`; run the GitHub Actions workflow first.

## Important
This is a learning project and a decision-support tool. Validate model performance and fairness before any real customer targeting. The test-set metrics are estimates, not business guarantees.
