from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Wellness Tourism Package Predictor", page_icon="✈️", layout="centered")
MODEL_PATH = Path(__file__).with_name("best_model.pkl")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model file is missing. Run the GitHub Actions training workflow first.")
    return joblib.load(MODEL_PATH)

st.title("🌿 Wellness Tourism Package Predictor")
st.write("Estimate whether a customer is likely to purchase the Wellness Tourism Package.")
st.info("Enter customer details available before the marketing contact. This is a decision-support estimate, not a guarantee.")
with st.form("customer_form"):
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age", min_value=18, max_value=100, value=35)
        city = st.selectbox("City Tier", [1, 2, 3])
        occupation = st.selectbox("Occupation", ["Salaried", "Free Lancer", "Small Business", "Large Business"])
        gender = st.selectbox("Gender", ["Male", "Female"])
        people = st.number_input("Number of people visiting", min_value=1, max_value=10, value=2)
        stars = st.selectbox("Preferred property stars", [3.0, 4.0, 5.0])
        marital = st.selectbox("Marital status", ["Married", "Single", "Divorced"])
    with c2:
        trips = st.number_input("Number of trips per year", min_value=0.0, max_value=30.0, value=3.0, step=1.0)
        passport = st.selectbox("Has passport?", [0, 1], format_func=lambda x: "Yes" if x else "No")
        car = st.selectbox("Owns a car?", [0, 1], format_func=lambda x: "Yes" if x else "No")
        children = st.number_input("Children below age 5", min_value=0, max_value=10, value=0)
        designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
        income = st.number_input("Monthly income (₹)", min_value=0.0, max_value=1000000.0, value=25000.0, step=1000.0)
    submitted = st.form_submit_button("Predict purchase likelihood", type="primary")

if submitted:
    row = pd.DataFrame([{
        "Age": age, "CityTier": city, "Occupation": occupation, "Gender": gender,
        "NumberOfPersonVisiting": people, "PreferredPropertyStar": stars,
        "MaritalStatus": marital, "NumberOfTrips": trips, "Passport": passport,
        "OwnCar": car, "NumberOfChildrenVisiting": children,
        "Designation": designation, "MonthlyIncome": income
    }])
    try:
        model = load_model()
        prediction = int(model.predict(row)[0])
        probability = float(model.predict_proba(row)[0][1])
        st.subheader("Prediction")
        st.metric("Estimated purchase probability", f"{probability:.1%}")
        if prediction == 1:
            st.success("Likely to purchase — consider prioritising this customer for a suitable campaign.")
        else:
            st.warning("Less likely to purchase — consider a lower-cost or nurture campaign.")
        st.caption("The probability is a model estimate based on historical data and may be imperfect.")
    except Exception as exc:
        st.error(f"Prediction could not be completed: {exc}")
