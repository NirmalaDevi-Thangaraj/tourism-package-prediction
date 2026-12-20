
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Tourism Package Prediction",
    page_icon="🏖️",
    layout="centered"
)

st.title("🏖️ Tourism Package Prediction")
st.write("Predict whether a customer is likely to purchase a wellness tourism package.")

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "best_model.pkl"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    st.write("Checking model path:", MODEL_PATH)

    if not os.path.exists(MODEL_PATH):
        st.error("Model file is missing!")
        st.write("Files in deployment folder:", os.listdir(os.path.dirname(__file__)))
        st.stop()

    model = load_model()
    st.success("Model loaded successfully!")

except Exception as e:
    st.error("Model loading failed. Actual error:")
    st.exception(e)
    st.stop()

st.subheader("Enter Customer Details")

# These fields should match the training dataset.
input_data = {}

input_data["Age"] = st.number_input("Age", min_value=18, max_value=100, value=35)
input_data["TypeofContact"] = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
input_data["CityTier"] = st.selectbox("City Tier", [1, 2, 3])
input_data["DurationOfPitch"] = st.number_input("Duration of Pitch", min_value=1, value=15)
input_data["Occupation"] = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business"])
input_data["Gender"] = st.selectbox("Gender", ["Male", "Female"])
input_data["NumberOfPersonVisiting"] = st.number_input("Number of Persons Visiting", min_value=1, value=2)
input_data["NumberOfFollowups"] = st.number_input("Number of Followups", min_value=1, value=3)
input_data["ProductPitched"] = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
input_data["PreferredPropertyStar"] = st.selectbox("Preferred Property Star", [3, 4, 5])
input_data["MaritalStatus"] = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
input_data["NumberOfTrips"] = st.number_input("Number of Trips", min_value=0, value=2)
input_data["Passport"] = st.selectbox("Has Passport?", [0, 1])
input_data["PitchSatisfactionScore"] = st.selectbox("Pitch Satisfaction Score", [1, 2, 3, 4, 5])
input_data["OwnCar"] = st.selectbox("Owns a Car?", [0, 1])
input_data["NumberOfChildrenVisiting"] = st.number_input("Number of Children Visiting", min_value=0, value=0)
input_data["Designation"] = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
input_data["MonthlyIncome"] = st.number_input("Monthly Income", min_value=0, value=25000)

if st.button("Predict Purchase"):
    input_df = pd.DataFrame([input_data])

    try:
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]

        if prediction == 1:
            st.success("Customer is likely to purchase the package!")
        else:
            st.warning("Customer is unlikely to purchase the package.")

        st.write(f"Purchase probability: {probability:.2%}")

    except Exception as e:
        st.error(f"Prediction error: {e}")
