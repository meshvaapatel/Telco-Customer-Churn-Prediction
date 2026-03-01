import streamlit as st
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
import joblib

# Load saved files
model = load_model('churn_model.h5')
scaler = joblib.load('scaler.pkl')

st.title("📊 Telco Customer Churn Predictor")

# Input Fields
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (Months)", 0, 72, 12)
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])

with col2:
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
    protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

# Additional fields to reach 19
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
monthly_charges = st.number_input("Monthly Charges", 0.0, 150.0, 70.0)
total_charges = st.number_input("Total Charges", 0.0, 9000.0, 1000.0)

# 1. Map inputs to numbers (Mirroring the LabelEncoder logic)
# Note: For a production app, you'd save the LabelEncoders too.
# This is a simplified mapping for the 19 features:
mapping = {"Yes": 1, "No": 0, "Male": 1, "Female": 0, 
           "No phone service": 2, "No internet service": 2,
           "DSL": 0, "Fiber optic": 1, "Month-to-month": 0, 
           "One year": 1, "Two year": 2, "Electronic check": 2, 
           "Mailed check": 3, "Bank transfer": 0, "Credit card": 1}

# Create the 19-feature list
features = [
    mapping[gender], senior, mapping[partner], mapping[dependents],
    tenure, mapping[phone], mapping[multiple_lines], mapping[internet],
    mapping[security], mapping[backup], mapping[protection], mapping[tech_support],
    mapping[streaming_tv], mapping[streaming_movies], mapping[contract],
    mapping[paperless], mapping[payment], monthly_charges, total_charges
]

if st.button("Predict Churn Risk"):
    # Convert to 2D array for the scaler
    input_array = np.array([features]) 
    
    # Scale and Predict
    scaled_data = scaler.transform(input_array)
    prediction = model.predict(scaled_data)[0][0]
    
    st.subheader(f"Churn Probability: {prediction:.2%}")
    if prediction > 0.5:
        st.error("⚠️ High Risk: Likely to churn")
    else:
        st.success("✅ Low Risk: Likely to stay")