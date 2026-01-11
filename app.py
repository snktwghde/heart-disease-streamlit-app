import streamlit as st
import pickle
import numpy as np

# -------------------------------
# Load model and scaler
# -------------------------------
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# -------------------------------
# App Title
# -------------------------------
st.title("❤️ Heart Disease Prediction App")
st.write("Enter basic patient details to assess heart disease risk")

st.divider()

# -------------------------------
# USER INPUTS (SIMPLIFIED)
# -------------------------------
age = st.number_input("Age", 1, 120, 50)

# 🔹 Sex as Male / Female (user-friendly)
sex_label = st.selectbox("Sex", ["Female", "Male"])
sex = 1 if sex_label == "Male" else 0

cp = st.selectbox(
    "Chest Pain Type",
    ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"]
)
cp_map = {
    "Typical Angina": 0,
    "Atypical Angina": 1,
    "Non-anginal Pain": 2,
    "Asymptomatic": 3
}
cp = cp_map[cp]

trestbps = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)

chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)

thalach = st.number_input(
    "Maximum Heart Rate Achieved (thalach)",
    60, 220, 150
)

st.divider()
st.caption("Other clinical values are set to standard medical defaults")

# -------------------------------
# DEFAULT VALUES FOR REMAINING FEATURES
# -------------------------------
fbs = 0          # fasting blood sugar normal
restecg = 0      # normal ECG
exang = 0        # no exercise-induced angina
oldpeak = 1.0    # mild ST depression
slope = 1        # flat slope
ca = 0           # no major vessels
thal = 1         # fixed defect (common)

# -------------------------------
# PREDICTION
# -------------------------------
if st.button("Predict Risk"):
    input_data = np.array([[
        age, sex, cp, trestbps, chol,
        fbs, restecg, thalach, exang,
        oldpeak, slope, ca, thal
    ]])

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")

# -------------------------------
# Disclaimer
# -------------------------------
st.caption("⚠️ This tool is for educational purposes only and not medical advice.")
