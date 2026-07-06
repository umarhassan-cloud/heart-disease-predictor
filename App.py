import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Heart Disease Risk Predictor", page_icon="❤️", layout="centered")

# ---- Load the saved pipeline (preprocessing + trained model in one object) ----
@st.cache_resource
def load_pipeline():
    return joblib.load("heart_disease_pipeline.joblib")

pipeline = load_pipeline()

st.title("❤️ Heart Disease Risk Predictor")
st.write(
    "Enter a patient's clinical values below. This demo uses an SVM (RBF) model "
    "trained on the UCI Cleveland Clinic heart disease dataset (303 patients, ~93% test accuracy)."
)
st.caption("⚠️ Educational demo only — not a substitute for medical diagnosis.")

with st.form("patient_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 18, 100, 55)
        sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
        cp = st.selectbox(
            "Chest Pain Type", options=[0, 1, 2, 3],
            format_func=lambda x: ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"][x]
        )
        trestbps = st.number_input("Resting Blood Pressure (mm Hg)", 80, 220, 130)
        chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 240)
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
        restecg = st.selectbox(
            "Resting ECG Result", options=[0, 1, 2],
            format_func=lambda x: ["Normal", "ST-T abnormality", "Left ventricular hypertrophy"][x]
        )

    with col2:
        thalach = st.number_input("Max Heart Rate Achieved", 60, 220, 150)
        exang = st.selectbox("Exercise-Induced Angina", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
        oldpeak = st.number_input("ST Depression (Oldpeak)", 0.0, 7.0, 1.0, step=0.1)
        slope = st.selectbox(
            "Slope of Peak Exercise ST Segment", options=[0, 1, 2],
            format_func=lambda x: ["Upsloping", "Flat", "Downsloping"][x]
        )
        ca = st.selectbox("Number of Major Vessels Colored (0-3)", options=[0, 1, 2, 3])
        thal = st.selectbox(
            "Thalassemia", options=[1, 2, 3],
            format_func=lambda x: {1: "Normal", 2: "Fixed defect", 3: "Reversible defect"}[x]
        )

    submitted = st.form_submit_button("Predict")

if submitted:
    input_df = pd.DataFrame([{
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal
    }])

    prediction = pipeline.predict(input_df)[0]
    probability = pipeline.predict_proba(input_df)[0][1]

    st.divider()
    if prediction == 1:
        st.error(f"⚠️ Higher likelihood of heart disease (probability: {probability:.1%})")
    else:
        st.success(f"✅ Lower likelihood of heart disease (probability: {probability:.1%})")

    st.progress(float(probability))
    st.caption("Probability reflects the model's confidence, not a clinical diagnosis.")