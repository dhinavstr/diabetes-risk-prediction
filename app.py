import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Diabetes Status Classification", page_icon="🩺", layout="centered")
st.title("Diabetes Status Classification")
st.caption("Week 13 – Evaluation and Deployment | DiaBD dataset")

@st.cache_resource
def load_artifact():
    return joblib.load("diabetes_model.joblib")

try:
    artifact = load_artifact()
    model = artifact["model"]
    feature_columns = artifact["feature_columns"]
    model_name = artifact["model_name"]
except Exception as e:
    st.error("Model belum tersedia. Jalankan notebook terlebih dahulu untuk menghasilkan diabetes_model.joblib.")
    st.stop()

st.write(f"**Model:** {model_name}")
st.warning("Aplikasi ini merupakan demonstrasi akademik klasifikasi dataset, bukan alat diagnosis medis.")

with st.form("prediction_form"):
    st.subheader("Masukkan data")
    age = st.number_input("Age (years)", min_value=1, max_value=120, value=35)
    gender = st.selectbox("Gender", ["Female", "Male"])
    pulse_rate = st.number_input("Pulse rate", min_value=1, max_value=250, value=70)
    systolic_bp = st.number_input("Systolic blood pressure", min_value=1, max_value=300, value=120)
    diastolic_bp = st.number_input("Diastolic blood pressure", min_value=1, max_value=200, value=80)
    glucose = st.number_input("Glucose", min_value=0.0, max_value=50.0, value=5.5, step=0.1)
    height = st.number_input("Height (m)", min_value=0.3, max_value=2.5, value=1.65, step=0.01)
    weight = st.number_input("Weight (kg)", min_value=1.0, max_value=300.0, value=60.0, step=0.5)
    bmi = st.number_input("BMI", min_value=1.0, max_value=100.0, value=22.0, step=0.1)
    family_diabetes = st.selectbox("Family history of diabetes", [0, 1], format_func=lambda x: "Yes" if x else "No")
    hypertensive = st.selectbox("Hypertensive", [0, 1], format_func=lambda x: "Yes" if x else "No")
    family_hypertension = st.selectbox("Family history of hypertension", [0, 1], format_func=lambda x: "Yes" if x else "No")
    cardiovascular_disease = st.selectbox("Cardiovascular disease", [0, 1], format_func=lambda x: "Yes" if x else "No")
    stroke = st.selectbox("History of stroke", [0, 1], format_func=lambda x: "Yes" if x else "No")
    submitted = st.form_submit_button("Predict")

if submitted:
    row = {
        "age": age, "gender": gender, "pulse_rate": pulse_rate,
        "systolic_bp": systolic_bp, "diastolic_bp": diastolic_bp,
        "glucose": glucose, "height": height, "weight": weight, "bmi": bmi,
        "family_diabetes": family_diabetes, "hypertensive": hypertensive,
        "family_hypertension": family_hypertension,
        "cardiovascular_disease": cardiovascular_disease, "stroke": stroke
    }
    input_df = pd.DataFrame([row], columns=feature_columns)
    prediction = int(model.predict(input_df)[0])
    label = "Yes" if prediction == 1 else "No"
    st.subheader(f"Predicted diabetic status: {label}")
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(input_df)[0][1])
        st.write(f"Model probability for class Yes: **{probability:.1%}**")
    st.caption("Prediksi ini hanya keluaran model machine learning untuk keperluan pembelajaran, bukan diagnosis.")
