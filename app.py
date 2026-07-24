from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "models" / "best_disease_model.joblib"

st.set_page_config(page_title="Disease Prediction App", page_icon="🩺", layout="wide")
st.title("🩺 Disease Prediction from Medical Data")
st.caption("Change the options below and the disease prediction updates automatically.")

if not MODEL_PATH.exists():
    st.error("The trained model file was not found. Please run the training script first.")
    st.stop()

model = joblib.load(MODEL_PATH)

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=57)
    blood_pressure = st.number_input("Blood Pressure", min_value=50, max_value=220, value=150)
    sugar_level = st.number_input("Sugar Level", min_value=40, max_value=400, value=190)
    test_report = st.number_input("Test Report Score", min_value=0, max_value=100, value=72)

with col2:
    medical_history = st.selectbox("Medical History", options=[0, 1], index=1)
    family_history = st.selectbox("Family History", options=[0, 1], index=1)
    fever = st.selectbox("Fever", options=[0, 1], index=1)
    cough = st.selectbox("Cough", options=[0, 1], index=0)
    chest_pain = st.selectbox("Chest Pain", options=[0, 1], index=1)

with col3:
    shortness_of_breath = st.selectbox("Shortness of Breath", options=[0, 1], index=1)
    headache = st.selectbox("Headache", options=[0, 1], index=0)
    nausea = st.selectbox("Nausea", options=[0, 1], index=0)
    fatigue = st.selectbox("Fatigue", options=[0, 1], index=1)
    dizziness = st.selectbox("Dizziness", options=[0, 1], index=0)
    sore_throat = st.selectbox("Sore Throat", options=[0, 1], index=0)
    joint_pain = st.selectbox("Joint Pain", options=[0, 1], index=0)

record = pd.DataFrame([
    {
        "age": age,
        "blood_pressure": blood_pressure,
        "sugar_level": sugar_level,
        "test_report": test_report,
        "medical_history": medical_history,
        "family_history": family_history,
        "fever": fever,
        "cough": cough,
        "chest_pain": chest_pain,
        "shortness_of_breath": shortness_of_breath,
        "headache": headache,
        "nausea": nausea,
        "fatigue": fatigue,
        "dizziness": dizziness,
        "sore_throat": sore_throat,
        "joint_pain": joint_pain,
    }
])

prediction = model.predict(record)[0]

st.success(f"Predicted Disease: {prediction}")

st.subheader("Patient Input Summary")
st.dataframe(record, use_container_width=True)
