import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ==============================
# Page config
# ==============================
st.set_page_config(
    page_title="Diabetes Prediction App", page_icon="🩺", layout="centered"
)

# ==============================
# Load model & scaler
# ==============================
model = joblib.load("diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")

# ==============================
# Background image
# ==============================
BACKGROUND_URL = "https://img.magnific.com/premium-photo/futuristic-robotic-doctor-doctor-s-coat-with-stethoscope-blue-background_656098-1522.jpg?semt=ais_hybrid&w=740&q=80"

st.markdown(
    f"""
<style>
.stApp {{
    background-image: linear-gradient(rgba(10, 25, 35, 0.55), rgba(10, 25, 35, 0.55)), url("{BACKGROUND_URL}");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}}
</style>
""",
    unsafe_allow_html=True,
)


# ==============================
# Load external stylesheet
# ==============================
def load_css(file_path):
    with open(file_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_css("style.css")

# ==============================
# Session state: controls whether we show the FORM or the RESULT
# ==============================
if "predicted" not in st.session_state:
    st.session_state.predicted = False
if "prediction" not in st.session_state:
    st.session_state.prediction = None
if "prediction_proba" not in st.session_state:
    st.session_state.prediction_proba = None

# ==============================
# Layout
# ==============================

with st.container(key="glass"):

    st.markdown(
        '<div class="app-title">🩺 Diabetes Prediction App</div>',
        unsafe_allow_html=True,
    )

    if not st.session_state.predicted:
        # ---------------------------------------------------
        # FORM VIEW: sliders + Predict button
        # ---------------------------------------------------
        st.markdown(
            '<div class="app-subtitle">Adjust the sliders below to match a'
            " patient's health profile</div>",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="field-label">Pregnancies</div>', unsafe_allow_html=True)
        pregnancies = st.slider("Pregnancies", min_value=0, max_value=17, value=1, label_visibility="collapsed")

        st.markdown('<div class="field-label">Glucose (mg/dL)</div>', unsafe_allow_html=True)
        glucose = st.slider("Glucose", min_value=0, max_value=300, value=99, label_visibility="collapsed")

        st.markdown('<div class="field-label">Blood Pressure</div>', unsafe_allow_html=True)
        blood_pressure = st.slider("Blood Pressure", min_value=0, max_value=200, value=70, label_visibility="collapsed")

        st.markdown('<div class="field-label">Skin Thickness</div>', unsafe_allow_html=True)
        skin_thickness = st.slider("Skin Thickness", min_value=0, max_value=100, value=20, label_visibility="collapsed")

        st.markdown('<div class="field-label">Insulin</div>', unsafe_allow_html=True)
        insulin = st.slider("Insulin", min_value=0, max_value=900, value=80, label_visibility="collapsed")

        st.markdown('<div class="field-label">BMI</div>', unsafe_allow_html=True)
        bmi = st.slider("BMI", min_value=0.0, max_value=70.0, value=25.0, label_visibility="collapsed")

        st.markdown('<div class="field-label">Diabetes Pedigree Function</div>', unsafe_allow_html=True)
        dpf = st.slider("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, label_visibility="collapsed")

        st.markdown('<div class="field-label">Age</div>', unsafe_allow_html=True)
        age = st.slider("Age", min_value=1, max_value=120, value=21, label_visibility="collapsed")

        st.write("")  
        predict_clicked = st.button("Predict")

        if predict_clicked:
            glucose_bmi = glucose * bmi
            glucose_age = glucose * age

            input_df = pd.DataFrame([{
                "Pregnancies": pregnancies,
                "Glucose": glucose,
                "BloodPressure": blood_pressure,
                "SkinThickness": skin_thickness,
                "Insulin": insulin,
                "BMI": bmi,
                "DiabetesPedigreeFunction": dpf,
                "Age": age,
                "GlucoseBMI": glucose_bmi,
                "GlucoseAge": glucose_age,
            }])
            input_df = input_df[scaler.feature_names_in_]
            input_scaled = scaler.transform(input_df)

            prediction = model.predict(input_scaled)[0]
            prediction_proba = (
                model.predict_proba(input_scaled)[0][1]
                if hasattr(model, "predict_proba")
                else None
            )

            # Store the result and switch to the "result page" on next rerun
            st.session_state.prediction = prediction
            st.session_state.prediction_proba = prediction_proba
            st.session_state.predicted = True
            st.rerun()

    else:
        # ---------------------------------------------------
        # RESULT VIEW: only the result card + a reset button
        # ---------------------------------------------------
        prediction = st.session_state.prediction
        prediction_proba = st.session_state.prediction_proba

        if prediction == 1:
            proba_text = (
                f"Estimated probability: <b>{prediction_proba:.1%}</b>"
                if prediction_proba is not None
                else ""
            )
            st.markdown(
                f"""
                <div class="result-card result-positive">
                    <div class="result-title">🔴 Likely Diabetic</div>
                    <div class="result-sub">{proba_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            proba_text = (
                f"Estimated probability of no diabetes: <b>{1 - prediction_proba:.1%}</b>"
                if prediction_proba is not None
                else ""
            )
            st.markdown(
                f"""
                <div class="result-card result-negative">
                    <div class="result-title">🟢 Likely Not Diabetic</div>
                    <div class="result-sub">{proba_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")  # small spacer
        retake_clicked = st.button("Take the test again")

        if retake_clicked:
            st.session_state.predicted = False
            st.rerun()