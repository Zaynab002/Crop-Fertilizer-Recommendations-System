# =========================
# Streamlit Fertilizer App (Redesigned UI)
# =========================

import streamlit as st
import numpy as np
import joblib

# -------------------------
# Load Model & Tools
# -------------------------
model = joblib.load("fertilizer_model.pkl")
scaler = joblib.load("scaler.pkl")
le_crop = joblib.load("crop_encoder.pkl")
le_fert = joblib.load("fertilizer_encoder.pkl")

# -------------------------
# Page Config
# -------------------------
st.set_page_config(
    page_title="Fertilizer Recommendation System",
    layout="centered"
)

# -------------------------
# Custom CSS (Centering)
# -------------------------
st.markdown("""
    <style>
        .main-container {
            max-width: 700px;
            margin: auto;
            text-align: center;
        }
    </style>
""", unsafe_allow_html=True)

# -------------------------
# Title
# -------------------------
st.markdown('<div class="main-container">', unsafe_allow_html=True)
st.title("🌱 Fertilizer Recommendation System")
st.write("Predict the optimal fertilizer based on soil and crop data.")

# -------------------------
# Input Section (Centered)
# -------------------------
st.subheader("Enter Soil & Crop Details")

col1, col2 = st.columns(2)

with col1:
    nitrogen = st.slider("Nitrogen (N)", 0, 150, 50)
    phosphorus = st.slider("Phosphorus (P)", 0, 100, 40)
    potassium = st.slider("Potassium (K)", 0, 120, 40)
    ph = st.slider("Soil pH", 4.0, 9.0, 6.5)

with col2:
    temperature = st.slider("Temperature (°C)", 10, 45, 25)
    rainfall = st.slider("Rainfall (mm)", 0, 300, 150)
    humidity = st.slider("Humidity (%)", 0, 100, 60)
    crop = st.selectbox("Crop Type", le_crop.classes_)

# -------------------------
# Prediction Function
# -------------------------
def predict():
    crop_encoded = le_crop.transform([crop])[0]

    features = np.array([[ 
        nitrogen,
        phosphorus,
        potassium,
        ph,
        temperature,
        rainfall,
        humidity,
        crop_encoded
    ]])

    features_scaled = scaler.transform(features)

    prediction = model.predict(features_scaled)
    fertilizer = le_fert.inverse_transform(prediction)

    return fertilizer[0]

# -------------------------
# Button (Centered)
# -------------------------
st.markdown("<br>", unsafe_allow_html=True)
if st.button("🌿 Recommend Fertilizer", use_container_width=True):
    result = predict()

    # -------------------------
    # Output Section (Below Inputs)
    # -------------------------
    st.markdown("---")
    st.subheader("Recommendation")

    st.success(f"Recommended Fertilizer: {result}")
    st.info("💡 Recommendation is based on soil nutrients and crop requirements.")

# -------------------------
# Footer
# -------------------------
st.markdown("---")
st.caption("Built with Machine Learning for Precision Agriculture 🌍")
st.markdown('</div>', unsafe_allow_html=True)