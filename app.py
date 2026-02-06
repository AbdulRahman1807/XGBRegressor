import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="House Price Predictor",
    layout="wide"
)

# ------------------ Load model ------------------
model = joblib.load("house_price_model.pkl")
features = joblib.load("model_features.pkl")

# ------------------ Neon Dark UI ------------------
st.markdown("""
<style>
body {
    background-color: rgba(0,0,0,0.85);
}

.block-container {
    padding-top: 2rem;
}

h1, h2, h3, label {
    color: #e0e0e0;
}

.neon-input input {
    background-color: rgba(0,0,0,0.6) !important;
    color: #ffffff !important;
    border: 1px solid #00ffaa !important;
    box-shadow: 0 0 8px rgba(0,255,170,0.6);
}

.stButton > button {
    background-color: transparent;
    color: #00ffaa;
    border: 2px solid #00ffaa;
    box-shadow: 0 0 12px rgba(0,255,170,0.8);
    padding: 0.6rem 1.2rem;
    font-size: 1.1rem;
}

.stButton > button:hover {
    background-color: rgba(0,255,170,0.15);
    box-shadow: 0 0 18px rgba(0,255,170,1);
}
</style>
""", unsafe_allow_html=True)

# ------------------ Title ------------------
st.markdown("<h1>House Price Prediction</h1>", unsafe_allow_html=True)

# ------------------ Inputs in Columns ------------------
input_data = {}

num_cols = 3
cols = st.columns(num_cols)

for i, feature in enumerate(features):
    with cols[i % num_cols]:
        st.markdown(f"<div class='neon-input'>", unsafe_allow_html=True)
        input_data[feature] = st.number_input(
            feature,
            value=0.0
        )
        st.markdown("</div>", unsafe_allow_html=True)

# ------------------ Predict ------------------
st.markdown("<br>", unsafe_allow_html=True)

if st.button("Predict Price"):
    input_df = pd.DataFrame([input_data])
    input_df = input_df[features]

    prediction = model.predict(input_df)[0]

    st.markdown(
        f"""
        <h2 style="color:#00ffaa; text-shadow:0 0 12px rgba(0,255,170,0.9);">
        Predicted Price: ₹ {prediction:,.2f}
        </h2>
        """,
        unsafe_allow_html=True
    )