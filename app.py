import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Bolton E-AVM Dashboard", layout="wide")

st.title("Bolton Explainable AVM (E-AVM) Dashboard")
st.caption("Decision-support tool (not a substitute for professional valuation).")

# Load model + feature list
model = joblib.load("tuned_random_forest_avm.joblib")
FEATURES = joblib.load("feature_list.joblib")

st.sidebar.header("Property Inputs")

# ---- Minimal user inputs (extend if you like) ----
total_floor_area = st.sidebar.number_input("Total floor area (m²)", min_value=20.0, max_value=500.0, value=90.0, step=1.0)
num_rooms = st.sidebar.number_input("Habitable rooms", min_value=1, max_value=15, value=3, step=1)

epc_rating = st.sidebar.selectbox("EPC Rating", ["A","B","C","D","E","F","G"])
sector = st.sidebar.text_input("Postcode sector (e.g., BL1 3)", value="BL1 3")

property_type = st.sidebar.selectbox("Property type", ["D","S","T","F","O"], index=1)
tenure = st.sidebar.selectbox("Tenure", ["F","L","U"], index=0)

tx_year = st.sidebar.number_input("Transaction year", min_value=1995, max_value=2025, value=2023, step=1)
tx_quarter = st.sidebar.number_input("Transaction quarter", min_value=1, max_value=4, value=2, step=1)

# ---- Feature engineering matching training ----
EPC_MAP = {"A":7, "B":6, "C":5, "D":4, "E":3, "F":2, "G":1}

log_floor_area = np.log(total_floor_area)
price_per_m2 = np.nan  # unknown at prediction time; keep as NaN so imputer handles it
rooms_per_m2 = num_rooms / total_floor_area

epc_rating_index = EPC_MAP.get(epc_rating, np.nan)
epc_efficiency_gap = np.nan  # unknown unless you collect current/potential
epc_improvement_flag = 0
epc_missing = 0 if epc_rating_index == epc_rating_index else 1

outcode = sector.split()[0].strip() if sector else None

# Missing indicators
floor_area_missing = 0
rooms_missing = 0

# Build one-row dataframe with ALL expected columns
row = {c: np.nan for c in FEATURES}

# Populate what we know (names must match your training columns)
def set_if_exists(col, val):
    if col in row:
        row[col] = val

set_if_exists("total_floor_area", total_floor_area)
set_if_exists("num_habitable_rooms", num_rooms)
set_if_exists("log_floor_area", log_floor_area)
set_if_exists("price_per_m2", price_per_m2)
set_if_exists("rooms_per_m2", rooms_per_m2)

set_if_exists("epc_current_rating", epc_rating)
set_if_exists("epc_rating_index", epc_rating_index)
set_if_exists("epc_efficiency_gap", epc_efficiency_gap)
set_if_exists("epc_improvement_flag", epc_improvement_flag)
set_if_exists("epc_missing", epc_missing)

set_if_exists("sector", sector)
set_if_exists("outcode", outcode)

set_if_exists("ppd_property_type", property_type)
set_if_exists("ppd_tenure", tenure)

set_if_exists("tx_year", tx_year)
set_if_exists("tx_quarter", tx_quarter)

set_if_exists("floor_area_missing", floor_area_missing)
set_if_exists("rooms_missing", rooms_missing)

input_df = pd.DataFrame([row])

st.subheader("Estimated Value")
try:
    pred_log = float(model.predict(input_df)[0])
    pred_price = float(np.exp(pred_log))
    st.metric("Estimated Sale Price (£)", f"£{pred_price:,.0f}")
except Exception as e:
    st.error("Prediction failed. This usually means the input columns do not match training features.")
    st.exception(e)

st.divider()
st.subheader("Notes on Explainability")
st.markdown("""
- The model uses your trained preprocessing pipeline (imputation + encoding).
- For a full SHAP/LIME dashboard, we typically compute explanations on-demand for the input row.
- If prediction works here, the next step is integrating SHAP waterfall and global plots.
""")
