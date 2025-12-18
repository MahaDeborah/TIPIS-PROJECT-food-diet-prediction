import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Diet Prediction", layout="centered")
st.title("🥗 Diet Type Prediction (food_coded.csv)")
st.write("Predict **diet_current_coded** using a trained ML model.")

model = joblib.load("model.pkl")

with open("defaults.json", "r", encoding="utf-8") as f:
    defaults = json.load(f)

all_features = list(defaults.keys())

# Pick a small set of features for manual input (you can change this list)
manual_features = [
    "GPA", "Gender", "breakfast", "calories_day", "coffee",
    "cook", "eating_out", "exercise", "sports", "veggies_day"
]
manual_features = [c for c in manual_features if c in all_features]

st.header("Option 1: Upload CSV")
uploaded = st.file_uploader("Upload a CSV with the same columns as training data", type=["csv"])

def align_columns(df_in: pd.DataFrame) -> pd.DataFrame:
    # Add missing columns with defaults
    for c in all_features:
        if c not in df_in.columns:
            df_in[c] = defaults[c]
    # Keep only known features, correct order
    return df_in[all_features]

if uploaded is not None:
    df_up = pd.read_csv(uploaded)
    df_up = align_columns(df_up)
    preds = model.predict(df_up)
    out = df_up.copy()
    out["prediction_diet_current_coded"] = preds
    st.success("Done! Here are the predictions:")
    st.dataframe(out.head(50))

st.header("Option 2: Manual Input")

# Start from defaults, then overwrite with user inputs
row = defaults.copy()

for c in manual_features:
    if isinstance(defaults[c], str):
        row[c] = st.text_input(c, value=defaults[c])
    else:
        row[c] = st.number_input(c, value=float(defaults[c]))

if st.button("Predict"):
    df_one = pd.DataFrame([row])
    df_one = align_columns(df_one)
    pred = model.predict(df_one)[0]
    st.success(f"Predicted diet_current_coded: **{pred}**")
