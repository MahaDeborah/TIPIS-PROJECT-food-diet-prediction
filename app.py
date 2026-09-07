import json
import joblib
import pandas as pd
import streamlit as st
mapping = {
    1: "Healthy",
    2: "Average",
    3: "Unhealthy"}

st.set_page_config(page_title="Diet Prediction", layout="centered")
st.title("🥗 Diet Type Prediction (food_coded.csv)")
st.write("Predict **diet_current_coded** using a trained ML model.")

model = joblib.load("model.pkl")

with open("defaults.json", "r", encoding="utf-8") as f:
    defaults = json.load(f)

all_features = list(defaults.keys())

# Pick a small set of features for manual input (you can change this list)
manual_features = [
    "GPA", "Gender", "cook", "eating_out", "exercise", "nutritional_check"
]
manual_features = [c for c in manual_features if c in all_features]

st.header("Option 1: Upload CSV")
uploaded = st.file_uploader("Upload a CSV with the same columns as training data", type=["csv"])

def align_columns(df_in: pd.DataFrame) -> pd.DataFrame:  # fix the uploaded table: add missing columns and arrange in correct order
    # Add missing columns with defaults
    for c in all_features:
        if c not in df_in.columns:
            df_in[c] = defaults[c]  # if a column is missing, add it with the default value
    # Keep only known features, correct order
    return df_in[all_features]  # return only the columns the model needs, in the right order

if uploaded is not None:
    df_up = pd.read_csv(uploaded)
    df_up = align_columns(df_up)
    mapping = {
    1: "Healthy",
    2: "Average",
    3: "Unhealthy"
}
    preds = [mapping[pred] for pred in model.predict(df_up)]  # convert model predictions (0,1,2) to text labels (Unhealthy, Average, Healthy)
    out = df_up.copy()  # make a separate copy so the original uploaded data is not changed
    out["prediction_diet_current_coded"] = preds  # add a new column with the predicted diet label for each row
    label=mapping[pred]
    st.success(f"Predicted Diet: {label}")#This line uses Streamlit's st.success() function to display a green success banner in the web app, showing the predicted diet type to the user. The message is formatted using an f-string, which embeds the value of label (a string like "Unhealthy", "Average", or "Healthy") into the text
    st.dataframe(out.head(80))#Yes, out.head(80) returns only the first 80 rows of the DataFrame out (or all rows if there are fewer than 80). The rest of the data is ignored for display, but the full DataFrame remains unchanged in memory. If you want to show all rows, use st.dataframe(out) instead.



st.header("Option 2: Manual Input")

# Start from defaults, then overwrite with user inputs
row = defaults.copy()  # copy default feature values so the original defaults stay unchanged
for c in manual_features:
    if c == "GPA":
        row[c] = st.number_input(c, value=float(defaults[c]))

    elif c == "Gender":
        gender_mapping = {"Female": 1, "Male": 2}
        selected = st.selectbox(c, ["Female", "Male"])
        row[c] = gender_mapping[selected]

    elif c == "cook":
        cook_mapping = {"Never": 1, "Rarely": 2, "Sometimes": 3, "Often": 4}
        selected = st.selectbox(c, ["Never", "Rarely", "Sometimes", "Often"])
        row[c] = cook_mapping[selected]
    elif c == "eating_out":
        eating_out_mapping = {"Never": 1, "Rarely": 2, "Sometimes": 3, "Often": 4}
        selected = st.selectbox(c, ["Never", "Rarely", "Sometimes", "Often"])
        row[c] = eating_out_mapping[selected]
    elif c == "exercise":
        exercise_mapping = {"Never": 1, "Rarely": 2, "Sometimes": 3, "Often": 4}
        selected = st.selectbox(c, ["Never", "Rarely", "Sometimes", "Often"])
        row[c] = exercise_mapping[selected]
    elif c == "nutritional_check":
        nutritional_check_mapping = {"Never": 1, "Rarely": 2, "Sometimes": 3, "Often": 4}
        selected = st.selectbox(c, ["Never", "Rarely", "Sometimes", "Often"])
        row[c] = nutritional_check_mapping[selected]

if st.button("Predict"):
    df_one = pd.DataFrame([row])# usedx to convert the dictionary to a DataFrame    df_one = align_columns(df_one)
    pred = model.predict(df_one)[0]
    label = mapping[pred]
    st.success(f"Predicted Diet: {label}")


    if label=="Healthy":
     st.balloons()
     st.success("Your diet is very healthy. You maintain strong and consistent eating habits.")
     st.write("Continue your current routine and maintain balance in your meals.")
     st.write("Keep up your physical activity and healthy lifestyle.")
     st.write("Stay consistent and continue making mindful food choices.")
    if label=="Average":
      st.info("Your diet is moderately healthy, but there is room for improvement.")
    if row["cook"] <= 2:
        st.write("Consider cooking more meals at home to have better control over ingredients and portion sizes.")
    if row["eating_out"] >= 3:
        st.write("Try to limit eating out, as restaurant meals can be higher in calories and less nutritious.")
    if row["exercise"] <= 2:
        st.write("Incorporate more regular physical activity into your routine to boost your overall health.")  
    if row["nutritional_check"] <= 2:
        st.write("Pay more attention to nutritional information, such as calories and ingredients, to improve your dietary awareness")
    if label=="Unhealthy":
      st.warning("Your diet quality is unhealthy and may negatively affect your overall health and energy levels.")
    if row["cook"]<=2:
        st.write("Try to cook more meals at home so you have better control over what you eat.")
        if row["eating_out"] >= 3:
            st.write("Try to limit eating out, as restaurant meals can be higher in calories and less nutritious.")
    if row["exercise"] <= 2:
        st.write("Incorporate more regular physical activity into your routine to boost your overall health.")
    if row["nutritional_check"] <= 2:
        st.write("Pay more attention to nutritional information, such as calories and ingredients, to improve your dietary awareness.")