import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="centered"
)

# Beautiful background and styling
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #e0f2fe, #ffffff, #cffafe);
}
h1 {
    color: #075985;
    text-align: center;
}
h2, h3 {
    color: #087eaa;
}
.stButton > button {
    background-color: #0284c7;
    color: white;
    border-radius: 12px;
    border: none;
    padding: 12px;
    font-weight: bold;
    width: 100%;
}
.stButton > button:hover {
    background-color: #075985;
    color: white;
}
</style>
""", unsafe_allow_html=True)

st.title("🩺 Diabetes Prediction System")
st.write("Enter your details below to get an AI-based prediction.")

CSV_PATH = "diabetes.csv"


@st.cache_resource
def load_and_train(path):
    df = pd.read_csv(path)

    X = df.drop("Outcome", axis=1).copy()
    y = df["Outcome"]

    pipeline = make_pipeline(
        SimpleImputer(strategy="mean"),
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    )

    pipeline.fit(X, y)

    return X.columns.tolist(), pipeline


try:
    feature_cols, model = load_and_train(CSV_PATH)

except FileNotFoundError:
    st.error("Dataset not found. Please upload diabetes.csv.")
    st.stop()

st.subheader("Enter Patient Information")

with st.form("prediction_form"):

    pregnancies = st.number_input(
        "Pregnancies", 0, 20, 1
    )

    glucose = st.number_input(
        "Glucose Level", 0.0, 300.0, 120.0
    )

    blood_pressure = st.number_input(
        "Blood Pressure (mm Hg)", 0.0, 200.0, 70.0
    )

    skin_thickness = st.number_input(
        "Skin Thickness (mm)", 0.0, 100.0, 20.0
    )

    insulin = st.number_input(
        "Insulin (mu U/ml)", 0.0, 900.0, 80.0
    )

    bmi = st.number_input(
        "BMI", 0.0, 70.0, 25.0
    )

    dpf = st.number_input(
        "Diabetes Pedigree Function",
        0.0, 3.0, 0.5, format="%.3f"
    )

    age = st.number_input(
        "Age (years)", 1, 120, 30
    )

    submitted = st.form_submit_button("🔍 Predict Diabetes")

if submitted:

    input_data = pd.DataFrame(
        [[
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            dpf,
            age
        ]],
        columns=feature_cols
    )

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(
            f"⚠️ Model Prediction: Positive "
            f"({probability[1] * 100:.1f}% model score)"
        )
    else:
        st.success(
            f"✅ Model Prediction: Negative "
            f"({probability[0] * 100:.1f}% model score)"
        )

    st.warning(
        "This result is for educational purposes only. "
        "It is not a medical diagnosis. Please consult "
        "a qualified healthcare professional."
    )

st.caption("AI Diabetes Prediction System | Educational Project")
