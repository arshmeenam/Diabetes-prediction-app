import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

st.set_page_config(page_title="Diabetes Prediction System", layout="wide")
st.title("🩺 Diabetes Prediction System")
st.write("Predict diabetes risk using a K-Nearest Neighbors (KNN) classifier.")

CSV_PATH = "diabetes.csv"


@st.cache_resource
def load_and_train(path):
    df = pd.read_csv(path)
    X = df.drop("Outcome", axis=1).copy()
    y = df["Outcome"]

    encoders = {}
    for col in X.columns:
        if X[col].dtype == "object":
            enc = LabelEncoder()
            X[col] = enc.fit_transform(X[col].astype(str))
            encoders[col] = enc

    pipeline = make_pipeline(
        SimpleImputer(strategy="mean"),
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5),
    )

    cv_scores = cross_val_score(pipeline, X, y, cv=10)
    pipeline.fit(X, y)

    return df, X.columns.tolist(), pipeline, cv_scores


try:
    df, feature_cols, model, scores = load_and_train(CSV_PATH)
except FileNotFoundError:
    st.error(
        f"Could not find `{CSV_PATH}`. Place `diabetes.csv` in the same folder as `app.py`."
    )
    st.stop()

st.header("1. Dataset Overview")
st.dataframe(df.head(10), use_container_width=True)
st.caption(f"Total records: {df.shape[0]} rows | Features: {df.shape[1]} columns")

st.header("2. Data Visualizations")
col_chart1, col_chart2 = st.columns(2)

with col_chart1:
    st.subheader("Outcome Distribution (0 = No Diabetes, 1 = Diabetes)")
    outcome_counts = df["Outcome"].value_counts()
    st.bar_chart(outcome_counts)

with col_chart2:
    st.subheader("Average Feature Values by Outcome")
    mean_by_outcome = df.groupby("Outcome")[
        ["Glucose", "BMI", "Age", "BloodPressure"]
    ].mean()
    st.bar_chart(mean_by_outcome.T)

st.header("3. KNN Model Performance (k = 5)")
metric_col1, metric_col2 = st.columns(2)
metric_col1.metric("10-Fold Average Accuracy", f"{scores.mean() * 100:.2f}%")
metric_col2.metric("Highest Fold Accuracy", f"{scores.max() * 100:.2f}%")

st.header("4. Patient Prediction Form")
st.write("Enter the 8 clinical measurements below:")

with st.form("prediction_form"):
    c1, c2 = st.columns(2)

    with c1:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
        glucose = st.number_input("Glucose Level", min_value=0.0, max_value=300.0, value=120.0)
        blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=0.0, max_value=200.0, value=70.0)
        skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0.0, max_value=100.0, value=20.0)

    with c2:
        insulin = st.number_input("Insulin (mu U/ml)", min_value=0.0, max_value=900.0, value=80.0)
        bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
        dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, format="%.3f")
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=30)

    submitted = st.form_submit_button("Predict Diabetes")

if submitted:
    input_data = pd.DataFrame(
        [[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]],
        columns=feature_cols,
    )

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    st.subheader("Prediction Result")
    if prediction == 1:
        st.error(f"⚠️ **Positive for Diabetes (Outcome: 1)** — Confidence: {probability[1] * 100:.1f}%")
    else:
        st.success(f"✅ **Negative for Diabetes (Outcome: 0)** — Confidence: {probability[0] * 100:.1f}%")

st.caption("This is for informational purposes only. For medical advice or diagnosis, consult a professional. AI responses may include mistakes.")
