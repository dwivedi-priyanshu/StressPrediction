import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = "stress_dataset.csv"
TARGET_COL = "stress_detected"
DROP_COLS = ["patient_id", TARGET_COL]


@st.cache_resource
def train_model() -> tuple[Pipeline, pd.DataFrame]:
    """Load data, train logistic regression pipeline, and return model with data."""
    df = pd.read_csv(DATA_PATH)

    # Separate features/target and remove identifier columns.
    X = df.drop(columns=DROP_COLS, errors="ignore")
    y = df[TARGET_COL].astype(int)

    # Detect numeric/categorical columns for preprocessing.
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    # Numeric preprocessing: fill missing and scale values.
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Categorical preprocessing: fill missing and one-hot encode.
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    # Combine preprocessing and model into one reusable pipeline.
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    model.fit(X, y)
    return model, df


def build_input_form(df: pd.DataFrame) -> pd.DataFrame:
    """Render sidebar input widgets and return one-row DataFrame for prediction."""
    st.sidebar.header("Patient Inputs")

    # Use dataset stats to provide sensible input defaults and ranges.
    age = st.sidebar.number_input("Age", min_value=1, max_value=120, value=30)
    gender = st.sidebar.selectbox("Gender", sorted(df["gender"].dropna().unique().tolist()))
    heart_rate = st.sidebar.number_input("Heart Rate", min_value=30.0, max_value=220.0, value=75.0, step=0.1)
    systolic_bp = st.sidebar.number_input("Systolic BP", min_value=70.0, max_value=220.0, value=120.0, step=0.1)
    diastolic_bp = st.sidebar.number_input("Diastolic BP", min_value=40.0, max_value=140.0, value=80.0, step=0.1)
    respiration_rate = st.sidebar.number_input("Respiration Rate", min_value=5.0, max_value=40.0, value=16.0, step=0.1)
    body_temp = st.sidebar.number_input("Body Temperature (F)", min_value=90.0, max_value=110.0, value=98.6, step=0.1)
    spo2 = st.sidebar.number_input("SpO2", min_value=70.0, max_value=100.0, value=97.0, step=0.1)
    skin_conductance = st.sidebar.number_input("Skin Conductance", min_value=0.0, max_value=20.0, value=5.0, step=0.01)
    cortisol = st.sidebar.number_input("Cortisol", min_value=0.0, max_value=30.0, value=10.0, step=0.01)
    hrv = st.sidebar.number_input("HRV", min_value=0.0, max_value=150.0, value=50.0, step=0.1)
    sleep_hours = st.sidebar.number_input("Sleep Hours", min_value=0.0, max_value=24.0, value=7.0, step=0.1)

    # Build a one-row DataFrame matching the model feature schema.
    input_data = pd.DataFrame(
        [
            {
                "age": age,
                "gender": gender,
                "heart_rate": heart_rate,
                "systolic_bp": systolic_bp,
                "diastolic_bp": diastolic_bp,
                "respiration_rate": respiration_rate,
                "body_temp": body_temp,
                "spo2": spo2,
                "skin_conductance": skin_conductance,
                "cortisol": cortisol,
                "hrv": hrv,
                "sleep_hours": sleep_hours,
            }
        ]
    )

    return input_data


def main() -> None:
    """Run the Streamlit app UI and prediction flow."""
    st.set_page_config(page_title="Stress Prediction App", page_icon="🧠", layout="centered")
    st.title("🧠 Stress Prediction")
    st.write("Predict whether stress is detected using Logistic Regression.")

    model, df = train_model()
    input_df = build_input_form(df)

    if st.button("Predict Stress"):
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]

        st.subheader("Prediction Result")
        if prediction == 1:
            st.error(f"Stress Detected (Probability: {probability:.2%})")
        else:
            st.success(f"No Stress Detected (Probability of Stress: {probability:.2%})")

        st.write("### Input Summary")
        st.dataframe(input_df, use_container_width=True)


if __name__ == "__main__":
    main()
