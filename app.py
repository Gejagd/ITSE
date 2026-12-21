import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report
)


# CONFIGURATION
st.set_page_config(
    page_title="Robot System Health Classifier",
    page_icon="🤖",
    layout="centered"
)

DATA_PATH = "data/raw"
MODEL_PATH = "models/best_model.joblib"

FEATURES = [
    "power_level",
    "cpu_usage",
    "memory_usage",
    "operational_mode"
]

TARGET = "system_health"


# DATA LOADING
@st.cache_data
def load_dataset():

    states = pd.read_csv(
        os.path.join(DATA_PATH, "system_states_train.csv")
    )

    sensors = pd.read_csv(
        os.path.join(DATA_PATH, "sensor_readings_train.csv")
    )

    data = pd.merge(
        states,
        sensors,
        on="timestamp",
        how="inner",
        validate="one_to_one"
    )

    return data


# MODEL TRAINING
@st.cache_resource
def train_models():

    data = load_dataset()

    X = data[FEATURES].copy()
    y = data[TARGET].copy()

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Preprocessing
    numeric_features = [
        "power_level",
        "cpu_usage",
        "memory_usage"
    ]

    categorical_features = [
        "operational_mode"
    ]

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, categorical_features)
    ])

    # Model candidates
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            class_weight="balanced",
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        )
    }

    results = []
    trained_models = {}

    # Train and evaluate
    for name, classifier in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        balanced_acc = balanced_accuracy_score(
            y_test,
            predictions
        )

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Macro F1": macro_f1,
            "Balanced Accuracy": balanced_acc
        })

        trained_models[name] = pipeline

    # Select best model based on Macro F1
    results_df = pd.DataFrame(results)

    best_name = results_df.loc[
        results_df["Macro F1"].idxmax(),
        "Model"
    ]

    best_model = trained_models[best_name]

    # Save model
    os.makedirs("models", exist_ok=True)

    joblib.dump(best_model, MODEL_PATH)

    # Evaluation report
    best_predictions = best_model.predict(X_test)

    report = classification_report(
        y_test,
        best_predictions,
        output_dict=True,
        zero_division=0
    )

    return best_model, results_df, best_name, report


# APPLICATION HEADER
st.title("🤖 Robot System Health Classifier")

st.write(
    "Predict the operational health condition "
    "of a robotic system using Machine Learning."
)

st.divider()


# AUTOMATIC TRAINING
with st.spinner("Training Machine Learning models..."):

    try:
        model, results, best_name, report = train_models()

        st.success("Models successfully trained!")

    except Exception as error:
        st.error(f"Training failed: {error}")
        st.stop()


# MODEL INFORMATION
with st.expander("Model Training Information"):

    st.write("### Model Comparison")

    display_results = results.copy()

    for column in [
        "Accuracy",
        "Macro F1",
        "Balanced Accuracy"
    ]:
        display_results[column] = (
            display_results[column] * 100
        ).round(2)

    st.dataframe(
        display_results,
        use_container_width=True,
        hide_index=True
    )

    st.write(f"**Selected Model:** {best_name}")

    st.write("### Best Model Classification Report")

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.round(3),
        use_container_width=True
    )


# USER INPUT
st.divider()

st.subheader("System Parameters")

col1, col2 = st.columns(2)

with col1:

    power_level = st.number_input(
        "Power Level (%)",
        min_value=0,
        max_value=150,
        value=95,
        step=1
    )

    cpu_usage = st.number_input(
        "CPU Usage (%)",
        min_value=0,
        max_value=100,
        value=50,
        step=1
    )

with col2:

    memory_usage = st.number_input(
        "Memory Usage (%)",
        min_value=0,
        max_value=100,
        value=70,
        step=1
    )

    operational_mode = st.selectbox(
        "Operational Mode",
        ["Active", "Standby", "Maintenance"]
    )


# PREDICTION
st.divider()

if st.button(
    "Predict System Health",
    use_container_width=True,
    type="primary"
):

    input_data = pd.DataFrame({
        "power_level": [power_level],
        "cpu_usage": [cpu_usage],
        "memory_usage": [memory_usage],
        "operational_mode": [operational_mode]
    })

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == "Good":

        st.success("System Health: GOOD")

        st.write(
            "The system is classified as having "
            "good operational health."
        )

    elif prediction == "Fair":

        st.warning("System Health: FAIR")

        st.write(
            "The system is classified as having "
            "fair operational health."
        )

    elif prediction == "Poor":

        st.error("System Health: POOR")

        st.write(
            "The system is classified as having "
            "poor operational health."
        )

    else:

        st.info(f"System Health: {prediction}")


# FOOTER
st.divider()

st.caption(
    "Robot System Health Classification | "
    "Machine Learning Mini Project"
)
