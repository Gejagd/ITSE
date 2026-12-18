
import streamlit as st
import kagglehub
import pandas as pd
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.dummy import DummyRegressor
from sklearn.base import clone

# ==========================================
# 1. LOAD DATASET
# ==========================================

@st.cache_data
def load_data():
    try:
        dataset = kagglehub.datasets.get_dataset(
            "wardabilal/salary-prediction-dataset"
        )

        if hasattr(dataset, "to_pandas"):
            return dataset.to_pandas()

        raise ValueError("Dataset tidak dapat dikonversi.")

    except Exception:
        try:
            if os.path.exists("Salary_Data.csv"):
                return pd.read_csv("Salary_Data.csv")

            st.error("Dataset gagal dimuat dari Kaggle Hub.")
            return pd.DataFrame()

        except Exception as e:
            st.error(f"Dataset loading error: {e}")
            return pd.DataFrame()


df = load_data()


# ==========================================
# 2. VALIDATE DATASET
# ==========================================

st.title("IT Salary Predictor")
st.write("Machine Learning - Random Forest Regressor")

if df.empty:
    st.error("Dataset kosong atau gagal dimuat.")
    st.stop()

st.subheader("Dataset Preview")
st.dataframe(df.head())

target_col = "Salary"

if target_col not in df.columns:
    st.error(f"Kolom target '{target_col}' tidak ditemukan.")
    st.write("Available columns:", df.columns.tolist())
    st.stop()


# ==========================================
# 3. DATA PREPROCESSING
# ==========================================

# Convert salary into numeric values
df[target_col] = pd.to_numeric(
    df[target_col].astype(str).str.replace(
        r"[^\d.-]", "", regex=True
    ),
    errors="coerce"
)

# Select available features
preferred_features = [
    "Age",
    "Gender",
    "Education Level",
    "Job Title",
    "Years of Experience"
]

feature_cols = [
    col for col in preferred_features
    if col in df.columns
]

# Fallback if preferred features are unavailable
if not feature_cols:
    excluded_cols = [
        target_col, "id", "Name",
        "City", "State", "Location"
    ]

    feature_cols = [
        col for col in df.columns
        if col not in excluded_cols
    ]

# Remove columns that contain no usable values
feature_cols = [
    col for col in feature_cols
    if df[col].notna().any()
]

if not feature_cols:
    st.error("Tidak ditemukan feature yang dapat digunakan.")
    st.stop()

# Remove rows without a valid target
df_clean = df.dropna(subset=[target_col]).copy()

# Separate numerical and categorical features
numeric_features = [
    col for col in feature_cols
    if pd.api.types.is_numeric_dtype(df_clean[col])
]

categorical_features = [
    col for col in feature_cols
    if col not in numeric_features
]

# Preprocessing pipeline
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# Random Forest pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])



# ==========================================
# 4. MODEL COMPARISON & EVALUATION
# ==========================================

X = df_clean[feature_cols]
y = df_clean[target_col]

# Split dataset: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Define candidate models
models = {
    "Dummy Regressor": DummyRegressor(strategy="mean"),

    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}

results = []
trained_models = {}

# Evaluate each model using the same preprocessing
for name, regressor in models.items():

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("regressor", regressor)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = mean_squared_error(
        y_test,
        predictions
    ) ** 0.5

    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    trained_models[name] = pipeline


# Display comparison
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="MAE",
    ascending=True
)

st.subheader("Model Performance Comparison")

st.dataframe(
    results_df.style.format({
        "MAE": "€{:,.2f}",
        "RMSE": "€{:,.2f}",
        "R2 Score": "{:.4f}"
    }),
    use_container_width=True
)

# Select best model based on lowest MAE
best_name = results_df.iloc[0]["Model"]

st.success(f"Best model based on MAE: {best_name}")

st.info(f"Currently Active Prediction Model: {best_name}")

# Refit selected model using all available valid data
model = clone(trained_models[best_name])
model.fit(X, y)

# Display metrics
best_result = results_df.iloc[0]

col1, col2, col3 = st.columns(3)

col1.metric(
    "MAE",
    f"€{best_result['MAE']:,.2f}"
)

col2.metric(
    "RMSE",
    f"€{best_result['RMSE']:,.2f}"
)

col3.metric(
    "R² Score",
    f"{best_result['R2 Score']:.4f}"
)

st.caption(
    "Evaluation uses an 80:20 train-test split. "
    "The selected model is subsequently retrained "
    "using all valid dataset samples."
)


# ==========================================
# 5. PREDICTION INTERFACE
# ==========================================

st.divider()
st.subheader("Salary Prediction")

input_data = {}

with st.form("prediction_form"):

    for col in feature_cols:

        if col in numeric_features:
            median_value = df_clean[col].median()

            if pd.isna(median_value):
                median_value = 0

            input_data[col] = st.number_input(
                col,
                value=float(median_value)
            )

        else:
            options = (
                df_clean[col]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            if options:
                input_data[col] = st.selectbox(
                    col,
                    options
                )
            else:
                input_data[col] = ""

    submitted = st.form_submit_button("Predict Salary")


# ==========================================
# 6. PREDICTION RESULT
# ==========================================

if submitted:

    try:
        input_df = pd.DataFrame([input_data])

        prediction = model.predict(input_df)[0]

        st.success("Prediction completed!")

        st.caption(f"Model used: {best_name}")

        st.metric(
            label="Predicted Annual Salary",
            value=f"€{prediction:,.2f}"
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")
