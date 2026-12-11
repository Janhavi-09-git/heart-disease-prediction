from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "heart_disease_model.joblib"
MODEL_NAME_PATH = ROOT / "models" / "model_name.txt"
RESULTS_PATH = ROOT / "results"
GRAPHS_PATH = RESULTS_PATH / "graphs"

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .main {
        background-color: #f7f9fc;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .hero {
        padding: 25px;
        border-radius: 15px;
        background: linear-gradient(120deg, #102a43, #2878a5);
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        margin-bottom: 5px;
    }

    .hero p {
        color: #e4f1f8;
        font-size: 16px;
    }

    /* Premium Dashboard Metric Cards */
div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #172554, #1e3a5f) !important;
    padding: 24px 20px;
    border-radius: 16px;
    border: 1px solid #315477;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
    transition: all 0.3s ease;
}

/* Metric Labels */
div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
    color: #cbd5e1 !important;
    font-size: 15px !important;
}

/* Metric Values */
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: 30px !important;
    font-weight: 700 !important;
}

/* Hover Effect */
div[data-testid="stMetric"]:hover {
    border: 1px solid #38bdf8;
    transform: translateY(-3px);
    box-shadow: 0 8px 22px rgba(56, 189, 248, 0.15);
}

    .section-title {
        font-size: 22px;
        font-weight: 700;
        margin-top: 15px;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error("Trained model not found. Please run `python train.py` first.")
    st.stop()

model = load_model()

model_name = (
    MODEL_NAME_PATH.read_text().strip()
    if MODEL_NAME_PATH.exists()
    else "Saved model"
)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("❤️ Heart Disease ML")
st.sidebar.caption("Machine Learning Demonstration")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Dashboard",
        "🔍 Make Prediction",
        "📊 Model Performance",
        "📈 Visualizations",
        "ℹ️ About Project"
    ]
)

st.sidebar.divider()
st.sidebar.write("**Active Model**")
st.sidebar.info(model_name)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>❤️ Heart Disease Prediction System</h1>
    <p>An interactive machine learning application using the UCI Heart Disease dataset.</p>
</div>
""", unsafe_allow_html=True)

st.warning(
    "Educational demonstration only. This application is not a medical device, "
    "does not provide a diagnosis, and must not be used for treatment or emergency-care "
    "decisions. Consult a qualified healthcare professional for medical concerns."
)

# --------------------------------------------------
# DASHBOARD PAGE
# --------------------------------------------------

if page == "🏠 Dashboard":

    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Input Features", "13")

    with col2:
        st.metric("Dataset Records", "303")

    with col3:
        st.metric("Selected Model", model_name)

    st.divider()

    st.subheader("Welcome to the Prediction Dashboard")

    st.write(
        """
        This project demonstrates how machine learning algorithms can be used
        to analyze heart disease dataset features and classify an input into
        one of two target classes.

        **Available functionality:**
        - Enter patient-like dataset values and generate a model prediction.
        - Compare Logistic Regression, Random Forest, and XGBoost.
        - Explore model evaluation graphs.
        - Review feature importance results.
        """
    )

    st.info("Use the navigation menu on the left to explore the application.")

# --------------------------------------------------
# PREDICTION PAGE
# --------------------------------------------------

elif page == "🔍 Make Prediction":

    st.subheader("Heart Disease Prediction")
    st.write("Enter the 13 features used by the trained machine learning model.")

    with st.form("prediction_form"):

        st.markdown("### Personal and Clinical Features")

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age (years)", 1, 120, 54)

            sex = st.selectbox(
                "Sex (dataset code)",
                [0, 1],
                format_func=lambda x: "Female (0)" if x == 0 else "Male (1)"
            )

            cp = st.selectbox("Chest pain type (cp)", [1, 2, 3, 4])

            trestbps = st.number_input(
                "Resting blood pressure (mm Hg)", 50, 250, 130
            )

            chol = st.number_input(
                "Serum cholesterol (mg/dl)", 50, 700, 240
            )

            fbs = st.selectbox("Fasting blood sugar > 120 mg/dl (fbs)", [0, 1])

            restecg = st.selectbox("Resting ECG (restecg)", [0, 1, 2])

        with col2:
            thalach = st.number_input(
                "Maximum heart rate achieved (thalach)", 40, 250, 150
            )

            exang = st.selectbox("Exercise-induced angina (exang)", [0, 1])

            oldpeak = st.number_input(
                "ST depression (oldpeak)", 0.0, 10.0, 1.0, 0.1
            )

            slope = st.selectbox("Peak exercise ST slope (slope)", [1, 2, 3])

            ca = st.selectbox("Major vessels (ca)", [0, 1, 2, 3])

            thal = st.selectbox("Thal test code (thal)", [3, 6, 7])

        submitted = st.form_submit_button(
            "🔍 Predict",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal
        }])

        try:
            prediction = int(model.predict(input_data)[0])

            score = None
            if hasattr(model, "predict_proba"):
                score = float(model.predict_proba(input_data)[0, 1])

            st.divider()
            st.subheader("Prediction Result")

            if prediction == 1:
                st.error(
                    "Model classification: Class 1 — heart disease present "
                    "in the training label."
                )
            else:
                st.success(
                    "Model classification: Class 0 — heart disease absent "
                    "in the training label."
                )

            if score is not None:
                st.metric(
                    "Class 1 model score",
                    f"{score:.1%}"
                )

            st.caption(
                "The score is a model output, not a calibrated clinical probability "
                "or an individual's diagnosis."
            )

            with st.expander("View submitted feature values"):
                st.dataframe(input_data, use_container_width=True)

        except Exception as error:
            st.error(f"Prediction failed: {error}")

# --------------------------------------------------
# MODEL PERFORMANCE PAGE
# --------------------------------------------------

elif page == "📊 Model Performance":

    st.subheader("Model Comparison")

    comparison_file = RESULTS_PATH / "model_comparison.csv"

    if comparison_file.exists():

        comparison = pd.read_csv(comparison_file)

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

        metric_columns = [
            "accuracy", "precision", "recall", "f1", "roc_auc"
        ]

        available_metrics = [
            col for col in metric_columns if col in comparison.columns
        ]

        if available_metrics:
            st.subheader("Performance Metrics")
            st.bar_chart(
                comparison.set_index("model")[available_metrics]
            )

    else:
        st.info("Model comparison file not found. Run `python train.py` first.")

    st.caption(
        "These are demonstration results from a small dataset and are not "
        "evidence of clinical performance."
    )

# --------------------------------------------------
# VISUALIZATIONS PAGE
# --------------------------------------------------

elif page == "📈 Visualizations":

    st.subheader("Model Evaluation Visualizations")

    graph_files = {
        "ROC Curve Comparison": "roc_curve_comparison.png",
        "Feature Importance": "feature_importance.png",
        "Logistic Regression Confusion Matrix": "logistic_regression_confusion_matrix.png",
        "Random Forest Confusion Matrix": "random_forest_confusion_matrix.png",
        "XGBoost Confusion Matrix": "xgboost_confusion_matrix.png"
    }

    for title, filename in graph_files.items():

        image_path = GRAPHS_PATH / filename

        if image_path.exists():
            st.markdown(f"### {title}")
            st.image(str(image_path), use_container_width=True)
        else:
            st.info(f"{filename} is not available.")

    # Show additional plots generated by visualize_results.py
    extra_graphs = [
        "accuracy_comparison.png",
        "overall_comparison.png",
        "precision_comparison.png",
        "roc_auc_comparison.png"
    ]

    for filename in extra_graphs:

        image_path = RESULTS_PATH / filename

        if image_path.exists():
            st.markdown(f"### {filename.replace('_', ' ').replace('.png', '').title()}")
            st.image(str(image_path), use_container_width=True)

    # Feature importance table
    importance_file = RESULTS_PATH / "feature_importance.csv"

    if importance_file.exists():
        st.subheader("Feature Importance Values")
        importance = pd.read_csv(importance_file)
        st.dataframe(importance, use_container_width=True, hide_index=True)

# --------------------------------------------------
# ABOUT PROJECT PAGE
# --------------------------------------------------

elif page == "ℹ️ About Project":

    st.subheader("About This Project")

    st.write("""
    This project demonstrates a binary classification workflow for the
    UCI Heart Disease dataset.

    **Machine learning algorithms:**
    - Logistic Regression
    - Random Forest
    - XGBoost

    **Technologies used:**
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - XGBoost
    - Matplotlib
    - Streamlit

    **Project workflow:**
    1. Dataset collection
    2. Exploratory data analysis
    3. Data preprocessing
    4. Model training
    5. Model evaluation
    6. Prediction through a web application
    """)

    st.markdown("### Dataset")

    st.write(
        "The project uses the UCI Heart Disease dataset, containing 303 records "
        "and 13 input features."
    )

    st.markdown(
        "[UCI Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)"
    )

    st.divider()

    st.caption(
        "Disclaimer: This project is developed for educational purposes only. "
        "It is not clinically validated and must not be used for medical decisions."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Heart Disease Prediction | Machine Learning Project | Educational Demonstration"
)