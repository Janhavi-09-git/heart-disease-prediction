"""
Train and compare heart-disease classification models.

Models:
1. Logistic Regression
2. Random Forest
3. XGBoost

Includes:
- Data preprocessing
- Model training and evaluation
- Confusion matrices
- ROC curves
- Feature importance
- Model comparison
- Prediction exports

Educational project only. Not a medical diagnostic tool.
"""

from pathlib import Path
import warnings
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance


# ==========================================
# 1. PROJECT DIRECTORIES
# ==========================================

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
GRAPH_DIR = RESULTS_DIR / "graphs"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
GRAPH_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. DATASET FEATURES
# ==========================================

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]

CATEGORICAL = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal"
]

NUMERIC = [
    c for c in FEATURES if c not in CATEGORICAL
]


# ==========================================
# 3. LOAD DATASET
# ==========================================

def load_data():

    local_file = DATA_DIR / "heart.csv"

    if local_file.exists():

        df = pd.read_csv(local_file)

        print(f"Loaded local dataset: {local_file}")

    else:

        print("Fetching UCI Heart Disease dataset...")

        from ucimlrepo import fetch_ucirepo

        dataset = fetch_ucirepo(id=45)

        df = dataset.data.features.copy()

        target = dataset.data.targets.copy()

        df["target"] = target.iloc[:, 0].values

    # Normalize column names

    df.columns = [
        str(c).strip().lower().replace(" ", "_")
        for c in df.columns
    ]

    # Identify target column

    target_aliases = [
        "target", "num", "hd",
        "diagnosis", "condition"
    ]

    target_col = next(
        (c for c in target_aliases if c in df.columns),
        None
    )

    if target_col is None:

        raise ValueError(
            "Could not identify target column. "
            f"Available columns: {list(df.columns)}"
        )

    if target_col != "target":

        df = df.rename(
            columns={target_col: "target"}
        )

    # Remove unnecessary columns

    df = df.drop(
        columns=[
            c for c in ["id", "dataset"]
            if c in df.columns
        ]
    )

    # Check required features

    missing = [
        c for c in FEATURES
        if c not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Dataset is missing features: {missing}"
        )

    df = df[FEATURES + ["target"]].copy()

    # Convert values to numeric

    for col in df.columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Remove rows without target

    df = df.dropna(subset=["target"])

    # Convert target into binary classification
    # 0 = No disease
    # 1, 2, 3, 4 = Disease present

    df["target"] = (
        df["target"] > 0
    ).astype(int)

    return df


# ==========================================
# 4. DATA PREPROCESSING
# ==========================================

def build_preprocessor():

    numeric_pipe = Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "scaler",
            StandardScaler()
        )

    ])

    categorical_pipe = Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),

        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore")
        )

    ])

    preprocessor = ColumnTransformer([

        (
            "numeric",
            numeric_pipe,
            NUMERIC
        ),

        (
            "categorical",
            categorical_pipe,
            CATEGORICAL
        )

    ])

    return preprocessor


# ==========================================
# 5. CONFUSION MATRIX
# ==========================================

def save_confusion_matrix(
    name,
    y_test,
    predictions
):

    fig, ax = plt.subplots(figsize=(7, 5))

    ConfusionMatrixDisplay.from_predictions(

        y_test,
        predictions,

        display_labels=[
            "No Disease",
            "Disease"
        ],

        cmap="Blues",
        values_format="d",
        ax=ax

    )

    ax.set_title(
        f"{name} - Confusion Matrix"
    )

    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    fig.savefig(
        GRAPH_DIR / f"{filename}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 6. ROC CURVE COMPARISON
# ==========================================

def save_roc_curves(roc_data):

    fig, ax = plt.subplots(figsize=(9, 7))

    for name, y_test, probabilities in roc_data:

        fpr, tpr, _ = roc_curve(
            y_test,
            probabilities
        )

        score = auc(fpr, tpr)

        ax.plot(
            fpr,
            tpr,
            label=f"{name} (AUC = {score:.3f})"
        )

    # Random classifier reference

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    ax.set_xlabel("False Positive Rate")

    ax.set_ylabel("True Positive Rate")

    ax.set_title("ROC Curve Comparison")

    ax.legend()

    ax.grid(alpha=0.3)

    plt.tight_layout()

    fig.savefig(
        GRAPH_DIR / "roc_curve_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 7. FEATURE IMPORTANCE
# ==========================================

def save_feature_importance(
    model,
    X_test,
    y_test
):

    print("\nCalculating feature importance...")

    importance = permutation_importance(

        model,
        X_test,
        y_test,

        n_repeats=10,
        random_state=42,
        scoring="roc_auc",
        n_jobs=-1

    )

    importance_df = pd.DataFrame({

        "Feature": X_test.columns,

        "Importance": importance.importances_mean

    }).sort_values(
        "Importance",
        ascending=False
    )

    # Save feature importance CSV

    importance_df.to_csv(

        RESULTS_DIR / "feature_importance.csv",

        index=False

    )

    # Plot feature importance

    plot_df = importance_df.sort_values(
        "Importance",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    ax.barh(
        plot_df["Feature"],
        plot_df["Importance"]
    )

    ax.set_xlabel(
        "Decrease in ROC-AUC after permutation"
    )

    ax.set_ylabel("Features")

    ax.set_title(
        "Feature Importance - Best Model"
    )

    plt.tight_layout()

    fig.savefig(
        GRAPH_DIR / "feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Feature importance generated successfully!")


# ==========================================
# 8. MAIN TRAINING FUNCTION
# ==========================================

def main():

    warnings.filterwarnings(
        "ignore",
        category=FutureWarning
    )

    print("\n================================")
    print(" HEART DISEASE PREDICTION MODEL")
    print("================================")

    # Load dataset

    df = load_data()

    X = df[FEATURES]

    y = df["target"]

    if y.nunique() != 2:

        raise ValueError(
            "Target must contain both classes (0 and 1)."
        )

    print("\nDataset shape:", df.shape)

    print("\nClass distribution:")

    print(y.value_counts().sort_index())

    # Split dataset

    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,

        test_size=0.20,

        random_state=42,

        stratify=y

    )

    # Initialize evaluation storage

    rows = []

    fitted = {}

    roc_data = []

    prediction_data = pd.DataFrame({

        "actual": y_test.reset_index(drop=True)

    })

    # ======================================
    # 9. DEFINE MACHINE LEARNING MODELS
    # ======================================

    candidates = {

        "Logistic Regression": LogisticRegression(

            max_iter=2000,

            class_weight="balanced"

        ),

        "Random Forest": RandomForestClassifier(

            n_estimators=400,

            min_samples_leaf=2,

            class_weight="balanced",

            random_state=42,

            n_jobs=-1

        )

    }

    # Try importing XGBoost

    try:

        from xgboost import XGBClassifier

        candidates["XGBoost"] = XGBClassifier(

            n_estimators=300,

            max_depth=3,

            learning_rate=0.04,

            subsample=0.9,

            colsample_bytree=0.9,

            reg_lambda=2,

            eval_metric="logloss",

            random_state=42

        )

        print("\nXGBoost is available.")

    except ImportError:

        print(
            "\nXGBoost not installed. Skipping XGBoost."
        )

    # ======================================
    # 10. TRAIN AND EVALUATE MODELS
    # ======================================

    for name, estimator in candidates.items():

        print("\n--------------------------------")

        print("Training:", name)

        print("--------------------------------")

        pipe = Pipeline([

            (
                "preprocess",
                build_preprocessor()
            ),

            (
                "model",
                estimator
            )

        ])

        # Train model

        pipe.fit(
            X_train,
            y_train
        )

        # Generate predictions

        pred = pipe.predict(X_test)

        prob = pipe.predict_proba(X_test)[:, 1]

        # Save confusion matrix

        save_confusion_matrix(
            name,
            y_test,
            pred
        )

        # Store ROC curve information

        roc_data.append(
            (name, y_test, prob)
        )

        # Store predictions

        safe_name = name.lower().replace(" ", "_")

        prediction_data[
            f"{safe_name}_prediction"
        ] = pred

        prediction_data[
            f"{safe_name}_probability"
        ] = prob

        # Calculate performance metrics

        metrics = {

            "model": name,

            "accuracy": accuracy_score(
                y_test,
                pred
            ),

            "precision": precision_score(
                y_test,
                pred,
                zero_division=0
            ),

            "recall": recall_score(
                y_test,
                pred,
                zero_division=0
            ),

            "f1": f1_score(
                y_test,
                pred,
                zero_division=0
            ),

            "roc_auc": roc_auc_score(
                y_test,
                prob
            )

        }

        rows.append(metrics)

        fitted[name] = pipe

        # Print classification report

        print(
            "\nClassification Report:\n"
        )

        print(
            classification_report(
                y_test,
                pred,
                zero_division=0
            )
        )

        print("\nConfusion Matrix:")

        print(
            confusion_matrix(
                y_test,
                pred
            )
        )

    # ======================================
    # 11. MODEL COMPARISON
    # ======================================

    results = pd.DataFrame(rows)

    results = results.sort_values(
        "roc_auc",
        ascending=False
    )

    results.to_csv(

        RESULTS_DIR / "model_comparison.csv",

        index=False

    )

    print("\n================================")

    print("MODEL PERFORMANCE COMPARISON")

    print("================================")

    print(
        results.to_string(index=False)
    )

    # ======================================
    # 12. SELECT BEST MODEL
    # ======================================

    best_name = results.iloc[0]["model"]

    best_model = fitted[best_name]

    # Save selected model

    joblib.dump(

        best_model,

        MODEL_DIR / "heart_disease_model.joblib"

    )

    (MODEL_DIR / "model_name.txt").write_text(
        best_name,
        encoding="utf-8"
    )

    print("\nBest model:", best_name)

    print(
        "Saved model successfully!"
    )

    # ======================================
    # 13. GENERATE ROC CURVE
    # ======================================

    save_roc_curves(roc_data)

    print("\nROC curve generated successfully!")

    # ======================================
    # 14. GENERATE FEATURE IMPORTANCE
    # ======================================

    save_feature_importance(

        best_model,

        X_test,

        y_test

    )

    # ======================================
    # 15. SAVE TEST PREDICTIONS
    # ======================================

    prediction_data.to_csv(

        RESULTS_DIR / "test_predictions.csv",

        index=False

    )

    # ======================================
    # 16. FINAL STATUS
    # ======================================

    print("\n================================")

    print("ALL TASKS COMPLETED SUCCESSFULLY!")

    print("================================")

    print("\nGenerated files:")

    print("1. Model comparison CSV")

    print("2. Test predictions CSV")

    print("3. Feature importance CSV")

    print("4. Confusion matrices")

    print("5. ROC curve comparison")

    print("6. Feature importance graph")

    print("\nGraphs location:")

    print(GRAPH_DIR)

    print("\nEducational demonstration only.")
    print("Not intended for medical diagnosis.")


# ==========================================
# 17. RUN PROGRAM
# ==========================================

if __name__ == "__main__":

    main()