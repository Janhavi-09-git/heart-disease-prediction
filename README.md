# Heart Disease Prediction — Machine Learning Project

An educational end-to-end classification project using the UCI Heart Disease dataset, comparing Logistic Regression, Random Forest, and (when installed) XGBoost, with a Streamlit demo.

> **Important:** This is a learning project, not a clinically validated diagnostic system. Do not use its output for medical decisions.

## 1. Project structure

```text
heart_disease_ml_project/
├── data/                  # Put Kaggle CSV here as heart.csv (optional)
├── models/                # Trained model is saved here
├── results/               # Model comparison CSV
├── app.py                 # Streamlit interface
├── train.py               # Data loading, preprocessing, training, evaluation
├── requirements.txt
└── README.md
```

## 2. Set up in VS Code

Open this folder in VS Code, then open its terminal.

Windows:
```bash
py -m venv .venv
.venv\\Scripts\\activate
```

macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install packages:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If XGBoost installation fails on your machine, install the rest with:
```bash
pip install pandas numpy scikit-learn joblib streamlit matplotlib seaborn ucimlrepo
```
The training script will skip XGBoost if it is unavailable.

## 3. Get the dataset

**Option A — UCI automatic download (simplest):** Leave `data/` empty. Run `python train.py`; the script fetches UCI dataset ID 45 using `ucimlrepo`.

**Option B — Kaggle CSV:** Download the dataset from the Kaggle mirror and place the CSV at `data/heart.csv`. The loader expects the 13 familiar feature columns and a target column named `num`, `target`, `hd`, `diagnosis`, or `condition`. It also removes optional `id` and `dataset` columns. For the original UCI target, values 1–4 are converted to class 1 and 0 remains class 0.

Do not combine multiple dataset versions in one CSV without checking their schema and source.

## 4. Train and evaluate

```bash
python train.py
```

The script:
- treats `?` and non-numeric entries as missing values;
- imputes numeric features with the median and categorical features with the most frequent value;
- scales numeric features and one-hot encodes categorical features;
- uses a stratified 80/20 train/test split;
- reports accuracy, precision, recall, F1, ROC-AUC and a confusion matrix;
- saves the best ROC-AUC model to `models/heart_disease_model.joblib`;
- writes the comparison table to `results/model_comparison.csv`.

For a stronger project report, use cross-validation and a final untouched test set, report confidence intervals, inspect calibration, and discuss false negatives/false positives. Avoid tuning repeatedly against the test set.

## 5. Run the app

After training:
```bash
streamlit run app.py
```
Streamlit will print a local URL (usually `http://localhost:8501`) to open in your browser.

## 6. Dataset and documentation

- UCI Heart Disease: https://archive.ics.uci.edu/dataset/45/heart+disease
- Kaggle mirror: https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data
- Scikit-learn: https://scikit-learn.org/stable/supervised_learning.html
- XGBoost: https://xgboost.readthedocs.io
- Streamlit: https://docs.streamlit.io

Please cite the dataset: Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease*. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X (CC BY 4.0).

## 7. Suggested next improvements

1. Add exploratory data analysis (class balance, missingness, distributions, correlations).
2. Compare models with stratified cross-validation rather than relying on one split.
3. Tune the classification threshold based on the cost of false negatives and false positives.
4. Add ROC and precision-recall curves, calibration plots, and feature-importance/SHAP explanations.
5. Add tests for input validation and data schema.
6. Document dataset limitations: small sample size for Cleveland-only data, historical cohort, possible site differences in the combined data, and no evidence of clinical generalization.
