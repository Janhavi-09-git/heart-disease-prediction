import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set visualization style
sns.set_theme(style="whitegrid")

# Create output directory
os.makedirs("results/graphs", exist_ok=True)

# Load model comparison results
df = pd.read_csv("results/model_comparison.csv")

print("\nMODEL PERFORMANCE COMPARISON")
print(df.to_string(index=False))

# Metrics to visualize
metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]

# Convert metrics into percentage values for display
for metric in metrics:
    df[metric] = df[metric] * 100

# --------------------------------
# 1. Model Accuracy Comparison
# --------------------------------

plt.figure(figsize=(9, 5))

sns.barplot(
    data=df,
    x="model",
    y="accuracy"
)

plt.title("Model Accuracy Comparison", fontsize=16)
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

for i, value in enumerate(df["accuracy"]):
    plt.text(i, value + 1, f"{value:.2f}%", ha="center")

plt.tight_layout()
plt.savefig("results/graphs/accuracy_comparison.png")
plt.show()


# --------------------------------
# 2. All Metrics Comparison
# --------------------------------

melted_df = df.melt(
    id_vars="model",
    value_vars=metrics,
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(12, 6))

sns.barplot(
    data=melted_df,
    x="Metric",
    y="Score",
    hue="model"
)

plt.title("Overall Model Performance Comparison", fontsize=16)
plt.ylabel("Score (%)")
plt.xlabel("Evaluation Metrics")
plt.ylim(0, 105)
plt.legend(title="Model")

plt.tight_layout()
plt.savefig("results/graphs/overall_comparison.png")
plt.show()


# --------------------------------
# 3. Precision vs Recall
# --------------------------------

plt.figure(figsize=(9, 5))

sns.barplot(
    data=df,
    x="model",
    y="precision",
    label="Precision"
)

plt.title("Precision Comparison", fontsize=16)
plt.ylabel("Precision (%)")
plt.xlabel("Machine Learning Models")
plt.ylim(0, 100)

plt.tight_layout()
plt.savefig("results/graphs/precision_comparison.png")
plt.show()


# --------------------------------
# 4. ROC-AUC Comparison
# --------------------------------

plt.figure(figsize=(9, 5))

sns.barplot(
    data=df,
    x="model",
    y="roc_auc"
)

plt.title("ROC-AUC Score Comparison", fontsize=16)
plt.xlabel("Machine Learning Models")
plt.ylabel("ROC-AUC (%)")
plt.ylim(0, 105)

for i, value in enumerate(df["roc_auc"]):
    plt.text(i, value + 1, f"{value:.2f}%", ha="center")

plt.tight_layout()
plt.savefig("results/graphs/roc_auc_comparison.png")
plt.show()


print("\nAll visualizations generated successfully!")

print("Check the results/graphs folder.")