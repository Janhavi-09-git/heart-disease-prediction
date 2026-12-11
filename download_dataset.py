import pandas as pd
from ucimlrepo import fetch_ucirepo
import os

print("Downloading UCI Heart Disease Dataset...")

# Fetch dataset from UCI Machine Learning Repository
heart_disease = fetch_ucirepo(id=45)

# Extract features and target
X = heart_disease.data.features
y = heart_disease.data.targets

# Combine features and target into one DataFrame
df = pd.concat([X, y], axis=1)

# Create data folder if it doesn't exist
os.makedirs("data", exist_ok=True)

# Save dataset as CSV
df.to_csv("data/heart.csv", index=False)

print("\nDataset downloaded successfully!")
print("Dataset shape:", df.shape)
print("\nFirst five rows:")
print(df.head())

print("\nDataset saved at: data/heart.csv")
