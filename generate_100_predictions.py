import pandas as pd

# Load original dataset
df = pd.read_csv("data/data.csv")

FEATURES = [
    "age", "gender", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]

# Randomly sample 100 patients
sample = df.sample(n=100, replace=True, random_state=42)

# Keep only model input features
predictions = sample[FEATURES].copy()

# Save dataset
predictions.to_csv("data/prediction_data_100.csv", index=False)

print("Generated 100-row prediction dataset")
print("Shape:", predictions.shape)
print(predictions.head())
