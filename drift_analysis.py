import pandas as pd
import numpy as np
from scipy.stats import ks_2samp

TRAIN_FILE = "data/data.csv"
PRED_FILE = "data/prediction_data_100.csv"

train = pd.read_csv(TRAIN_FILE)
pred = pd.read_csv(PRED_FILE)

FEATURES = [
    "age", "gender", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]

results = []

for feature in FEATURES:

    if pd.api.types.is_numeric_dtype(train[feature]):

        train_values = train[feature].dropna()
        pred_values = pred[feature].dropna()

        statistic, p_value = ks_2samp(train_values, pred_values)

        results.append({
            "feature": feature,
            "type": "numeric",
            "metric": "KS",
            "statistic": round(statistic, 4),
            "p_value": round(p_value, 4),
            "drift_detected": "YES" if p_value < 0.05 else "NO"
        })

    else:

        train_dist = train[feature].value_counts(normalize=True)
        pred_dist = pred[feature].value_counts(normalize=True)

        categories = set(train_dist.index) | set(pred_dist.index)

        max_difference = max(
            abs(
                train_dist.get(category, 0)
                - pred_dist.get(category, 0)
            )
            for category in categories
        )

        results.append({
            "feature": feature,
            "type": "categorical",
            "metric": "max_proportion_difference",
            "statistic": round(max_difference, 4),
            "p_value": np.nan,
            "drift_detected": "YES" if max_difference > 0.20 else "NO"
        })

results_df = pd.DataFrame(results)

print("\n===== DATA DRIFT REPORT =====\n")
print(results_df.to_string(index=False))

print("\n===== SUMMARY =====")
print("Features analysed:", len(results_df))
print(
    "Features with detected drift:",
    (results_df["drift_detected"] == "YES").sum()
)

results_df.to_csv("drift_report.csv", index=False)

print("\nSaved: drift_report.csv")
