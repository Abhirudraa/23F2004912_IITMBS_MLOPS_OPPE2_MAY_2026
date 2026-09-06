import pandas as pd
import numpy as np
import joblib

from fairlearn.metrics import (
    MetricFrame,
    selection_rate,
    true_positive_rate,
    false_positive_rate,
    demographic_parity_difference,
    equalized_odds_difference
)

# ============================================================
# 1. Load data and trained model
# ============================================================

DATA_FILE = "data/data.csv"
MODEL_FILE = "model.joblib"

df = pd.read_csv(DATA_FILE)
model = joblib.load(MODEL_FILE)


# ============================================================
# 2. Define model features
# ============================================================

FEATURES = [
    "age",
    "gender",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal"
]

X = df[FEATURES]

# Convert target to binary
y = df["target"].map({
    "no": 0,
    "yes": 1
})


# ============================================================
# 3. Train/test split
# ============================================================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)


# ============================================================
# 4. Generate predictions
# ============================================================

y_pred = model.predict(X_test)


# ============================================================
# 5. Create meaningful age groups
#
# Age is the required sensitive attribute.
# Grouping age makes fairness metrics interpretable
# and avoids extremely small groups for individual ages.
# ============================================================

age_groups = pd.cut(
    X_test["age"],
    bins=[0, 39, 49, 59, 69, 120],
    labels=[
        "<40",
        "40-49",
        "50-59",
        "60-69",
        "70+"
    ],
    include_lowest=True
)


# ============================================================
# 6. Fairlearn MetricFrame
# ============================================================

metrics = {
    "selection_rate": selection_rate,
    "true_positive_rate": true_positive_rate,
    "false_positive_rate": false_positive_rate
}

metric_frame = MetricFrame(
    metrics=metrics,
    y_true=y_test,
    y_pred=y_pred,
    sensitive_features=age_groups
)


# ============================================================
# 7. Print fairness metrics by age group
# ============================================================

print("\n==============================================")
print("FAIRNESS ANALYSIS USING AGE")
print("==============================================\n")

print("Sensitive attribute: age")
print("Age groups: <40, 40-49, 50-59, 60-69, 70+\n")

print("===== METRICS BY AGE GROUP =====\n")

print(
    metric_frame.by_group.to_string()
)


# ============================================================
# 8. Overall fairness differences
# ============================================================

print("\n===== FAIRNESS DIFFERENCES =====\n")

dp_difference = demographic_parity_difference(
    y_true=y_test,
    y_pred=y_pred,
    sensitive_features=age_groups
)

eo_difference = equalized_odds_difference(
    y_true=y_test,
    y_pred=y_pred,
    sensitive_features=age_groups
)

print(
    f"Demographic Parity Difference: "
    f"{dp_difference:.4f}"
)

print(
    f"Equalized Odds Difference: "
    f"{eo_difference:.4f}"
)


# ============================================================
# 9. Calculate ranges
# ============================================================

selection_range = (
    metric_frame.by_group["selection_rate"].max()
    - metric_frame.by_group["selection_rate"].min()
)

tpr_range = (
    metric_frame.by_group["true_positive_rate"].max()
    - metric_frame.by_group["true_positive_rate"].min()
)

fpr_range = (
    metric_frame.by_group["false_positive_rate"].max()
    - metric_frame.by_group["false_positive_rate"].min()
)

print("\n===== METRIC RANGES =====\n")

print(
    f"Selection rate range: {selection_range:.4f}"
)

print(
    f"TPR range: {tpr_range:.4f}"
)

print(
    f"FPR range: {fpr_range:.4f}"
)


# ============================================================
# 10. Save fairness report
# ============================================================

report = metric_frame.by_group.reset_index()

report.to_csv(
    "fairness_report.csv",
    index=False
)


# ============================================================
# 11. Save summary
# ============================================================

summary = pd.DataFrame({
    "metric": [
        "demographic_parity_difference",
        "equalized_odds_difference",
        "selection_rate_range",
        "tpr_range",
        "fpr_range"
    ],
    "value": [
        dp_difference,
        eo_difference,
        selection_range,
        tpr_range,
        fpr_range
    ]
})

summary.to_csv(
    "fairness_summary.csv",
    index=False
)


# ============================================================
# 12. Final confirmation
# ============================================================

print("\n===== OUTPUT FILES =====")

print("Saved: fairness_report.csv")
print("Saved: fairness_summary.csv")

print("\nFairness analysis completed successfully.")
