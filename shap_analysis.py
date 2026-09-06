import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt


# ============================================================
# 1. Load dataset and trained model
# ============================================================

DATA_FILE = "data/data.csv"
MODEL_FILE = "model.joblib"

df = pd.read_csv(DATA_FILE)
model = joblib.load(MODEL_FILE)


# ============================================================
# 2. Model input features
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


# ============================================================
# 3. Select samples for SHAP explanation
# ============================================================

X_sample = X.sample(
    n=min(100, len(X)),
    random_state=42
)


# ============================================================
# 4. Extract preprocessing and Random Forest
# ============================================================

preprocessor = model.named_steps["preprocessor"]
rf = model.named_steps["model"]


# ============================================================
# 5. Apply preprocessing
# ============================================================

X_transformed = preprocessor.transform(X_sample)

# Convert sparse matrix to dense
if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()

feature_names = preprocessor.get_feature_names_out()

X_transformed_df = pd.DataFrame(
    X_transformed,
    columns=feature_names
)


# ============================================================
# 6. Create SHAP TreeExplainer
# ============================================================

explainer = shap.TreeExplainer(rf)

shap_values = explainer.shap_values(
    X_transformed_df
)


# ============================================================
# 7. Handle SHAP output format
# ============================================================

# SHAP versions can return either:
#   list[class] -> (samples, features)
# or
#   ndarray -> (samples, features, classes)

if isinstance(shap_values, list):

    # Binary classification:
    # class 1 = heart disease = yes
    values = shap_values[1]

else:

    values = np.asarray(shap_values)

    if values.ndim == 3:

        # Expected shape:
        # samples x features x classes
        values = values[:, :, 1]

    elif values.ndim != 2:

        raise ValueError(
            f"Unexpected SHAP output shape: {values.shape}"
        )


# ============================================================
# 8. Calculate mean absolute SHAP importance
# ============================================================

mean_abs_shap = np.abs(values).mean(axis=0)

if mean_abs_shap.ndim != 1:
    raise ValueError(
        f"Unexpected SHAP importance shape: "
        f"{mean_abs_shap.shape}"
    )


# ============================================================
# 9. Create transformed-feature importance table
# ============================================================

shap_df = pd.DataFrame({
    "transformed_feature": feature_names,
    "mean_absolute_shap": mean_abs_shap
})


# ============================================================
# 10. Map transformed features to original features
# ============================================================

def original_feature(name):

    name = name.replace("num__", "")
    name = name.replace("cat__", "")

    # One-hot encoded gender columns
    if name.startswith("gender_"):
        return "gender"

    return name


shap_df["feature"] = shap_df[
    "transformed_feature"
].apply(original_feature)


# ============================================================
# 11. Aggregate one-hot encoded features
# ============================================================

feature_importance = (
    shap_df
    .groupby("feature")["mean_absolute_shap"]
    .sum()
    .sort_values(ascending=False)
    .reset_index()
)

feature_importance.rename(
    columns={
        "mean_absolute_shap": "mean_absolute_shap"
    },
    inplace=True
)


# ============================================================
# 12. Print SHAP results
# ============================================================

print("\n===== SHAP FEATURE IMPORTANCE =====\n")

print(
    feature_importance.to_string(index=False)
)


print("\n===== MOST IMPORTANT FEATURES =====\n")

print(
    feature_importance
    .head(5)
    .to_string(index=False)
)


print("\n===== LEAST IMPORTANT FEATURES =====\n")

print(
    feature_importance
    .tail(5)
    .to_string(index=False)
)


# ============================================================
# 13. Save CSV report
# ============================================================

feature_importance.to_csv(
    "shap_feature_importance.csv",
    index=False
)


# ============================================================
# 14. Generate SHAP feature importance plot
# ============================================================

plt.figure(figsize=(10, 7))

plt.barh(
    feature_importance["feature"],
    feature_importance["mean_absolute_shap"]
)

plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Feature")
plt.title(
    "SHAP Feature Importance - Heart Disease Model"
)

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    "shap_feature_importance.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 15. Final confirmation
# ============================================================

print("\n===== OUTPUT FILES =====")

print("Saved: shap_feature_importance.csv")
print("Saved: shap_feature_importance.png")

print("\nSHAP analysis completed successfully.")
