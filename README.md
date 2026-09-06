# Heart Disease Prediction — Production MLOps Deployment

## Overview

This project implements a production-ready deployment pipeline for a heart disease prediction model on Google Cloud Platform (GCP).

The system takes 13 clinical input features and predicts whether a patient is likely to have heart disease. The trained model is exposed through a Flask REST API, containerized using Docker, deployed on Google Kubernetes Engine (GKE), and automatically deployed through GitHub Actions.

The project also includes explainability, fairness analysis, per-sample logging, stress testing, and input-drift analysis.

---

## Architecture

```text
Heart Disease Dataset
        |
        v
   Model Training
     train.py
        |
        v
   model.joblib
        |
        v
 Flask Prediction API
       app.py
        |
        v
      Docker
        |
        v
 Artifact Registry
        |
        v
      GKE
        |
        +---- LoadBalancer
        |
        +---- HPA (1–3 pods)
        |
        +---- Cloud Logging
        |
        v
 Prediction Requests
        |
        +---- SHAP Explainability
        |
        +---- Fairlearn Fairness
        |
        +---- Stress Testing
        |
        +---- Input Drift Analysis
```

---

# Repository Files

## Data

### `data/data.csv`

The original heart disease dataset used for training and evaluation.

It contains patient clinical attributes and the target variable indicating whether heart disease is present.

### `data/prediction_data_100.csv`

A 100-row dataset generated from the original data distribution.

It is used for:

* Per-sample API prediction testing
* Cloud Logging demonstration
* Input drift analysis

---

# Model Development

### `train.py`

Trains the heart disease prediction model.

Main responsibilities:

* Loads the heart disease dataset
* Removes non-predictive columns
* Separates input features and target
* Handles missing numerical values using median imputation
* Handles categorical values using most-frequent imputation
* One-hot encodes categorical features
* Trains a Random Forest classifier
* Evaluates the model on a stratified test set
* Saves the trained pipeline as `model.joblib`

### `model.joblib`

Serialized trained machine-learning pipeline.

It contains both:

* Feature preprocessing
* Random Forest classification model

The API loads this file during startup to perform predictions.

---

# API and Containerization

### `app.py`

Flask REST API used for serving the trained model.

Endpoints:

* `GET /` — health check
* `POST /predict` — performs heart disease prediction

The prediction endpoint:

1. Receives patient features as JSON
2. Validates required features
3. Runs the trained model
4. Returns the prediction and label
5. Logs the input features, prediction, and timestamp

### `requirements.txt`

Contains the Python dependencies required to run the API and model.

Main dependencies include:

* Flask
* pandas
* scikit-learn
* joblib
* Gunicorn

### `Dockerfile`

Defines the container image for the prediction API.

It:

* Uses Python 3.11
* Installs application dependencies
* Copies the API and trained model
* Exposes port `8081`
* Runs the Flask application through Gunicorn

---

# Kubernetes Deployment

### `k8s/deployment.yaml`

Defines the Kubernetes Deployment for the heart disease API.

It specifies:

* Container image
* CPU and memory requests/limits
* Port configuration
* Readiness probe
* Liveness probe
* Initial replica configuration

### `k8s/service.yaml`

Creates a Kubernetes `LoadBalancer` service.

It exposes the API externally so that prediction requests can be sent to the deployed GKE application.

### `k8s/hpa.yaml`

Defines the Horizontal Pod Autoscaler.

Configuration:

* Minimum replicas: `1`
* Maximum replicas: `3`
* CPU target: `50%`

This allows the application to scale horizontally under increased load.

---

# CI/CD

### `.github/workflows/deploy.yml`

GitHub Actions workflow for continuous deployment.

When code is pushed to the `main` branch, the workflow:

1. Checks out the repository
2. Authenticates to GCP using Workload Identity Federation
3. Configures Docker authentication
4. Builds the Docker image
5. Pushes the image to Google Artifact Registry
6. Obtains GKE credentials
7. Applies Kubernetes manifests
8. Updates the deployment image
9. Waits for successful rollout
10. Verifies pods, service, and HPA

This provides automated build and deployment from GitHub to GKE.

---

# Per-Sample Prediction and Logging

### `generate_100_predictions.py`

Generates a random 100-row prediction dataset from the original heart disease data.

The generated dataset contains the 13 model input features and is saved as:

```text
data/prediction_data_100.csv
```

### Cloud Logging

Each prediction request is sent individually to the deployed API.

The API logs:

* Event name
* Timestamp
* All input features
* Predicted class
* Prediction label

These entries can be inspected using Google Cloud Logging.

---

# Explainability

### `shap_analysis.py`

Performs model explainability using SHAP.

The script:

* Loads the trained Random Forest pipeline
* Applies the same preprocessing used during training
* Uses SHAP TreeExplainer
* Calculates mean absolute SHAP values
* Aggregates one-hot encoded features
* Ranks features according to their contribution to model predictions
* Identifies the most and least influential features

### `shap_feature_importance.csv`

Contains the calculated SHAP importance for each original input feature.

The resulting ranking showed that:

* `cp`
* `thal`
* `ca`
* `oldpeak`
* `thalach`

were the most influential features.

### `shap_feature_importance.png`

Visualization of the SHAP feature-importance ranking.

It provides a visual explanation of which features have the greatest influence on the model.

---

# Fairness

### `fairness_analysis.py`

Performs fairness analysis using the Fairlearn library.

The required sensitive attribute is **age**.

Age is divided into meaningful groups:

* `<40`
* `40-49`
* `50-59`
* `60-69`
* `70+`

The script evaluates:

* Selection rate
* True positive rate
* False positive rate
* Demographic parity difference
* Equalized odds difference

### `fairness_report.csv`

Contains fairness metrics calculated separately for each age group.

### `fairness_summary.csv`

Contains the overall fairness-difference metrics.

The analysis showed measurable differences between age groups, providing a baseline for future fairness mitigation.

---

# Input Drift

### `drift_analysis.py`

Compares the training dataset with the generated 100-row prediction dataset.

For numerical features, the script uses the **Kolmogorov–Smirnov (KS) test**.

For the categorical `gender` feature, it compares the maximum difference in category proportions.

A significance threshold of `p < 0.05` is used for numerical drift detection.

### `drift_report.csv`

Contains the drift statistic, p-value, and drift-detection result for each of the 13 model input features.

The current analysis detected **no statistically significant input drift** across the 13 features.

---

# Performance Testing

### `stress/post.lua`

Lua request script used with `wrk` for load testing the `/predict` endpoint.

It sends POST requests containing a representative patient record.

### Stress Test

The deployed API was tested with:

```text
4 threads
2500 concurrent connections
30 seconds
```

The test exceeded the required 2000 concurrent connections and recorded throughput, latency, and socket/timeout behavior.

The Kubernetes HPA also scaled the deployment up to 3 pods during the stress test.

---

# Key Deployment Components

| Component                    | Purpose                              |
| ---------------------------- | ------------------------------------ |
| Flask                        | REST API for model inference         |
| Random Forest                | Heart disease classification         |
| SHAP                         | Model explainability                 |
| Fairlearn                    | Age-based fairness analysis          |
| Docker                       | Application containerization         |
| Artifact Registry            | Docker image storage                 |
| GKE                          | Kubernetes deployment                |
| HPA                          | Automatic scaling from 1–3 pods      |
| GitHub Actions               | CI/CD automation                     |
| Workload Identity Federation | Keyless GitHub-to-GCP authentication |
| Cloud Logging                | Per-request prediction logging       |
| wrk                          | Concurrent performance testing       |
| KS Test                      | Numerical input-drift detection      |

---

# Validation Summary

The following OPPE requirements were implemented:

* Dockerized heart disease prediction API
* GKE deployment
* Kubernetes LoadBalancer
* Horizontal autoscaling with maximum 3 pods
* GitHub Actions CI/CD
* Per-sample prediction logging
* Cloud Logging verification
* Stress testing above 2000 concurrent connections
* SHAP explainability
* Fairlearn fairness analysis using age
* Input drift analysis using the 100-row prediction dataset

The system therefore provides an end-to-end production-oriented MLOps workflow from model training through deployment, monitoring, explainability, fairness evaluation, performance testing, and drift detection.
