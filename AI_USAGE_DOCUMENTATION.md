# OPPE AI Usage Documentation

## AI Tools Utilized and Conversation History

### Tool Name #1: ChatGPT

* **Purpose:** Used for technical guidance, debugging, implementation assistance, explanation of MLOps concepts, Kubernetes/GKE deployment, GitHub Actions CI/CD, SHAP explainability, Fairlearn fairness analysis, Cloud Logging, stress testing, input drift analysis, and documentation.
* **Shared Chat Link:** https://chatgpt.com/share/6a9d36ae-5c08-83e8-995a-64ce3ce930ca
* **Notes:** ChatGPT was used as an AI assistance tool throughout the implementation and debugging process. The final implementation was tested and executed in the project environment.

---

# Prompts and Responses Used

## Tool Name #1: ChatGPT

### Prompt 1: Project and Problem Understanding

* **Prompt:** Asked ChatGPT to explain the OPPE-2 problem statement, required deliverables, architecture, and implementation approach.
* **Response Log:** ChatGPT explained the required MLOps pipeline, including model training, API development, Dockerization, GKE deployment, CI/CD, explainability, fairness, logging, stress testing, and drift detection.

### Prompt 2: Model Training

* **Prompt:** Asked for guidance on implementing the heart disease prediction model using the provided dataset and preprocessing pipeline.
* **Response Log:** ChatGPT helped structure the training pipeline using preprocessing, missing-value imputation, categorical encoding, and Random Forest classification. The resulting model was trained and saved as `model.joblib`.

### Prompt 3: Flask Prediction API

* **Prompt:** Asked how to convert the trained heart disease model into a Flask prediction API.
* **Response Log:** ChatGPT helped design the `/predict` endpoint, input validation, prediction response, health endpoint, and per-sample logging.

### Prompt 4: Dockerization

* **Prompt:** Asked how to containerize the Flask API and deploy it using Docker.
* **Response Log:** ChatGPT provided guidance for creating `requirements.txt` and a Dockerfile using Gunicorn and port 8081. The Docker image was built and tested successfully.

### Prompt 5: GKE Deployment

* **Prompt:** Asked for help deploying the Dockerized API to Google Kubernetes Engine.
* **Response Log:** ChatGPT helped create Kubernetes Deployment, Service, and Horizontal Pod Autoscaler configurations. The API was successfully deployed to GKE with a LoadBalancer and autoscaling from 1 to 3 replicas.

### Prompt 6: GitHub Actions CI/CD

* **Prompt:** Asked for help creating a GitHub Actions workflow for building, pushing, and deploying the Docker image to GKE.
* **Response Log:** ChatGPT helped configure GitHub Actions with Google Cloud Workload Identity Federation, Artifact Registry authentication, Docker image build/push, GKE credentials, Kubernetes deployment, and rollout verification.

### Prompt 7: SHAP Explainability

* **Prompt:** Asked how to implement SHAP-based explainability for the Random Forest model and identify the most and least important features.
* **Response Log:** ChatGPT helped implement SHAP analysis, handle the SHAP output format, aggregate encoded categorical features, calculate mean absolute SHAP values, and generate a feature-importance report and visualization.

### Prompt 8: Fairlearn Fairness Analysis

* **Prompt:** Asked how to perform fairness analysis using Fairlearn with `age` as the sensitive attribute.
* **Response Log:** ChatGPT helped implement Fairlearn `MetricFrame`, age-group analysis, selection rate, true positive rate, false positive rate, demographic parity difference, and equalized odds difference.

### Prompt 9: Per-Sample Prediction Logging

* **Prompt:** Asked how to generate a 100-row prediction dataset and send each sample individually to the deployed API while recording the inputs, prediction, and timestamp.
* **Response Log:** ChatGPT helped create the 100-row dataset generation script and the procedure for sending individual requests to the deployed API. It also helped diagnose JSON serialization issues caused by missing values (`NaN`) and convert them appropriately before sending requests.

### Prompt 10: Google Cloud Logging

* **Prompt:** Asked how to demonstrate that individual prediction requests were being logged in Google Cloud Logging.
* **Response Log:** ChatGPT explained how to verify the individual structured log entries containing prediction inputs, outputs, and timestamps in Cloud Logging.

### Prompt 11: Stress Testing

* **Prompt:** Asked how to perform the required `wrk` stress test with more than 2000 concurrent connections and interpret throughput, latency, and timeout behavior.
* **Response Log:** ChatGPT helped create the `wrk` Lua POST script and interpret the stress-test results. A test using 2500 concurrent connections was successfully performed.

### Prompt 12: Input Drift

* **Prompt:** Asked how to compare the training dataset with the 100-row prediction dataset to detect input drift.
* **Response Log:** ChatGPT helped implement a drift analysis using the Kolmogorov-Smirnov test for numeric features and proportion differences for categorical features. The generated report showed no detected drift across the analysed features.

### Prompt 13: README and Project Documentation

* **Prompt:** Asked for help documenting the purpose and utility of each project file and the overall architecture.
* **Response Log:** ChatGPT helped structure the project README covering model training, API, Docker, Kubernetes, CI/CD, explainability, fairness, logging, stress testing, and drift detection.

### Prompt 14: Debugging and Verification

* **Prompt:** Asked ChatGPT to diagnose errors encountered during implementation and verify whether individual deliverables were completed.
* **Response Log:** ChatGPT assisted with debugging deployment, Docker, Kubernetes, API, SHAP, Fairlearn, logging, and drift-analysis issues and helped verify the completion status of the deliverables.
