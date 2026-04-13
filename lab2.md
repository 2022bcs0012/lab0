Below is a structured, implementation-focused report that you can directly follow to complete the lab. It includes project setup, training script, GitHub Actions workflow, and artifact handling.

---

# Lab 2 Report: Automated Training and Metric Reporting Using GitHub Actions

## 1. Overview

This lab demonstrates how to integrate machine learning workflows with CI/CD using GitHub Actions. The pipeline automatically trains a model, evaluates it, logs metrics, and stores outputs as artifacts on every push or pull request.

---

## 2. Repository Structure

Create a repository named `lab2` with the following structure:

```
lab2/
│
├── data/
│   └── winequality.csv
│
├── app/
│   ├── train.py
│   └── artifacts/
│       ├── model.pkl
│       └── metrics.json
│
├── requirements.txt
│
└── .github/
    └── workflows/
        └── train.yml
```

---

## 3. Dataset

Download the Wine Quality dataset from UCI and place it inside the `data/` folder.

---

## 4. Training Script (train.py)

This script performs:

* Data loading
* Preprocessing
* Model training
* Evaluation (MSE, R²)
* Saving outputs

### Code: `app/train.py`

```python
import pandas as pd
import os
import json
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score

# Paths
DATA_PATH = "data/winequality.csv"
ARTIFACTS_DIR = "app/artifacts"
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "model.pkl")
METRICS_PATH = os.path.join(ARTIFACTS_DIR, "metrics.json")

os.makedirs(ARTIFACTS_DIR, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# Feature-target split
X = df.drop("quality", axis=1)
y = df["quality"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Preprocessing
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model (manually modify for experiments)
model = Ridge(alpha=1.0)

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Metrics
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Print metrics (important for logs)
print(f"MSE: {mse}")
print(f"R2 Score: {r2}")

# Save model
joblib.dump(model, MODEL_PATH)

# Save metrics
metrics = {
    "mse": mse,
    "r2_score": r2
}

with open(METRICS_PATH, "w") as f:
    json.dump(metrics, f, indent=4)

print("Training complete. Artifacts saved.")
```

---

## 5. Requirements File

### `requirements.txt`

```
pandas
scikit-learn
joblib
```

---

## 6. GitHub Actions Workflow

This workflow:

* Runs on push and PR
* Installs dependencies
* Executes training
* Displays metrics
* Uploads artifacts

---

### Code: `.github/workflows/train.yml`

```yaml
name: Train Model CI

on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]

jobs:
  train:
    runs-on: ubuntu-latest

    steps:
    - name: Checkout Repository
      uses: actions/checkout@v3

    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: 3.10

    - name: Install Dependencies
      run: |
        python -m pip install --upgrade pip
        pip install -r requirements.txt

    - name: Run Training Script
      run: |
        python app/train.py

    - name: Display Metrics in Job Summary
      run: |
        echo "## Model Evaluation Results" >> $GITHUB_STEP_SUMMARY
        echo "Name: YOUR_NAME" >> $GITHUB_STEP_SUMMARY
        echo "Roll No: YOUR_ROLL_NUMBER" >> $GITHUB_STEP_SUMMARY

        echo "### Metrics" >> $GITHUB_STEP_SUMMARY
        echo "MSE:" >> $GITHUB_STEP_SUMMARY
        cat app/artifacts/metrics.json | grep mse >> $GITHUB_STEP_SUMMARY

        echo "R2 Score:" >> $GITHUB_STEP_SUMMARY
        cat app/artifacts/metrics.json | grep r2_score >> $GITHUB_STEP_SUMMARY

    - name: Upload Artifacts
      uses: actions/upload-artifact@v4
      with:
        name: model-and-metrics
        path: app/artifacts/
```

---

## 7. Experiment Workflow

For each experiment:

1. Modify training script:

   * Change model (e.g., Ridge → Lasso)
   * Change hyperparameters
   * Change preprocessing

2. Commit changes:

```
git add .
git commit -m "Model: Ridge, alpha=0.5, scaled features"
git push
```

3. GitHub Actions will:

   * Train model automatically
   * Log metrics
   * Save artifacts

---

## 8. Output Verification

After each run:

### Check Job Summary

* Go to **Actions tab**
* Open workflow run
* View **Summary**
* Confirm:

  * Name & Roll Number
  * MSE
  * R² Score

### Check Artifacts

* Download:

  * `model.pkl`
  * `metrics.json`

---

## 9. Key Constraints (Important)

* Do NOT pass hyperparameters via workflow
* All changes must be inside `train.py`
* Each experiment must be a separate commit

---

## 10. Benefits of This Setup

* Reproducibility: Every run is tracked
* Automation: No manual training required
* Traceability: Each commit = experiment
* Versioned artifacts: Models and metrics saved per run

---

## 11. Common Errors and Fixes

**1. Metrics not showing**

* Ensure JSON file is written correctly
* Check path: `app/artifacts/metrics.json`

**2. Artifact upload fails**

* Ensure directory exists before saving

**3. Workflow fails**

* Check Python version compatibility
* Verify dependencies installed

**4. grep not working (Windows issue locally)**

* Only relevant locally; GitHub Actions uses Linux so it works fine

---

If you want, I can also:

* Generate multiple experiment versions (Ridge, Lasso, ElasticNet)
* Add logging + experiment comparison
* Convert this into Lab report PDF format for submission
