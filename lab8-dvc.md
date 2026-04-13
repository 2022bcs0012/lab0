## Lab 8 Report: Data Versioning with DVC + S3 using California Housing Dataset

### Objective

This lab shows how dataset versioning changes model performance in an automated ML pipeline. You will create two versions of the California Housing dataset, track them with DVC, store them in S3, run GitHub Actions for both versions, compare metrics, and reproduce the old result by checking out the earlier commit and pulling the earlier dataset version. DVC supports tracking data via `.dvc` metadata and storing file contents in remote storage such as S3, while GitHub Actions can install dependencies, write job summaries through `GITHUB_STEP_SUMMARY`, and upload artifacts from workflow runs. ([Data Version Control · DVC][1])

---

## 1. Repository structure

Use this layout:

```text
lab8/
├── app/
│   └── app.py
├── data/
│   └── housing.csv
├── src/
│   └── train.py
├── outputs/
│   ├── metrics.json
│   └── model.joblib
├── .github/
│   └── workflows/
│       └── ci.yml
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## 2. Create Dataset Version 1

Download the California Housing dataset from the given Kaggle source and keep only the first 5,000 rows.

Example script:

```python
import pandas as pd

df = pd.read_csv("housing_full.csv")
df_v1 = df.iloc[:5000]
df_v1.to_csv("data/housing.csv", index=False)
print(df_v1.shape)
```

This becomes **Dataset Version 1**.

---

## 3. Initialize DVC

Run these commands inside the repository:

```bash
git init
dvc init
git add .dvc .dvcignore
git commit -m "Initialize DVC"

dvc add data/housing.csv
git add data/.gitignore data/housing.csv.dvc
git commit -m "Track dataset version 1 with DVC"
```

`dvc add` creates a `.dvc` file that stores metadata while Git ignores the real dataset file, so Git tracks the pointer and not the raw data. DVC remotes are the storage backends used by `dvc push` and `dvc pull`. ([Data Version Control · DVC][1])

To verify Git is not tracking the dataset directly:

```bash
git status
git ls-files
```

You should see `data/housing.csv.dvc`, not `data/housing.csv`.

---

## 4. Configure S3 remote

Create an S3 bucket named with your roll number, then add it as a DVC remote:

```bash
dvc remote add -d s3remote_<roll_no> s3://<roll_no>
```

Example:

```bash
dvc remote add -d s3remote_2022bcs0012 s3://2022bcs0012
```

DVC’s S3 remote works with AWS credentials from the AWS CLI config or environment variables, and the AWS identity needs permissions such as `s3:ListBucket`, `s3:GetObject`, `s3:PutObject`, and `s3:DeleteObject`. ([Data Version Control · DVC][2])

Configure AWS locally:

```bash
aws configure
```

Then push Version 1 to S3:

```bash
dvc push
```

This stores the dataset contents in S3 while Git keeps only the DVC pointer file. ([Data Version Control · DVC][2])

---

## 5. Training script

Create `src/train.py`:

```python
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/housing.csv")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

MODEL_PATH = OUTPUT_DIR / "model.joblib"
METRICS_PATH = OUTPUT_DIR / "metrics.json"


def main():
    df = pd.read_csv(DATA_PATH)

    # Target column in common California housing CSVs
    target_col = "median_house_value"

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Simple preprocessing
    X = pd.get_dummies(X, drop_first=True)
    X = X.fillna(X.median(numeric_only=True))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    rmse = mean_squared_error(y_test, preds) ** 0.5
    r2 = r2_score(y_test, preds)

    joblib.dump(model, MODEL_PATH)

    metrics = {
        "dataset_size": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "rmse": float(rmse),
        "r2": float(r2),
    }

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Dataset size: {metrics['dataset_size']}")
    print(f"Train samples: {metrics['train_samples']}")
    print(f"Test samples: {metrics['test_samples']}")
    print(f"RMSE: {metrics['rmse']:.4f}")
    print(f"R2: {metrics['r2']:.4f}")


if __name__ == "__main__":
    main()
```

---

## 6. GitHub Actions workflow

Create `.github/workflows/ci.yml`:

```yaml
name: DVC + S3 ML Pipeline

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  train:
    runs-on: ubuntu-latest

    env:
      ROLL_NO: YOUR_ROLL_NO
      NAME: YOUR_NAME

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt
          pip install dvc dvc-s3

      - name: Configure AWS credentials
        env:
          AWS_ACCESS_KEY_ID: ${{ secrets.AWS_ACCESS_KEY_ID }}
          AWS_SECRET_ACCESS_KEY: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
          AWS_DEFAULT_REGION: ${{ secrets.AWS_DEFAULT_REGION }}
        run: |
          echo "AWS credentials configured"

      - name: Pull dataset using DVC
        env:
          AWS_ACCESS_KEY_ID: ${{ secrets.AWS_ACCESS_KEY_ID }}
          AWS_SECRET_ACCESS_KEY: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
          AWS_DEFAULT_REGION: ${{ secrets.AWS_DEFAULT_REGION }}
        run: |
          dvc pull

      - name: Train model
        run: |
          python src/train.py

      - name: Write GitHub Summary
        run: |
          python - <<'PY'
          import json
          import os

          with open("outputs/metrics.json") as f:
              m = json.load(f)

          roll = os.environ["ROLL_NO"]
          name = os.environ["NAME"]

          with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as s:
              s.write(f"# Lab 8 Results\n\n")
              s.write(f"**Name:** {name}\n\n")
              s.write(f"**Roll No:** {roll}\n\n")
              s.write(f"## Current Run\n\n")
              s.write(f"- Dataset size: {m['dataset_size']}\n")
              s.write(f"- Train samples: {m['train_samples']}\n")
              s.write(f"- Test samples: {m['test_samples']}\n")
              s.write(f"- RMSE: {m['rmse']:.4f}\n")
              s.write(f"- R²: {m['r2']:.4f}\n")
          PY

      - name: Upload metrics artifact
        uses: actions/upload-artifact@v4
        with:
          name: metrics
          path: outputs/metrics.json

      - name: Upload model artifact
        uses: actions/upload-artifact@v4
        with:
          name: model
          path: outputs/model.joblib

      - name: Compare metric threshold
        id: compare
        run: |
          python - <<'PY'
          import json
          with open("outputs/metrics.json") as f:
              m = json.load(f)

          # Example policy: push Docker image only if R² > 0.60
          passed = m["r2"] > 0.60
          with open("compare.txt", "w") as f:
              f.write("true" if passed else "false")
          print(f"passed={str(passed).lower()}")
          PY
          echo "passed=$(cat compare.txt)" >> $GITHUB_OUTPUT

      - name: Log in to Docker Hub
        if: steps.compare.outputs.passed == 'true'
        uses: docker/login-action@v3
        with:
          username: ${{ secrets.DOCKERHUB_USERNAME }}
          password: ${{ secrets.DOCKERHUB_TOKEN }}

      - name: Build Docker image
        if: steps.compare.outputs.passed == 'true'
        run: |
          docker build -t ${{ secrets.DOCKERHUB_USERNAME }}/lab8-housing:latest .

      - name: Push Docker image
        if: steps.compare.outputs.passed == 'true'
        run: |
          docker push ${{ secrets.DOCKERHUB_USERNAME }}/lab8-housing:latest
```

GitHub Actions supports writing markdown to the job summary through `GITHUB_STEP_SUMMARY`, supports artifact uploads through `actions/upload-artifact`, and Docker’s recommended login action for GitHub Actions supports Docker Hub authentication using a personal access token rather than an account password. ([GitHub Docs][3])

---

## 7. Requirements file

Create `requirements.txt`:

```text
pandas
scikit-learn
joblib
flask
```

If you want DVC only in CI and local setup, you can keep `dvc` and `dvc-s3` out of this file and install them separately, as shown in the workflow.

---

## 8. Dockerfile

Create `Dockerfile`:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ app/
COPY outputs/ outputs/

CMD ["python", "app/app.py"]
```

Example `app/app.py`:

```python
from flask import Flask, jsonify
import json

app = Flask(__name__)

@app.route("/")
def home():
    with open("outputs/metrics.json") as f:
        metrics = json.load(f)
    return jsonify({
        "message": "California Housing model",
        "metrics": metrics
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
```

---

## 9. Run pipeline with Version 1

After committing and pushing Version 1, the workflow should:

* run `dvc pull`
* restore Version 1 dataset from S3
* train the model
* save `outputs/metrics.json`
* upload artifacts
* show summary with your roll number and Version 1 metrics

Record:

* dataset size
* RMSE
* R²

This is **Result Version 1**.

---

## 10. Create Dataset Version 2

Now replace `data/housing.csv` with the full dataset:

```python
import pandas as pd

df = pd.read_csv("housing_full.csv")
df.to_csv("data/housing.csv", index=False)
print(df.shape)
```

Track the updated data:

```bash
dvc add data/housing.csv
git add data/housing.csv.dvc
git commit -m "Update to dataset version 2"
dvc push
git push
```

This creates **Dataset Version 2** in DVC and pushes the new content to S3 while updating the `.dvc` metadata in Git. ([Data Version Control · DVC][1])

---

## 11. Trigger CI again

Push the Version 2 commit. The workflow now pulls Version 2, retrains, and produces new metrics.

Compare both versions like this:

| Metric       | Version 1 |    Version 2 |
| ------------ | --------: | -----------: |
| Dataset size |      5000 | Full dataset |
| RMSE         |     value |        value |
| R²           |     value |        value |

Expected observation: with more training data, performance often improves, but the exact RMSE and R² depend on preprocessing, split, and model choice.

---

## 12. Reproducibility check

To reproduce Version 1 locally:

```bash
git checkout <commit_hash_of_version_1>
dvc pull
python src/train.py
```

Because Git restores the old `.dvc` metadata and `dvc pull` restores the matching dataset version from remote storage, rerunning training should reproduce the earlier Version 1 result, assuming the code and environment are unchanged. This is the core value of DVC-based data versioning. ([Data Version Control · DVC][1])

---

## 13. GitHub secrets needed

Add these repository secrets in GitHub:

* `AWS_ACCESS_KEY_ID`
* `AWS_SECRET_ACCESS_KEY`
* `AWS_DEFAULT_REGION`
* `DOCKERHUB_USERNAME`
* `DOCKERHUB_TOKEN`

