Below is a complete, implementation-oriented report for Lab 3. It is structured so you can both **understand the workflow** and **directly use the code**.

---

# Lab 3 Report: Model Deployment for Inference Using FastAPI, Docker, and Docker Hub

## 1. Overview

This lab extends the ML workflow from training (Lab 2) to deployment. The best-performing model is exposed as a REST API using FastAPI, containerized using Docker, and published to Docker Hub for reuse.

---

## 2. Task 1: Model Selection and Retrieval

From Lab 2:

1. Go to GitHub → **Actions tab**

2. Review workflow runs

3. Identify best model:

   * Lowest MSE
   * Highest R²

4. Download artifacts:

   * `model.pkl`
   * `metrics.json`

5. Record:

   * Commit hash
   * Workflow run ID
   * Metrics

Example (fill your own values):

* Commit: `abc1234`
* Run ID: `78562391`
* MSE: `0.52`
* R²: `0.61`

Place the model file inside your project:

```
app/model/model.pkl
```

---

## 3. Project Structure

```id="f7k1qp"
lab3/
│
├── app/
│   ├── main.py
│   ├── model/
│   │   └── model.pkl
│   └── schema.py
│
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## 4. Task 2: FastAPI Inference API

### 4.1 Request Schema

#### `app/schema.py`

```python id="u9g3lz"
from pydantic import BaseModel

class WineInput(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar: float
    chlorides: float
    free_sulfur_dioxide: float
    total_sulfur_dioxide: float
    density: float
    pH: float
    sulphates: float
    alcohol: float
```

---

### 4.2 API Implementation

#### `app/main.py`

```python id="x4mb8h"
import joblib
import numpy as np
from fastapi import FastAPI, Request

app = FastAPI()

MODEL_PATH = "app/model/model.pkl"
model = joblib.load(MODEL_PATH)

@app.get("/")
def home():
    return {"message": "Wine Quality Prediction API"}

@app.post("/predict")
async def predict(request: Request):
    data = await request.json()

    try:
        features = np.array([[
            data["fixed_acidity"],
            data["volatile_acidity"],
            data["citric_acid"],
            data["residual_sugar"],
            data["chlorides"],
            data["free_sulfur_dioxide"],
            data["total_sulfur_dioxide"],
            data["density"],
            data["pH"],
            data["sulphates"],
            data["alcohol"]
        ]])

        prediction = model.predict(features)[0]

        return {
            "name": "YOUR_NAME",
            "roll_no": "YOUR_ROLL_NO",
            "wine_quality": int(round(prediction))
        }

    except KeyError as e:
        return {"error": f"Missing field: {str(e)}"}

    except Exception as e:
        return {"error": str(e)}
```

---

## 5. Task 3: Local Testing

Run locally:

```bash id="7d5c2m"
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open browser:

```
http://127.0.0.1:8000/docs
```

Test `/predict` endpoint.

---

## 6. Requirements File

```id="v2q9jx"
fastapi
uvicorn
scikit-learn
joblib
numpy
```

---

## 7. Task 4: Dockerization

### 7.1 Dockerfile

```dockerfile id="k3pz8s"
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ app/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

### 7.2 Build Docker Image

```bash id="z1n8ft"
docker build -t wine_predict .
```

---

### 7.3 Run Container

```bash id="l6e3qp"
docker run -p 8000:8000 wine_predict
```

Test again using:

```
http://localhost:8000/docs
```

---

## 8. Task 5: Push to Docker Hub

### 8.1 Login

```bash id="r8k2dn"
docker login
```

---

### 8.2 Tag Image

Format:

```
<username>/wine_predict_<roll_no>:v1
```

Example:

```bash id="y4t8mw"
docker tag wine_predict yourusername/wine_predict_2022bcs0012:v1
```

---

### 8.3 Push Image

```bash id="h3p7vk"
docker push yourusername/wine_predict_2022bcs0012:v1
```

Verify on Docker Hub.

---

## 9. Task 6: Pull and Validate Portability

### 9.1 Clean Environment

```bash id="c6x9sh"
docker system prune -a
```

---

### 9.2 Pull Image

```bash id="n2b7fq"
docker pull yourusername/wine_predict_2022bcs0012:v1
```

---

### 9.3 Run Container

```bash id="p9d4lu"
docker run -p 8000:8000 yourusername/wine_predict_2022bcs0012:v1
```

---

### 9.4 Test Inference

Example request:

```json id="q8j1zs"
{
  "fixed_acidity": 7.4,
  "volatile_acidity": 0.7,
  "citric_acid": 0.0,
  "residual_sugar": 1.9,
  "chlorides": 0.076,
  "free_sulfur_dioxide": 11,
  "total_sulfur_dioxide": 34,
  "density": 0.9978,
  "pH": 3.51,
  "sulphates": 0.56,
  "alcohol": 9.4
}
```

Expected response:

```json id="4k2vbc"
{
  "name": "YOUR_NAME",
  "roll_no": "YOUR_ROLL_NO",
  "wine_quality": 5
}
```

---

## 10. Verification Checklist

* API runs locally
* `/predict` works correctly
* Docker container runs successfully
* Image pushed to Docker Hub
* Image pulled and works in clean environment
* Predictions consistent

---

## 11. Key Learnings

* Model deployment is a separate phase from training
* REST APIs enable model accessibility
* Containers ensure portability
* Docker Hub enables sharing and reuse

---

## 12. Common Issues

**1. Model not loading**

* Check path: `app/model/model.pkl`

**2. Module import errors**

* Ensure correct folder structure (`app/` as module)

**3. Docker build fails**

* Check dependency versions

**4. Wrong predictions**

* Ensure preprocessing matches training

---

If needed, I can extend this with:

* Logging + monitoring
* CI/CD deployment pipeline (Lab 4 level)
* GPU-enabled container setup
