Here is a **clean, minimal full report** for Lab 6 that you can submit directly.

---

# Lab 6: Jenkins Pipeline Equivalent to GitHub Actions

## Objective

To implement a CI/CD pipeline using Jenkins that automates model training, evaluation, and conditional Docker image deployment, replicating the functionality of GitHub Actions.

---

## Prerequisites

* Jenkins running locally (inside Docker)
* Required plugins:

  * Pipeline
  * Git
  * Docker Pipeline
  * Pipeline Utility Steps
* GitHub repository containing:

  * `train.py`
  * `requirements.txt`
  * `Dockerfile`

---

## Task 1: Configure Credentials

In Jenkins: **Manage Jenkins → Credentials → Global**

Add:

* **git-creds** → GitHub username & password
* **dockerhub-creds** → Docker Hub username & password
* **best-accuracy** → Secret text (initial value: `0.0`)

---

## Task 2: Create Pipeline Job

* Go to Dashboard → New Item
* Enter job name `<roll_no>`
* Select **Pipeline**
* Click OK

---

## Task 3: Configure Pipeline Source

* Select **Pipeline script from SCM**
* SCM: Git
* Repository URL: your GitHub repo
* Credentials: `git-creds`
* Script Path: `Jenkinsfile`

---

## Task 4: Jenkins Pipeline Implementation

### Jenkinsfile

```groovy
pipeline {
    agent any

    environment {
        METRICS = "app/artifacts/metrics.json"
        IMAGE = "yourdockerhubusername/wine_predict_<roll_no>:latest"
    }

    stages {

        stage('Checkout') {
            steps {
                git credentialsId: 'git-creds', url: 'YOUR_REPO_URL'
            }
        }

        stage('Setup & Train') {
            steps {
                sh '''
                python3 -m venv venv
                . venv/bin/activate
                pip install -r requirements.txt
                python app/train.py
                '''
            }
        }

        stage('Read Accuracy') {
            steps {
                script {
                    def m = readJSON file: METRICS
                    env.CURR = m.r2_score.toString()
                }
            }
        }

        stage('Compare Accuracy') {
            steps {
                script {
                    withCredentials([string(credentialsId: 'best-accuracy', variable: 'BEST')]) {
                        env.BUILD = (env.CURR.toFloat() > BEST.toFloat()) ? "true" : "false"
                    }
                }
            }
        }

        stage('Build & Push Docker Image') {
            when {
                expression { env.BUILD == "true" }
            }
            steps {
                script {
                    docker.build(IMAGE)
                    docker.withRegistry('', 'dockerhub-creds') {
                        docker.image(IMAGE).push()
                    }
                }
            }
        }
    }
}
```

---

## Pipeline Workflow

1. **Checkout**: Clone repository from GitHub
2. **Setup & Train**: Create virtual environment, install dependencies, run training script
3. **Read Accuracy**: Extract R² score from `metrics.json`
4. **Compare Accuracy**: Compare with stored baseline (`best-accuracy`)
5. **Build & Push**: If improved, build and push Docker image

---

## Key Points

* Accuracy metric used: **R² Score**
* Conditional execution prevents unnecessary builds
* Credentials securely managed in Jenkins
* Pipeline runs in Linux (since Jenkins runs in Docker), so `sh` works correctly

---

## Common Issues

* `readJSON` error → install *Pipeline Utility Steps* plugin
* Docker build fails → ensure Docker is running
* Credential errors → verify correct IDs
* Python issues → ensure `python3` is available in container

---

## Conclusion

The pipeline implemented in Jenkins successfully replicates GitHub Actions by automating training, evaluation, and conditional deployment of models using Docker.
