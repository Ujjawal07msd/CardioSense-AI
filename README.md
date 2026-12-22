# CardioSense AI — Heart Disease Prediction System

[![Live Demo](https://img.shields.io/badge/Live_Demo-CardioSense_AI-brightgreen?style=for-the-badge&logo=render)](https://cardiosense-ai-gpw4.onrender.com/)
[![Interactive Docs](https://img.shields.io/badge/Swagger_UI-/docs-teal?style=for-the-badge&logo=swagger)](https://cardiosense-ai-gpw4.onrender.com/docs)
[![FastAPI](https://img.shields.io/badge/Framework-FastAPI-009688?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![Pydantic](https://img.shields.io/badge/Validation-Pydantic_v2-e92063?style=for-the-badge&logo=pydantic)](https://docs.pydantic.dev/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-orange?style=for-the-badge&logo=scikit-learn)](https://scikit-learn.org/)

> 🌐 **Live Web Application:** [https://cardiosense-ai-gpw4.onrender.com/](https://cardiosense-ai-gpw4.onrender.com/)  
> 📖 **Interactive Swagger API Documentation:** [https://cardiosense-ai-gpw4.onrender.com/docs](https://cardiosense-ai-gpw4.onrender.com/docs)

A complete, end-to-end Machine Learning web application and diagnostic support tool to predict the presence or risk of heart disease in patients using clinical biomarkers.

Based on the UCI Heart Disease Dataset, evaluating multiple classification models (Random Forest, Gradient Boosting, Logistic Regression, etc.).

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Offline["1. Offline Training Pipeline"]
        D["heart.csv (UCI Dataset: 13 features + target)"]
        T["train_model.py (80/20 Stratified Split)"]
        M1["Random Forest"]
        M2["Gradient Boosting"]
        M3["Logistic Regression"]
        SEL["Select Best Model by Test Accuracy"]
        PKL["heart_model.pkl (Model + Metadata)"]

        D --> T
        T --> M1 & M2 & M3
        M1 & M2 & M3 --> SEL
        SEL --> PKL
    end

    subgraph Clients["2. User / Client Layer"]
        WEB["Web Dashboard (Browser / templates/index.html)"]
        API["REST API Clients / Swagger UI (/docs, /redoc)"]
        CSV["CSV File Upload (Batch Records)"]
    end

    subgraph Backend["3. FastAPI Server (app.py on Uvicorn / Render)"]
        LOAD["load_or_train_model()"]
        GET_HOME["GET / (Jinja2 Render)"]
        POST_PRED["POST /predict (Pydantic v2 Validation)"]
        POST_BATCH["POST /predict_batch (CSV Validation)"]
        INF["ML Inference (predict & predict_proba)"]
        RULES["Risk Factor Flags & Recommendations"]
    end

    subgraph Output["4. Responses"]
        UI["Interactive Dashboard + Risk Score Bar"]
        JSON["JSON Response (PredictionResponse)"]
        DL["Download: heart_disease_predictions.csv"]
    end

    PKL --> LOAD
    LOAD -. "auto-trains if missing" .-> T
    LOAD --> INF

    WEB --> GET_HOME --> UI
    WEB -- "fetch /predict" --> POST_PRED
    API --> POST_PRED
    CSV --> POST_BATCH

    POST_PRED --> INF --> RULES --> JSON
    JSON --> UI
    POST_BATCH --> INF --> DL
```

### How It Works (Step-by-Step)
1. **Model Training (`train_model.py`)**: Reads `heart.csv`, splits data into 80% train / 20% test (stratified), trains Random Forest, Gradient Boosting, and Logistic Regression, and saves the highest-accuracy model along with feature names and accuracy into `heart_model.pkl`.
2. **Server Startup (`app.py`)**: Loads `heart_model.pkl` via `joblib` (automatically runs `train_model.py` if the file is missing). Deployed on Render using the `Procfile` (`uvicorn app:app`).
3. **Single Prediction (`POST /predict`)**: Accepts 13 clinical biomarkers, validates ranges with Pydantic v2 (`PatientInput`), runs `predict()` and `predict_proba()`, appends rule-based risk flags and lifestyle recommendations, and returns a structured JSON response.
4. **Batch Prediction (`POST /predict_batch`)**: Accepts an uploaded `.csv` containing the 13 required columns, predicts risk for every row, and streams back `heart_disease_predictions.csv`.

---

## 📁 Project Structure

```text
CardioSense_AI/
├── app.py                  # FastAPI server, Pydantic schemas, and inference routes
├── train_model.py          # Model training, evaluation, and pickle export script
├── heart.csv               # UCI Heart Disease dataset (13 features + target)
├── heart_model.pkl         # Serialized best ML model and metadata
├── templates/
│   └── index.html          # Interactive web dashboard (calls /predict & /predict_batch)
├── test_app.py             # Unit tests using FastAPI TestClient
├── requirements.txt        # Python dependencies
├── Procfile                # Render deployment start command
└── run.bat                 # One-click Windows launcher
```

---

## 🌟 Key Features

1. **Machine Learning Model Engine (`train_model.py`)**:
   - Automated model evaluation across algorithms.
   - Evaluates Random Forest, Gradient Boosting, and Logistic Regression with Stratified Cross-Validation.
   - Saves model and metadata (`heart_model.pkl`) with high accuracy and probability confidence.

2. **Modern Interactive Web Application (`app.py` & `templates/index.html`)**:
   - Clean, responsive clinical dashboard with real-time risk assessment.
   - Dynamic Risk Score progress bar and risk severity flags (Hypertension, High Cholesterol, ST depression, Angina).
   - Instant 1-click patient preset autofill buttons (**Sample: Normal** and **Sample: High Risk**) for instant testing.
   - Clinical lifestyle and medical recommendations tailored to the prediction outcome.

3. **Batch Prediction via CSV (`/predict_batch`)**:
   - Upload any CSV with patient records matching the 13 feature columns.
   - Automatically computes risk predictions and exports a downloadable CSV with predicted classifications and probabilities.

4. **REST API Endpoint (`/predict`)**:
   - Standard JSON API endpoint for integration into external apps, hospital systems, or mobile clients.

---

## 📋 Clinical Features Used

| Feature | Name | Description | Values / Range |
|---|---|---|---|
| `age` | Age | Patient age in years | 29 – 77 |
| `sex` | Sex | Biological sex | `1` = Male, `0` = Female |
| `cp` | Chest Pain Type | Constriction/pain experience | `0`: Typical Angina, `1`: Atypical Angina, `2`: Non-anginal, `3`: Asymptomatic |
| `trestbps` | Resting BP | Resting blood pressure | mm Hg (e.g., 94 – 200) |
| `chol` | Cholesterol | Serum cholesterol | mg/dl (e.g., 126 – 564) |
| `fbs` | Fasting Blood Sugar | Sugar level > 120 mg/dl | `1` = True, `0` = False |
| `restecg` | Resting ECG | Resting electrocardiogram | `0`: Normal, `1`: ST-T wave abnormality, `2`: Left ventricular hypertrophy |
| `thalach` | Max Heart Rate | Maximum heart rate achieved | bpm (e.g., 71 – 202) |
| `exang` | Exercise Angina | Exercise-induced angina | `1` = Yes, `0` = No |
| `oldpeak` | ST Depression | ST depression induced by exercise | Numeric (e.g., 0.0 – 6.2) |
| `slope` | ST Slope | Slope of peak exercise ST segment | `0`: Upsloping, `1`: Flat, `2`: Downsloping |
| `ca` | Major Vessels | Number of major vessels (0–3) | 0, 1, 2, 3 |
| `thal` | Thalassemia | Blood disorder test | `1` = Normal, `2` = Fixed defect, `3` = Reversible defect |

---

## 🚀 Quickstart Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Machine Learning Model
```bash
python train_model.py
```
This evaluates the models and outputs `heart_model.pkl`.

### 3. Run the FastAPI Application
```bash
python app.py
```
*(Or `uvicorn app:app --reload --port 5000`)*

Open your browser and navigate to:
- **Web Dashboard:** `http://127.0.0.1:5000`
- **Interactive Swagger Docs:** `http://127.0.0.1:5000/docs`

Or simply double-click **`run.bat`** on Windows!

---

## 📡 REST API Usage

### Single Patient Prediction:
**`POST /predict`**
```json
{
  "age": 60,
  "sex": 1,
  "cp": 0,
  "trestbps": 145,
  "chol": 282,
  "fbs": 0,
  "restecg": 0,
  "thalach": 142,
  "exang": 1,
  "oldpeak": 2.8,
  "slope": 1,
  "ca": 2,
  "thal": 3
}
```

**Response:**
```json
{
  "status": "success",
  "prediction": 1,
  "label": "Heart Disease Detected",
  "confidence": 92.0,
  "risk_score": 92.0,
  "risk_factors": [
    "High resting blood pressure (Hypertension Stage 2)",
    "High serum cholesterol (Hypercholesterolemia)",
    "Significant ST segment depression on exercise",
    "Presence of exercise-induced angina",
    "Fluoroscopy detects vessel blockage"
  ],
  "recommendations": [...]
}
```
