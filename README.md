# AQI Predictor

A production-grade Air Quality Index prediction system. Input pollutant readings and get an AQI prediction powered by a tuned ML model, with SHAP-based explanations showing which pollutants drove the result.

---

## Project Structure

```
aq-predictor/
├── data/
│   ├── raw/                        # Source dataset
│   ├── processed/                  # Scaled train/test arrays
│   └── pipeline.py                 # Preprocessing pipeline
├── models/
│   ├── artifacts/                  # Saved model, scaler, SHAP plot
│   ├── train.py                    # Model training & evaluation
│   └── explainability.py           # SHAP explainability
├── backend/
│   ├── main.py                     # FastAPI app
│   ├── schemas.py                  # Pydantic request/response models
│   └── predictor.py                # Prediction service
├── frontend/
│   └── app.py                      # Streamlit dashboard
├── utils/
│   ├── aqi_calculator.py           # CPCB AQI category lookup
│   └── logger.py                   # Centralised logging
├── india_city_aqi_2015_2023.csv    # Raw dataset
└── requirements.txt
```

---

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Running the Pipeline

Run these steps **in order** once before starting the app:

```bash
# Step 1 — Preprocess data
python data/pipeline.py

# Step 2 — Train models (LR, Random Forest, XGBoost)
python models/train.py

# Step 3 — Generate SHAP summary plot
python models/explainability.py
```

---

## Starting the Application

**Terminal 1 — Backend:**
```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

**Terminal 2 — Frontend:**
```bash
streamlit run frontend/app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

---

## API Reference

### `GET /health`
Returns API and model status.

### `POST /predict`
**Request body:**
```json
{
  "pm25": 85.0,
  "pm10": 120.0,
  "no2":  55.0,
  "so2":  18.0,
  "co":   1.2,
  "o3":   60.0,
  "city": "Delhi"
}
```

**Response:**
```json
{
  "aqi": 162.0,
  "aqi_category": "Moderate",
  "aqi_color": "#ffff00",
  "shap_values": { "pm25": 42.1, "pm10": 9.3, ... },
  "model_name": "XGBoost"
}
```

Interactive docs: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Dataset

`india_city_aqi_2015_2023.csv` — Daily AQI readings for 10 Indian cities (2015–2023).

| Column | Description |
|---|---|
| city | One of 10 Indian cities |
| date | Daily date (2015-01-01 to 2023-12-31) |
| pm25, pm10, no2, so2, co, o3 | Pollutant concentrations |
| aqi | Air Quality Index (target variable) |
| aqi_category | CPCB category label |

---

## Models Trained

| Model | Notes |
|---|---|
| Linear Regression | Interpretable baseline |
| Random Forest | Bagging ensemble, RandomizedSearchCV tuned |
| XGBoost | Gradient boosting, RandomizedSearchCV tuned |

Best model selected by test R² and serialised to `models/artifacts/best_model.joblib`.
